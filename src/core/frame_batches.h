#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include <VapourSynth4.h>

#include "vsfeel.h"

// Output frames computed together, in one submission, for the filters whose single
// frame has too few workgroups to fill a GPU. The core exposes ONE compute queue, and
// every barrier of a submission waits for the submissions before it, so frames only
// overlap inside one.
//
// A lone request must not pay for a batch, nor make every filter above compute
// one, so arInitial decides the range: a frame is served alone until its
// playback position (Run) proves sequential, then with its whole aligned
// block. The first request of a block to become ready records it and the others
// take their frame from the cache. What keeps this right in any request order:
//
//  - A range always contains the requested frame, and the request asked for
//    every input of the range, so any request can finish without the others.
//  - Claims never overlap each other or the cache: a claim is cut to the free
//    frames around its own under the lock that registers it.
//  - A thread waits only on a claim, whose owner already holds all its inputs
//    and never waits here itself, so the wait always ends.
//  - The cache owns its frames until a caller takes one. Leftovers go when
//    their run is forgotten, past three batches' worth, or with the filter.
class FrameBatches {
  public:
    int size { 4 };        // the most frames in a batch
    int last_frame { -1 }; // last valid output frame index, -1 if unknown
    bool adapts { false }; // batches may get smaller, see follow()

    // arInitial: return frame `n` if a batch already computed it, else set the
    // range [first, last] this request may compute. It asks for the inputs of
    // [first, ahead]: a slow filter above needs the next batch requested early.
    VSFrame * plan(const int n, int & first, int & last, int & ahead,
                   const VSAPI * vsapi) {
        first = last = ahead = n;
        if (!batched()) {
            return nullptr; // unknown length: never request past the end
        }
        std::vector<VSFrame *> stale;
        VSFrame * hit = nullptr;
        {
            std::lock_guard guard(cache_lock);
            hit = take(n);

            // Requests in flight arrive slightly out of order, so a run accepts a
            // small step ahead of its newest frame and latecomers just behind it.
            // A longer step is a cut: the block must not ask for what it skips.
            constexpr int kBehind = 16;
            const int max_step = std::min(size, 8);
            Run * const slots = runs.data();
            Run * const end = slots + runs.size();
            Run * run = std::find_if(slots, end, [&](const Run & r) {
                return r.used && n - r.head <= max_step &&
                       r.head - n <= kBehind;
            });
            if (run == end) {
                run = std::min_element(slots, end,
                                       [](const Run & a, const Run & b) {
                                           return a.used < b.used;
                                       });
                // Nobody is playing there any more: drop what its batches left.
                std::erase_if(cache, [&](const auto & e) {
                    const bool drop =
                        e.first >= run->from && e.first < run->head + size;
                    if (drop) {
                        stale.push_back(e.second);
                    }
                    return drop;
                });
                *run = { .head = n };
            }
            run->used = ++requests;
            if (n > run->head) {
                run->seen <<= n - run->head;
                run->head = n;
            }
            const uint32_t bit = 1u << (run->head - n);
            const bool repeat = run->seen & bit;
            run->seen |= bit;

            // A repeated frame was served before, so it is alone again. From there
            // on every frame has one block, whichever request comes first.
            if (n >= run->from && !repeat) {
                const int now = std::min(adapted, size);
                const int block = n / now * now;
                first = std::max(run->from, block);
                last = std::min(block + now - 1, last_frame);
                ahead = std::min(n + now - 1, last_frame);
            }
            // Six of the last eight frames: more than a lone seek through a
            // frame-doubling or a five-frame temporal filter asks for.
            if (run->from == INT_MAX && std::popcount(run->seen & 0xFF) >= 6) {
                run->from = run->head + 1;
            }
            waiting += hit == nullptr;
        }
        for (VSFrame * f : stale) {
            vsapi->freeFrame(f);
        }
        return hit;
    }

    // arError: an input of this request's range failed. Serve the frames around it
    // alone, so that only the ones that need the bad input fail.
    void forget_run(const int n) {
        std::lock_guard guard(cache_lock);
        waiting -= batched();
        for (Run & r : runs) {
            if (n >= r.from && n <= r.head) {
                r.from = INT_MAX;
                r.seen = 0;
            }
        }
    }

    // arAllFramesReady: take frame `n` if it is there, else claim it with the free
    // frames around it in [first, last]. One lock covers both, so a frame another
    // batch published cannot be evicted between "it is cached" and "take it". NULL
    // means the caller owns the claim, which `first` and `last` now hold.
    VSFrame * take_or_claim(const int n, int & first, int & last) {
        std::unique_lock lock(cache_lock);
        waiting -= batched();
        cache_cv.wait(lock, [&] { return cache_has(n) || !claimed(n); });
        if (VSFrame * frame = take(n)) {
            return frame;
        }
        auto grow = [&](const int limit, const int step) {
            int f = n;
            while (f != limit && !cache_has(f + step) && !claimed(f + step)) {
                f += step;
            }
            return f;
        };
        first = grow(first, -1);
        last = grow(last, 1);
        claims.emplace_back(first, last);
        return nullptr;
    }

    // After a submission, which `pool` signals with `value`: how many frames the next
    // batches take. Returns that number if it changed, else 0.
    //
    // A batch starts when all its inputs are there. If they come from the CPU and the
    // output goes back there, the two copies then take turns while the GPU has nothing
    // to do, and single frames are up to 1.3 times as fast. So batches get smaller
    // while the GPU is idle and requests wait for uploads, and larger again when the
    // GPU always has two submissions more to do. With one or two requests at a time a
    // batch computes ahead, and is up to 1.7 times as fast as single frames.
    //
    // Only for filters whose clip the core uploads for them (`adapts`). Frames from
    // another GPU filter are waited for as well, but that filter needs the many
    // requests of a full batch, and frames in video memory cost no copy.
    int follow(const GPUDevice & g, VSGPUExecPool * pool,
               const uint64_t value) {
        if (!adapts || !batched()) {
            return 0;
        }
        uint64_t done = 0;
        g.vk->vkGetSemaphoreCounterValue(
            g.device,
            g.api->getGPUTimelineSemaphore(g.api->gpuExecPoolTimeline(pool)),
            &done);
        std::lock_guard guard(cache_lock);
        alone = waiting > 1 ? 0 : alone < 63 ? alone + 1 : 32;
        if (done + 2 < value) { // two or more earlier ones are not finished
            trend = std::max(trend, 0) + 1;
        } else if (done + 1 >= value && alone < 32) { // none
            trend = std::min(trend, 0) - 1;
        } else {
            trend = 0;
        }
        const int before = adapted = std::min(adapted, size);
        if (trend <= -std::max(adapted, 8)) {
            adapted = std::max(adapted / 2, 1);
            trend = 0;
        } else if (trend >= 4 || alone % 32 == 31) {
            adapted = std::min(adapted * 2, size);
            trend = 0;
        }
        if (adapted > before) {
            // The larger blocks start behind the last smaller one that was asked for.
            for (Run & r : runs) {
                if (r.from != INT_MAX) {
                    r.from = std::max(r.from, (r.head / before + 1) * before);
                }
            }
        }
        return adapted == before ? 0 : adapted;
    }

    void release_claim(const int first, const int last) {
        std::lock_guard guard(cache_lock);
        for (auto it = claims.begin(); it != claims.end(); ++it) {
            if (it->first == first && it->second == last) {
                claims.erase(it);
                break;
            }
        }
        cache_cv.notify_all();
    }

    // Publish freshly computed frames, hand frame `n` back to the caller and
    // drop the claim. The take happens under the same lock as the publish, so a
    // sibling batch publishing (and evicting) concurrently cannot take it first.
    // The oldest entries are evicted past three batches' worth; their frames are
    // freed outside the lock.
    VSFrame * publish(const int n, const int first, const int last,
                      std::vector<std::pair<int, VSFrame *>> & produced,
                      const VSAPI * vsapi) {
        std::vector<VSFrame *> victims;
        VSFrame * mine = nullptr;
        {
            std::lock_guard guard(cache_lock);
            for (auto & p : produced) {
                cache.push_back(p);
            }
            produced.clear();
            const size_t cap = static_cast<size_t>(size) * 3;
            while (cache.size() > cap) {
                victims.push_back(cache.front().second);
                cache.erase(cache.begin());
            }
            mine = take(n);
        }
        release_claim(first, last);
        for (VSFrame * v : victims) {
            vsapi->freeFrame(v);
        }
        return mine;
    }

    // The cache owns every frame no caller has taken yet.
    void free_frames(const VSAPI * vsapi) {
        for (auto & entry : cache) {
            vsapi->freeFrame(entry.second);
        }
        cache.clear();
    }

  private:
    // One playback position: its newest request and which of the frames before it
    // were requested.
    struct Run {
        int head {};          // newest frame requested
        int from { INT_MAX }; // first frame served in batches, once sequential
        uint32_t seen {};     // bit i: frame head - i was requested
        uint64_t used {}; // request counter at the last match, 0 = free slot
    };

    bool batched() const {
        return size > 1 && last_frame >= 0;
    }

    bool cache_has(const int n) const {
        for (const auto & e : cache) {
            if (e.first == n) {
                return true;
            }
        }
        return false;
    }

    bool claimed(const int n) const {
        for (const auto & c : claims) {
            if (n >= c.first && n <= c.second) {
                return true;
            }
        }
        return false;
    }

    VSFrame * take(const int n) {
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if (it->first == n) {
                VSFrame * frame = it->second;
                cache.erase(it);
                return frame;
            }
        }
        return nullptr;
    }

    std::vector<std::pair<int, VSFrame *>>
        cache; // computed frames awaiting a caller
    std::vector<std::pair<int, int>> claims; // ranges being recorded
    std::array<Run, 4> runs {};              // recent playback positions
    uint64_t requests {};
    int adapted { INT_MAX }; // frames in a batch at the moment, if not `size`
    int waiting {};          // requests that wait for their inputs
    int alone { 32 }; // submissions since three requests waited together, to 63
    int trend {};     // submissions in a row that ask for larger batches (> 0)
                      // or smaller ones (< 0)
    std::mutex cache_lock; // guards everything private
    std::condition_variable cache_cv;
};

# Analyse — notes

**Shipped.** `core.vsfeel.Analyse` and `AnalyseMany` find where every block of a frame
moves, `Recalculate` carries those vectors to smaller blocks, and `refine` does that
inside `AnalyseMany`. For integers of 8 to 16 bits every vector and SAD is MVUtensils 11's,
bit for bit, wide search and scene cuts included. f32 SADs differ in their last bits, because
MVUtensils' order of adding depends on the CPU. That can turn a vector between two nearly
equal ones; it did in none of 146,000. Where sharpened half pixels are beyond 0 to 1, chroma in
4:4:4 stops at what fits in 32 bits, and MVUtensils' goes on: with blocks of 128 that swap black
and white, SADs came out up to 0.06% smaller, and with `pnew=0` 4 of 320 vectors were others.
Without that the sum starts again at 0, and at any block size most vectors can be wrong.
f16 is exact against f32 on the same samples. Blocks of 8, 16, 32, 64 and 128 with any
overlap up to half, `pel` 1 or 2, `search` 1 to 3, `trymany=0`; anything else is refused.

| GPU ms per frame, vectors only, 1080p 4:2:0 u16 | Radeon 8060S | RTX 5090 | RTX 5070 Ti | RTX 5070 | RTX 3060 | RTX 2080 Ti |
|---|---:|---:|---:|---:|---:|---:|
| tr=1, blocks 16 refined to 8 | 3.2 | 1.3 | 1.7 | 2.0 | 5.2 | 4.0 |
| the same, white noise of sigma 3 | 11.1 | 5.7 | 6.5 | 7.1 | 20.8 | 14.5 |
| tr=2, blocks 64 refined to 8 | 4.0 | 1.6 | 2.2 | 2.5 | 8.5 | 5.2 |
| the same, white noise of sigma 3 | 9.2 | 4.1 | 5.2 | 6.2 | 21.9 | 13.1 |

Public clip of 32 frames, 18 of them behind a scene cut, `satd=True, mvlambda=100`, one
request, from timestamps over 60 frames. `DEGRAIN.md` has the whole chain beside a CPU and
mvutensilsvk.

## Implementation

`src/filters/mvtools/analyse.{comp,cpp}`, `analyse_small.comp` for nearly all searches, and
`motion.glsl` with what they share. `mv_layout.h` holds the layout of the super and vector
frames.

- **The serial scan as a fixed point.** MVUtensils starts each block from its neighbours'
  results, so every block waits for the one before. Here all blocks start at once with the
  coarser level's vectors as a guess for their neighbours. Then only those go again that
  have a neighbour which came out different, until none is left. Each block has then seen
  exactly what it would have seen in the scan.
- **A serial last step** (`ENTRY_FINISH`) takes what the recorded rounds leave over, in scan
  order. It also does the wide search of very bad blocks: its threshold depends on how
  many there were before.
- **No submission runs for seconds.** The serial step stops after `kPieceSteps` and goes on in
  another dispatch. A frame whose worst case exceeds `kMostCost` goes out in several
  submissions, under a lock, because they share the scratch buffers. At blocks 16 that is every
  1080p frame, and costs 1 to 2% of `feel_degrain`.
- **Many directions go in batches** (`kMostArea`), each searched like a frame with fewer of them
  and in submissions of its own: 21 at a time at 1080p, 5 at 2160p. That bounds every pass, and
  the scratch buffers hold one batch only. A batch has its own `GridInfo`s and table of frames;
  no kernel knows of it.
- **A batch shrinks to the device.** After planning, every dispatch the batch makes and every
  scratch buffer is checked against the device's limits; one that does not fit is planned again
  with fewer directions. Analyse's search lists take one head for all directions, Recalculate's
  refine lists one per direction; only a single direction that cannot fit is an error.
- **Rounds are indirect dispatches** over a list that the round before wrote. An empty one
  costs 2 to 3 us.
- **Rules that depend on the scan have closed forms** in `motion.glsl`: the global vector,
  which MVUtensils clips to every block it passes (`global_at()`), and the diagonal
  neighbour, which is above only in the last row.
- **Threads side by side, tiles stacked.** A 64x64 block has 16x4 threads with a column of
  four 4x4 tiles each. NVIDIA fetches a load by the memory rows its 32 threads touch; this
  layout compares 1.8 times as fast as four tiles in a row. With 128x128 a thread has 16
  tiles and takes them in portions of four (`PORTIONS`): registers hold no more, and floats
  hold the sum of four tiles exactly.
- **A hexagon or ring shares its rows** (`WITH_WINDOWS`): each row is read and transformed
  once for all candidates on it. The finest level and the coarser ones have a kernel each
  that holds only their own patterns (`SearchSpec::together`).
- **Blocks from 32x32 up remember their last 32 candidates** (`seen[]`), so a later round
  measures only what is new.
- **Nearly all searches use other kernels**, see below. The ones above serve padding below 4
  (`is_small()`).
- **Barriers wait for the lists' counts only before a dispatch that reads one.** Most passes of a
  quiet frame find nothing to do, and there it is the barriers that take the time: about 4% of a
  clean clip at blocks 16 on the RTX 5090, 2% on the RTX 5070.
- **One set of scratch buffers per instance.** A barrier waits for the whole queue, so frames
  could not overlap anyway. One set per frame took 296 instead of 40 MiB at blocks 16 with
  8 requests.
- **Creation checks every reachable read** (`fits()`): all blocks, with the outermost
  vectors the clipping allows, against the planes of the super.
- **What decides where a frame is read is checked again on the GPU** (`word_of()`, `listed()`),
  so that a wrong start stays inside the frame. The rows after it are not checked: a wrong start
  in the frame's last rows can still read past the end. On 25 December 2026 a Radeon 8060S was
  reset in a test run by reads at two frames' addresses plus 8 GiB, which is what a sample number
  slightly below 0 comes to. The same wrong place in the centre and in a reference fits a wrong
  `luma_at` in `GridInfo`, but not a wrong block number: `%` is `OpSMod`, which keeps
  negative ones inside the grid, on that Radeon too. With every read of such searches compared
  with the frame's size on lavapipe, none was outside. So the likely cause is that machine's
  memory, which had failed in other filters, too. That is not proven. The checks cost less than
  can be measured. Not covered: a table of frame addresses that reads as zero, seen before as
  well. The addresses could come with the commands, as `Super` and `Degrain` have them.

### Tables, settling, rows

`analyse_small.comp`, because the general rounds have too little to do at 16x16, where most of
them only find out that nothing changes, and far too much with grain.

- **Windows.** Each cell of half a block is compared once with 10x10 vectors around the mean of
  the coarser level's vectors of the four blocks on it, and with zero and the global one.
  All rounds then only add four table entries per candidate.
- **With another overlap than half every block has four cells of its own** (`HALF`), as no two
  blocks share a whole one. Without any overlap that is as much work as the shared ones at
  half. Through the general kernels sigma 3 took 39 instead of 1.9 ms on the RTX 5090 at blocks 16
  without overlap, and 71 instead of 5.3 on the RTX 3060. On clean footage the 3060 is up to
  1.6 times as slow with tables, and still 1.5 to 2.3 times as fast as MVUtensils on its box's CPU.
- **`refine` only takes half overlaps.** With others the grid of the smaller blocks can be larger
  than the super's, depending on the size of the clip.
- **An entry of a u16 cell of 8x8 is luma plus chroma, with luma's lowest byte on top.** MVUtensils
  rounds the penalties of luma and chroma down separately; the low byte is enough to repeat
  that (`with_penalty()`). Larger cells and floats keep the two apart.
- **Chroma's tables follow its subsampling:** 6 vectors where it is halved, 10 where it is not,
  each way. A cell of 4x4, for blocks of 8, is a single tile for 4 threads instead of 16.
  One of 64x64, for blocks of 128, has 64: with 16 the finest level of a 2160p clip took
  10.5 ms on a Radeon 8060S, now 3.6, and whole frames are 2 to 10% faster on NVIDIA.
- **Chroma's tiles roll:** a tile's lower rows are the next one's upper ones, as with luma. One
  own row at a time read five rows of the reference for it, and 4:4:4's tables took 2.7
  instead of 1.3 ms at blocks 64 on the RTX 5070.
- **Settling.** A thread takes a block and follows its changes to the next one, up to 32
  turns per round; a queue gives further blocks to idle threads. `stamp` counts the
  changes nobody has looked at. Who raises it from 0 has to see to the block, and it goes
  back to 0 only if it did not rise meanwhile, so no change is lost.
- **A settling thread keeps little while it measures.** What it learned of its block goes to
  memory at once, and a candidate is judged as soon as its sums are known; of the open ones a bit
  each is left. That took the kernel from 232 to 161 registers on the RTX 5090 and from 239 to 128
  on the RTX 3060. More groups fit on the GPU, and others work while one waits for memory: the
  first round at 16x16 takes 0.69 instead of 0.86 ms in fast motion on the RTX 5070, 1.68 instead
  of 2.16 on the Radeon.
- **Blocks start one after the other on the finest level** (`stagger`). All at once, nearly every
  first turn is for nothing, as the neighbours still have the coarser level's vectors. So in a
  row every fourth block begins, and the next one in the scan sees its result. The first
  round takes as long as before, the later ones and the rows have less to do: 5% of a frame after
  a cut on the RTX 5070 and the Radeon. Coarser levels have few blocks and would only wait.
- **Vectors outside the windows** are measured by all threads of the group together. At 16x16 the
  finest level's first round has 23,000 of them in an ordinary frame of the public clip, 425,000
  in fast motion and 650,000 behind a cut. From 32x32 up the 6 or 8 vectors of a step are one job
  (`measure_pattern()`): they lie on the same rows, each read and transformed once.
- **After a scene cut a few groups have most of the work**, because one search in ten needs 14
  vectors from the pictures. At 64x64 the busiest of 122 groups measured 900 times in a row
  while most of the GPU had nothing to do. So groups on small levels start with 8 blocks
  instead of 64, those for blocks from 32x32 up have 128 threads, and one that passes `BUDGET`
  leaves its blocks to the next round.
- **Rows, for grain** (`ENTRY_ROWS`). With white noise of sigma 10 a change goes on for up to
  475 blocks. All at once, dozens of changes chase each other through the same blocks: 120
  searches per block. So a group of `ENTRY_SETTLE` that still has more than 8 blocks at work
  after 8 turns gives up, and each row of blocks gets a group of its own, which works from
  the first block that is due. A change only goes along a row and down, so a row is done soon
  after the one above.
- **A row's turn takes about 5 us.** It makes one trip to memory, for the row above and the
  tables of up to 4 blocks, loaded as `uvec4`; single words came one after another and took
  5.0 instead of 1.8 us. All else is in shared memory, and 8 threads try one candidate each.
- **Helpers for large blocks.** 32 threads own a row. With blocks of 64 there are 96 more, with
  32 another 32, that only measure: a level has 130 rows, the GPU room for thousands of
  groups. Sigma 3 at 64x64 on the RTX 5090: 5.1 to 2.2 ms.
- **The coarser levels settle in a kernel of their own** (`COARSE`). They have few blocks, so
  their time is turns that wait for memory, one after the other, while most threads of a group
  have nothing to do. A search ends there with the 24 vectors around its best starting point.
  They were three steps with a wait each; now all threads look them up at once, three each, for
  up to 32 blocks (`refine_at_once()`). Where the windows lack more than 4 of them, all are
  measured as 5 columns, whose threads read each row for 5 vectors. At 16x16 a frame in fast
  motion takes 1.91 instead of 2.12 ms on the RTX 5090, 2.64 instead of 2.87 on the RTX 5070 and
  4.32 instead of 4.58 on the Radeon, one behind a cut 2.84 instead of 3.32 on the RTX 5090.
  Ordinary frames stay the same.
- **Groups of the coarser levels have 128 threads,** those of the finest at 16x16 only 64 for
  settling and 32 for rows: with 128 for all rows the RTX 5070 is up to 19% slower with grain, the
  RTX 5090 up to 12% faster. With 64 for the coarser levels fast motion takes 5% longer on the RTX
  5090. For rows at 32x32 it makes no difference.
- **The finest level's kernel reads its number of steps from memory.** It is always 3, but as a
  constant it cost the RTX 3060 20% of the first round.
- **The width of the widest row is a constant of the pipeline.** Every turn compares the whole row
  above. With room for 512 blocks where 1080p has 239, the rows took 5.7 instead of 4.9 ms with
  sigma 3 on the RTX 5090, 5.7 instead of 5.0 on the RTX 5070. On the Radeon and the RTX 3060 the
  difference is within the scatter.
- **Rows leave no marks for each other.** A block remembers which vectors of its neighbours it
  used (`used`) and is due when they are others now. Fences between marks and vectors had
  cost more than reading the whole row above.
- **Two dispatches of at most 4096 turns a row.** With 1024 turns and a shorter wait for the
  row above, 2160p with noise of sigma 10 left so much to the serial step that a frame took
  0.7 s on the RTX 5070; now it is 0.1 s.
- **A row's shared arrays are whole sets of 32 words** (`PLACES * THREADS`), up to 1024 blocks.
  Exactly 239 words put the next array across the 32 that threads read side by side: 9.5
  instead of 8.4 ms with noise of sigma 3 on the RTX 5070.
- **The top level has no rows.** Its vectors start from SADs, which `used` does not hold.
- **Any `search` and range can go through the tables** (`STEP_BY_STEP`): settling and rows then
  take their steps from `next_step()`, as the general kernels do. Rings and hexagons with a
  range of 2 keep their shorter ways. With `search=1` the finest level is searched like a coarse one.
- **`search=1` stops at a range of 4.** Vectors outside the windows are measured again whenever a
  block has another turn, and with noise that is most of them: a 1080p frame at tr=1 with sigma 10
  takes an RTX 3060 0.28 s at a range of 4, 1.5 s at 8. The CPU has every block once.

### Exactness traps

- **Samples are floats plus 2^23**, so the difference of two is exact without a conversion.
  A sum of two is not: past 2^24 odd numbers are lost. `across()` and `hadamard()` need
  `precise` on the subtraction and on the sum after it; NVIDIA's drivers 595, 615 and 620
  add first otherwise (SADs off by up to 93); 580 and RADV do not.
- **A `barrier()` must not depend on one block's state** where a group holds several.
  Neither tests nor validation show it.
- **A thread that looks up for another one's block takes all it needs from the job** (`Job`),
  the direction's global vector as well. A leftover of its own block gave wrong vectors by
  chance, in fast pans on the Radeon and the RTX 5070, 3060 and 2080 Ti but not on the 5090, and
  no other test saw it: `test_pans`.
- **Float sums in the tables are whole numbers**, fractions of a 16-bit code, so that they come
  out the same in any order. Otherwise ties between vectors that lead to the same samples fall
  differently than with measured ones.
- **`NONE` as a cost must never be added to:** it wraps around and wins. Only a large
  `mvlambda` shows it.
- **SADs of 128x128 blocks need all 32 bits,** their costs more (4:4:4 with `satd` comes to 2^32
  less 65536). Costs then stop at `NONE` (`plus()`), where MVUtensils still tells them apart.
  With the default penalties that takes a SAD above 91% of the largest, and only 4:4:4 has such
  ones; 4:2:0 gets there with a `pzero` above 150. `test_costs_past_32_bits` does. `mvlambda` has
  to fit 31 bits on the coarsest level: 1000 with `plevel=2` is refused, unlike in MVUtensils.
- **Specialization constants in vector arithmetic** (`ivec2(A, B) - 1`) fail validation;
  write `ivec2(A - 1, B - 1)`.
- **GPU-AV's check of indirect dispatches** (`gpuav_indirect_dispatches_buffers`) crashes the
  layer here and reset the Radeon once. Keep it off.

### Tests

`tests/test_motion_search.py` compares with MVUtensils through `tests/mv_reference.py`, which
hands its super and vector frames over, so nothing else can hide or cause an error. The
test clip has a cut, which leaves work for the serial last step in every case. `test_pans` has
fast pans in four directions, whose global vectors lie outside each other's tables.

**Two wrong pictures on one Radeon 8060S are put down to that machine.** On 25 December 2026
`test_reuses_vectors_and_stays_on_the_gpu` failed once, and a loop of the same comparison once, both
with vectors made in the first seconds of a process and with other programs on the GPU. The
second one's numbers of wrong samples are those of a single super frame, number 3, that is blank
or garbage: super frames come before the search. The first one's could not be repeated. That
machine is known to lose or blank whole pictures of other filters under such load, too.

- Not the cause: old contents of the scratch buffers (filled with garbage, 105 of 105 cases exact)
  and the order of the lists (shuffled, exact on the Radeon, an RTX 5070 Ti and the CPU driver).
- It did not come back: 592 new processes on that Radeon made 1,184 right results, half of them
  without `search` 1 and 3 and other overlaps, and longer runs about 57,000. An RTX 5070 Ti made
  526 in 263 new processes.

## Performance

The same runs by step, all levels together, on the RTX 5070:

| ms | tables | settling | rows | serial step | refining to 8 | sum |
|---|---:|---:|---:|---:|---:|---:|
| tr=1, blocks 16 | 0.42 | 0.98 | 0.36 | 0.02 | 0.10 | 2.0 |
| the same, sigma 3 | 0.43 | 1.82 | 4.40 | 0.02 | 0.37 | 7.1 |
| tr=2, blocks 64 | 0.70 | 1.09 | 0.16 | 0.01 | 0.53 | 2.5 |
| the same, sigma 3 | 0.71 | 1.85 | 1.78 | 0.01 | 1.78 | 6.2 |

The longest submissions with white noise of sigma 10, which leaves the most to the late passes:

| ms | RTX 3060 | RTX 5070 |
|---|---:|---:|
| 2160p, blocks 16, tr=1 | 186 | 83 |
| 2160p, blocks 16, tr=3 | 322 | 125 |
| 2160p, blocks 16, tr=6 | 278 | 128 |
| 2160p 4:4:4, blocks 16, tr=1 | 158 | 76 |
| 2160p, blocks 8, tr=1 | 164 | 61 |
| 2160p 4:4:4, blocks 8, tr=1 | 244 | 102 |

Other formats, search only, the clip of 32 frames, with the general rounds and with tables:

| ms | RTX 5070 | RTX 3060 | RTX 2080 Ti | Radeon 8060S |
|---|---:|---:|---:|---:|
| 4:4:4, blocks 16 refined to 8 | 4.1 / 2.8 | 9.1 / 7.1 | 6.9 / 6.5 | 5.2 / 4.8 |
| the same, sigma 3 | 317 / 9.7 | 464 / 26 | 404 / 20 | 265 / 16 |
| 4:4:4, blocks 64 refined to 8 | 4.8 / 4.4 | 11.2 / 11.7 | 9.3 / 9.4 | 7.4 / 7.4 |
| the same, sigma 3 | 60 / 9.5 | 84 / 31 | 117 / 22 | 61 / 16 |
| 4:2:2, blocks 16 refined to 8 | 3.7 / 2.4 | 7.9 / 6.0 | 6.2 / 5.6 | 4.9 / 4.4 |
| 4:2:2, blocks 64 refined to 8 | 3.6 / 3.2 | 8.3 / 8.9 | 6.4 / 6.7 | 5.9 / 5.1 |
| blocks 8 | 4.4 / 3.9 | 9.2 / 10.8 | 7.3 / 8.2 | 6.1 / 6.8 |
| the same, sigma 3 | 39 / 18 | 85 / 46 | 67 / 34 | 52 / 27 |

Longer searches of the finest level against MVUtensils on the CPU: 1080p, blocks 16, tr=1, ms:

| clean / sigma 3 | RTX 5090 | Core Ultra 9 285K | RTX 3060 | RTX 2080 Ti | RTX 5070 |
|---|---:|---:|---:|---:|---:|
| `search=2` | 1.3 / 5.5 | 3.8 / 4.4 | 5.3 / 19 | 3.8 / 14 | 1.9 / 6.8 |
| `search=1` | 1.4 / 7.8 | 4.8 / 5.9 | 5.5 / 24 | 4.1 / 18 | 2.2 / 9.6 |
| `search=1, pelsearch=4` | 3.7 / 37 | 9.9 / 14 | 15 / 90 | 12 / 89 | 5.2 / 53 |
| `search=3` | 2.4 / 19 | 5.7 / 7.8 | 9.0 / 55 | 7.2 / 44 | 3.3 / 24 |
| `search=3, pelsearch=16` | 8.8 / 102 | 12 / 18 | 29 / 290 | 23 / 203 | 11 / 131 |

Half of the clip of 32 frames is cuts and fast motion, where most vectors lie outside the windows. In its
ordinary frames the tables are 1.4 to 1.9 times as fast at blocks 16 and 1.2 to 1.4 times at
blocks 64 on all four cards. Blocks 8 come out even, except on the RTX 5070, where they are 1.3
times as fast.

- **Loads and arithmetic cost about the same on NVIDIA.** One 64x64 luma candidate takes an
  RTX 3060 7 ns with the arithmetic alone, 10 ns with the loads alone and 10 ns with both,
  so saving only one of them gains little.
- **The general kernels' late rounds are waiting, not work.** A round with a handful of blocks
  takes 15 to 30 us on every NVIDIA card.
- **Real footage is quiet:** after the first round 3 to 85% of the blocks go again, 1.1 to
  2.8 turns per block in all.
- **The shared rows cost the RTX 2080 Ti 16%** (246 to 206 fps), while the RTX 5070 and 5070 Ti
  gain 11% and 6%. In a test of their own they are 1.6 times as fast there, too; in the
  kernel its driver takes 128 instead of 96 registers. `kNoneTogether` in both `kSearch`
  rows of `plan_levels()` turns them off.
- **Settling and rows are waiting, too.** One turn follows the other, each with its trips to
  memory, and a faster GPU does not make them much shorter: at 16x16 with noise the RTX 5090 is
  hardly faster than the RTX 5070.
- **Code that never runs costs the RTX 3060 registers.** `measure_pattern()` behind a condition
  the driver could not resolve made settling at 16x16 30% slower there; `PATTERNS` is a
  constant for that reason.
- **Order on a list matters.** Recalculate's blocks once put themselves on it one by one, so
  neighbours ended up far apart and shared no reads: 0.75 instead of 0.33 ms to 8x8 on the RTX
  5090. Now a group puts its blocks there together, a list per direction.
- **Creation compiles 0.9 s beside the RTX 5090 and 2.5 s on 10 CPU threads beside the RTX 3060**
  at blocks 64 refined to 8, and 0.5 and 1.2 s at the defaults. One kernel after the other it was
  3.0 and 8.2, 2.5 and 5.2 s. Now the slowest one counts, settling or rows, to which every copy of
  the comparison or of the look-ups adds. From the cache on disk it takes 0.01 s.
- **A clip of another width compiles only the rows again,** as `widest` is 0 for the other
  kernels. One after the other that is 0.8 instead of 2.5 s beside the RTX 5070 Ti.

## Historical

- **2026-12-24 — first version.** From one candidate after the other in a loop per step to
  shared rows in one loop: 5.0 to 4.2 ms on the Radeon, 2.8 to 2.5 ms on the RTX 5070.

- **2026-12-24 — frames after a cut, and noise at large blocks.** Vectors measured 8 at a time,
  small starting groups, more threads: `feel_degrain` at blocks 64 from 7.3 to 3.7 ms clean and
  16.1 to 7.5 ms with sigma 3 on the RTX 5070, 8.8 to 5.3 and 18.7 to 10.8 on the Radeon. The first
  round took 1.3 ms at 64x64 on the RTX 5090, most of it one group.

## Open work

- **Compile time.** The patterns doubled it; the rows hold five of them. "Coarse level" and the
  half-pel step as constants of the pipelines take 10 to 15% off that kernel, but at 64x64 they
  would need another one.
- **Noise at blocks of 16.** At `feel_degrain`'s defaults a Core Ultra 9 285K is quicker than
  the RTX 50 series only with noise of sigma 10, but quicker than the RTX 3060, the RTX 2080 Ti
  and the Radeon with grain of sigma 2 already. mvutensilsvk is quicker with noise up to sigma
  4, and beside the RTX 5090 on a clean clip as well. See the tables in `DEGRAIN.md`. Nearly all
  of the time goes into the rows.
- `pel=4`, the other values of `search`, and `trymany`.

## Do not retry

- **Quarter blocks shared by the four blocks on them, at 64x64:** 6.7 against 5.3 ms on the
  Radeon, 4% slower on the RTX 2080 Ti, within 3% on the 50 series.
- **A block's 8 candidates spread over more threads in late rounds:** slower everywhere.
- **One group per row of blocks for the late rounds:** one unlucky row holds up all others.
- **A group follows a change to the next block by itself, at 64x64.** With 4 turns the late
  rounds and the serial step nearly vanish, but the first round grows by as much: 1.62 against
  1.53 ms on the RTX 5090, 2.55 against 2.57 on the RTX 5070, 6.3 against 5.7 on the RTX 2080 Ti.
  The waiting is in a block's turn, which reads the frame several times in a row, and not
  between rounds. At 16x16 a turn only looks up tables, so there it pays.
- **One window with offsets chosen at run time** for all patterns: the selects cost more than
  the loads they save, and registers rise to the limit of 255.
- **Aligned 8-byte loads:** up to 20% slower on the RTX 3060.
- **Each chroma position once per step:** exact, but the bookkeeping costs more.
- **Less state per thread:** 96 to 80 registers and 1% faster on the RTX 3060, 5% slower on the
  RTX 5070.
- **16x16: a group owning a fixed tile of blocks:** 12 times the work of a list.
- **Rows claimed by any idle group** instead of one group each: most claims were lost, and the
  marks they need cost two fences per turn.
- **Rows at 16x16: other ways to measure less.** Half of a turn or more goes into vectors outside
  the tables, 2 to 3 times a turn. They are the neighbours' vectors, near nothing a table could be
  centred on: tables built again around the vectors found so far, just before the rows, miss 7 to
  17% more. Two parts per thread at once: 13% slower on the RTX 5090, 30% on the RTX 3060, and more
  on clean footage. 64 threads per row: 14% slower on the RTX 5090.
- **Rows at 16x16: more blocks per turn.** Simulated, 32 instead of 4 need 390 instead of 616 turns
  with sigma 3, 526 instead of 1057 with sigma 10 and 113 instead of 162 with film grain, for 2.2,
  2.7 and 1.4 times the searches. The Radeon and the RTX 3060 have no room for that. Not built.
- **Settling gives up after 2, 4 or 16 turns instead of 8:** 2 and 4 cost the Radeon up to 15% on
  clean footage or light noise, 16 is within the scatter.
- **Rows: what a block measured kept for its next turn:** no gain on either vendor. A changed
  start leads to other vectors.
- **Several output frames in one pass**, to share the waiting: a larger radius does the same to
  the GPU, and twice the directions take 1.7 to 1.8 times as long on the RTX 5090 and about
  twice as long on the others.
- **The previous frame's vectors as the first guess** instead of the coarser level's: exact, as
  any guess is, and no faster in any kind of frame.
- **16x16: windows of 8x8 or 9x9** miss too often or waste a fifth of the steps; **a second window
  per cell** costs 30% more for a third fewer misses; **other centres** made no difference.
- **16x16: windows in shared memory:** 31 KB, 18,600 instructions, slower.
- **16x16: the 8 positions around an outside vector from shared rows:** 13,400 instructions,
  settling 1.16 against 0.90 ms on the RTX 5070.
- **16x16: fewer starting blocks per group in the finest level's first round:** 15% slower on the
  RTX 5070.
- **64x64: 256 threads per group for settling:** 16.8 against 9.7 ms on the RTX 3060, no faster on
  the RTX 5090.
- **Recalculate: 16 bytes per load, two tiles beside each other to a thread:** 2.5 times slower on
  the RTX 3060. **Rows kept for the tile below:** within 3%. **Samples unpacked without a
  branch:** nothing.
- **16x16: all that a far block's later steps can lead to, copied to shared memory first.** One trip
  instead of one per step, but 5.4 KB per block. Fewer groups fit, and
  the first round took 0.48 instead of 0.36 ms in fast motion on the RTX 5090, 2.84 instead of
  1.68 on the Radeon.
- **16x16: a candidate given up after its upper half.** Only 1 to 3% can be, as after a cut all are
  about equally bad.
- **16x16: a memory of the last refinement's sums** has 8 to 16% of what later turns want on the
  finest level and costs more than that.
- **16x16: the last ring of the finest level in 3 columns** that share rows, instead of 8 vectors:
  the first round took 0.47 instead of 0.38 ms in fast motion on the RTX 5090, 0.79 instead of
  0.70 on the RTX 5070 and 1.83 instead of 1.65 on the Radeon.
- **16x16: what a group leaves over straight to the rows,** without a round of its own: 0.70
  instead of 0.59 ms for both on the RTX 5090. A larger `BUDGET` only moves the time into the
  first round.
- **`measure_column()` with the code of the other steps,** `add_window()` for luma and a vector's
  chroma at a time, 54 lines less: frames take 1 to 4% longer on the RTX 5090 and 5070. Only the
  chroma, 32 lines less: 4:4:4 in fast motion 3% longer on the RTX 5090.
- **The coarser levels' rows with their rings at once, too:** 2% behind cuts on the RTX 50 series,
  nothing on the Radeon, for one more kernel.
- **16x16: all upper parts measured first,** which lie on fewer rows: up to 3% faster on the
  Radeon, 1 to 2% slower on the RTX 50 series.
- **16x16: a first round without measuring, measuring while lookups are in flight, one patch
  after the other to save registers:** no change in total.

## Debug env vars

None of its own. `VSFEEL_DEBUG=1|2` and `VSFEEL_TRACE=1|2` are shared.

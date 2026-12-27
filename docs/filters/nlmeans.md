# NLMeans

Vulkan version of [KNLMeansCL](https://github.com/Khanattila/KNLMeansCL) by Khanattila.

Removes noise using [non-local means](https://en.wikipedia.org/wiki/Non-local_means), averaging pixels with nearby pixels whose surrounding patches look similar. Works within a single frame or across neighboring frames.

For chroma, [WNNM](wnnm.md) usually looks better at a similar speed.

```python
core.vsfeel.NLMeans(
    clip clip[,
    int d=1,
    int a=2,
    int s=4,
    float h=1.2,
    int wmode=0,
    float wref=1.0,
    string channels="auto",
    clip rclip]
)
```

## Parameters

- ### `d`
    (int, default: 1, range: 0..16): How many frames before and after the current one to use. `0` works on each frame alone and is about 3x faster, while `2` is slower.
- ### `a`
    (int, default: 2, range: 1..64): Search window radius in pixels within each frame. Larger windows get much slower (about 3x as slow at `4`, 10x at `8`).
- ### `s`
    (int, default: 4, range: 0..8): Radius in pixels of the patch compared around each pixel. Costs little speed even at `8`.
- ### `h`
    (float, default: 1.2, range: > 0): How strong the denoising is, consistent across bit depths. Higher values remove more noise but also soften detail.
- ### `wmode`
    (int, default: 0, range: 0..3): How quickly a patch's weight drops as its difference `x` grows:

    - `0`: `exp(-x)`
    - `1`: `max(1 - x, 0)`
    - `2`: `max(1 - x, 0) ** 2`
    - `3`: `max(1 - x, 0) ** 8`

- ### `wref`
    (float, default: 1.0, range: >= 0): Weight given to the pixel itself relative to its best match.
- ### `channels`
    (string, default: `"auto"`): Which planes to denoise together: `"Y"` (luma, brightness), `"UV"` (chroma, color), `"YUV"` (4:4:4 only), `"RGB"`, or `"auto"` (`"RGB"` for RGB clips, `"Y"` for others, leaving chroma untouched). On subsampled YUV clips, run `"Y"` and `"UV"` in separate calls.
- ### `rclip`
    (clip, optional): Guide clip used to measure similarity while still denoising `clip`. Must match `clip` in format, dimensions, and frame count.

Compared with vszip: arguments and defaults match, except `channels` comes before `wmode` in vszip.

## Examples

```python
import vsfeel

# Luma and chroma of a 4:2:0 clip in separate calls
denoised = core.vsfeel.NLMeans(clip, h=0.6, channels="Y")
denoised = core.vsfeel.NLMeans(denoised, h=0.4, channels="UV")

# Luma with BM3D and chroma with NLMeans, both guided by feel_degrain
clip = core.std.GPUUpload(clip)  # upload once for the whole chain
ref = vsfeel.feel_degrain(clip, tr=2, blksize=64, refine=3)
denoised = core.vsfeel.BM3D(clip, ref=ref, sigma=[0.7, 0, 0], radius=2)
denoised = core.vsfeel.NLMeans(denoised, d=2, h=0.2, channels="UV", rclip=ref)
```

In vs-jetpack, `nl_means` uses this filter with [`backend=vsfeel.Backend`](../functions/backend.md).

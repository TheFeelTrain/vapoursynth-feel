# Model

Runs the [ArtCNN](https://github.com/Artoriuz/ArtCNN) neural networks by Artoriuz from their ONNX files.

ArtCNN doubles the size of anime, or repairs chroma (color planes) and JPEG damage at the original size. Model works like a [vs-mlrt](https://github.com/AmusementClub/vs-mlrt) plugin, so [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) can use it for its `ArtCNN` scalers without a separate runtime. New ONNX files work right away if they use the same layout.

On NVIDIA cards, vsfeel automatically uses the card's matrix units (tensor cores), running `R16F96` 1.3x to 1.7x as fast as TensorRT at its best settings and `R8F64` 1.0x to 1.2x as fast. For `C4F32` and `C4F16`, speed ranges from 0.75x to 1.5x on RTX 30 cards and newer, depending on the card and clip format, though `C4F16` is clearly faster when frames stay on the GPU. On Radeon cards, vsfeel is faster than MIGraphX. See [Performance](../performance.md) for speeds by card.

RTX 20 cards need driver 615 or newer to use their matrix units. Without them, TensorRT is still more than twice as fast. With RTX 50 cards, use driver 620 or newer, because `R8F64` can be slower with older ones. Radeon cards from the RX 7000 series on use theirs on Linux.

```python
core.vsfeel.Model(
    clip[] clips,
    string network_path[,
    int[] overlap=[0, 0],
    int[] tilesize,
    string flexible_output_prop]
)
```

## Parameters

- ### `clips`
    (clip): One clip in 16-bit integer, half float, or 32-bit float.

    | Network | Clip | Result |
    |---|---|---|
    | `C4F16`, `C4F32`, `R8F64`, `R16F96`, and their `_DN` and `_DS` versions | Gray | Gray, twice the width and height |
    | `R8F64_Chroma`, `R8F64_Chroma_DN` | YUV 4:4:4 | The same clip with new U and V planes |
    | `R8F64_JPEG420`, `R8F64_JPEG444` | RGB (or YUV 4:4:4, for a network that was trained on it) | The same format |

    **Float clips go to the network unchanged, expecting 0 to 1 in every plane.** That includes U and V, which run from -0.5 to 0.5 in VapourSynth and the other filters here, so add 0.5 before and subtract 0.5 after (vs-jetpack does this automatically). 16-bit integer clips need no adjustment. They are converted using `_Range` (`1` = full range, `0` or absent = limited range, except in RGB where absent means full).

- ### `network_path`
    (string): Path to the ONNX file. It must use one of ArtCNN's two layouts (3x3 convolutions with ReLU, or residual blocks with SiLU) at 16, 32, 64, or 96 channels. Unsupported networks such as Waifu2x and DPIR return an error explaining what does not match.
- ### `overlap`, `tilesize`
    (int[], defaults: 0, full frame): Accepted as width and height for vs-mlrt compatibility, but ignored. Frames are always processed in seamless strips that match whole-frame output and keep memory use low. Tiled backends can differ along tile edges.
- ### `flexible_output_prop`
    (string, optional): Store each output plane as a gray frame in the frame properties `<name>0`, `<name>1`, and so on, for `std.PropToClip`. The function then returns a dict with `clip` and `num_planes`. Used by vs-jetpack for the chroma networks.

## Examples

With vs-jetpack, download the ONNX files once and pass `vsfeel.Backend` to `ArtCNN`:

```bash
vsscale onnx download ArtCNN
```

```python
import vsfeel
from vsscale import ArtCNN
from vstools import depth

doubled = ArtCNN.R8F64(backend=vsfeel.Backend).supersample(depth(clip, 32))

# As the upscaler in feel_aa
aa = vsfeel.feel_aa(depth(clip, 32), supersampler=ArtCNN.R8F64(backend=vsfeel.Backend))
```

vs-jetpack finds the model file and converts the clip for you, but accepts float clips only. Some of vs-jetpack's steps run on the CPU, so the result can be a CPU clip even if you pass a GPU clip.

Model always computes in half float (fp16) when the GPU supports it, regardless of the clip's format. `vsfeel.Backend(fp16=True)` works as well, so you can swap it in for vs-jetpack's `Backend.TRT(fp16=True)`, but `fp16=False` is an error.

Or call `core.vsfeel.Model` directly with an ONNX file:

```python
from vsscale import get_model_path

# 2x luma upscale from an 8-bit YUV clip, recombined with upscaled chroma
clip16 = core.resize.Point(clip, format=vs.YUV420P16)
y = core.std.ShufflePlanes(clip16, 0, vs.GRAY)
y_2x = core.vsfeel.Model(y, get_model_path("ArtCNN", "ArtCNN_C4F32"))
chroma_2x = core.resize.Spline36(clip16, y_2x.width, y_2x.height)
upscaled = core.std.ShufflePlanes([core.std.GPUDownload(y_2x), chroma_2x], [0, 1, 2], vs.YUV)

# 1x chroma refinement of a YUV 4:2:0 clip (the chroma networks expect BT.709
# chroma that was upsampled bilinearly to 4:4:4)
yuv444 = core.resize.Bilinear(clip, format=vs.YUV444P16)
refined = core.vsfeel.Model(yuv444, get_model_path("ArtCNN", "ArtCNN_R8F64_Chroma"))
```

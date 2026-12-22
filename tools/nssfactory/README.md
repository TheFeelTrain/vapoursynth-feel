# vapoursynth-nssfactory (r4 repackaging)

nssfactory ships no Python wheels, only GitHub release archives holding one
plugin library each (`libnss_vk.so` / `nss_vk.dll`, `libnss_cuda.so` /
`nss_cuda.dll`). `uv` can only install Python distributions, so this project
repackages the pinned r4 archives as a wheel: the build hook runs
`tools/fetch_nssfactory.py`, which downloads the host archive, verifies its
sha256 against the pin recorded there, and stages the library flat into
`vapoursynth/plugins/`.

Bump the pin by updating `TAG` and the `RELEASES` hashes in
`tools/fetch_nssfactory.py`. The `dev` dependency group in the top-level
`pyproject.toml` depends on this project by path, so `uv sync` installs both
oracles alongside the other reference plugins.

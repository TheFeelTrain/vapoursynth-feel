"""Build plumbing: plugin version reporting, the SPIR-V header generator, the
half-rounding patcher, and the shipped build tools (the shader-limits checker,
benchmark script generation, wheel staging)."""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import vapoursynth as vs

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "tools" / "gen_spirv_header.py"
RTE_HALF = ROOT / "tools" / "spirv_rte_half.py"
BENCHMARK = ROOT / "tools" / "benchmark.py"
SHADER_LIMITS = ROOT / "tools" / "shader_limits.py"
LINT_STUB = ROOT / "tools" / "lint_stub.py"
HATCH_BUILD = ROOT / "hatch_build.py"

# A minimal header-only SPIR-V module: magic, version, generator, bound,
# schema. The generator only inspects the header, so this exercises it fully.
SPV_HEADER = bytes.fromhex("0302230700010000" + "00000000" * 3)


def run_generator(tmp_path, data):
    spv = tmp_path / "shader.spv"
    spv.write_bytes(data)
    out = tmp_path / "shader.h"
    proc = subprocess.run(
        [sys.executable, str(GENERATOR), "--out", str(out), str(spv)],
        capture_output=True,
        text=True,
    )
    return proc, out


def test_plugin_reports_a_real_version():
    """The installed plugin exposes the version baked in at build time."""
    version = vs.core.vsfeel.Version()
    assert isinstance(version, str) and version
    # Guards the old failure mode, where the version silently degraded to a
    # bare git hash because no r* tag was reachable.
    assert re.match(r"^\d+\.\d+", version), version


def test_generator_emits_the_standard_includes(tmp_path):
    proc, out = run_generator(tmp_path, SPV_HEADER)
    assert proc.returncode == 0, proc.stderr
    header = out.read_text()
    assert "#include <cstddef>" in header
    assert "#include <cstdint>" in header
    assert "static const uint32_t shader_spv[]" in header


def test_generator_rejects_a_truncated_module(tmp_path):
    """A length that is not a multiple of 4 must be a hard error."""
    proc, out = run_generator(tmp_path, SPV_HEADER[:-2])
    assert proc.returncode != 0
    assert not out.exists()
    assert "multiple of 4" in proc.stderr


def read_hashes(path):
    text = path.read_text()
    whole = re.search(r'#define VSFEEL_SPIRV_HASH "([0-9a-f]{16})"', text)
    assert whole, text
    families = dict(re.findall(r'\{\s*"([a-z0-9]+)",\s*"([0-9a-f]{16})"\s*\}', text))
    return whole.group(1), families


def test_generator_emits_per_family_hashes(tmp_path):
    """A family's hash names its cache file, so one shader edit moves one family.

    The other families must stay warm; the whole-build hash still changes.
    """
    eedi3 = tmp_path / "eedi3_row.spv"
    bm3d = tmp_path / "bm3d_row.spv"
    eedi3.write_bytes(SPV_HEADER)
    bm3d.write_bytes(SPV_HEADER)
    out = tmp_path / "shader.h"
    hash_out = tmp_path / "shader_hash.h"
    cmd = [
        sys.executable,
        str(GENERATOR),
        "--out",
        str(out),
        "--hash-out",
        str(hash_out),
        str(eedi3),
        str(bm3d),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    whole_first, families_first = read_hashes(hash_out)
    assert set(families_first) == {"eedi3", "bm3d"}, families_first
    assert families_first["eedi3"] != families_first["bm3d"]

    eedi3.write_bytes(SPV_HEADER + b"\0\0\0\0")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    whole_second, families_second = read_hashes(hash_out)
    assert whole_second != whole_first
    assert families_second["eedi3"] != families_first["eedi3"]
    assert families_second["bm3d"] == families_first["bm3d"]


def run_lint_stub(build):
    return subprocess.run(
        [sys.executable, str(LINT_STUB), "--build-dir", str(build)],
        capture_output=True,
        text=True,
    )


def test_lint_stub_collapses_arrays_and_shadows_the_build_include(tmp_path):
    """The analysis view keeps every symbol but parses no array bodies."""
    proc, made = run_generator(tmp_path, SPV_HEADER)
    assert proc.returncode == 0, proc.stderr
    build = tmp_path / "build"
    build.mkdir()
    (build / "spirv_binaries.h").write_text(made.read_text())
    (build / "compile_commands.json").write_text(
        json.dumps(
            [
                {
                    "directory": str(build),
                    "file": "shader.cpp",
                    "output": "shader.o",
                    "command": f"c++ -I{build} -c shader.cpp",
                }
            ]
        )
    )

    proc = run_lint_stub(build)
    assert proc.returncode == 0, proc.stderr
    stub = (build / "lint" / "spirv_binaries.h").read_text()
    assert "static const uint32_t shader_spv[] = {0};" in stub
    assert "static const size_t shader_spv_size = sizeof(shader_spv);" in stub
    database = json.loads((build / "lint" / "compile_commands.json").read_text())
    lint = _load_module("lint_stub", LINT_STUB)
    argv = lint._split_command(database[0]["command"], posix=os.name != "nt")
    # The stub directory must come before the build directory, which holds the
    # real generated header.
    assert argv.index(f"-I{build / 'lint'}") < argv.index(f"-I{build}")


def test_lint_stub_rejects_a_header_without_arrays(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "spirv_binaries.h").write_text("#pragma once\n")
    (build / "compile_commands.json").write_text("[]")

    proc = run_lint_stub(build)
    assert proc.returncode != 0
    assert "no SPIR-V arrays" in proc.stderr
    assert not (build / "lint" / "spirv_binaries.h").exists()


def test_generator_rejects_a_non_spirv_module(tmp_path):
    proc, out = run_generator(tmp_path, b"\x00" * 20)
    assert proc.returncode != 0
    assert not out.exists()
    assert "not SPIR-V" in proc.stderr


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shader_limits_stem_survives_windows_globs():
    """A glob result must reduce to a variant stem on either platform.

    glob echoes the pattern's separators and joins the matched tail with the
    platform's own, so a forward-slash pattern on Windows yields
    ``build/vk_spv\\eedi3_f32_row.spv``. Splitting on ``/`` alone then leaves the
    directory in the stem, which matches no host declaration: every module is
    reported unchecked and ``--check`` passes without comparing anything.
    """
    limits = _load_module("shader_limits", SHADER_LIMITS)
    for path in (
        "build/vk_spv/eedi3_f32_row.spv",
        "build/vk_spv\\eedi3_f32_row.spv",
        "build\\vk_spv\\eedi3_f32_row.spv",
        "eedi3_f32_row.spv",
    ):
        assert limits.path_basename(path) == "eedi3_f32_row.spv", path
        assert limits.variant_stem(path) == "eedi3_f32_row", path
    # A non-.spv match keeps its whole name (the pattern is user-supplied).
    assert limits.variant_stem("build\\vk_spv\\notes.txt") == "notes.txt"


def test_shader_limits_check_fails_on_an_unattributable_module(tmp_path):
    """--check must fail when a live module has no resolvable host workgroup.

    WNNM's runtime picker is allow-listed because its module and workgroup are
    both runtime state; anything else unattributable is a gate failure.
    """
    limits = _load_module("shader_limits", SHADER_LIMITS)
    src = tmp_path / "src"
    src.mkdir()
    module = MagicMock()
    module.local_size = (64, 1, 1)
    module.shared_bytes.return_value = (0, False)

    assert limits.check(str(src), {"unattributed": module}, {"unattributed"}) == 1
    assert limits.check(str(src), {"wnnm_finish": module}, {"wnnm_finish"}) == 0
    # A module the generated header does not embed is a removed variant, not a
    # live one: stale artifacts must not fail the gate.
    assert limits.check(str(src), {"removed_variant": module}, set()) == 0


def test_shader_limits_check_reads_kernel_table_rows(tmp_path):
    """A table row that names its modules and their workgroup is compared too.

    DFTTest picks a row at runtime, so no pipeline call names the modules; the
    named constant and the literal are the two ways its rows give the workgroup.
    """
    limits = _load_module("shader_limits", SHADER_LIMITS)
    src = tmp_path / "src"
    src.mkdir()
    (src / "filter.cpp").write_text("""
        constexpr GpuWorkgroup kPad { .x = 8, .y = 16 };
        constexpr uint32_t kBlocks = 8;
        static const Kernel kKernels[2] {
            { { { pad_u16_spv, pad_u16_spv_size }, { pad_f32_spv, pad_f32_spv_size } }, kPad, true },
            { { { fused_spv, fused_spv_size } },
              { .x = kBlocks * 16, .shared_bytes = kBlocks * (16 * 9 + 4) }, false }
        };
    """)

    def module(local_size, shared):
        mock = MagicMock()
        mock.local_size = local_size
        mock.shared_bytes.return_value = (shared, False)
        return mock

    good = {
        "pad_u16": module((8, 16, 1), 0),
        "pad_f32": module((8, 16, 1), 0),
        "fused": module((128, 1, 1), 1184),
    }
    assert limits.check(str(src), good, set(good)) == 0
    for stem, wrong in (("pad_f32", module((8, 8, 1), 0)), ("fused", module((128, 1, 1), 1188))):
        bad = {**good, stem: wrong}
        assert limits.check(str(src), bad, set(bad)) == 1, stem


def test_benchmark_synthetic_scripts_compile_and_eval(monkeypatch):
    """Every ``--synthetic`` vpy the benchmark can emit must compile and run.

    The eedi3aa arm used to leave its outermost call unclosed and the eedi3h
    arm referenced undefined ``sclip``/``mclip``; both made the run die before
    any plugin call, which the harness reports only as "unavailable / failed".
    Compiling the generated vpy catches the SyntaxError, and evaluating each
    call against a stubbed ``core`` catches the undefined names.
    """
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--synthetic"])
    ns = bench.parse_args()
    assert ns.synthetic
    for name, spec in bench.FILTERS.items():
        bench._apply_filter_args(ns, name, spec)
        calls = spec.build(ns, spec.input, spec)
        assert "vsfeel" in calls, name
        for plugin, chain in calls.items():
            vpy = bench.make_vpy(
                clip=spec.input,
                extra=bench._plugin_loader(plugin),
                chain=chain,
                frames=1,
                synth_format=spec.synth_format,
            )
            compile(vpy, f"<{name}/{plugin}>", "exec")
            if chain.startswith("from "):
                continue  # reference arms import vsaa, which may be absent
            # The names the generated vpy prelude defines; the chain only ever
            # reads the clip and the vstools helpers applied to it.
            env = {
                "core": MagicMock(),
                "clip": MagicMock(),
                "depth": MagicMock(),
                "get_y": MagicMock(),
                "vsscale": MagicMock(),
            }
            # A plugin's loader (resize2's box kernel) defines names the chain
            # uses, exactly as it does in the generated vpy.
            exec(bench._plugin_loader(plugin), env)
            exec(chain, env)


def test_benchmark_wnnm_sigma_takes_a_list(monkeypatch):
    """WNNM's sigma is per plane: the CLI takes a list and defaults to [0, 3, 3]."""
    bench = _load_module("benchmark", BENCHMARK)
    spec = bench.FILTERS["wnnm"]

    def call(argv):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", "--filter", "wnnm", *argv])
        ns = bench.parse_args()
        bench._apply_filter_args(ns, "wnnm", spec)
        return spec.build(ns, spec.input, spec), bench.args_desc(spec, ns)

    default, default_desc = call([])
    assert "sigma=[0, 3, 3]" in default["vsfeel"]
    assert "sigma=[0, 3, 3]" in default_desc
    assert "radius=[1]" in default["vsfeel"]
    full, full_desc = call(["--wnnm-args", "sigma=[3, 3, 3], radius=[0]"])
    assert "sigma=[3, 3, 3]" in full["vsfeel"] and "radius=[0]" in full["vsfeel"]
    assert "sigma=[3, 3, 3]" in full_desc
    # A bare number still covers every plane, through the plugin's
    # missing-entry repeat rule.
    single, _ = call(["--wnnm-args", "sigma=5"])
    assert "sigma=[5]" in single["vsfeel"]
    # A non-uniform list has no vszip arm (the reference takes one radius), so
    # the benchmark requires an explicit vsfeel-only run.
    per_plane, _ = call(["--wnnm-args", "radius=[1, 0, 2]", "vsfeel"])
    assert "radius=[1, 0, 2]" in per_plane["vsfeel"]
    assert "vszip" not in per_plane


def test_benchmark_bm3d_radius_takes_a_list(monkeypatch):
    """BM3D's radius is per plane in vsfeel; the references take one value."""
    bench = _load_module("benchmark", BENCHMARK)
    spec = bench.FILTERS["bm3d"]

    def call(argv):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", "--filter", "bm3d", *argv])
        ns = bench.parse_args()
        bench._apply_filter_args(ns, "bm3d", spec)
        return spec.build(ns, spec.input, spec), bench.args_desc(spec, ns)

    default, default_desc = call([])
    assert "radius=[2]" in default["vsfeel"]
    assert "radius=[2]" in default_desc
    assert "radius=2" in default["vszipcl"]
    # A non-uniform list has no reference arm (they take one radius for all
    # planes), so the benchmark requires an explicit vsfeel-only run.
    with pytest.raises(SystemExit):
        call(["--bm3d-args", "radius=[1, 0, 2]"])
    for bad in ("radius=two", "radius=[]"):
        with pytest.raises(SystemExit):
            call(["--bm3d-args", bad, "vsfeel"])
    per_plane, _ = call(["--bm3d-args", "radius=[1, 0, 2]", "vsfeel"])
    assert "radius=[1, 0, 2]" in per_plane["vsfeel"]
    assert set(per_plane) == {"vsfeel"}
    # A uniform list still has every reference arm.
    uniform, _ = call(["--bm3d-args", "radius=[2, 2, 2]"])
    assert "radius=[2, 2, 2]" in uniform["vsfeel"]
    assert "radius=2" in uniform["vszipcl"]


def test_benchmark_download_selects_vspipe_output(monkeypatch):
    """The default leaves the output resident; ``--download`` times the transfer.

    vspipe consumes a GPU resident output with sgfAllowGPUResident only when it
    writes no output, so the default target is ``--`` and the opt-out swaps it
    to /dev/null. Every run also enables progress, which is the timing window.
    """
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--synthetic", "--download"])
    ns = bench.parse_args()
    assert not ns.no_download
    # The header labels the opt-out mode; what it must not do is still describe
    # the retired chain rewrite.
    assert "--download" in bench._mode_desc(ns)
    for name, spec in bench.FILTERS.items():
        bench._apply_filter_args(ns, name, spec)
        for chain in spec.build(ns, spec.input, spec).values():
            assert "CropAbs" not in chain, name

    default = bench._vspipe_cmd(Path("chain.vpy"), no_download=True)
    download = bench._vspipe_cmd(Path("chain.vpy"), no_download=False)
    assert "--progress" in default
    assert default[-1] == "--"
    assert download[-1] == os.devnull
    assert bench._vspipe_cmd(Path("chain.vpy"), True, 16)[-4:-2] == ["--requests", "16"]


def test_benchmark_scale_is_applied_once(monkeypatch):
    """--no-cache --scale must not fold the upscale into the GPU path twice."""
    bench = _load_module("benchmark", BENCHMARK)
    for gpu_cache in (True, False):
        vpy = bench.make_vpy(
            clip="/nonexistent.mkv",
            extra="",
            chain="core.vsfeel.GaussBlur(clip, sigma=1.0)",
            frames=2,
            synth_format=None,
            cache_frames=None,
            cache_conv="depth(get_y(clip), 16)",
            gpu_cache=gpu_cache,
            scale=1.5,
        )
        assert vpy.count("resize.Point") == 1, vpy


@pytest.mark.parametrize("fmt,limit", [("u16", "15420"), ("f16", "0.235"), ("f32", "0.235")])
def test_benchmark_makes_the_masks_before_the_timing(monkeypatch, fmt, limit):
    """Hysteresis' edges are made while the frames are preloaded, not in the timed chain."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(bench, "_available_plugins", lambda: frozenset({"vsfeel", "hysteresis"}))

    def edges(*flags):
        args = ["benchmark.py", "--filter", "hysteresis", "--format", fmt, *flags]
        monkeypatch.setattr(sys, "argv", args)
        plan = bench._prepare_filter("hysteresis", bench.parse_args())
        return ["Prewitt" in (e or "") for e in (plan.cache_conv, *plan.calls.values())], plan

    made, plan = edges()
    assert made == [True, False, False]
    assert f"x {limit}" in plan.cache_conv
    assert edges("--adaptive-cache")[0] == edges("--cpu-cache")[0] == made
    assert edges("--no-cache")[0] == [False, True, True]  # there is no preload
    made, plan = edges("--synthetic")
    assert plan.synth and not any(made)


def test_benchmark_eedi3aa_rejects_a_non_double_rate_field(monkeypatch):
    """field 2/3 are the double-rate forms; 4 has no fused chain to grade."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--eedi3aa-args", "field=4"])
    ns = bench.parse_args()
    spec = bench.FILTERS["eedi3aa"]
    bench._apply_filter_args(ns, "eedi3aa", spec)
    with pytest.raises(SystemExit, match="field 2 or 3"):
        spec.build(ns, spec.input, spec)


def test_benchmark_all_arms_failed_is_reported(monkeypatch):
    """A run where every arm fails must not exit 0."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--filter", "box", "--synthetic"])
    ns = bench.parse_args()
    bench._apply_filter_args(ns, "box", bench.FILTERS["box"])
    plan = bench.FilterPlan(
        input_expr=bench.FILTERS["box"].input,
        frames=1,
        synth=bench.FILTERS["box"].synth_format,
        cache_frames=None,
        cache_conv=None,
        clip_desc="synthetic",
        format_desc="",
        calls={"vsfeel": "core.vsfeel.Box(clip, width=8, height=8)"},
        gpu_arms=[],
        download_arms=[],
        plugins=["vsfeel"],
        unavailable=[],
    )
    monkeypatch.setattr(bench, "_prepare_filter", lambda *a, **k: plan)
    monkeypatch.setattr(bench, "_run_plan_once", lambda *a, **k: None)
    assert not bench.bench_filter("box", ns, bench._make_schedule(ns))


@pytest.fixture
def page():
    return _load_module("benchmark_page", BENCHMARK.with_name("benchmark_page.py"))


def test_benchmark_page_and_readme_are_current(page):
    """Both are made from docs/benchmarks/. After a change there, to a call or to the text, run
    tools/benchmark_page.py."""
    for path, text in page.pages().items():
        assert path.read_text() == text, path.name


def test_benchmark_page_cells(page):
    rows = page.names()["Filters"]
    # the name links to its page, and the hover text is the call without default arguments
    assert rows["DFTTest"] == (
        '[DFTTest](filters/dfttest.md "core.vsfeel.DFTTest(clip)") '
        '| <span title="core.vszip.DFTTest(clip)">vszip</span>'
    )
    assert '"core.zsmooth.Repair(clip, ref, mode=3)">zsmooth*<' in rows["Repair"]
    assert "channels=&#x27;UV&#x27;)" in rows["NLMeans"]  # a quote ends the hover text
    gpu = {"fps": {"Hysteresis": {"u16": [1000.4], "f16": [900.0], "f32": [80.0]}}}
    cpu = {"fps": {"Hysteresis": {"u16": [250.0], "f16": [0.0], "f32": [100.0]}}}
    table = page.table("Filters", rows, gpu, cpu, page.B.FORMAT_TYPES).splitlines()
    assert len(table) == 3
    assert table[2].endswith("| `1000 / 250 (4.00x)` | `900 / --- (0.00x)` | `80 / 100 (0.80x)` |")
    assert [page.number(x) for x in (0.94, 9.94, 9.96, 12.6)] == ["0.9", "9.9", "10", "13"]
    gpu["fps"] = {"Hysteresis": {"u16": [1000.4]}}  # a failed run leaves no fps
    assert page.table("Filters", rows, gpu, cpu, page.B.FORMAT_TYPES).endswith(
        "| `1000 / 250 (4.00x)` | `---  ` | `---  ` |"
    )


def test_benchmark_page_names_the_versions(page):
    """In every row of the filters. For vs-jetpack in the heading, or per row if they differ."""
    rows = page.names()
    fps = {"u16": [2.0, 1.0]}
    gpu = {"fps": {"WNNM": {"reference": "nss_vk 4.0.0", **fps}, "Repair": {"u16": [2.0]}}}
    cpu = {"fps": {"Repair": {"reference": "zsmooth 0.20.0", "u16": [1.0]}}}
    filters = page.table("Filters", rows["Filters"], gpu, cpu, ["u16"])
    assert ">nss_vk\N{NO-BREAK SPACE}r4</span>" in filters
    assert ">zsmooth\N{NO-BREAK SPACE}0.20*</span>" in filters

    def functions(version):
        gpu = {"fps": dict.fromkeys(("feel_aa", "feel_degrain"), {"u16": [2.0]})}
        used = {"feel_aa": "vs-jetpack 3.0.0", "feel_degrain": f"vs-jetpack {version}"}
        cpu = {"fps": {row: {"reference": x, "u16": [1.0]} for row, x in used.items()}}
        return page.table("Functions", rows["Functions"], gpu, cpu, ["u16"])

    assert functions("3.0.0").startswith("| vsfeel | vs-jetpack\N{NO-BREAK SPACE}3.0.0 |")
    assert functions("3.0.0").count("3.0.0") == 1
    mixed = functions("3.1.0")
    assert mixed.startswith("| vsfeel | vs-jetpack |")
    assert "3.0.0</span>" in mixed and "3.1.0</span>" in mixed


def _stub_measuring(monkeypatch, tmp_path, page, bench):
    """Measure in ``tmp_path``, with ``bench(row, fmt, arms)`` for the fps."""
    (tmp_path / "clip.mkv").write_bytes(b"")
    (tmp_path / "benchmarks").mkdir()
    monkeypatch.setattr(page, "DOCS", tmp_path)
    monkeypatch.setattr(page, "installed", lambda kind: "this one")
    names = {*page.FILTERS.values(), "vs-jetpack"}
    names |= {*page.ARTCNN_REFERENCES}
    monkeypatch.setattr(page, "versions", lambda: {name: f"{name} 2" for name in names})
    monkeypatch.setattr(page, "fetch_artcnn", lambda wanted: None)
    monkeypatch.setattr(page.B, "DEFAULT_CLIP", str(tmp_path / "clip.mkv"))
    monkeypatch.setattr(page, "CLIP_SHA256", hashlib.sha256(b"").hexdigest())
    monkeypatch.setattr(
        page.B, "bench_filter", lambda row, ns, _: bench(row, ns.format, ns.plugins)
    )
    monkeypatch.setattr(
        page.C, "bench_row", lambda row, fmt, *a: bench(page.C._name(row.vsfeel), fmt, a[-1])
    )


def test_benchmark_page_new_version_that_fails(monkeypatch, tmp_path, page):
    """A new version of a reference that fails in a format it takes isn't saved as 0."""

    def bench(row, fmt, arms):
        return dict.fromkeys(arms[:1] if (row, fmt) == ("eedi3", "f32") else arms, 5.0)

    _stub_measuring(monkeypatch, tmp_path, page, bench)
    results = tmp_path / "benchmarks" / "card.json"
    before = {"reference": "vszip 1", **dict.fromkeys(("u16", "f16", "f32"), [7.0, 6.0])}
    results.write_text(json.dumps({"gpu": "this one", "fps": {"EEDI3": before}}))
    with pytest.raises(SystemExit, match=r"failed: EEDI3 \(f32\)$"):
        page.measure("card", [])
    assert json.loads(results.read_text())["fps"]["EEDI3"] == {
        "reference": "vszip 2",
        "u16": [5.0, 5.0],
        "f16": [5.0, 5.0],
    }


def test_benchmark_page_reference_that_fails_at_first(monkeypatch, tmp_path, page):
    """On a new machine, only the formats a reference doesn't take are saved as 0."""
    lacks = [("hysteresis", "f16"), ("Grainer, poisson", "f32")]

    def bench(row, fmt, arms):
        failed = row == "AWarpSharp" or (row, fmt) in lacks
        return {} if failed else dict.fromkeys(arms, 5.0)

    _stub_measuring(monkeypatch, tmp_path, page, bench)
    with pytest.raises(SystemExit, match=r"failed: AWarpSharp \(u16\), AWarpSharp \(f32\)$"):
        page.measure("cpu", [])
    fps = json.loads((tmp_path / "benchmarks" / "cpu-this-one.json").read_text())["fps"]
    assert "AWarpSharp" not in fps
    assert fps["Hysteresis"]["f16"] == fps["Grainer, poisson"]["f32"] == [0.0]


@pytest.mark.parametrize("name", ["card", "cpu"])
def test_benchmark_page_measures(monkeypatch, tmp_path, page, name):
    """A GPU's file gets vsfeel and the references on the GPU, a CPU's the other references.
    A failed run leaves what is there."""
    asked = {}

    def bench(row, fmt, arms):
        asked[row] = arms
        return {} if row == "wnnm" else dict.fromkeys(arms, 5.0)

    _stub_measuring(monkeypatch, tmp_path, page, bench)
    results = tmp_path / "benchmarks" / f"{name.replace('cpu', 'cpu-this-one')}.json"
    before = {"WNNM": {"u16": [7.0, 6.0]}}
    for row, reference in {"Repair": "zsmooth 1", "BM3D": "vszip 1", "EEDI3": "vszip 2"}.items():
        before[row] = {"reference": reference, "u8": [7.0]}
    results.write_text(json.dumps({name.replace("card", "gpu"): "this one", "fps": before}))

    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"another")
    with pytest.raises(SystemExit, match="same clip"):
        page.measure(name, [])
    clip.write_bytes(b"")
    if name == "cpu":
        page.measure(name, [])
        rows = page.names()
        chains = {*rows["Equivalents to vs-jetpack"], *rows["Functions"]}
        on_cpu = {"addnoise", "hysteresis", "median", "removegrain", "repair"}
        assert set(asked) == on_cpu | chains - {"Grainer, placebo"}
        assert (asked["repair"], asked["Unsharpen"]) == (["zsmooth"], ["vs-jetpack"])
    else:
        with pytest.raises(SystemExit, match=r"failed: WNNM \(u16\)"):
            page.measure(name, [])
        assert asked["bm3d"] == ["vsfeel", "vszip"]
        assert asked["repair"] == asked["Unsharpen"] == ["vsfeel"]
        assert asked["Grainer, placebo"] == ["vsfeel", "vs-jetpack"]  # on the GPU, too
    fps = json.loads(results.read_text())["fps"]
    assert fps["WNNM"]["u16"] == [7.0, 6.0]
    # what was measured with another version of the reference goes
    formats = dict.fromkeys(("u16", "f16", "f32"), [5.0] if name == "cpu" else [5.0, 5.0])
    if name == "cpu":
        assert fps["Unsharpen"] == {"reference": "vs-jetpack 2", "u16": [5.0], "f32": [5.0]}
        assert fps["Repair"] == {"reference": "zsmooth 2", **formats}
    else:
        assert fps["Unsharpen"] == {"u16": [5.0], "f32": [5.0]}
        assert fps["BM3D"] == {"reference": "vszip 2", **formats}
        assert fps["EEDI3"] == {"reference": "vszip 2", "u8": [7.0], **formats}

    monkeypatch.setattr(page, "installed", lambda kind: "another")
    if name == "cpu":
        page.measure(name, ["Repair"])
        another = json.loads(results.with_name("cpu-another.json").read_text())
        assert another["cpu"] == "another" and [*another["fps"]] == ["Repair"]
    else:
        with pytest.raises(SystemExit, match="this one"):
            page.measure(name, ["Repair"])


def test_benchmark_page_measures_vram(monkeypatch, tmp_path, page):
    """The highest number a script notes becomes its cell, and the other rows and text stay."""
    seen = []

    def run_vspipe(script, seconds, timeout, no_download, requests):
        text = script.read_text()
        seen.append((no_download, requests, "core.max_vram_cache_size = 5000" in text))
        note = re.search(r'open\("?\'?([^"\')]+)', text)[1]
        Path(note).write_text(str((2 if "width * 2" in text else 1) << 30))

    results = shutil.copytree(page.DOCS / "benchmarks", tmp_path / "benchmarks")
    monkeypatch.setattr(page, "DOCS", tmp_path)
    monkeypatch.setattr(page.B, "run_vspipe", run_vspipe)
    before = json.loads((results / "vram.json").read_text())
    page.measure_vram(["Grainer, gauss", "Deblock"])
    assert seen == [(False, 16, True)] * 12
    after = json.loads((results / "vram.json").read_text())
    assert after == before | dict.fromkeys(("Grainer", "Deblock"), [1.0, 2.0])
    text = page.pages()[tmp_path / "vram.md"]
    assert text.count("| 1.0 GB | 2.0 GB |") >= 2 and "[Grainer](filters/grainer.md " in text
    halves = [re.findall(r"\[([^]]+)\]\(", x) for x in text.splitlines() if x.startswith("| [")]
    left, right = ([x[i] for x in halves if i < len(x)] for i in (0, 1))
    assert left + right == sorted(after, key=str.lower) and len(left) - len(right) in (0, 1)
    by_hand = page.VRAM.read_text().partition("\n\nA script that does")
    assert by_hand[1] and text.endswith("".join(by_hand[1:]))


def test_benchmark_page_fetches_artcnn(monkeypatch, tmp_path, page):
    """ArtCNN's models are downloaded once, and another release of them is refused."""
    settings = pytest.importorskip("vsscale.mlrt.settings")
    monkeypatch.setattr(settings, "get_onnx_folder", lambda *, global_: tmp_path)
    sha = dict.fromkeys(page.ARTCNN_SHA256, hashlib.sha256(b"model").hexdigest())
    monkeypatch.setattr(page, "ARTCNN_SHA256", sha)
    runs = []

    def download(command, check):
        runs.append(command[1:])
        folder = tmp_path / "artcnn" / command[5].partition("==")[2]
        folder.mkdir(parents=True, exist_ok=True)
        for model in sha:
            (folder / f"ArtCNN_{model}.onnx").write_bytes(b"model")

    monkeypatch.setattr(page.subprocess, "run", download)
    page.fetch_artcnn(["BM3D"])  # doesn't need them
    assert not runs
    page.fetch_artcnn(["BM3D", "ArtCNN, C4F16"])
    page.fetch_artcnn([])
    assert runs == [
        ["-m", "vsscale.mlrt", "onnx", "download", "ArtCNN==v1.6.2", "--global", "-y"],
    ]
    # vs-jetpack would take the newer one
    (tmp_path / "artcnn" / "v1.7.0").mkdir()
    with pytest.raises(SystemExit, match="another release"):
        page.fetch_artcnn([])


def test_benchmark_page_artcnn_rows(monkeypatch, tmp_path, page):
    """ArtCNN has a row per network, each against the reference that is the fastest there, or none, and
    its VRAM is measured on luma."""
    real_docs = page.DOCS
    rows = ["ArtCNN, C4F16", "ArtCNN, R8F64"]
    speed = {"vsfeel": 100.0, "trt2": 200.0, "trt4": 300.0, "trt_rtx": 250.0, "migx": 50.0}

    def bench(row, fmt, arms):
        assert row == "artcnn"
        return {arm: speed[arm] for arm in arms if arm in speed}

    _stub_measuring(monkeypatch, tmp_path, page, bench)
    every = page.ARTCNN_REFERENCES
    for installed, slow, used in (
        (every, "", "trt4"),
        (every, "trt4", "trt_rtx"),
        (("migx",), "", "migx"),
        ((), "", ""),
    ):
        speed.pop(slow, None)  # it fails on this GPU
        monkeypatch.setattr(page, "versions", lambda x=installed: {name: f"{name} 2" for name in x})
        page.measure("card", rows)
        card = json.loads((tmp_path / "benchmarks" / "card.json").read_text())
        cells = page.names(card)["ArtCNN"]
        for row in rows:
            model = row[-5:]
            path = f"vsscale.get_model_path(&#x27;ArtCNN&#x27;, &#x27;ArtCNN_{model}&#x27;)"
            assert f'[{row}](filters/model.md "core.vsfeel.Model(clip, {path})")' in cells[row]
            measured = dict.fromkeys(("u16", "f16", "f32"), [100.0])
            if used:
                for fmt in ("f32",) if used == "migx" else ("f16", "f32"):
                    measured[fmt] = [100.0, speed[used]]
                measured["reference"] = f"{used} 2"
                assert f"vsscale.ArtCNN.{model}(backend=vsscale.Backend." in cells[row]
                assert cells[row].endswith(f">{used}</span>")
            else:
                assert cells[row].endswith(" | ---")
            assert card["fps"][row] == measured | {"cpu": card["cpu"]}

    # benchmark.py rejects chroma/unknown models rather than feeding them GRAY16.
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(
        sys, "argv", ["benchmark.py", "--filter", "artcnn", "--artcnn-args", "model=R8F64_Chroma"]
    )
    ns = bench.parse_args()
    spec = bench.FILTERS["artcnn"]
    bench._apply_filter_args(ns, "artcnn", spec)
    with pytest.raises(SystemExit, match="luma models only"):
        spec.build(ns, spec.input, spec)

    # VRAM measurement extracts luma via get_y(clip) and matches only the requested ArtCNN row.
    scripts = []

    def run_vspipe(script, seconds, timeout, no_download, requests):
        text = script.read_text()
        scripts.append(text)
        note = re.search(r'open\("?\'?([^"\')]+)', text)[1]
        Path(note).write_text(str(1 << 30))

    vram_dir = tmp_path / "vram"
    shutil.copytree(real_docs / "benchmarks", vram_dir / "benchmarks")
    monkeypatch.setattr(page, "DOCS", vram_dir)
    monkeypatch.setattr(page.B, "run_vspipe", run_vspipe)
    fetched = []
    monkeypatch.setattr(page, "fetch_artcnn", fetched.append)
    page.measure_vram(["ArtCNN, C4F16"])
    assert fetched == [["ArtCNN, C4F16"]] and len(scripts) == 6
    assert all("core.vsfeel.Model(get_y(clip), vsscale.get_model_path(" in s for s in scripts)
    vram_md = page.pages()[vram_dir / "vram.md"]
    assert "[ArtCNN, C4F16](filters/model.md " in vram_md
    assert "[ArtCNN, C4F32]" not in vram_md


def test_benchmark_page_artcnn_has_its_own_table(page):
    """The last table of a GPU, with a note. In the README with a text above it, without u16."""
    texts = page.pages()
    _, *tabs = texts[page.DOCS / "performance.md"].split('\n=== "')
    for tab in tabs:
        before, _, after = tab.partition("**ArtCNN**")
        assert "[ArtCNN" not in before
        assert re.findall(r"\[ArtCNN, (\w+)\]", after) == [
            "R8F64",
            "R16F96",
            "C4F32",
            "C4F16",
        ]
        assert "from RAM" in after and page.ARTCNN_FP16 in after
        assert ("MIGraphX" in after) == ("on a Radeon" in tab)
        # Without any numbers, the note says so instead.
        measured = re.search(r"\[ArtCNN, .*\d / ", after) is not None
        assert ("vsfeel ran on the [matrix units]" in after) == measured
        assert ("New numbers follow soon." in after) != measured
    before, _, after = texts[page.README].partition("#### ArtCNN\n\n")
    assert "[ArtCNN, " not in before
    assert "[Model](https://docs.thefeeltra.in/filters/model/)" in after
    assert "(https://docs.thefeeltra.in/performance/)" in after
    assert "\n| Filter | Reference | f16 | f32 |\n" in after
    assert re.findall(r"\[ArtCNN, (\w+)\]", after) == ["R8F64", "R16F96", "C4F32", "C4F16"]

    # A long name in the README has a place to break.
    assert ">contrasharpening_&#8203;dehalo</span>" in texts[page.README]
    assert "&#8203;" not in texts[page.DOCS / "performance.md"]

    for name, cpu in (
        ("Xeon E5-2673 v4", "Intel Xeon CPU E5-2673 v4 @ 2.30GHz"),
        ("Xeon W-2133", "Intel Xeon W-2133 CPU @ 3.60GHz"),
        ("Core Ultra 9 285K", "Intel Core Ultra 9 285K"),
    ):
        assert page.short(cpu) == name

    # The CPU of ArtCNN's machine is named if the page names another one for the GPU.
    amd, epyc = "AMD Ryzen 9 9900X 12-Core Processor", "AMD EPYC 9684X 96-Core Processor"
    gpu = {"fps": {f"ArtCNN, {x}": {"cpu": amd} for x in ("C4F16", "R16F96", "R8F64")}}
    assert page.artcnn_cpus(gpu, amd) == page.artcnn_cpus({"fps": {}}, amd) == ""
    assert page.artcnn_cpus(gpu, epyc) == "ArtCNN ran on a machine with a Ryzen 9 9900X."
    gpu["fps"]["ArtCNN, C4F32"] = {"cpu": epyc}
    assert page.artcnn_cpus(gpu, amd) == (
        "ArtCNN ran on machines with a Ryzen 9 9900X (`R8F64`, `R16F96`, `C4F16`) "
        "and an EPYC 9684X (`C4F32`)."
    )

    # A network that wasn't measured on this GPU still has its row, without a reference.
    gpu = {"fps": {"ArtCNN, R8F64": {"reference": "migx v17.1", "f32": [2.0, 1.0]}}}
    table = page.table("ArtCNN", page.names(gpu)["ArtCNN"], gpu, {"fps": {}}, ["f32"])
    _, _, r8f64, r16f96, *_ = table.splitlines()
    assert "v17.1</span>" in r8f64 and "[ArtCNN, R16F96]" in r16f96
    assert re.fullmatch(r".* \| --- \| `--- +` \|", r16f96)


def test_benchmark_page_names_the_cpu(monkeypatch, tmp_path, page):
    """A GPU is compared with the CPU of its machine if that was measured, else with DEFAULT_CPU."""
    results = shutil.copytree(page.DOCS / "benchmarks", tmp_path / "benchmarks")
    monkeypatch.setattr(page, "DOCS", tmp_path)
    ryzen = "AMD Ryzen 9 9950X 16-Core Processor"
    gpu = {"gpu": "AMD Radeon RX 9070 XT (RADV NAVI48)", "cpu": ryzen}
    gpu["fps"] = {"Repair": {"u16": [100.0]}, "Unsharpen": {"u16": [100.0]}}
    (results / "rx-9070-xt.json").write_text(json.dumps(gpu))

    def tab():
        text = page.pages()[tmp_path / "performance.md"]
        return re.search(r'=== "9070 XT"\n(.*?)(?==== |\Z)', text, re.DOTALL)[1]

    assert "on a Radeon RX 9070 XT and an Intel Core Ultra 9 285K (" in tab()
    cpu = {"cpu": ryzen, "fps": {"Repair": {"u16": [50.0]}, "Unsharpen": {"u16": [25.0]}}}
    (results / "cpu-ryzen-9-9950x.json").write_text(json.dumps(cpu))
    assert "on a Radeon RX 9070 XT and an AMD Ryzen 9 9950X (" in tab()
    assert "<code>100 / 50 (2.00x)</code>" in tab() and "<code>100 / 25 (4.00x)</code>" in tab()
    others = page.pages()[tmp_path / "performance.md"].replace(tab(), "")
    assert "on an RTX 5090 and an Intel Core Ultra 9 285K (" in others and "9950X" not in others


@pytest.fixture
def upstreams(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "tools")
    return _load_module("upstreams", ROOT / "tools" / "upstreams.py")


def test_upstreams_has_every_filter(upstreams):
    """A new filter needs an entry in upstreams.toml. After a change there, run
    tools/upstreams.py."""
    ports = upstreams.ports()
    named = {name for port in ports for name in port["filters"]}
    assert named | upstreams.NOT_PORTED == upstreams.documented().keys()
    for port in ports:
        assert port["project"] in upstreams.PROJECTS
        assert port["files"] and port["source"] in ("recorded", "reconstructed", "guess")
        commits = [port["ported"], port["reviewed"]]
        commits += [x["commit"] for x in port.get("differences", [])]
        assert all(re.fullmatch("[0-9a-f]{40}", x) for x in commits), port["filters"]
    assert upstreams.PAGE.read_text(encoding="utf-8") == upstreams.page()


def test_upstreams_finds_changes(monkeypatch, tmp_path, upstreams):
    repo = tmp_path / "upstream"

    def git(*args):
        user = ["-c", "user.name=x", "-c", "user.email=x@x"]
        out = subprocess.check_output(["git", "-C", repo, *user, *args], text=True)
        return out.strip()

    def commit(file, title):
        (repo / file).write_text(title)
        git("add", file)
        git("commit", "-qm", title)
        return git("rev-parse", "HEAD")

    repo.mkdir()
    git("init", "-qb", "main")
    start = commit("a.py", "start")
    known = commit("a.py", "known")
    entry = MagicMock(url=str(repo), branch="main")
    port = dict(filters=["A"], project="up", files=["a.py"], ported=start, reviewed=known)
    port["differences"] = [{"commit": known, "text": "A is faster."}]
    monkeypatch.setattr(upstreams, "PROJECTS", {"up": entry})
    monkeypatch.setattr(upstreams, "ports", lambda: [port])

    def changes(name):
        (tmp_path / name).mkdir()
        return upstreams.changes("up", tmp_path / name)

    commit("b.py", "another file")
    assert changes("nothing") == ""  # the known difference isn't released yet
    git("tag", "v2")
    new = commit("a.py", "new `thing` (#3)")
    text = changes("both")
    assert f"/commit/{known}) is in v2 now. A is faster." in text
    assert f"/commit/{new}) " in text and "`new 'thing' (#3)` (not released yet)" in text
    port["differences"][0]["keep"] = True
    assert "A is faster." not in changes("kept")
    git("mv", "a.py", "c.py")
    git("commit", "-qm", "moved")
    assert "`a.py` is no longer there" in changes("moved")
    port["reviewed"] = "0" * 40
    with pytest.raises(RuntimeError):
        changes("unknown")


def test_benchmark_chains_reports_a_failed_call(monkeypatch):
    chains = _load_module("benchmark_chains", BENCHMARK.with_name("benchmark_chains.py"))
    monkeypatch.setattr(sys, "argv", ["benchmark_chains.py", "--clip", str(BENCHMARK)])
    fps = {"vsfeel": 2.0, "vs-jetpack": 1.0}
    monkeypatch.setattr(chains, "bench_row", lambda row, fmt, *a: fps)
    chains.main()
    monkeypatch.setattr(chains, "bench_row", lambda row, fmt, *a: {} if fmt == "f32" else fps)
    with pytest.raises(SystemExit, match=r"AWarpSharp \(f32\), .*feel_degrain \(f32\)$"):
        chains.main()


def test_plugin_library_name_follows_the_platform(monkeypatch):
    bench = _load_module("benchmark", BENCHMARK)
    for platform, name in (
        ("linux", "libvsfeel.so"),
        ("darwin", "libvsfeel.dylib"),
        ("win32", "vsfeel.dll"),
    ):
        monkeypatch.setattr(bench.sys, "platform", platform)
        assert bench._plugin_library_name() == name


def test_check_fresh_sees_every_cmake_input(monkeypatch, tmp_path):
    """A weights/bin/config edit must fail freshness, not only a .cpp edit."""
    bench = _load_module("benchmark", BENCHMARK)
    (tmp_path / "src").mkdir()
    (tmp_path / "CMakeLists.txt").write_text("")
    (tmp_path / "src" / "a.cpp").write_text("")
    weights = tmp_path / "src" / "nnedi3_weights.bin"
    weights.write_bytes(b"")
    build = tmp_path / "build" / "libvsfeel.so"
    build.parent.mkdir()
    build.write_bytes(b"binary")
    monkeypatch.setattr(bench, "REPO_ROOT", tmp_path)
    old = 1000.0
    for p in (tmp_path / "CMakeLists.txt", tmp_path / "src" / "a.cpp", weights):
        os.utime(p, (old, old))
    os.utime(build, (old + 10, old + 10))
    bench.check_fresh(build, build)
    os.utime(weights, (old + 20, old + 20))
    with pytest.raises(SystemExit, match="nnedi3_weights.bin"):
        bench.check_fresh(build, build)


@pytest.mark.parametrize(
    ("posix", "compiler", "quoted"),
    [
        (True, "/opt/llvm bin/clang++", "'/opt/llvm bin/clang++'"),
        (False, "C:\\Program Files\\LLVM\\clang-cl.exe", '"C:\\Program Files\\LLVM\\clang-cl.exe"'),
    ],
    ids=["posix", "windows"],
)
def test_lint_stub_keeps_the_command_shell_quoting(tmp_path, posix, compiler, quoted):
    """A command string must round-trip through the convention it came from."""
    lint = _load_module("lint_stub", LINT_STUB)
    # Each arm carries the path convention its database would have: a POSIX
    # command string with a Windows include path is quoted (and its backslashes
    # eaten) by the POSIX splitter, which is not a case a real database mixes.
    root = tmp_path.as_posix() if posix else str(tmp_path)
    stub = f"{root}/lint"
    database = [
        {
            "directory": root,
            "file": "a b.cpp",
            "command": f'"{compiler}" -I{root} -c "a b.cpp"',
        }
    ]
    out = lint.stub_database(database, stub, posix=posix)
    assert out[0]["command"].startswith(f"{quoted} -I")
    argv = lint._split_command(out[0]["command"], posix=posix)
    assert argv[0] == compiler
    # The stub directory must come before the build directory, which holds the
    # real generated header.
    assert argv.index(f"-I{stub}") < argv.index(f"-I{root}")
    argv = [{"directory": str(tmp_path), "file": "a.cpp", "arguments": ["cl.exe", "/c", "a.cpp"]}]
    out = lint.stub_database(argv, tmp_path)
    assert out[0]["arguments"][1] == f"-I{tmp_path}"


def test_benchmark_rejects_negative_cache_budgets(monkeypatch):
    """A negative cache budget must fail at the CLI, not deep inside vspipe."""
    bench = _load_module("benchmark", BENCHMARK)
    for argv, match in (
        (["--cache-frames", "-1"], "cache-frames"),
        (["--gpu-cache-mb", "0"], "gpu-cache-mb"),
    ):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", "--synthetic", *argv])
        with pytest.raises(SystemExit, match=match):
            bench.main()


def test_vspipe_plugin_path_matches_the_install():
    """The A/B guard must see the same plugin path vspipe actually loads."""
    bench = _load_module("benchmark", BENCHMARK)
    expected = bench._default_plugin_so()
    if expected is None or not expected.exists():
        pytest.skip("plugin is not installed")
    assert bench._vspipe_plugin_path() == expected.resolve()


def test_benchmark_time_window_counts_frames(monkeypatch):
    """The window is the first report span at least --seconds long after the warm-up."""
    bench = _load_module("benchmark", BENCHMARK)
    reports = [(0.0, 1), (0.5, 100), (1.0, 400), (1.5, 900), (2.0, 1400), (2.5, 1900)]
    timing = bench._timing_from_reports(reports, 1.0)
    assert timing is not None
    assert timing.frames == 1000
    assert timing.seconds == 1.0
    assert timing.fps == 1000.0
    # A single report or a window that never fills is not a measurement.
    assert bench._timing_from_reports([(0.0, 1)], 1.0) is None
    assert bench._timing_from_reports(reports, 5.0) is None


def test_benchmark_unavailable_plugin_is_listed_not_run(monkeypatch, capsys):
    """A plugin the core does not load is listed as unavailable, not run."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--filter",
            "gaussblur",
            "--synthetic",
            "--repeat",
            "2",
            "vsfeel",
            "vszipcu",
        ],
    )
    ns = bench.parse_args()
    monkeypatch.setattr(bench, "_available_plugins", lambda: frozenset({"vsfeel"}))
    plan = bench._prepare_filter("gaussblur", ns)
    assert plan.unavailable == ["vszipcu"]

    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return bench.Timing(100.0, 200, 2.0)

    monkeypatch.setattr(bench, "run_vspipe", fake_run)
    bench.bench_filter("gaussblur", ns, bench._make_schedule(ns))
    out = capsys.readouterr()
    assert f"  {'vszipcu':10s}  {bench._UNAVAILABLE_TAG}" in out.out
    assert len(calls) == 2  # two repeats of vsfeel, nothing for vszipcu


def test_benchmark_args_string_overrides_defaults(monkeypatch):
    """A --<filter>-args string lands on the namespace; the rest keep defaults."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(
        sys, "argv", ["benchmark.py", "--bm3d-args", "sigma=0.7, radius=2, th_mse=None"]
    )
    ns = bench.parse_args()
    bench._apply_filter_args(ns, "bm3d", bench.FILTERS["bm3d"])
    assert ns.bm3d_sigma == 0.7
    assert ns.bm3d_radius == "2"
    assert ns.bm3d_th_mse is None
    # Untouched params keep their defaults.
    assert ns.bm3d_bm_range == 9
    assert ns.bm3d_ps_range == 4
    assert ns.bm3d_block_step == 8


def test_benchmark_args_string_converts_types(monkeypatch):
    """Ints, bools and the planes list parse; omission means defaults."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--eedi3-args",
            "field=3, mclip=0, hp=true",
            "--nnedi3-args",
            "planes=[0,1]",
        ],
    )
    ns = bench.parse_args()
    bench._apply_filter_args(ns, "eedi3", bench.FILTERS["eedi3"])
    assert ns.eedi3_field == 3
    assert ns.eedi3_mclip is False
    assert ns.eedi3_hp is True
    bench._apply_filter_args(ns, "nnedi3", bench.FILTERS["nnedi3"])
    assert ns.nnedi3_planes == "0,1"
    assert ns.nnedi3_field == 3  # default, not in the string
    # Shared dests never leak across filters: re-applying resets to defaults.
    bench._apply_filter_args(ns, "eedi3h", bench.FILTERS["eedi3h"])
    assert ns.eedi3_mclip is True


def test_benchmark_args_string_rejects_misuse(monkeypatch):
    """Unknown keys, missing '=' and bad values abort instead of benchmarking defaults."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(sys, "argv", ["benchmark.py"])
    ns = bench.parse_args()
    spec = bench.FILTERS["bm3d"]
    for bad in ("sig ma=1", "sigma", "bm_range=two", "bm_range=", "sigma=1, sigma"):
        with pytest.raises(SystemExit):
            bench._parse_filter_args(ns, "bm3d", spec, bad)
    with pytest.raises(SystemExit):
        bench._parse_filter_args(ns, "bm3d", spec, "planes=[0,1")
    # The --<filter>-args dests default to None (main() reads them to reject a
    # string given for a filter that is not run).
    assert ns.bm3d_args is None


def test_ab_env_spec_sets_and_unsets():
    """Arm env specs distinguish set, unset and inherit (presence alone can gate)."""
    bench = _load_module("benchmark", BENCHMARK)
    assert bench._parse_ab_env("VSFEEL_X=1,VSFEEL_Y=0", "--ab-a-env") == [
        ("VSFEEL_X", "1"),
        ("VSFEEL_Y", "0"),
    ]
    assert bench._parse_ab_env("-VSFEEL_X", "--ab-b-env") == [("VSFEEL_X", None)]
    assert bench._parse_ab_env("", "--ab-a-env") == []
    assert bench._parse_ab_env("A=1,,B=2", "--ab-a-env") == [("A", "1"), ("B", "2")]
    # A value may itself contain '=' (split on the first one only).
    assert bench._parse_ab_env("A=b=c", "--ab-a-env") == [("A", "b=c")]
    # ... or a comma, when quoted.
    assert bench._parse_ab_env('A="1,2",B=3', "--ab-a-env") == [("A", "1,2"), ("B", "3")]
    for bad in ("VSFEEL_X", "1A=1", "-", 'A="unterminated'):
        with pytest.raises(SystemExit):
            bench._parse_ab_env(bad, "--ab-a-env")


def test_benchmark_bm3d_radius_none_means_unset(monkeypatch):
    """The documented literal None must leave radius off the call, not crash."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--filter", "bm3d", "vsfeel", "--bm3d-args", "radius=None"],
    )
    ns = bench.parse_args()
    bench._apply_filter_args(ns, "bm3d", bench.FILTERS["bm3d"])
    assert ns.bm3d_radius is None
    calls = bench._bm3d_build(ns, "clip", bench.FILTERS["bm3d"])
    assert "radius" not in calls["vsfeel"]


def test_ab_env_applies_and_restores(monkeypatch):
    """An arm's overrides are visible inside the cell and gone after it."""
    import os

    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setenv("VSFEEL_KEEP", "orig")
    monkeypatch.delenv("VSFEEL_NEW", raising=False)
    with bench._ab_env([("VSFEEL_KEEP", "arm"), ("VSFEEL_NEW", "1"), ("VSFEEL_ABSENT", None)]):
        assert os.environ["VSFEEL_KEEP"] == "arm"
        assert os.environ["VSFEEL_NEW"] == "1"
        assert "VSFEEL_ABSENT" not in os.environ
    assert os.environ["VSFEEL_KEEP"] == "orig"
    assert "VSFEEL_NEW" not in os.environ


def test_ab_cli_wiring(monkeypatch):
    """Arm names, round order, and any arm flag selecting A/B mode."""
    bench = _load_module("benchmark", BENCHMARK)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--synthetic"])
    ns = bench.parse_args()
    assert not bench._ab_active(ns)
    assert bench._ab_names(ns) == ("a", "b")
    assert bench._ab_rounds(ns) == 2

    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--ab-names", "new,old"])
    ns = bench.parse_args()
    assert bench._ab_names(ns) == ("new", "old")
    for bad in ("only", "a,a", "a,", ",b", "a,b,c"):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", "--ab-names", bad])
        with pytest.raises(SystemExit):
            bench._ab_names(bench.parse_args())

    assert bench._ab_round_order(1, "alternate") == [0, 1]
    assert bench._ab_round_order(2, "alternate") == [1, 0]
    assert bench._ab_round_order(1, "abba") == [0, 1, 1, 0]

    # A bare modifier still selects A/B mode (two identical arms), so a
    # misspelled arm setup cannot silently run a normal benchmark instead.
    for argv in (
        ["benchmark.py", "--ab-names", "new,old"],
        ["benchmark.py", "--ab-so", "a.so", "b.so"],
        ["benchmark.py", "--ab-b-env", "VSFEEL_X=1"],
        ["benchmark.py", "--ab-rounds", "3"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        assert bench._ab_active(bench.parse_args())
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--ab-rounds", "0"])
    with pytest.raises(SystemExit):
        bench._ab_rounds(bench.parse_args())


def test_ab_install_copies_and_verifies(tmp_path):
    """The swap installs byte-identical copies (the sha guard ab_dfttest.sh had)."""
    import hashlib

    bench = _load_module("benchmark", BENCHMARK)
    src = tmp_path / "new.so"
    src.write_bytes(b"fake-binary-\x00" * 100)
    dst = tmp_path / "installed.so"
    dst.write_bytes(b"old")
    bench._install_ab_so(src, dst)
    assert dst.read_bytes() == src.read_bytes()
    assert bench._sha256(dst) == hashlib.sha256(src.read_bytes()).hexdigest()


def test_hatch_stages_exactly_this_platforms_library(tmp_path):
    """A stale foreign-platform library must fail the wheel build, not ship."""
    pytest.importorskip("hatchling")
    hb = _load_module("hatch_build", HATCH_BUILD)
    staged = tmp_path / "vapoursynth/plugins/vsfeel"
    staged.mkdir(parents=True)
    (staged / "libvsfeel.so").write_bytes(b"so")

    assert hb.find_staged_library(staged, "linux") == staged / "libvsfeel.so"
    assert hb.plugin_library_name("win32") == "vsfeel.dll"

    # A Windows DLL left behind by an earlier build is ignored on Linux, and a
    # Linux-only staging cannot satisfy a Windows build.
    (staged / "vsfeel.dll").write_bytes(b"dll")
    assert hb.find_staged_library(staged, "linux") == staged / "libvsfeel.so"
    dll_only = tmp_path / "dll_only"
    dll_only.mkdir()
    (dll_only / "vsfeel.dll").write_bytes(b"dll")
    with pytest.raises(RuntimeError):
        hb.find_staged_library(dll_only, "linux")
    assert hb.find_staged_library(dll_only, "win32") == dll_only / "vsfeel.dll"

    # The old "first .so sorted() finds" pick would silently stage this one.
    (staged / "libother.so").write_bytes(b"other")
    with pytest.raises(RuntimeError):
        hb.find_staged_library(staged, "linux")

    # Nothing staged at all is an error too.
    with pytest.raises(RuntimeError):
        hb.find_staged_library(tmp_path / "empty", "linux")


# --- the half-rounding patcher ------------------------------------------------

SPIRV_MAGIC = 0x07230203
OP_CAPABILITY = 17
OP_MEMORY_MODEL = 14
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_TYPE_FLOAT = 22
OP_F_CONVERT = 115
CAPABILITY_ROUNDING_MODE_RTE = 4467
EXECUTION_MODE_ROUNDING_MODE_RTE = 4462


def spv_instruction(opcode, *operands):
    return [((len(operands) + 1) << 16) | opcode, *operands]


def spv_module(*instructions):
    """A header plus hand-built instructions: the patcher reads no semantics."""
    words = [SPIRV_MAGIC, 0x00010600, 0, 64, 0]
    for instruction in instructions:
        words.extend(instruction)
    return struct.pack(f"<{len(words)}I", *words)


def half_module(*, capability=False, execution_mode=False, narrowing=True):
    """A module whose single f32 <-> f16 OpFConvert either narrows or widens."""
    instructions = [spv_instruction(OP_CAPABILITY, 1)]  # Shader
    if capability:
        instructions.append(spv_instruction(OP_CAPABILITY, CAPABILITY_ROUNDING_MODE_RTE))
    instructions += [
        spv_instruction(OP_MEMORY_MODEL, 0, 1),  # Logical, GLSL450
        # GLCompute, entry point %4, name "main".
        spv_instruction(OP_ENTRY_POINT, 5, 4, 0x6E69616D, 0),
    ]
    if execution_mode:
        instructions.append(
            spv_instruction(OP_EXECUTION_MODE, 4, EXECUTION_MODE_ROUNDING_MODE_RTE, 16)
        )
    instructions += [
        spv_instruction(OP_TYPE_FLOAT, 1, 16),
        spv_instruction(OP_TYPE_FLOAT, 2, 32),
        spv_instruction(OP_F_CONVERT, 1 if narrowing else 2, 3, 2 if narrowing else 1),
    ]
    return spv_module(*instructions)


def spv_instructions(data):
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    offset = 5
    while offset < len(words):
        count = words[offset] >> 16
        yield words[offset] & 0xFFFF, words[offset + 1 : offset + count]
        offset += count


def write_module(tmp_path, data):
    spv = tmp_path / "module.spv"
    spv.write_bytes(data)
    return spv


def run_rte_half(spv):
    return subprocess.run([sys.executable, str(RTE_HALF), str(spv)], capture_output=True, text=True)


def test_rte_half_declares_the_mode_on_a_narrowing_module(tmp_path):
    """The capability belongs before OpMemoryModel, the mode after OpEntryPoint."""
    spv = write_module(tmp_path, half_module())
    proc = run_rte_half(spv)
    assert proc.returncode == 0, proc.stderr

    parsed = list(spv_instructions(spv.read_bytes()))
    opcodes = [opcode for opcode, _ in parsed]
    capabilities = [ops[0] for opcode, ops in parsed if opcode == OP_CAPABILITY]
    assert capabilities == [1, CAPABILITY_ROUNDING_MODE_RTE]
    assert opcodes.index(OP_CAPABILITY) < opcodes.index(OP_MEMORY_MODEL)
    modes = [ops for opcode, ops in parsed if opcode == OP_EXECUTION_MODE]
    assert modes == [[4, EXECUTION_MODE_ROUNDING_MODE_RTE, 16]]
    assert opcodes.index(OP_ENTRY_POINT) < opcodes.index(OP_EXECUTION_MODE)


def test_rte_half_leaves_a_widening_module_byte_identical(tmp_path):
    """No f32 -> f16 conversion means there is no rounding to declare."""
    data = half_module(narrowing=False)
    spv = write_module(tmp_path, data)
    proc = run_rte_half(spv)
    assert proc.returncode == 0, proc.stderr
    assert spv.read_bytes() == data


def test_rte_half_is_idempotent(tmp_path):
    """A second run must not add a second capability or mode."""
    spv = write_module(tmp_path, half_module())
    assert run_rte_half(spv).returncode == 0
    once = spv.read_bytes()
    assert run_rte_half(spv).returncode == 0
    assert spv.read_bytes() == once


def test_rte_half_leaves_a_declared_module_byte_identical(tmp_path):
    """Both declarations already present leaves nothing to add, so no rewrite."""
    data = half_module(capability=True, execution_mode=True)
    spv = write_module(tmp_path, data)
    assert run_rte_half(spv).returncode == 0
    assert spv.read_bytes() == data


def test_rte_half_adds_a_missing_execution_mode(tmp_path):
    """A capability declared without its mode is completed, not skipped."""
    spv = write_module(tmp_path, half_module(capability=True))
    assert run_rte_half(spv).returncode == 0
    modes = [
        ops for opcode, ops in spv_instructions(spv.read_bytes()) if opcode == OP_EXECUTION_MODE
    ]
    assert modes == [[4, EXECUTION_MODE_ROUNDING_MODE_RTE, 16]]


def test_rte_half_without_arguments_prints_usage():
    proc = subprocess.run([sys.executable, str(RTE_HALF)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "usage:" in proc.stderr


def test_rte_half_rejects_a_non_spirv_module(tmp_path):
    spv = write_module(tmp_path, b"\x00" * 20)
    proc = run_rte_half(spv)
    assert proc.returncode != 0
    assert "not a SPIR-V module" in proc.stderr

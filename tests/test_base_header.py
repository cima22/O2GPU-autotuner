"""The base header generated from `ca --RTCTECHprintLaunchBounds 2`, and the check of the tune spaces against it."""
import re

import pytest
from conftest import FIXTURES

from O2GPU_autotuner import base_header as bh
from O2GPU_autotuner import config
from O2GPU_autotuner import spaces as tune_spaces
from O2GPU_autotuner.benchmark_backend.parsing import rewrite_header

PRINTED = (FIXTURES / "amd" / "ca_print_launch_bounds.txt").read_text()
CSV = FIXTURES / "GPUParameters_excerpt.csv"
TRACKFIT = ["GPUTPCGMMergerTrackFit_def", "GPUTPCGMMergerTrackFit_rebuild", "GPUTPCGMMergerTrackFit_retry"]
STREAM_COMPACTION = ["scanStart", "scanUp", "scanTop", "scanDown", "compactDigits"]


def resolve(text, macro):
    """Value of `macro` after following the links, as the compiler would see it."""
    values = dict(bh.parse_defines(text))
    value = values[macro]
    for _ in range(10):
        refs = [r for r in re.findall(r"GPUCA_\w+", value) if r in values]
        if not refs:
            return re.sub(r"\s+", " ", value)
        for r in refs:
            value = value.replace(r, values[r])
    raise AssertionError(f"link cycle at {macro}")


def rtc_export(text, macro, factor=4 * 64):
    """What ca prints for `macro` when RTC-compiling the header on the MI50 (EUS_PER_CU 4, warp 64): the second
    launch-bound value becomes ceil(threads * minBlocks / factor), as in O2's GPUDefParametersExport."""
    value = resolve(text, macro)
    parts = [p.strip() for p in value.split(",")]
    if macro.startswith("GPUCA_LB_") and len(parts) == 2 and all(p.isdigit() for p in parts):
        threads, blocks = int(parts[0]), int(parts[1])
        return f"{threads}, {-(-threads * blocks // factor)}"
    return value


def amd_defines():
    return bh.waves_to_min_blocks(bh.parse_printed_defines(PRINTED))[0]


@pytest.fixture(scope="module")
def generated():
    links = bh.merge_links(bh.csv_links(CSV), bh.load_groups())
    return bh.build_header(amd_defines(), links)


@pytest.fixture(scope="module")
def spaces():
    return tune_spaces.load_spaces(config.tune_space_dir(), tune_spaces.discover_steps(config.tune_space_dir()))


# ---------------------------------------------------------------- parsing ca's printout

def test_parse_real_printout():
    defines = bh.parse_printed_defines(PRINTED)
    assert defines[0] == ("GPUCA_LB_GPUTPCNeighboursFinder", "960, 30")
    assert defines[-1] == ("GPUCA_WARP_SIZE", "64")
    assert ("GPUCA_PAR_AMD_EUS_PER_CU", "4") in defines
    assert ("GPUCA_PAR_DEDX_STORAGE_TYPE", "CAMath::half_t") in defines
    assert len(defines) == 101 and all(m.startswith("GPUCA_") for m, _ in defines)


@pytest.mark.parametrize("output", ["", "GPU processing enabled\nterminate called after throwing\n", "RTC Launch Bounds:\n\nStarting\n"])
def test_parse_without_bounds_raises(output):
    with pytest.raises(ValueError, match="launch bounds|no #define"):
        bh.parse_printed_defines(output)


def test_csv_links():
    links = bh.csv_links(CSV)
    assert links["GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE"] == [f"GPUTPCCFStreamCompaction_{k}" for k in STREAM_COMPACTION]
    assert links["GPUCA_LB_GPUTPCCFNoiseSuppression"] == ["GPUTPCCFNoiseSuppression_noiseSuppression", "GPUTPCCFNoiseSuppression_updatePeaks"]
    assert set(links["GPUCA_WARP_SIZE"]) == {"GPUTPCCFDecodeZSLink", "GPUTPCCFDecodeZSDenseLink"}
    assert len(links["GPUCA_LB_COMPRESSION_GATHER"]) == 5
    assert not any("half_t" in t for t in links)   # type defaults are not links


# ---------------------------------------------------------------- AMD: waves per EU -> blocks per CU

def test_amd_printout_converted_to_min_blocks_per_cu():
    # Regression: the printout holds min waves per EU on AMD; it was written to baseParams.h as min blocks per CU,
    # so the "defaults" were compiled with ~4x the waves per EU (e.g. NeighboursFinder 960, 30 instead of 960, 8)
    # and both the tuning baseline and o2gpu-analyze's default.par were not ca's defaults.
    values = dict(amd_defines())
    # matches the VEGA column of O2's GPUParameters.csv where the conversion is exact
    assert values["GPUCA_LB_GPUTPCNeighboursFinder"] == "960, 8"
    assert values["GPUCA_LB_GPUTPCStartHitsFinder"] == "1024, 7"
    assert values["GPUCA_LB_GPUTPCTrackletConstructor"] == "512, 10"
    assert values["GPUCA_LB_GPUTPCGMMergerCollect"] == "1024, 1"
    # small blocks: 7 and 8 blocks of 64 threads are both 2 waves per EU; the largest is chosen
    assert values["GPUCA_LB_GPUTPCGMMergerTrackFit_def"] == "64, 8"
    assert values["GPUCA_LB_GPUTPCCFHIPTailConnector"] == "256"        # no second value: unchanged
    assert values["GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE"] == "512"


def test_min_blocks_round_trip_to_ca_printout():
    text = "".join(f"#define {m} {v}\n" for m, v in amd_defines())
    for macro, value in bh.parse_printed_defines(PRINTED):
        assert rtc_export(text, macro) == re.sub(r"\s+", " ", value), macro


def test_nvidia_printout_unchanged():
    defines = [("GPUCA_LB_GPUTPCNeighboursFinder", "640, 1"), ("GPUCA_WARP_SIZE", "32")]
    assert bh.waves_to_min_blocks(defines) == (defines, [])


def test_kernel_groups_file():
    assert bh.load_groups() == {}   # the TrackFit variants are tuned independently since O2 split the kernel


def test_kernel_groups_link_their_members(tmp_path):
    groups = tmp_path / "groups.yaml"
    groups.write_text("GPUCA_LB_GPUTPCGMMergerTrackFit:\n" + "".join(f"  - {k}\n" for k in TRACKFIT))
    assert bh.load_groups(str(groups)) == {"GPUCA_LB_GPUTPCGMMergerTrackFit": TRACKFIT}
    text, _ = bh.build_header(amd_defines(), bh.merge_links(bh.csv_links(CSV), bh.load_groups(str(groups))))
    values = dict(bh.parse_defines(text))
    assert values["GPUCA_LB_GPUTPCGMMergerTrackFit"] == "64, 8"
    assert all(values[f"GPUCA_LB_{k}"] == "GPUCA_LB_GPUTPCGMMergerTrackFit" for k in TRACKFIT)
    tuned = rewrite_header(text, {"GMMergerTrackFit": {"block_size": 128, "blocks_per_sm": 3}})
    assert all(resolve(tuned, f"GPUCA_LB_{k}") == "128, 3" for k in TRACKFIT)


# ---------------------------------------------------------------- the generated header

def test_generated_header_reproduces_ca_defaults(generated):
    # The baseline of the tuning (and of o2gpu-analyze) must be exactly what ca uses.
    text, _ = generated
    for macro, value in bh.parse_printed_defines(PRINTED):
        assert rtc_export(text, macro) == re.sub(r"\s+", " ", value), macro


def test_generated_header_restores_links(generated):
    text, notes = generated
    values = dict(bh.parse_defines(text))
    for k in STREAM_COMPACTION:
        assert values[f"GPUCA_LB_GPUTPCCFStreamCompaction_{k}"] == "GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE"
    assert values["GPUCA_LB_GPUTPCCFNoiseSuppression"] == "512"                  # not printed by ca: added
    assert values["GPUCA_LB_GPUTPCCFNoiseSuppression_updatePeaks"] == "GPUCA_LB_GPUTPCCFNoiseSuppression"
    assert values["GPUCA_LB_COMPRESSION_GATHER"] == "1024"
    assert values["GPUCA_LB_GPUTPCCFDecodeZSLink"] == "GPUCA_WARP_SIZE"
    assert "GPUCA_LB_GPUTPCGMMergerTrackFit" not in values                       # no group: each variant its own
    assert all(values[f"GPUCA_LB_{k}"] == "64, 8" for k in TRACKFIT)
    # "64, 16" on this GPU, not the warp size: stays a number, and the reason is reported
    assert values["GPUCA_LB_GPUTPCCFDecodeZSDenseLink"] == "64, 16"
    assert any("DecodeZSDenseLink" in n for n in notes)


def test_member_differing_from_target_is_kept_separate():
    defines = [("GPUCA_LB_A_x", "128, 2"), ("GPUCA_LB_A_y", "128, 2"), ("GPUCA_LB_A_z", "256")]
    text, notes = bh.build_header(defines, {"GPUCA_LB_A": ["A_x", "A_y", "A_z", "A_unknown"]})
    values = dict(bh.parse_defines(text))
    assert values["GPUCA_LB_A"] == "128, 2"   # the most common value
    assert values["GPUCA_LB_A_x"] == values["GPUCA_LB_A_y"] == "GPUCA_LB_A"
    assert values["GPUCA_LB_A_z"] == "256" and len(notes) == 1


def test_tuning_follows_links(generated):
    text, _ = generated
    tuned = rewrite_header(text, {"CFNoiseSuppression": {"block_size": 256, "blocks_per_sm": None},
                                  "GMMergerTrackFit_def": {"block_size": 128, "blocks_per_sm": 3},
                                  "PAR_CF_SCAN_WORKGROUP_SIZE": 224})
    assert resolve(tuned, "GPUCA_LB_GPUTPCCFNoiseSuppression_noiseSuppression") == "256"
    assert resolve(tuned, "GPUCA_LB_GPUTPCCFNoiseSuppression_updatePeaks") == "256"
    assert resolve(tuned, "GPUCA_LB_GPUTPCGMMergerTrackFit_def") == "128, 3"
    assert resolve(tuned, "GPUCA_LB_GPUTPCGMMergerTrackFit_rebuild") == "64, 8"     # independent of _def
    assert resolve(tuned, "GPUCA_LB_GPUTPCGMMergerTrackFit_retry") == "64, 8"
    assert all(resolve(tuned, f"GPUCA_LB_GPUTPCCFStreamCompaction_{k}") == "224" for k in STREAM_COMPACTION)


# ---------------------------------------------------------------- tune spaces vs. header

def test_tune_spaces_match_generated_header(generated, spaces):
    assert bh.missing_names(generated[0], spaces) == []


@pytest.mark.parametrize("vendor", ["amd", "nvidia"])
def test_tune_spaces_match_bundled_headers(vendor, spaces):
    with open(bh.bundled_parameter_file(vendor)) as f:
        assert bh.missing_names(f.read(), spaces) == []


def test_renamed_kernel_is_reported_with_suggestions():
    # Regression: GMMergerTrackFit was split into _def/_rebuild/_retry in O2. rewrite_header skipped the unknown
    # name, so the mergerTrackFit step tuned nothing and only measured noise.
    text, _ = bh.build_header(amd_defines(), bh.csv_links(CSV))
    problems = bh.missing_names(text, {"mergerTrackFit": {"GMMergerTrackFit": {}}})   # the tune space before the split
    assert problems == [("mergerTrackFit", "GMMergerTrackFit", ["GMMergerTrackFit_def", "GMMergerTrackFit_rebuild", "GMMergerTrackFit_retry"])]
    message = bh.format_missing(problems, "baseParams.h")
    assert "mergerTrackFit.yaml: GMMergerTrackFit (did you mean: GMMergerTrackFit_def" in message


# ---------------------------------------------------------------- o2gpu-tune

class PrintingBackend:
    def __init__(self, output):
        self.output = output

    def print_launch_bounds(self):
        return self.output


def o2_checkout(tmp_path):
    csv_dir = tmp_path / "O2" / bh.CSV_IN_O2
    csv_dir.parent.mkdir(parents=True)
    csv_dir.write_text(CSV.read_text())
    return str(tmp_path / "O2")


def test_generate_base_header(tmp_path, spaces):
    path = bh.generate_base_header(PrintingBackend(PRINTED), str(tmp_path), o2_checkout(tmp_path))
    assert path == str(tmp_path / "baseParams.h")
    text = (tmp_path / "baseParams.h").read_text()
    assert "GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE" in dict(bh.parse_defines(text))["GPUCA_LB_GPUTPCCFStreamCompaction_scanUp"]
    assert (tmp_path / "logs" / "ca_launch_bounds.log").read_text() == PRINTED
    assert bh.missing_names(text, spaces) == []
    assert dict(bh.parse_defines(text))["GPUCA_LB_GPUTPCNeighboursFinder"] == "960, 8"   # o2gpu-tune converts on AMD


def test_generate_base_header_ca_failure(tmp_path):
    out = "AMD_EUS_PER_CU not set in the parameters provided for the AMD GPU\nterminate called\n"
    with pytest.raises(ValueError, match="(?s)launch bounds.*AMD_EUS_PER_CU not set.*--parameter-file bundled"):
        bh.generate_base_header(PrintingBackend(out), str(tmp_path), o2_checkout(tmp_path))


def test_generate_base_header_needs_o2_csv(tmp_path):
    with pytest.raises(ValueError, match="GPUParameters.csv"):
        bh.generate_base_header(PrintingBackend(PRINTED), str(tmp_path), str(tmp_path / "no-O2"))
    with pytest.raises(ValueError, match="O2 checkout unknown"):
        bh.generate_base_header(PrintingBackend(PRINTED), str(tmp_path), None)


# ---------------------------------------------------------------- defaults of the tune spaces (baseline trial)

def test_default_config_of_tune_spaces(generated, spaces):
    configs = {}
    for step, space in spaces.items():
        config, problems = bh.default_config(generated[0], space)
        assert problems == [] and set(config) == set(space), step
        configs.update(config)
    # ca's defaults on the MI50 (VEGA column of GPUParameters.csv), through the links where there are some
    assert configs["NeighboursFinder"] == {"block_size": 960, "blocks_per_sm": 8}
    assert configs["TrackletConstructor"] == {"block_size": 512, "blocks_per_sm": 10}
    assert all(configs[f"GMMergerTrackFit_{v}"] == {"block_size": 64, "blocks_per_sm": 8} for v in ("def", "rebuild", "retry"))
    assert configs["CFNoiseSuppression"] == {"block_size": 512, "blocks_per_sm": 0}
    assert configs["CFDecodeZSDenseLink"] == {"block_size": 64, "blocks_per_sm": 16}
    assert configs["PAR_CF_SCAN_WORKGROUP_SIZE"] == 512
    assert configs["PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL"] == 2


@pytest.mark.parametrize("vendor", ["amd", "nvidia"])
def test_default_config_of_bundled_headers(vendor, spaces):
    with open(bh.bundled_parameter_file(vendor)) as f:
        text = f.read()
    for step, space in spaces.items():
        assert bh.default_config(text, space)[1] == [], step


def test_default_config_compiles_to_the_defaults(generated, spaces):
    """The baseline trial writes its config into the header: every value the compiler sees must stay the same."""
    text = generated[0]
    macros = [m for m, _ in bh.parse_defines(text)]
    for step, space in spaces.items():
        rewritten = rewrite_header(text, bh.default_config(text, space)[0])
        changed = [m for m in macros if resolve(rewritten, m) != resolve(text, m)]
        assert changed == [], step


def test_default_config_reports_problems():
    text = "#define GPUCA_LB_GPUTPCA 256, 2\n#define GPUCA_LB_GPUTPCB GPUCA_LB_GPUTPCA\n#define GPUCA_LB_GPUTPCC foo(3)\n" \
           "#define GPUCA_PAR_X GPUCA_PAR_Y\n#define GPUCA_PAR_Y 4\n#define GPUCA_PAR_Z half\n"
    config, problems = bh.default_config(text, {"A": {}, "B": {}, "C": {}, "D": {}, "PAR_X": {}, "PAR_Z": {}})
    assert config == {"A": {"block_size": 256, "blocks_per_sm": 2}, "B": {"block_size": 256, "blocks_per_sm": 2},
                      "PAR_X": 4, "PAR_Z": "half"}
    assert problems == ["C: GPUCA_LB_GPUTPCC is 'foo(3)', not '<threads>[, <min blocks>]'", "D: no #define GPUCA_LB_GPUTPCD"]


def test_link_cycle_stays_unresolved():
    values = bh.resolved_defines("#define GPUCA_A GPUCA_B\n#define GPUCA_B GPUCA_A\n")
    assert set(values.values()) <= {"GPUCA_A", "GPUCA_B"}


# ---------------------------------------------------------------- kernels timed by each step

def test_step_kernels_follow_the_links(generated, spaces):
    kernels = {step: bh.step_kernels(generated[0], space) for step, space in spaces.items()}
    assert kernels["mergerTrackFit"] == {f"krnl_{k}": k[len("GPUTPC"):] for k in TRACKFIT}   # each variant its own entry
    clusterizer = kernels["clusterizer"]
    assert all(clusterizer[f"krnl_GPUTPCCFStreamCompaction_{k}"] == "PAR_CF_SCAN_WORKGROUP_SIZE" for k in STREAM_COMPACTION)
    assert clusterizer["krnl_GPUTPCCFNoiseSuppression_noiseSuppression"] == "CFNoiseSuppression"
    assert clusterizer["krnl_GPUTPCCFNoiseSuppression_updatePeaks"] == "CFNoiseSuppression"
    assert "krnl_GPUTPCExtrapolationTrackingCopyNumbers" not in kernels["tracklet"]
    owners = [s for s, k in kernels.items() for name in k if name == "krnl_GPUTPCCFDecodeZSLink"]
    assert owners == []   # follows GPUCA_WARP_SIZE, which no step tunes
    every = [name for k in kernels.values() for name in k]
    assert len(every) == len(set(every)), "a kernel is timed by two steps"


def test_step_kernels_without_links():
    assert bh.step_kernels("", {"TrackletSelector": {}, "PAR_X": {}}) == {"krnl_GPUTPCTrackletSelector": "TrackletSelector"}

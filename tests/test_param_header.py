import pytest
from conftest import DEFAULT_HEADERS

from O2GPU_autotuner.benchmark_backend.parsing import rewrite_header


def changed_lines(before, after):
    a, b = before.splitlines(), after.splitlines()
    assert len(a) == len(b), "rewrite must never add or remove lines"
    return [(x, y) for x, y in zip(a, b) if x != y]


@pytest.fixture(params=DEFAULT_HEADERS, ids=lambda p: p.name)
def header(request):
    return request.param.read_text()


def test_default_headers_present():
    assert {p.name for p in DEFAULT_HEADERS} >= {"defaultParamsNVIDIA.h", "defaultParamsAMD.h"}


def test_empty_config_is_identity(header):
    assert rewrite_header(header, {}) == header


def test_replaces_block_size_and_blocks_per_sm(header):
    out = rewrite_header(header, {"NeighboursFinder": {"block_size": 256, "blocks_per_sm": 3}})
    assert changed_lines(header, out) == [(next(line for line in header.splitlines() if line.startswith("#define GPUCA_LB_GPUTPCNeighboursFinder ")),
                                           "#define GPUCA_LB_GPUTPCNeighboursFinder 256, 3")]


def test_appends_blocks_per_sm_when_missing():
    text = "#define GPUCA_LB_GPUTPCNeighboursCleaner 512\n"
    assert rewrite_header(text, {"NeighboursCleaner": {"block_size": 128, "blocks_per_sm": 2}}) == \
        "#define GPUCA_LB_GPUTPCNeighboursCleaner 128, 2\n"


def test_zero_blocks_per_sm_drops_second_value():
    text = "#define GPUCA_LB_GPUTPCTrackletSelector 192, 3\n"
    assert rewrite_header(text, {"TrackletSelector": {"block_size": 64, "blocks_per_sm": 0}}) == \
        "#define GPUCA_LB_GPUTPCTrackletSelector 64\n"


def test_none_values_leave_line_untouched():
    text = "#define GPUCA_LB_GPUTPCTrackletSelector 192, 3\n"
    assert rewrite_header(text, {"TrackletSelector": {"block_size": None, "blocks_per_sm": None}}) == text


def test_block_size_only_keeps_existing_blocks_per_sm():
    text = "#define GPUCA_LB_GPUTPCTrackletSelector 192, 3\n"
    assert rewrite_header(text, {"TrackletSelector": {"block_size": 256, "blocks_per_sm": None}}) == \
        "#define GPUCA_LB_GPUTPCTrackletSelector 256, 3\n"


def test_kernel_name_must_match_exactly():
    text = ("#define GPUCA_LB_GPUTPCExtrapolationTracking 128, 4\n"
            "#define GPUCA_LB_GPUTPCExtrapolationTrackingCopyNumbers 256\n")
    out = rewrite_header(text, {"ExtrapolationTracking": {"block_size": 512, "blocks_per_sm": 1}})
    assert out == ("#define GPUCA_LB_GPUTPCExtrapolationTracking 512, 1\n"
                   "#define GPUCA_LB_GPUTPCExtrapolationTrackingCopyNumbers 256\n")


def test_unknown_kernel_is_ignored(header):
    assert rewrite_header(header, {"DoesNotExist": {"block_size": 64, "blocks_per_sm": 1}}) == header


def test_lb_defined_via_macro_is_replaced():
    text = "#define GPUCA_LB_GPUTPCCFStreamCompaction_scanUp GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE\n"
    assert rewrite_header(text, {"CFStreamCompaction_scanUp": {"block_size": 128, "blocks_per_sm": 0}}) == \
        "#define GPUCA_LB_GPUTPCCFStreamCompaction_scanUp 128\n"


def test_par_macro_is_replaced(header):
    out = rewrite_header(header, {"PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL": 8})
    (old, new), = changed_lines(header, out)
    assert old.startswith("#define GPUCA_PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL ")
    assert new == "#define GPUCA_PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL 8"


def test_par_macro_must_match_exactly():
    # Regression: a prefix match used to rewrite GPUCA_PAR_X_Y as well.
    text = "#define GPUCA_PAR_X 1\n#define GPUCA_PAR_X_Y 2\n"
    assert rewrite_header(text, {"PAR_X": 5}) == "#define GPUCA_PAR_X 5\n#define GPUCA_PAR_X_Y 2\n"


def test_non_par_scalar_keys_are_ignored():
    text = "#define GPUCA_X 1\n"
    assert rewrite_header(text, {"X": 5}) == text


def test_full_step_config_touches_only_its_lines(header):
    config = {
        "TrackletConstructor": {"block_size": 128, "blocks_per_sm": 4},
        "TrackletSelector": {"block_size": 256, "blocks_per_sm": 0},
        "PAR_NEIGHBOURS_FINDER_UNROLL_SHARED": 0,
    }
    changes = changed_lines(header, rewrite_header(header, config))
    assert {new for _, new in changes} == {
        "#define GPUCA_LB_GPUTPCTrackletConstructor 128, 4",
        "#define GPUCA_LB_GPUTPCTrackletSelector 256",
        "#define GPUCA_PAR_NEIGHBOURS_FINDER_UNROLL_SHARED 0",
    }


"""Status of the PARs (O2GPU_autotuner/pars.yaml): never tuned, or tuned with a space and a kernel."""
import pytest

from O2GPU_autotuner import config
from O2GPU_autotuner import spaces as tune_spaces
from O2GPU_autotuner.base_header import rewrite_header

REBUILD = "PAR_TPC_MERGER_REBUILD_CONSTRAINED_ROW_MEMORY"


def test_the_rebuild_memory_mode_is_listed_with_a_reason():
    assert tune_spaces.do_not_tune()[REBUILD]


def test_bundled_tune_spaces_hold_no_forbidden_parameter():
    steps = tune_spaces.discover_steps(config.DEFAULT_TUNE_SPACE_DIR)
    assert tune_spaces.forbidden_entries(tune_spaces.load_spaces(config.DEFAULT_TUNE_SPACE_DIR, steps)) == []


def test_forbidden_entries():
    spaces = {"merger": {"GMMergerCollect": {}, REBUILD: {"type": "values", "values": [0, 1]}}, "empty": None}
    assert [(s, e) for s, e, _ in tune_spaces.forbidden_entries(spaces)] == [("merger", REBUILD)]


def test_tune_refuses_a_space_with_a_forbidden_parameter(tmp_path):
    (tmp_path / "merger.yaml").write_text(f"{REBUILD}:\n  type: values\n  values: [0, 1]\n")
    spaces = tune_spaces.load_spaces(str(tmp_path), tune_spaces.discover_steps(str(tmp_path)))
    with pytest.raises(ValueError, match=f"{REBUILD} in merger.yaml"):
        tune_spaces.check_not_forbidden(spaces)


def test_header_rewrite_refuses_a_forbidden_parameter():
    text = f"#define GPUCA_{REBUILD} 0\n"
    with pytest.raises(ValueError, match="Refusing to change"):
        rewrite_header(text, {REBUILD: 1})


def test_tuned_pars_have_a_space_and_their_kernel():
    pars = tune_spaces.tuned_pars()
    assert pars["PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL"] == (["NeighboursFinder"], {"type": "values", "values": [2, 4, 8]})
    assert pars["PAR_CF_SCAN_WORKGROUP_SIZE"][0] == []   # a unit of the trace: kernels follow it through the header
    assert len(pars["PAR_NO_ATOMIC_PRECHECK"][0]) > 1     # several kernels: joined into one step
    assert not set(pars) & set(tune_spaces.do_not_tune())


def test_bundled_tune_spaces_agree_with_pars():
    pars = tune_spaces.tuned_pars()
    steps = tune_spaces.discover_steps(config.DEFAULT_TUNE_SPACE_DIR)
    for space in tune_spaces.load_spaces(config.DEFAULT_TUNE_SPACE_DIR, steps).values():
        for entry, definition in (space or {}).items():
            if entry.startswith("PAR_"):
                assert definition == pars[entry][1], entry


@pytest.mark.parametrize("entry", ["PAR_X: {kernel: A}", "PAR_X: {do_not_tune: why, space: {}}", "PAR_X: why",
                                   "TrackletSelector: {space: {type: values, values: [1]}}"])
def test_invalid_entries_are_refused(tmp_path, entry):
    (tmp_path / "pars.yaml").write_text(entry + "\n")
    with pytest.raises(ValueError, match="PAR_X in|TrackletSelector in"):
        tune_spaces.pars(str(tmp_path / "pars.yaml"))

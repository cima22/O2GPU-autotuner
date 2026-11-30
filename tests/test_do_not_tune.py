"""Parameters that must never be tuned (O2GPU_autotuner/do_not_tune.yaml)."""
import pytest

from O2GPU_autotuner import config, tune
from O2GPU_autotuner.benchmark_backend.parsing import rewrite_header

REBUILD = "PAR_TPC_MERGER_REBUILD_CONSTRAINED_ROW_MEMORY"


def test_the_rebuild_memory_mode_is_listed_with_a_reason():
    assert config.do_not_tune()[REBUILD]


def test_bundled_tune_spaces_hold_no_forbidden_parameter():
    steps = tune.discover_steps(config.DEFAULT_TUNE_SPACE_DIR)
    assert config.forbidden_entries(tune.load_spaces(config.DEFAULT_TUNE_SPACE_DIR, steps)) == []


def test_forbidden_entries():
    spaces = {"merger": {"GMMergerCollect": {}, REBUILD: {"type": "values", "values": [0, 1]}}, "empty": None}
    assert [(s, e) for s, e, _ in config.forbidden_entries(spaces)] == [("merger", REBUILD)]


def test_tune_refuses_a_space_with_a_forbidden_parameter(tmp_path):
    (tmp_path / "merger.yaml").write_text(f"{REBUILD}:\n  type: values\n  values: [0, 1]\n")
    spaces = tune.load_spaces(str(tmp_path), tune.discover_steps(str(tmp_path)))
    with pytest.raises(ValueError, match=f"{REBUILD} in merger.yaml"):
        tune.check_not_forbidden(spaces)


def test_header_rewrite_refuses_a_forbidden_parameter():
    text = f"#define GPUCA_{REBUILD} 0\n"
    with pytest.raises(ValueError, match="Refusing to change"):
        rewrite_header(text, {REBUILD: 1})

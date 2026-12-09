"""End-to-end smoke test on real hardware. Opt-in: runs only with `pytest -m gpu` and

    O2GPU_SMOKE_DATASET=<dataset>   dataset name passed to `ca -e`
    TUNER_WORKDIR=<dir>             directory containing the `ca` executable
    TUNER_PARAMETER_FILE=<header>   optional, default: generated from the defaults of ca

The environment of ca/root is derived from the `src` link in TUNER_WORKDIR, as in o2gpu-tune (run pytest from a clean
shell, without sourcing prepare.sh).

Runs a 2-trial tuning on 1 event, selects with 1 finalist in 2 rounds and validates with 2 interleaved rounds.
Takes a few minutes; run before tagging a release, never in CI.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

DATASET = os.environ.get("O2GPU_SMOKE_DATASET")
WORKDIR = os.environ.get("TUNER_WORKDIR")


@pytest.fixture(scope="module")
def tuning_dir(tmp_path_factory):
    if not DATASET or not WORKDIR or not (Path(WORKDIR) / "ca").exists():
        pytest.skip("set O2GPU_SMOKE_DATASET and TUNER_WORKDIR (containing ./ca) to run the GPU smoke test")
    out = tmp_path_factory.mktemp("smoke")
    cmd = [sys.executable, "-m", "O2GPU_autotuner.tune", "--output", str(out), "--dataset", DATASET,
           "--nEvents", "1", "--trials", "2", "--startup", "1"]
    subprocess.run(cmd, check=True, timeout=1800)
    return out


def test_tuning_produces_studies(tuning_dir):
    import optuna
    dbs = sorted(tuning_dir.glob("*.db"))
    assert dbs, "no study databases written"
    for db in dbs:
        storage = f"sqlite:///{db}"
        name = optuna.study.get_all_study_summaries(storage)[0].study_name
        trials = optuna.load_study(study_name=name, storage=storage).trials
        assert len(trials) == 3, f"{name}: expected the default configuration (trial 0) and 2 trials"
        assert trials[0].user_attrs.get("baseline"), f"{name}: trial 0 is not the default configuration"
        assert "measured_ms" in trials[0].user_attrs and "run_start" in trials[0].user_attrs
    assert (tuning_dir / "run_config.yaml").exists() and (tuning_dir / "logs" / "tune.log").exists()
    assert (tuning_dir / "logs" / "gpu_samples.csv").exists(), "no GPU samples recorded"


def test_analyze_validates(tuning_dir):
    cmd = [sys.executable, "-m", "O2GPU_autotuner.analyze", str(tuning_dir), "--finalists", "1",
           "--selection-rounds", "2", "--repeats", "2", "--warmup", "1", "--runs", "1"]
    result = subprocess.run(cmd, timeout=1800)
    assert result.returncode in (0, 1)   # 1 = significant slowdown, still a valid run
    for name in ("selection_samples.csv", "selection_summary.yaml", "optimized.h", "optimized.par", "default.par"):
        assert (tuning_dir / name).exists(), name
    # validated only when a step beats its defaults (2 tuning trials rarely do)
    assert (tuning_dir / "validation_summary.yaml").exists() or "No step beats its defaults" in \
        (tuning_dir / "logs" / "analyze.log").read_text()

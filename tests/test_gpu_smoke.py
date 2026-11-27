"""End-to-end smoke test on real hardware. Opt-in: runs only with `pytest -m gpu` and

    O2GPU_SMOKE_DATASET=<dataset>   dataset name passed to `ca -e`
    TUNER_WORKDIR=<dir>             directory containing the `ca` executable
    TUNER_ENV_SETUP=<snippet>       optional environment for ca/root (default: derived from the
                                    CMake cache of the build in TUNER_WORKDIR, or TUNER_O2_DIR)
                                    (run pytest from a clean shell, without sourcing prepare.sh)
    TUNER_PARAMETER_FILE=<header>   optional, defaults to the bundled header of the detected vendor

Runs a 2-trial tuning on 1 event and validates it with 2 interleaved rounds.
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
    assert (tuning_dir / "run_config.yaml").exists() and (tuning_dir / "logs" / "tune.log").exists()


def test_analyze_validates(tuning_dir):
    cmd = [sys.executable, "-m", "O2GPU_autotuner.analyze", str(tuning_dir), "--repeats", "2", "--warmup", "0"]
    result = subprocess.run(cmd, timeout=1800)
    assert result.returncode in (0, 1)   # 1 = significant slowdown, still a valid run
    for name in ("optimized.h", "optimized.par", "default.par", "validation_samples.csv", "validation_summary.yaml"):
        assert (tuning_dir / name).exists(), name

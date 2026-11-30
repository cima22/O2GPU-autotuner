import os
import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from O2GPU_autotuner import analyze
from O2GPU_autotuner.step_tuner import StepTuner
from conftest import FakeBackend

RANGE = {"block_size": {"type": "range", "min": 1, "max_value": "max_block_size", "step": 1}}
SPACES = {
    "tracklet": {"TrackletConstructor": RANGE, "TrackletSelector": RANGE, "PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL": {"type": "values", "values": [2, 4, 8]}},
    "merger": {"GMMergerCollect": RANGE},
}


def run_studies(workdir, n=6):  # trials must match run_config.yaml below
    """Create real Optuna studies the way o2gpu-tune does. Returns {step: flat params of best trial}."""
    be = FakeBackend()
    tuners = {s: StepTuner(s, space, be, str(workdir), startup=2) for s, space in SPACES.items()}
    best = {}
    for i in range(n):
        for name, t in tuners.items():
            t.ask()
            t.sample_params()
            value = 100.0 - i if name == "tracklet" else 50.0 + i   # tracklet best = last, merger best = first
            if (name == "tracklet" and i == n - 1) or (name == "merger" and i == 0):
                best[name] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in t.get_flat_params().items()}
            t.tell(value)
    return best


@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    """Real sqlite studies, built once per module (sqlite writes are slow on some filesystems)."""
    src = tmp_path_factory.mktemp("studies")
    return src, run_studies(src)


@pytest.fixture
def make_workdir(studies):
    def _make(tmp_path):
        src, best = studies
        workdir = tmp_path / "tuning"
        shutil.copytree(src, workdir)
        (workdir / "run_config.yaml").write_text(yaml.safe_dump({
            "output": str(workdir), "dataset": "ds", "nEvents": 2, "trials": 6, "startup": 2,
            "time_budget": "30m", "parameter_file": str(tmp_path / "hdr.h"), "backend": "nvidia",
            "workdir": str(tmp_path), "gpu": None,
        }))
        (tmp_path / "hdr.h").write_text("")
        return workdir, best
    return _make


# ---------------------------------------------------------------- best-config extraction

def test_extract_and_reshape_round_trip(tmp_path, make_workdir):
    workdir, best = make_workdir(tmp_path)
    params, attrs = analyze.extract_best_configs(str(workdir))
    reshaped = analyze.reshape_config(params, attrs)
    expected = {**best["tracklet"], **best["merger"]}
    assert reshaped == expected


def test_extract_skips_unreadable_db(tmp_path, capsys, make_workdir):
    workdir, _ = make_workdir(tmp_path)
    (workdir / "broken.db").write_text("not a database")
    params, attrs = analyze.extract_best_configs(str(workdir))
    assert "Failed reading broken.db" in capsys.readouterr().out
    assert "TrackletConstructor_block_size" in attrs and "GMMergerCollect_block_size" in attrs


def test_extract_without_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze.extract_best_configs(str(tmp_path))


def test_reshape_rejects_incomplete_kernel():
    with pytest.raises(RuntimeError, match="Incomplete kernel config"):
        analyze.reshape_config({}, {"K_block_size": 128})


def test_baseline_best_writes_the_exact_defaults(tmp_path, capsys):
    """When no trial beats the default configuration (trial 0), analyze writes the defaults, also those outside the
    search space (960, 8 asks for more blocks than fit; PAR 3 is not one of the values)."""
    be = FakeBackend("amd", 64)
    be.GPUlimits = {"max_threads_per_sm": 2560, "max_threads_per_block": 1024, "max_blocks_per_sm": 24}
    defaults = {"tracklet": {"TrackletConstructor": {"block_size": 960, "blocks_per_sm": 8}, "TrackletSelector": {"block_size": 192, "blocks_per_sm": 0},
                             "PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL": 3},
                "merger": {"GMMergerCollect": {"block_size": 1024, "blocks_per_sm": 1}}}
    for step, space in SPACES.items():
        t = StepTuner(step, space, be, str(tmp_path), startup=2)
        t.set_baseline(defaults[step])
        t.record_baseline(10.0)
        for i in range(3):
            t.ask()
            t.sample_params()
            t.tell(20.0 + i)
    params, attrs = analyze.extract_best_configs(str(tmp_path))
    out = capsys.readouterr().out
    assert out.count("the best trial is the default configuration") == 2 and "Overwriting" not in out
    assert analyze.reshape_config(params, attrs) == {**defaults["tracklet"], **defaults["merger"]}


# ---------------------------------------------------------------- interleaved measurement

def test_measurement_order_is_abba():
    assert analyze.measurement_order(4) == [("default", "optimized"), ("optimized", "default")] * 2


def test_measure_interleaved_order_and_samples():
    be = FakeBackend()
    dumps = {"default": "d.par", "optimized": "o.par"}
    be.wall_times = {"d.par": [[1.0], [10.0, 20.0], [12.0, 22.0]], "o.par": [[1.0], [8.0, 18.0], [9.0, 19.0]]}
    samples, rows = analyze.measure_interleaved(be, dumps, repeats=2, warmup=1)
    calls = [c[1] for c in be.calls if c[0] == "get_sync_wall_times"]
    assert calls == ["d.par", "o.par",            # warm-up (discarded)
                     "d.par", "o.par",            # round 1: A B
                     "o.par", "d.par"]            # round 2: B A
    # one sample per invocation = mean over the events it processed
    assert samples == {"default": [15.0, 17.0], "optimized": [13.0, 14.0]}
    assert [(r["round"], r["config"], r["n_values"]) for r in rows] == [
        (0, "default", 2), (0, "optimized", 2), (1, "optimized", 2), (1, "default", 2)]


def test_measure_interleaved_without_wall_time_fails():
    be = FakeBackend()
    be.wall_times = {"d.par": [[]]}
    with pytest.raises(RuntimeError, match="No 'Total Wall Time'"):
        analyze.measure_interleaved(be, {"default": "d.par", "optimized": "o.par"}, repeats=1, warmup=0)


# ---------------------------------------------------------------- end to end (fake backend)

def run_main(make_workdir, tmp_path, monkeypatch, default_ms, optimized_ms, argv=()):
    workdir, _ = make_workdir(tmp_path)
    be = FakeBackend()
    real = workdir.resolve()
    be.wall_times = {str(real / "default.par"): [[x] for x in default_ms],
                     str(real / "optimized.par"): [[x] for x in optimized_ms]}
    code = analyze.main([str(workdir), *argv], backend_factory=lambda out, **kwargs: be)
    return code, workdir, be


def test_main_reports_significant_improvement(make_workdir, tmp_path, monkeypatch, capsys):
    code, workdir, be = run_main(make_workdir, tmp_path, monkeypatch, [100, 101, 99, 100.5], [90, 91, 89.5, 90.5],
                                 ["--repeats", "4", "--warmup", "0"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Verdict: IMPROVEMENT" in out
    summary = yaml.safe_load((workdir / "validation_summary.yaml").read_text())
    assert summary["verdict"] == analyze.IMPROVEMENT and summary["n_default"] == summary["n_optimized"] == 4
    with open(workdir / "validation_samples.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and {r["config"] for r in rows} == {"default", "optimized"}
    assert (workdir / "optimized.h").exists() and (workdir / "optimized.par").exists() and (workdir / "default.par").exists()
    # the optimized dump is written from the best trials, the default one from an empty config
    assert be.calls[0] == ("update_param_file", {})
    assert "TrackletConstructor" in be.calls[1][1]


def test_main_significant_slowdown_exits_nonzero(make_workdir, tmp_path, monkeypatch, capsys):
    code, _, _ = run_main(make_workdir, tmp_path, monkeypatch, [90, 91, 90.5], [100, 101, 100.5], ["--repeats", "3", "--warmup", "0"])
    assert code == 1
    assert "Verdict: SLOWDOWN" in capsys.readouterr().out


def test_main_noise_is_no_difference(make_workdir, tmp_path, monkeypatch, capsys):
    code, _, _ = run_main(make_workdir, tmp_path, monkeypatch, [100, 104, 98], [99, 103.5, 97], ["--repeats", "3", "--warmup", "0"])
    assert code == 0
    assert "Verdict: NO SIGNIFICANT DIFFERENCE" in capsys.readouterr().out


def test_main_keeps_cwd(make_workdir, tmp_path, monkeypatch):
    before = tmp_path.cwd()
    run_main(make_workdir, tmp_path, monkeypatch, [100, 101], [90, 91], ["--repeats", "2", "--warmup", "0"])
    assert tmp_path.cwd() == before


@pytest.mark.parametrize("argv, expected", [([], (None, None)), (["--workdir", "{ca}", "--gpu", "3"], ("{ca}", 3))])
def test_main_uses_the_tuning_ca_dir_and_gpu(make_workdir, tmp_path, argv, expected):
    """o2gpu-analyze validates with the ca and GPU of the tuning (run_config.yaml), unless overridden."""
    workdir, _ = make_workdir(tmp_path)
    config = yaml.safe_load((workdir / "run_config.yaml").read_text())
    tuning_ca = tmp_path / "tuning_build"
    tuning_ca.mkdir()
    config.update(workdir=str(tuning_ca), gpu=5)
    (workdir / "run_config.yaml").write_text(yaml.safe_dump(config))
    other = tmp_path / "other_build"
    other.mkdir()
    received = {}

    def factory(out, backend, num_runs=None, env=None, ca_dir=None, gpu=None):
        received.update(ca_dir=ca_dir, gpu=gpu)
        return FakeBackend()

    analyze.main([str(workdir), "--repeats", "2", "--warmup", "0", *[a.format(ca=other) for a in argv]], backend_factory=factory)
    want_ca, want_gpu = expected
    assert received == {"ca_dir": str(other.resolve()) if want_ca else str(tuning_ca.resolve()),
                        "gpu": want_gpu if want_gpu is not None else 5}


def test_main_without_run_config(tmp_path, capsys):
    assert analyze.main([str(tmp_path)], backend_factory=None) == 1
    assert "No config found" in capsys.readouterr().out


def test_main_missing_directory(tmp_path):
    assert analyze.main([str(tmp_path / "nope")], backend_factory=None) == 1


@pytest.mark.parametrize("argv", [["d", "--repeats", "0"], ["d", "--warmup", "-1"], ["d", "--confidence", "1.5"], ["d", "--runs", "0"]])
def test_parse_args_validation(argv):
    with pytest.raises(SystemExit):
        analyze.parse_args(argv)


def test_parse_args_defaults():
    a = analyze.parse_args(["d"])
    assert (a.repeats, a.warmup, a.confidence, a.runs) == (5, 1, 0.95, 12)


@pytest.mark.parametrize("argv, expected", [([], 12), (["--runs", "3"], 3)])
def test_main_passes_runs_to_backend(make_workdir, tmp_path, monkeypatch, argv, expected):
    workdir, _ = make_workdir(tmp_path)
    received = {}

    def factory(out, backend, num_runs=None, env=None, **kwargs):
        received["num_runs"] = num_runs
        return FakeBackend()

    analyze.main([str(workdir), "--repeats", "2", "--warmup", "0", *argv], backend_factory=factory)
    assert received["num_runs"] == expected


# ---------------------------------------------------------------- environment for ca/root

def test_resolve_env_setup_precedence():
    assert analyze.resolve_env_setup("from-cli", {"env_setup": "from-run-config"}) == "from-cli"
    assert analyze.resolve_env_setup(None, {"env_setup": "from-run-config"}) == "from-run-config"
    # tuning inherited its environment: analyze must do the same, not derive one
    assert analyze.resolve_env_setup(None, {"env_setup": "none"}) == "none"
    assert analyze.resolve_env_setup(None, {"env_setup": None}) == "none"
    # run_config.yaml from before env_setup was recorded: automatic choice (None)
    assert analyze.resolve_env_setup(None, {}) is None


def test_main_passes_tuning_environment_to_backend(make_workdir, tmp_path, monkeypatch):
    workdir, _ = make_workdir(tmp_path)
    setup = tmp_path / "prepare.sh"
    setup.write_text("export O2GPU_TEST_FOO=bar\nexport PYTHONHOME=/broken\n")
    config = yaml.safe_load((workdir / "run_config.yaml").read_text())
    config["env_setup"] = f"source {setup}"
    (workdir / "run_config.yaml").write_text(yaml.safe_dump(config))
    received = {}

    def factory(out, backend, num_runs=None, env=None, **kwargs):
        received["env"] = env
        return FakeBackend()

    assert analyze.main([str(workdir), "--repeats", "2", "--warmup", "0"], backend_factory=factory) in (0, 1)
    assert received["env"]["O2GPU_TEST_FOO"] == "bar"
    assert received["env"]["PYTHONHOME"] == "/broken"   # children get the setup's environment unchanged
    assert os.environ.get("PYTHONHOME") != "/broken"    # the tuner's own does not


def test_main_failing_env_setup_stops_early(make_workdir, tmp_path, monkeypatch, capsys):
    workdir, _ = make_workdir(tmp_path)

    def factory(*args, **kwargs):
        raise AssertionError("backend must not be created when the environment setup fails")

    code = analyze.main([str(workdir), "--env-setup", "echo broken >&2; false"], backend_factory=factory)
    assert code == 1
    out = capsys.readouterr().out
    assert "Environment setup failed" in out and "broken" in out


# ---------------------------------------------------------------- deterministic check

def det_build(tmp_path):
    det = tmp_path / "det"
    (det / "events" / "ds").mkdir(parents=True)
    (det / "ca").write_text("")
    return det


class DetBackend(FakeBackend):
    """FakeBackend that also answers the deterministic runs with `tracks` per parameter dump."""
    def __init__(self, tracks):
        super().__init__()
        self.tracks, self.ca_dir, self.env, self.commands = tracks, None, None, []

    def _ca(self, *args):
        return ["ca", *args]

    def _events_options(self, dataset):
        return ["-e", dataset]

    def _rtc_cache_options(self):
        return []

    def _run_and_log(self, cmd, global_log_path, run_log_path=None, timeout=None, env=None, cwd=None):
        self.commands.append(cmd)
        dump = os.path.basename(cmd[cmd.index("--RTCTECHloadLaunchBoundsFromFile") + 1])
        Path(run_log_path).write_text("GPU Deterministic Reconstruction is enabled\nProcessing Event 0\n"
                                      f"Output Tracks (GPU): {self.tracks[dump]} - Clusters: 1 / 2\nDebug hash: h\n")


@pytest.mark.parametrize("optimized_tracks, code, verdict", [(296602, 0, "identical"), (364662, 1, "different")])
def test_deterministic_only(make_workdir, tmp_path, capsys, optimized_tracks, code, verdict):
    workdir, _ = make_workdir(tmp_path)
    det = det_build(tmp_path)
    main_be = FakeBackend()
    det_be = DetBackend({"deterministic_default.par": 296602, "deterministic_optimized.par": optimized_tracks})

    def factory(out, ca_dir=None, **kwargs):
        if ca_dir == str(det):
            det_be.ca_dir = ca_dir
            return det_be
        return main_be

    assert analyze.main([str(workdir), "--deterministic-only", "--deterministic-workdir", str(det)],
                        backend_factory=factory) == code
    assert not [c for c in main_be.calls if c[0] == "get_sync_wall_times"]      # no timing validation
    assert len(det_be.commands) == 3
    summary = yaml.safe_load((workdir / "deterministic_summary.yaml").read_text())
    assert summary["verdict"] == verdict and summary["build"] == str(det)
    assert (workdir / "logs" / "deterministic_default_repeat.log").exists()


def test_deterministic_only_needs_a_build(make_workdir, tmp_path):
    workdir, _ = make_workdir(tmp_path)
    with pytest.raises(SystemExit):
        analyze.parse_args([str(workdir), "--deterministic-only"])


def test_deterministic_build_without_ca(make_workdir, tmp_path, capsys):
    workdir, _ = make_workdir(tmp_path)
    assert analyze.main([str(workdir), "--deterministic-only", "--deterministic-workdir", str(tmp_path / "none")],
                        backend_factory=lambda out, **kwargs: FakeBackend()) == 1
    assert "No ca in the deterministic build" in capsys.readouterr().out

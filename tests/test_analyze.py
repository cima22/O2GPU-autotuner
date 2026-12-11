import csv
import os
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import FakeBackend

from O2GPU_autotuner import analyze
from O2GPU_autotuner.step_tuner import StepTuner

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
            # distinct configurations: a repeated one would be told the mean of its runs
            kernel = "TrackletConstructor" if name == "tracklet" else "GMMergerCollect"
            t.study.enqueue_trial({f"{kernel}_block_size": 32 * (i + 1)})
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
            "workdir": str(tmp_path), "gpu": None, "env_setup": "none", "tune_spaces": str(tmp_path / "spaces"),
        }))
        (tmp_path / "hdr.h").write_text("")
        return workdir, best
    return _make


# ---------------------------------------------------------------- best-config extraction

def steps_of(workdir):
    return analyze.load_steps(str(workdir), "")


def test_load_steps_best_configurations(tmp_path, make_workdir):
    workdir, best = make_workdir(tmp_path)
    steps = steps_of(workdir)
    assert [s.name for s in steps] == ["merger", "tracklet"]
    assert analyze.merged(s.ranked[0][0] for s in steps) == {**best["tracklet"], **best["merger"]}
    tracklet = steps[1]
    assert tracklet.kernels == ["krnl_GPUTPCTrackletConstructor", "krnl_GPUTPCTrackletSelector"]
    assert [round(mean) for _, mean, _ in tracklet.ranked] == sorted(round(mean) for _, mean, _ in tracklet.ranked)


def test_load_steps_skips_unreadable_db(tmp_path, capsys, make_workdir):
    workdir, _ = make_workdir(tmp_path)
    (workdir / "broken.db").write_text("not a database")
    assert [s.name for s in steps_of(workdir)] == ["merger", "tracklet"]
    assert "Failed reading broken.db" in capsys.readouterr().out


def test_load_steps_without_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        steps_of(tmp_path)


def tuned_study(tmp_path, values, space=None, baseline=None):
    """A study of one kernel K: each value of `values` is (block size, step time); `baseline` the default's time."""
    t = StepTuner("step", space or {"K": {"block_size": {"type": "values", "values": [64, 128, 256]}}}, FakeBackend(),
                  str(tmp_path), startup=50, storage=None)
    if baseline is not None:
        t.set_baseline({"K": {"block_size": 512, "blocks_per_sm": 0}})
        t.record_baseline(baseline)
    for block_size, value in values:
        t.study.enqueue_trial({"K_block_size": block_size, "K_blocks_per_sm_fraction": 0.0})
        t.ask()
        t.sample_params()
        t.tell(value)
    return t.study


def test_ranking_uses_the_mean_of_all_runs_and_leaves_out_the_defaults(tmp_path):
    """A configuration lucky once (64: 90) ranks below one that is good in every run (128: 95, 95, 96): the mean of
    64's three runs is 100. The defaults (50) are not a finalist: the validation compares with them."""
    study = tuned_study(tmp_path, [(64, 90), (128, 95), (64, 105), (128, 95), (64, 105), (128, 96), (256, 99)],
                        baseline=50)
    ranked = analyze.ranked_configs(study)
    assert [(cfg["K"]["block_size"], round(mean, 3), n) for cfg, mean, n in ranked] == \
        [(128, 95.333, 3), (256, 99.0, 1), (64, 100.0, 3)]


# ---------------------------------------------------------------- selection

def two_steps():
    a = [({"A": {"block_size": bs, "blocks_per_sm": 0}}, 10.0 + i, 1) for i, bs in enumerate((64, 128, 192))]
    b = [({"B": {"block_size": 256, "blocks_per_sm": 0}}, 20.0, 1)]
    return [analyze.StepResult("a", ["krnl_GPUTPCA"], a), analyze.StepResult("b", ["krnl_GPUTPCB"], b)]


def test_selection_candidates_combine_the_ith_best_of_every_step():
    candidates = analyze.selection_candidates(two_steps(), 2)
    assert list(candidates) == ["finalist1", "finalist2"]      # no defaults: the validation compares with them
    assert candidates["finalist2"][0] == {"A": {"block_size": 128, "blocks_per_sm": 0},
                                          "B": {"block_size": 256, "blocks_per_sm": 0}}   # b has one: repeated
    assert candidates["finalist1"][1]["b"] == candidates["finalist2"][1]["b"]
    assert list(analyze.selection_candidates(two_steps(), 5)) == ["finalist1", "finalist2", "finalist3"]


def test_measure_candidates_rotates_the_order_and_pools_equal_configurations(tmp_path):
    be = FakeBackend()
    steps = two_steps()
    candidates = analyze.selection_candidates(steps, 3)
    be.busy = lambda dump, kernels: {"finalist1": 10.0, "finalist2": 11.0, "finalist3": 12.0}[
        os.path.basename(dump)[len("selection_"):-len(".par")]] + (100 if kernels == ["krnl_GPUTPCB"] else 0)
    samples, rows = analyze.measure_candidates(be, steps, candidates, "hdr.h", str(tmp_path), rounds=3, warmup=1)
    compiled = [os.path.basename(c[1]) for c in be.calls if c[0] == "rtc"]
    assert compiled == ["selection_finalist1.par", "selection_finalist2.par", "selection_finalist3.par"]
    runs = [os.path.basename(c[1]) for c in be.calls if c[0] == "profile_benchmark"]
    assert runs == ["selection_finalist1.par", "selection_finalist2.par", "selection_finalist3.par",    # warm-up
                    "selection_finalist2.par", "selection_finalist3.par", "selection_finalist1.par",
                    "selection_finalist3.par", "selection_finalist1.par", "selection_finalist2.par",
                    "selection_finalist1.par", "selection_finalist2.par", "selection_finalist3.par"]
    key = {label: keys for label, (_, keys) in candidates.items()}
    assert samples["a"] == {key[f]["a"]: [v] * 3 for f, v in (("finalist1", 10.0), ("finalist2", 11.0), ("finalist3", 12.0))}
    assert list(samples["b"]) == [key["finalist1"]["b"]]      # b has one configuration: all finalists share it
    assert sorted(samples["b"][key["finalist1"]["b"]]) == [110.0] * 3 + [111.0] * 3 + [112.0] * 3
    assert len(rows) == 3 * 3 * 2 and {r["candidate"] for r in rows} == {"finalist1", "finalist2", "finalist3"}


def test_a_candidate_that_does_not_compile_is_left_out(tmp_path):
    be = FakeBackend()
    be.rtc_plan = [None, RuntimeError("RTC failed"), None]       # finalist2 fails
    steps = two_steps()
    samples, _ = analyze.measure_candidates(be, steps, analyze.selection_candidates(steps, 3), "hdr.h", str(tmp_path),
                                            rounds=2, warmup=0)
    runs = {os.path.basename(c[1]) for c in be.calls if c[0] == "profile_benchmark"}
    assert runs == {"selection_finalist1.par", "selection_finalist3.par"} and len(samples["a"]) == 2


def test_main_fails_when_no_run_is_measured(make_workdir, tmp_path, capsys):
    workdir, _ = make_workdir(tmp_path)
    be = FakeBackend()
    be.bench_fail = True
    assert analyze.main([str(workdir), "--finalists", "2"], backend_factory=lambda out, **kwargs: be) == 1
    assert "No run of the selection gave a measurement" in capsys.readouterr().out


def test_choose_takes_the_fastest_finalist_and_keeps_the_defaults_of_a_step_not_measured():
    steps = two_steps()
    key_a = {analyze.config_key(cfg): cfg for cfg, _, _ in steps[0].ranked}
    k64, k128 = list(key_a)[:2]
    chosen = analyze.choose(steps, {"a": {k64: [11.0, 11.2], k128: [10.5, 10.7]}, "b": {}})
    assert chosen["a"] == (key_a[k128], [10.6, 11.1])     # 64 ranked first in the tuning, 128 is faster here
    assert chosen["b"] == (None, [])
    out = analyze.format_selection(chosen)
    assert "10.600  11.100" in out and "not measured" in out


def test_main_selects_and_validates(make_workdir, tmp_path, capsys):
    """End to end: finalist 1 is the fastest for the tracklet, finalist 2 (its second best in the tuning) for the merger."""
    workdir, best = make_workdir(tmp_path)
    merger_second = steps_of(workdir)[0].ranked[1][0]
    be = FakeBackend()
    run = {str((workdir / "work" / f"selection_finalist{i}.par").resolve()): i for i in (1, 2)}
    noise = iter([0.1, -0.1, 0.05, -0.05, 0.0] * 100)
    be.busy = lambda dump, kernels: (5.0 if (run[dump] == 1) == ("krnl_GPUTPCTrackletConstructor" in kernels)
                                     else 10.0) + next(noise)
    code = analyze.main([str(workdir), "--finalists", "2", "--selection-rounds", "4", "--repeats", "2"],
                        backend_factory=lambda out, **kwargs: be)
    assert code == 0
    out = capsys.readouterr().out
    assert "SELECTION" in out and "Verdict:" in out
    summary = yaml.safe_load((workdir / "selection_summary.yaml").read_text())
    assert summary["tracklet"]["config"] == best["tracklet"] and summary["merger"]["config"] == merger_second
    assert summary["merger"]["choice"] == "tuned" and len(summary["merger"]["finalist_means_ms"]) == 2
    optimized = [c[1] for c in be.calls if c[0] == "update_param_file"][-1]
    assert optimized == {**best["tracklet"], **merger_second}
    with open(workdir / "selection_samples.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4 * 2 * 2      # rounds x candidates x steps


def test_main_with_one_finalist_takes_the_best_means_without_selection_runs(make_workdir, tmp_path):
    workdir, best = make_workdir(tmp_path)
    be = FakeBackend()
    analyze.main([str(workdir), "--finalists", "1", "--repeats", "2"], backend_factory=lambda out, **kwargs: be)
    assert not [c for c in be.calls if c[0] == "profile_benchmark"]
    assert [c[1] for c in be.calls if c[0] == "update_param_file"][-1] == {**best["tracklet"], **best["merger"]}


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
    code = analyze.main([str(workdir), "--finalists", "0", *argv], backend_factory=lambda out, **kwargs: be)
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
    # with --finalists 0 the optimized dump is written from the best trials, the default one from an empty config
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

    def factory(out, backend, num_runs=None, env=None, ca_dir=None, gpu=None, **kwargs):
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


@pytest.mark.parametrize("argv", [["d", "--repeats", "0"], ["d", "--warmup", "-1"], ["d", "--confidence", "1.5"], ["d", "--runs", "0"],
                                  ["d", "--finalists", "-1"], ["d", "--selection-rounds", "0"]])
def test_parse_args_validation(argv):
    with pytest.raises(SystemExit):
        analyze.parse_args(argv)


def test_parse_args_defaults():
    a = analyze.parse_args(["d"])
    assert (a.repeats, a.warmup, a.confidence, a.runs, a.finalists, a.selection_rounds) == (5, 1, 0.95, None, 3, 5)


@pytest.mark.parametrize("argv, recorded, expected", [([], None, 1), ([], 4, 4), (["--runs", "3"], 4, 3)])
def test_main_passes_runs_to_backend(make_workdir, tmp_path, monkeypatch, argv, recorded, expected):
    """The runs of the tuning (1 in an older run_config.yaml), unless --runs is given."""
    workdir, _ = make_workdir(tmp_path)
    if recorded:
        config = yaml.safe_load((workdir / "run_config.yaml").read_text())
        (workdir / "run_config.yaml").write_text(yaml.safe_dump({**config, "runs": recorded}))
    received = {}

    def factory(out, backend, num_runs=None, env=None, **kwargs):
        received["num_runs"] = num_runs
        return FakeBackend()

    analyze.main([str(workdir), "--repeats", "2", "--warmup", "0", *argv], backend_factory=factory)
    assert received["num_runs"] == expected


# ---------------------------------------------------------------- environment for ca/root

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

    def run_ca(self, dump, *options, log_path, timeout, global_log=None):
        self.commands.append([dump, *options])
        dump = os.path.basename(dump)
        Path(log_path).write_text("GPU Deterministic Reconstruction is enabled\nProcessing Event 0\n"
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


def test_deterministic_only_checks_the_configuration_of_the_earlier_selection(make_workdir, tmp_path):
    workdir, best = make_workdir(tmp_path)
    (workdir / "selection_summary.yaml").write_text(yaml.safe_dump({
        "merger": {"choice": "defaults", "config": None, "comparison": None},
        "tracklet": {"choice": "tuned", "config": best["tracklet"], "comparison": None}}))
    det = det_build(tmp_path)
    main_be = FakeBackend()
    det_be = DetBackend({"deterministic_default.par": 1, "deterministic_optimized.par": 1})

    def factory(out, ca_dir=None, **kwargs):
        return det_be if ca_dir == str(det) else main_be

    assert analyze.main([str(workdir), "--deterministic-only", "--deterministic-workdir", str(det)],
                        backend_factory=factory) == 0
    written = [c[1] for c in main_be.calls + det_be.calls if c[0] == "update_param_file"]
    assert written[1] == written[-1] == best["tracklet"]       # optimized.par and the deterministic dump: no merger


def test_deterministic_only_needs_a_build(make_workdir, tmp_path):
    workdir, _ = make_workdir(tmp_path)
    with pytest.raises(SystemExit):
        analyze.parse_args([str(workdir), "--deterministic-only"])


def test_deterministic_build_without_ca(make_workdir, tmp_path, capsys):
    workdir, _ = make_workdir(tmp_path)
    assert analyze.main([str(workdir), "--deterministic-only", "--deterministic-workdir", str(tmp_path / "none")],
                        backend_factory=lambda out, **kwargs: FakeBackend()) == 1
    assert "No ca in the deterministic build" in capsys.readouterr().out

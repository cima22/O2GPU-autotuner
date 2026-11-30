"""Deterministic check of o2gpu-analyze: defaults twice, tuned parameters once, results compared exactly."""
import pytest

from O2GPU_autotuner import deterministic as det

HEAD = ("GPU Deterministic Reconstruction is enabled\nStarting HIP RTC Compilation\n"
        "Using random seed 226069972\n")


def output(tracks=(296602, 300369), hash_="abc", seed=1):
    lines = [HEAD.replace("226069972", str(seed))]
    for i, t in enumerate(tracks):
        lines += [f"Processing Event {i}", "Event has 37998435 TPC Clusters, 0 TRD Tracklets",
                  f"Output Tracks (GPU): {t} - Clusters: 20464350 / 37998435 (attached / total)",
                  f"Total Wall Time:   {17069310 + seed} us"]
    lines += [f"Total: 61808655 clusters, {sum(tracks)} tracks", f"Debug hash: {hash_}"]
    return "\n".join(lines) + "\n"


def lines_of(**outputs):
    return {run: det.result_lines(text) for run, text in outputs.items()}


def test_result_lines_skip_times_and_seeds():
    assert det.result_lines(output(seed=1)) == det.result_lines(output(seed=2))
    assert "Debug hash: abc" in det.result_lines(output())


def test_identical():
    result = det.compare(lines_of(default=output(), default_repeat=output(seed=2), optimized=output(seed=3)))
    assert result.verdict == det.IDENTICAL and result.differences == []


def test_tuned_parameters_change_the_tracks():
    result = det.compare(lines_of(default=output(), default_repeat=output(), optimized=output((364662, 300369), "xyz")))
    assert result.verdict == det.DIFFERENT
    assert ("Output Tracks (GPU): 296602 - Clusters: 20464350 / 37998435 (attached / total)",
            "Output Tracks (GPU): 364662 - Clusters: 20464350 / 37998435 (attached / total)") in result.differences
    assert "VERDICT: DIFFERENT" in det.format_report(result, "/det").upper()


def test_only_the_dump_differs():
    result = det.compare(lines_of(default=output(), default_repeat=output(), optimized=output(hash_="xyz")))
    assert result.verdict == det.DIFFERENT and result.differences == [("Debug hash: abc", "Debug hash: xyz")]


def test_defaults_disagreeing_with_themselves_is_inconclusive():
    result = det.compare(lines_of(default=output(), default_repeat=output((296603, 300369)), optimized=output()))
    assert result.verdict == det.NOT_DETERMINISTIC and result.compared_with == det.REPEAT_RUN


def test_missing_tracks_line_is_an_error():
    with pytest.raises(ValueError, match="optimized"):
        det.compare(lines_of(default=output(), default_repeat=output(), optimized="crashed\n"))


@pytest.mark.parametrize("text, match", [
    ("WARNING, deterministicGPUReconstruction needs GPUCA_DETERMINISTIC_MODE for being fully deterministic", "not compiled"),
    ("Invalid argument: --PROCdebugDumpFinal\n", "deterministic-counts-only"),
    ("Starting HIP RTC Compilation\n", "did not report"),
])
def test_mode_problems(text, match):
    with pytest.raises(ValueError, match=match):
        det.check_mode(text, "/det")


class FakeDetBackend:
    """Writes a canned ca output per run instead of running ca; records the commands."""
    def __init__(self, outputs, ca_dir="/det"):
        self.outputs, self.ca_dir, self.env, self.commands = list(outputs), ca_dir, None, []
        self.num_events, self.dataset = 2, "reference"

    def _ca(self, *args):
        return ["ca", *args]

    def _events_options(self, dataset):
        return ["-e", dataset, "-n", str(self.num_events)]

    def _rtc_cache_options(self):
        return []

    def _run_and_log(self, cmd, global_log_path, run_log_path=None, timeout=None, env=None, cwd=None):
        self.commands.append(cmd)
        with open(run_log_path, "w") as f:
            f.write(self.outputs.pop(0))


def test_run_checks_runs_defaults_twice_then_the_tuned_parameters(tmp_path):
    backend = FakeDetBackend([output(), output(), output()])
    lines = det.run_checks(backend, {"default": "d.par", "optimized": "o.par"}, str(tmp_path))
    assert list(lines) == [det.DEFAULT_RUN, det.REPEAT_RUN, det.OPTIMIZED_RUN]
    dumps = [c[c.index("--RTCTECHloadLaunchBoundsFromFile") + 1] for c in backend.commands]
    assert dumps == ["d.par", "d.par", "o.par"]
    assert all("--PROCdeterministicGPUReconstruction" in c and "--PROCdebugDumpChecksum" in c for c in backend.commands)
    assert (tmp_path / "deterministic_optimized.log").exists()


def test_counts_only_leaves_out_the_dump_options(tmp_path):
    backend = FakeDetBackend([output()] * 3)
    det.run_checks(backend, {"default": "d.par", "optimized": "o.par"}, str(tmp_path), counts_only=True)
    assert not any("--PROCdebugDumpFinal" in c for c in backend.commands)


def test_build_without_deterministic_mode_stops_after_the_first_run(tmp_path):
    backend = FakeDetBackend(["WARNING, deterministicGPUReconstruction needs GPUCA_DETERMINISTIC_MODE\n"] * 3)
    with pytest.raises(ValueError, match="not compiled"):
        det.run_checks(backend, {"default": "d.par", "optimized": "o.par"}, str(tmp_path))
    assert len(backend.commands) == 1


def test_crash_is_reported_as_a_crash(tmp_path):
    crash = "Warning in <UnknownClass::SetDisplay>\n *** Break *** illegal instruction\n#0 0x0 in wait4 ()\n"
    with pytest.raises(RuntimeError, match="crashed: illegal instruction.*-march=native"):
        det.check_mode(crash, "/det")
    backend = FakeDetBackend([crash])
    with pytest.raises(RuntimeError, match="illegal instruction"):
        det.run_checks(backend, {"default": "d.par", "optimized": "o.par"}, str(tmp_path))

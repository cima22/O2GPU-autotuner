"""The automatic step finder (o2gpu-steps): units from the header, grouping by real overlap, threshold, names,
generated tune spaces."""

import optuna
import pytest
import yaml
from conftest import FIXTURES, FakeBackend, event_rows, make_trace

from O2GPU_autotuner import base_header as bh
from O2GPU_autotuner import config, tune
from O2GPU_autotuner import spaces as tune_spaces
from O2GPU_autotuner import step_finder as sf
from O2GPU_autotuner.benchmark_backend.parsing import split_events
from O2GPU_autotuner.step_tuner import StepTuner

MS = 1_000_000
HEADER = """#define GPUCA_WARP_SIZE 64
#define GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE 512
#define GPUCA_LB_GPUTPCA 256
#define GPUCA_LB_GPUTPCB 128, 2
#define GPUCA_LB_GPUTPCC 256
#define GPUCA_LB_GPUTPCD 256
#define GPUCA_LB_GPUTPCE 256
#define GPUCA_LB_GPUTPCK_x 256
#define GPUCA_LB_GPUTPCK_y 256
#define GPUCA_LB_GPUTPCK_a 256
#define GPUCA_LB_GPUTPCK_b 256
#define GPUCA_LB_GPUTPCK_c 256
#define GPUCA_LB_GPUTPCK_d 256
#define GPUCA_LB_GPUTPCScanUp GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE
#define GPUCA_LB_GPUTPCNoise 512
#define GPUCA_LB_GPUTPCNoise_update GPUCA_LB_GPUTPCNoise
#define GPUCA_LB_GPUTPCZSLink GPUCA_WARP_SIZE
#define GPUCA_LB_GPUTPCCompressionGatherKernels_multiBlock GPUCA_LB_COMPRESSION_GATHER
#define GPUCA_LB_COMPRESSION_GATHER 1024
"""
UNITS, UNTUNABLE = sf.kernel_units(HEADER)


def events_of(*events):
    """events: lists of (short kernel name, start ms, end ms), one list per event -> step-finder events."""
    rows = []
    for i, kernels in enumerate(events):
        rows += event_rows(i * 10**9, kernels)
    return sf.collect_events(split_events(make_trace(rows)), UNITS)


def steps_by_name(result):
    return {s.name: s for s in result.steps}


# ---------------------------------------------------------------- units

def test_units_follow_the_links_of_the_header():
    assert UNITS["krnl_GPUTPCA"] == "A"
    assert UNITS["krnl_GPUTPCScanUp"] == "PAR_CF_SCAN_WORKGROUP_SIZE"
    assert UNITS["krnl_GPUTPCNoise_update"] == UNITS["krnl_GPUTPCNoise"] == "Noise"


def test_kernels_ending_at_other_macros_are_not_units():
    assert UNTUNABLE["krnl_GPUTPCZSLink"] == "GPUCA_WARP_SIZE"
    assert UNTUNABLE["krnl_GPUTPCCompressionGatherKernels_multiBlock"] == "GPUCA_LB_COMPRESSION_GATHER"
    assert "krnl_GPUTPCZSLink" not in UNITS


def test_link_cycle_does_not_hang():
    units, untunable = sf.kernel_units("#define GPUCA_LB_GPUTPCA GPUCA_LB_GPUTPCB\n#define GPUCA_LB_GPUTPCB GPUCA_LB_GPUTPCA\n")
    assert set(units) | set(untunable) == {"krnl_GPUTPCA", "krnl_GPUTPCB"}


def test_unit_class():
    assert sf.unit_class("GMMergerHitWeights_compute") == "GMMergerHitWeights"
    assert sf.unit_class("CFClusterizer") == "CFClusterizer"
    assert sf.unit_class("PAR_CF_SCAN_WORKGROUP_SIZE") == "PAR_CF_SCAN_WORKGROUP_SIZE"


# ---------------------------------------------------------------- overlap

@pytest.mark.parametrize("b, joined", [
    ((5, 15), True),          # half of b runs with a
    ((10, 20), False),        # back to back
    ((9.95, 20), False),      # 0.05 ms of 10 ms: below 1 % of the shorter
    ((9.8, 10.1), True),      # 0.2 of 0.3 ms: most of the shorter one
])
def test_overlapping_pairs(b, joined):
    launches = [(0, 10 * MS, "A"), (int(b[0] * MS), int(b[1] * MS), "B")]
    assert (sf.overlapping_pairs(launches) == {("A", "B")}) == joined


def test_back_to_back_kernels_do_not_pair():
    # Seen in a real trace: a 4.5 us kernel and the next one on its queue share 0.1 us, more than 1 % of 4.5 us.
    launches = [(0, 4500, "A"), (4400, 3_400_000, "B")]
    assert sf.overlapping_pairs(launches) == set()
    assert sf.overlapping_pairs(launches, min_shared_us=0) == {("A", "B")}


def test_launches_of_the_same_unit_do_not_pair():
    assert sf.overlapping_pairs([(0, 10, "A"), (2, 8, "A")]) == set()


# ---------------------------------------------------------------- grouping, timing, threshold

def test_concurrent_units_share_a_step_serial_units_do_not():
    # A and B run at the same time, C overlaps B only (joined through B), D and E run after them, one after the other.
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 20), ("C", 18, 30), ("D", 30, 60), ("E", 60, 100)]))
    groups = sorted(sorted(s.units) for s in result.steps)
    assert groups == [["A", "B", "C"], ["D"], ["E"]]


def test_step_time_is_the_busy_time_of_its_kernels():
    # A runs twice around E: its window (0..30 ms) would count E, its busy time does not.
    result = sf.find_steps(events_of([("A", 0, 10), ("E", 10, 20), ("A", 20, 30), ("B", 5, 8)]))
    a = next(s for s in result.steps if "A" in s.units)
    assert a.units == {"A": 20.0, "B": 3.0} and a.busy_ms == 20.0
    assert result.event_busy_ms == pytest.approx(31.0)   # all kernels, incl. the delimiter (31..32 ms)


def test_busy_time_is_averaged_over_events():
    result = sf.find_steps(events_of([("A", 0, 10), ("D", 10, 20)], [("A", 0, 30), ("D", 30, 40)]))
    assert steps_by_name(result)["A"].busy_ms == 20.0 and result.n_events == 2


def test_threshold_drops_small_steps():
    # event busy time: 100 + 0.5 + 2 ms, + 1 ms of the delimiter = 103.5 ms; 1 % = 1.035 ms
    result = sf.find_steps(events_of([("A", 0, 100), ("D", 100, 100.5), ("E", 101, 103)]), threshold=0.01)
    kept = {s.name: s.kept for s in result.steps}
    assert kept == {"A": True, "D": False, "E": True}


def test_overlap_in_few_events_is_reported():
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15)], [("A", 0, 10), ("B", 10, 20)], [("A", 0, 10), ("B", 10, 20)]))
    assert len(result.steps) == 1
    assert any("1 of 3 events" in n for n in result.notes)


def test_overlap_in_few_events_is_not_reported_when_others_join_the_step_anyway():
    # B and C overlap in every event; A overlaps B in every event and C in the first one only.
    events = events_of([("A", 0, 14), ("B", 5, 15), ("C", 12, 20)], [("A", 0, 10), ("B", 5, 15), ("C", 12, 20)],
                       [("A", 0, 10), ("B", 5, 15), ("C", 12, 20)])
    result = sf.find_steps(events)
    assert len(result.steps) == 1 and not any("fewer than half" in n for n in result.notes)


def test_events_without_units_are_ignored():
    views = split_events(make_trace(event_rows(0, [("A", 0, 10)]) + [("krnl_GPUTPCZSLink", 10**10, 10**10 + 5 * MS)]))
    assert len(views) == 2 and len(sf.collect_events(views, UNITS)) == 1


def test_kernels_that_are_not_units_are_listed():
    result = sf.find_steps(events_of([("A", 0, 10), ("ZSLink", 10, 14)]))
    assert result.other_ms["krnl_GPUTPCZSLink"] == 4.0


# ---------------------------------------------------------------- names

def test_names():
    anchors = {"tracklet": "C", "clusterizer": "A"}
    assert sf.step_name({"A", "B"}, anchors) == "clusterizer"
    assert sf.step_name({"B", "C", "A"}, anchors) == "tracklet"           # first anchor in the file wins
    assert sf.step_name({"D"}, anchors) == "D"                            # one unit: its name
    assert sf.step_name({"K_x", "K_y"}, anchors) == "K"                   # variants of one class
    assert sf.step_name({"E", "D", "K_x"}, anchors) == "D_plus2"          # fallback


def test_name_collision_gets_a_suffix():
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15), ("D", 20, 30), ("E", 25, 35)]),
                           anchors={"x": "A", "y": "D"})
    assert {s.name for s in result.steps} == {"x", "y"}
    result = sf.find_steps(events_of([("K_x", 0, 10), ("K_x", 5, 15), ("K_y", 20, 30), ("K_y", 25, 35)]))
    assert {s.name for s in result.steps} == {"K_x", "K_y"}


def test_the_busier_step_gets_the_name():
    # Two steps of class K; the small one comes first in the trace.
    result = sf.find_steps(events_of([("K_c", 0, 0.01), ("K_d", 0.005, 0.02), ("K_a", 1, 11), ("K_b", 6, 16)]))
    names = {s.name: sorted(s.units) for s in result.steps}
    assert names == {"K": ["K_a", "K_b"], "K_2": ["K_c", "K_d"]}


def test_two_anchors_in_one_step_are_reported():
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15)]), anchors={"x": "A", "y": "B"})
    assert [s.name for s in result.steps] == ["x"] and any("x, y anchors" in n for n in result.notes)


# ---------------------------------------------------------------- PAR attachments

def test_par_is_added_to_the_step_of_its_kernel():
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15), ("D", 20, 20.01)]),
                           par_units={"PAR_P": "B", "PAR_Q": "D", "PAR_R": "Missing"})
    by_unit = {u: s for s in result.steps for u in s.units}
    assert by_unit["A"].pars == ["PAR_P"] and by_unit["D"].pars == []
    assert any("PAR_Q" in n and "dropped" in n for n in result.notes)
    assert any("PAR_R" in n and "not in the trace" in n for n in result.notes)



def test_forbidden_par_is_not_attached():
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15)]), par_units={"PAR_P": "B"},
                           forbidden={"PAR_P": "why"})
    assert all(s.pars == [] for s in result.steps)
    assert any("PAR_P" in n and "must not be tuned" in n for n in result.notes)


def test_forbidden_unit_is_left_out_of_the_space_and_an_empty_step_is_not_written(tmp_path):
    result = sf.find_steps(events_of([("A", 0, 10), ("C", 5, 15), ("E", 20, 30)]))
    forbidden = {"C": "why", "E": "why"}
    written = sf.write_steps(str(tmp_path), result, {}, ["trace"], 0.01, 0.01, forbidden=forbidden)
    spaces = {name: yaml.safe_load(open(path)) for name, path in written.items()}
    assert list(spaces) == ["A_plus1"] and list(spaces["A_plus1"]) == ["A"]
    assert any("Step E has nothing to tune" in n for n in result.notes)



def test_kernels_without_a_template_entry_are_listed(tmp_path):
    # A kernel with constraints (e.g. a fixed block size) needs a template entry: show which ones have none.
    result = sf.find_steps(events_of([("A", 0, 10), ("C", 5, 15), ("E", 20, 30)]))
    templates = {"A": {"block_size": {"type": "values", "values": [64, 128]}}}
    sf.write_steps(str(tmp_path), result, templates, ["trace"], 0.01, 0.01)
    notes = [n for n in result.notes if "default block-size range" in n]
    assert notes == ["Step A_plus1: no template entry for C, so the default block-size range is used. Add an entry "
                     "to a template tune space if a kernel needs constraints.",
                     "Step E: no template entry for E, so the default block-size range is used. Add an entry "
                     "to a template tune space if a kernel needs constraints."]


# ---------------------------------------------------------------- tune spaces

TEMPLATES = {"A": {"block_size": {"type": "values", "values": [64, 128]}}, "PAR_P": {"type": "values", "values": [0, 1]}}


def test_step_space_uses_templates_and_defaults():
    step = sf.Step("x", {"A": 1.0, "B": 1.0, "PAR_CF_SCAN_WORKGROUP_SIZE": 1.0}, 2.0, 0.5, True, pars=["PAR_P"])
    notes = []
    space = sf.step_space(step, TEMPLATES, notes)
    assert space == {"A": TEMPLATES["A"], "B": sf.DEFAULT_ENTRY, "PAR_P": TEMPLATES["PAR_P"]}
    assert space["B"] is not sf.DEFAULT_ENTRY
    assert any("PAR_CF_SCAN_WORKGROUP_SIZE" in n for n in notes)


def test_bundled_templates_cover_the_tuned_entries():
    templates, notes = sf.load_templates(config.DEFAULT_TUNE_SPACE_DIR)
    assert notes == []
    assert templates["CFDecodeZSDenseLink"]["block_size"]["type"] == "single"   # requires one warp: kept fixed
    assert "PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL" in templates


def write(tmp_path, result, previous=None, templates=TEMPLATES):
    return sf.write_steps(str(tmp_path / "spaces"), result, templates, ["trace.csv"], 0.01, 0.01, previous)


def test_write_steps(tmp_path):
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15), ("D", 20, 40), ("E", 40, 40.01)]), anchors={"pair": "A"})
    written = write(tmp_path, result)
    assert sorted(written) == ["D", "pair"]
    text = open(written["D"]).read()
    assert text.startswith("# Generated by o2gpu-steps") and "&id" not in text
    report = yaml.safe_load(open(tmp_path / "spaces" / sf.REPORT_FILE))
    assert [(s["name"], s["kept"]) for s in report["steps"]] == [("D", True), ("pair", True), ("E", False)]
    assert report["steps"][1]["overlaps"] == [["A", "B", 1]]
    assert tune_spaces.discover_steps(str(tmp_path / "spaces")) == ["D", "pair"]   # the report is not a step


def test_rewriting_replaces_the_previous_steps(tmp_path):
    out = str(tmp_path / "spaces")
    write(tmp_path, sf.find_steps(events_of([("A", 0, 10), ("D", 20, 40)])))
    previous = sf.check_output_dir(out)
    result = sf.find_steps(events_of([("A", 0, 10), ("D", 5, 40)]))       # now A and D overlap
    write(tmp_path, result, previous)
    assert tune_spaces.discover_steps(out) == ["A_plus1"]
    assert sf.membership_changes(previous, result.steps) == [
        "step A is no longer generated", "new step A_plus1", "step D is no longer generated"]


def test_membership_change_of_a_named_step(tmp_path):
    previous = {"steps": [{"name": "x", "kept": True, "units": {"A": 1}, "pars": []}]}
    result = sf.find_steps(events_of([("A", 0, 10), ("B", 5, 15)]), anchors={"x": "A"})
    assert sf.membership_changes(previous, result.steps) == ["step x changed: added B"]


def test_output_dir_with_hand_written_spaces_is_refused(tmp_path):
    (tmp_path / "tracklet.yaml").write_text("A: {}\n")
    with pytest.raises(ValueError, match="not written by o2gpu-steps"):
        sf.check_output_dir(str(tmp_path))


# ---------------------------------------------------------------- command line, real traces

def fixture_header(tmp_path):
    defines, _ = bh.waves_to_min_blocks(bh.parse_printed_defines((FIXTURES / "amd" / "ca_print_launch_bounds.txt").read_text()))
    text, _ = bh.build_header(defines, bh.merge_links(bh.csv_links(FIXTURES / "GPUParameters_excerpt.csv"), bh.load_groups()))
    path = tmp_path / "baseParams.h"
    path.write_text(text)
    return path


def test_main_on_a_real_amd_trace(tmp_path, capsys):
    header = fixture_header(tmp_path)
    out = tmp_path / "spaces"
    assert sf.main(["--trace", str(FIXTURES / "amd" / "times_raw_3events.csv"), "--parameter-file", str(header),
                    "--spaces-out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "3 events" in printed and "o2gpu-tune --tune-spaces" in printed
    steps = tune_spaces.discover_steps(str(out))
    spaces = tune_spaces.load_spaces(str(out), steps)
    assert "tracklet" in steps and "TrackletConstructor" in spaces["tracklet"]
    assert "PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL" in spaces["tracklet"]
    # what o2gpu-tune checks before tuning
    text = header.read_text()
    assert bh.missing_names(text, spaces) == []
    assert all(bh.default_config(text, spaces[s])[1] == [] for s in steps)
    timed = [k for s in steps for k in bh.step_kernels(text, spaces[s])]
    assert len(timed) == len(set(timed)), "a kernel is timed by two steps"


def test_main_with_trace_needs_the_header(tmp_path, capsys):
    assert sf.main(["--trace", str(FIXTURES / "amd" / "times_raw_3events.csv"), "--spaces-out", str(tmp_path)]) == 1
    assert "--parameter-file" in capsys.readouterr().out


def test_main_rejects_unknown_trace_format(tmp_path, capsys):
    trace = tmp_path / "trace.pftrace"
    trace.write_bytes(b"")
    assert sf.main(["--trace", str(trace), "--parameter-file", str(fixture_header(tmp_path)),
                    "--spaces-out", str(tmp_path / "spaces")]) == 1
    assert "Unknown trace format" in capsys.readouterr().out


# ---------------------------------------------------------------- the tuner refuses a study of another tune space

def test_study_of_another_tune_space_is_refused(tmp_path):
    space = {"A": {"block_size": {"type": "values", "values": [64, 128]}}}
    tuner = StepTuner("x", space, FakeBackend(), str(tmp_path), startup=1)
    assert tuner.study.user_attrs["tune_space"] == space
    StepTuner("x", space, FakeBackend(), str(tmp_path), startup=1)        # same space: continued
    with pytest.raises(ValueError, match="another tune space.*differing entries: B"):
        StepTuner("x", dict(space, B=space["A"]), FakeBackend(), str(tmp_path), startup=1)


def test_study_without_recorded_space_is_continued(tmp_path):
    study = optuna.create_study(study_name="x", storage=f"sqlite:///{tmp_path}/x.db")
    study.add_trial(optuna.trial.create_trial(params={}, distributions={}, value=1.0))
    tuner = StepTuner("x", {"A": {}}, FakeBackend(), str(tmp_path), startup=1)
    assert "tune_space" not in tuner.study.user_attrs and len(tuner.study.trials) == 1


# ---------------------------------------------------------------- automatic steps in o2gpu-tune

def test_tune_space_choice(tmp_path, monkeypatch):
    assert tune.tune_space_choice(None) == (tune.AUTO, None)                      # the default
    assert tune.tune_space_choice("bundled")[1].endswith("tune_spaces")
    assert tune.tune_space_choice(str(tmp_path)) == ("dir", str(tmp_path))
    monkeypatch.setenv("TUNE_SPACE_DIR", str(tmp_path))
    assert tune.tune_space_choice(None) == ("dir", str(tmp_path))
    with pytest.raises(ValueError, match="not found"):
        tune.tune_space_choice(str(tmp_path / "missing"))


def test_tune_finds_the_steps_once_per_output(tmp_path, monkeypatch, capsys):
    header = fixture_header(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    calls = []

    def profile(backend, parameter_file):
        calls.append(parameter_file)
        trace = output / "times_raw.csv"
        trace.write_text((FIXTURES / "amd" / "times_raw_3events.csv").read_text())
        return split_events(sf.read_trace(str(trace))), str(trace)

    monkeypatch.setattr(sf, "profile_views", profile)
    spaces, seconds = tune.auto_tune_spaces(None, str(header), header.read_text(), str(output), 0.01)
    assert spaces == str(output / "tune_spaces") and seconds is not None and len(calls) == 1
    steps = tune_spaces.discover_steps(spaces)
    assert "tracklet" in steps and "GMMergerFollowLoopers" in steps
    assert not (output / "times_raw.csv").exists() and (output / "tune_spaces" / "defaults_times_raw.csv").exists()
    # continued run: the same steps, no profiling
    assert tune.auto_tune_spaces(None, str(header), header.read_text(), str(output), 0.01) == (spaces, None)
    assert len(calls) == 1 and tune_spaces.discover_steps(spaces) == steps


def test_automatic_steps_refuse_an_output_tuned_with_other_spaces(tmp_path):
    (tmp_path / "tracklet.db").write_text("")
    with pytest.raises(ValueError, match="other tune spaces"):
        tune.auto_tune_spaces(None, "unused.h", "", str(tmp_path), 0.01)

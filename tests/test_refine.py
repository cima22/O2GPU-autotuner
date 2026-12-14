import ast
from pathlib import Path

import yaml
from conftest import FakeBackend
from test_analyze import make_workdir, studies  # noqa: F401  (fixtures)

from O2GPU_autotuner import analyze, refine, traces

ENTRIES = "ABCDE"
HEADER = "#define GPUCA_PAR_COMP_GATHER_MODE 3\n#define GPUCA_PAR_RTC_STACK_SIZE 0\n"


def bounds(block_size, blocks=0):
    return {"block_size": block_size, "blocks_per_sm": blocks}


def dumped(dump):
    """The configuration FakeBackend wrote into a dump."""
    return dict(ast.literal_eval(Path(dump).read_text()))


def big_step(cfg, space=None):
    return analyze.StepResult("big", {f"krnl_GPUTPC{e}": e for e in ENTRIES}, [(cfg, 1.0, 1)], space)


def test_moved_stays_within_the_limits_and_keeps_the_min_blocks_a_minimum():
    be = FakeBackend()
    assert refine.moved(bounds(64, 4), 32, be) == bounds(96, 4)
    assert refine.moved(bounds(512, 4), 32, be) == bounds(544, 3)       # 544 * 4 > 2048 threads per SM
    assert refine.moved(bounds(960, 8), 32, be) == bounds(992, 8)       # did not fit before either: unchanged
    assert refine.moved(bounds(32), -32, be) is None and refine.moved(bounds(1024), 32, be) is None


def test_targets_are_the_main_kernels_of_large_steps():
    be = FakeBackend()
    cfg = {**{e: bounds(128) for e in ENTRIES}, "PAR_X": 1}
    be.busy = lambda dump, kernels: sum({"krnl_GPUTPCA": 6.0, "krnl_GPUTPCB": 3.0}.get(k, 0.5) for k in kernels)
    small = analyze.StepResult("small", {"krnl_GPUTPCA": "A"}, [({"A": cfg["A"]}, 1.0, 1)])
    assert refine.targets(be, [big_step(cfg), small], cfg) == {"big": ["A", "B"]}     # 6/10.5 and 3/10.5
    fixed = {"A": {"block_size": {"type": "single"}}}
    assert refine.targets(be, [big_step(cfg, fixed)], cfg) == {"big": ["B"]}
    assert refine.targets(be, [big_step(cfg)], {}) == {}                             # step kept its defaults


def test_block_size_hill_climb(tmp_path):
    """A is fastest at 320: from 192 it moves up twice, then 384 is slower and it stops."""
    be = FakeBackend()
    cfg = {e: bounds(192) for e in ENTRIES}

    def busy(dump, kernels):
        c = dumped(dump)
        return sum(10 + abs(c["A"]["block_size"] - 320) / 64 if k == "krnl_GPUTPCA" else 1.0 for k in kernels)
    be.busy, be.warp_size = busy, 64
    result, rows, decisions = refine.refine_block_sizes(be, [big_step(cfg)], cfg, "hdr.h", str(tmp_path), rounds=2,
                                                        warmup=0, confidence=0.95)
    assert result == {**cfg, "A": bounds(320)}
    assert [(d["to"]["block_size"], d["verdict"]) for d in decisions] == [
        (256, analyze.IMPROVEMENT), (128, analyze.SLOWDOWN), (320, analyze.IMPROVEMENT), (384, analyze.SLOWDOWN)]
    assert {r["iteration"] for r in rows} == {1, 2, 3}


def test_runtime_takes_only_significant_changes(tmp_path):
    be = FakeBackend()
    be.scratch = 13584                                      # stack sizes 0, 14336, 28672, 57344
    be.wall = lambda dump, options: 100.0 - 5 * ("2" in options[:2]) - ("28672" in options)
    changes, rows, summary = refine.refine_runtime(be, {}, HEADER, "hdr.h", str(tmp_path), rounds=3, warmup=1,
                                                   confidence=0.95)
    assert changes == {refine.GATHER: 2, refine.STACK: 28672}
    stack_runs = [c[2] for c in be.calls if c[0] == "get_wall_times" and refine.STACK_OPTION in c[2]]
    assert stack_runs and all(o[:2] == [refine.GATHER_OPTION, "2"] for o in stack_runs)   # with the chosen mode
    assert sorted(summary[refine.STACK]) == [14336, 28672, 57344]
    be.calls.clear()
    be.wall = lambda dump, options: 100.0
    assert refine.refine_runtime(be, {}, HEADER, "hdr.h", str(tmp_path), 3, 0, 0.95)[0] == {}


def test_max_scratch_bytes(tmp_path):
    trace = tmp_path / "times_raw.csv"
    trace.write_text("Kind,Kernel_Name,Scratch_Size\nKERNEL_DISPATCH,krnl_GPUTPCA,656\n"
                     "KERNEL_DISPATCH,krnl_GPUTPCB,13584\nKERNEL_DISPATCH,rocprim_sort,20000\n")
    assert traces.max_scratch_bytes(str(trace)) == 13584
    trace.write_text("Kind,Kernel_Name\nKERNEL_DISPATCH,krnl_GPUTPCA\n")
    assert traces.max_scratch_bytes(str(trace)) == 0


def test_main_refines_and_writes_the_changes(make_workdir, tmp_path, capsys):  # noqa: F811
    workdir, best = make_workdir(tmp_path)
    (tmp_path / "hdr.h").write_text(HEADER)
    be = FakeBackend()
    be.wall = lambda dump, options: 90.0 if options == [refine.GATHER_OPTION, "2"] else 100.0
    assert analyze.main([str(workdir), "--finalists", "1", "--refine", "--refine-rounds", "2", "--repeats", "2"],
                        backend_factory=lambda out, **kwargs: be) == 0
    assert "REFINEMENT" in capsys.readouterr().out
    assert yaml.safe_load((workdir / "refine_summary.yaml").read_text())["changes"] == {refine.GATHER: 2}
    optimized = [c[1] for c in be.calls if c[0] == "update_param_file"][-1]
    assert optimized == {**best["tracklet"], **best["merger"], refine.GATHER: 2}

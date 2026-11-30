# O2GPU-autotuner
Automated tool to tune O2 GPU kernels - limited to TPC kernels.
## Installation
Requires Python >= 3.9. Install from a shell where the O2/ALICE environment is **not** loaded (see [Environment for `ca`](#environment-for-ca)):
```bash
git clone https://github.com/cima22/O2GPU-autotuner.git
cd O2GPU-autotuner
python3 -m pip install --user -e .
```
## Quickstart
From a clean shell (without the O2 environment loaded), point the tuner to the directory containing `ca` and start tuning. The tuner finds and loads the environment `ca` needs by itself (see [Environment for `ca`](#environment-for-ca)):
```bash
export TUNER_WORKDIR=~/alice/standalone
o2gpu-tune --dataset tpc_data_dump --output tuning_result_dir --time-budget 2h30m
```
Analyze the results with
```bash
o2gpu-analyze tuning_result_dir
```
## Detailed guide
The tuner assumes that the repository has been cloned into the parent directory of the `standalone` directory that contains the `ca` executable. To personalize the execution, there are some environment variables that can be modified:
- `TUNER_WORKDIR` to set the directory of the standalone build: `ca`, `events/`, `include/GPU` and `share/GPU`. The tuner never writes there, and never changes its own working directory: `ca` and `root` run with this directory as their current directory.
- `TUNER_PARAMETER_FILE` to set the parameter header file which will be used as base for the tuning, or `bundled` for the header bundled for the detected GPU vendor (`O2GPU_autotuner/defaults/defaultParamsAMD.h` or `defaultParamsNVIDIA.h`). On an AMD GPU, a header without `GPUCA_PAR_AMD_EUS_PER_CU` (i.e. an NVIDIA one) is rejected, because `ca` aborts with it. By default the base header is generated, see [Base parameters](#base-parameters).
- `TUNER_DATASET` to set the tpc data dump to be used during tuning: the name of a directory in `$TUNER_WORKDIR/events/`. There is no default: the tuner stops right away, listing the available datasets, if none is given or it does not exist.
- `TUNER_ENV_SETUP` to set the shell command that loads the environment of `ca`, or `none` (see below).
- `TUNER_O2_DIR` to set the O2 checkout whose `prepare.sh` loads the environment of `ca` (see below).
- `TUNER_GPU` to set the GPU device index used by `ca` (`--gpuDevice`) and by the device queries (default: `ca`'s automatic choice).
- `TUNE_SPACE_DIR` to set the steps to tune: `auto` (the default) finds them from a profiling run of `ca`, `bundled` uses the hand-written ones of `O2GPU_autotuner/tune_spaces`, anything else is a directory of tune spaces (see [Tune spaces](#tune-spaces)).
- `OUTPUT_DIR` to set the output directory (default: `./tuning_results`).

Each setting is resolved when a command starts: command-line option, else environment variable, else default (`O2GPU_autotuner/config.py`).

### Environment for `ca`
`ca`, `root`, the profilers and `hipcc`/`nvcc` need the O2 standalone environment, loaded with `GPU/GPUTracking/Standalone/cmake/prepare.sh` from the O2 checkout. That script also sets `PYTHONHOME`/`PYTHONPATH` for ALICE's own Python, which breaks any other Python started in the same shell, including this tool. Therefore, **do not source it in the shell where you run the tuner**: the tuner loads it by itself.

At startup the tuner runs a setup command once in a separate bash shell and records the resulting environment, including the `PYTHONHOME`/`PYTHONPATH` that ALICE's own `python3` needs. That copy is passed to every program the tuner starts, and the tuner's own interpreter never uses it. The setup command is chosen as follows (the first that applies):
1. `--env-setup` or `TUNER_ENV_SETUP`: any shell command, used as is. It runs in its own shell, so `cd` and `source` behave as in a terminal. The value `none` disables loading.
   ```bash
   export TUNER_ENV_SETUP='cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh'
   ```
2. `TUNER_O2_DIR`: the O2 checkout, e.g. `export TUNER_O2_DIR=~/alice/O2`. The tuner sources `$TUNER_O2_DIR/GPU/GPUTracking/Standalone/cmake/prepare.sh` from the parent directory of the checkout (`~/alice`), which must contain `sw/`: `prepare.sh` sources `sw/<arch>/...` relative to the current directory.
3. Automatic: the O2 checkout is read from the CMake cache of the standalone build of `ca` (`$TUNER_WORKDIR/build/CMakeCache.txt` or `$TUNER_WORKDIR/CMakeCache.txt`, entry `GPUTrackingStandalone_SOURCE_DIR`), then as in 2. If the derived paths do not exist, a warning is printed and step 4 applies.
4. Nothing: programs inherit the tuner's environment, as in older versions.

The tuner prints which setup it used. If the setup fails, the tuner stops immediately with its error output. `o2gpu-tune` saves the setup in `run_config.yaml`, and `o2gpu-analyze` reuses exactly that one (also `none`); `--env-setup` overrides it.

To run `ca` by hand without polluting your shell, use a subshell:
```bash
( cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh && cd - >/dev/null && ./ca ... )
```

### Tuning
`o2gpu-tune` can accept the following arguments, which override the enviroment variables:
- `--output` to set the output directory.
- `--dataset` to set the tpc data dump.
- `--nEvents` to set the number of events to be used in the dataset.
- `--trials` to set the number of trials to use. Will override the trials computed by the time budget request.
- `--startup` to set the number of startup iterations to use. Will override the startup iterations computed by the time budget request.
- `--time-budget` to set the desired duration of the tuning. Can be set like: minutes (30m), hours (1h), hours and minutes (2h30m), or hh:mm (1:30).
- `--backend` to force a backend: `auto`, `nvidia`, `amd`.
- `--parameter-file` to set the parameter header used as the base of the tuning, or `bundled` (default: `$TUNER_PARAMETER_FILE`, else generated from `ca`, see [Base parameters](#base-parameters)).
- `--env-setup` to set the command that loads the environment of `ca` (default: `$TUNER_ENV_SETUP`).
- `--workdir` to set the directory of the standalone build (default: `$TUNER_WORKDIR`).
- `--gpu` to set the GPU device index (default: `$TUNER_GPU`).
- `--tune-spaces` to set the steps to tune: `auto`, `bundled` or a directory (default: `$TUNE_SPACE_DIR`, else `auto`).
- `--step-threshold` with automatic steps, to drop the steps below this fraction of the GPU busy time (default 0.01).

#### Files of a run
A run writes only to its output directory. Its logs are in `<output>/logs/`:
- `tune.log`: the tuner's own log (iterations, RTC failures, timing summaries);
- `rtc.log`: the output of the latest RTC compile, from which failing kernels are read; `rtc_history.log`: every compile;
- `benchmark_backend.log`: the output of every `ca` run; `last_run.log`: the latest one;
- `ca_launch_bounds.log`: the defaults printed by `ca` for the base header.

Its scratch files are in `<output>/work/`: the header of the current trial, the binary parameter dump `ca` loads (`parameters.out`) and the RTC cache (`rtccache/`, emptied when a run starts). The device queries compile their small programs in a private temporary directory.

#### O2 bugs of the build
`o2gpu-tune` and `o2gpu-analyze` check the code of the `ca` build for known O2 bugs that make some launch bounds give wrong results, and print an alarm if they find one. They read the RTC source embedded in `libGPUTrackingHIP.so` / `libGPUTrackingCUDA.so` of the build (what `ca` really runs), else the O2 checkout. Known bugs (`o2_checks.py`):
- MergerResolve shared memory: in older O2, `GPUResolveSharedMemory` (used by `GMMergerResolve_step4`) is sized by the thread count of `GMMergerResolve_step3`. A trial with more threads in step4 than in step3 writes past it and finds a different number of tracks, in a time that looks much faster. Update O2 and rebuild `ca` before tuning.

#### Several runs at once
Runs can share a build and a node; give each its own output directory and GPU, e.g. on a node with 8 GPUs:
```bash
for g in 0 1 2 3; do
  nohup o2gpu-tune --dataset reference_20kHz --gpu $g --output tuning_gpu$g --time-budget 8h > tuning_gpu$g.log 2>&1 &
done
```


### Base parameters
By default the tuning starts from the defaults of your `ca` build on your GPU, so it always matches your O2 checkout and `o2gpu-analyze` compares against what `ca` really uses:

1. `ca --RTCTECHprintLaunchBounds 2` prints its launch bounds and `GPUCA_PAR_*` values and exits, without compiling. The output is kept in `<output>/logs/ca_launch_bounds.log`.
2. The printed values are already resolved, so the links between parameters are restored from `GPU/GPUTracking/Definitions/Parameters/GPUParameters.csv` of the O2 checkout (found like the environment: `TUNER_O2_DIR` or the CMake cache), e.g. the StreamCompaction kernels follow `GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE`. Kernels the tuner should tune together can be linked in `O2GPU_autotuner/tune_spaces/_kernel_groups.yaml` (currently none: the three `GMMergerTrackFit` variants `_def`, `_rebuild` and `_retry` have their own launch bounds in O2 and are tuned independently). A kernel is linked only if its default equals the target's, so the header still reproduces `ca`'s defaults exactly.
3. The result is `<output>/baseParams.h`, recorded in `run_config.yaml`.

Each step is timed on the kernels whose launch bounds it sets, matched by exact name: the kernel of each tune-space entry, and every kernel whose `#define` links to an entry in the base header, e.g. the StreamCompaction kernels for `PAR_CF_SCAN_WORKGROUP_SIZE`, or both NoiseSuppression kernels for `CFNoiseSuppression`. `o2gpu-tune` prints the list of each step when it starts. The same list attributes an RTC failure to its step. A step's time in an event is the busy time of these kernels: the time at least one of them runs (the length of the union of their intervals). Kernels running at the same time count once, and kernels of other steps running between them don't count, so a step's time depends only on its own parameters, even though all steps change in every iteration.

A study continued in an existing `--output` must have been made with the same tune space: each study records its tune space, and `o2gpu-tune` stops if a step's space has changed (e.g. a step regenerated by `o2gpu-steps` with other kernels). Studies from before this check are continued unchecked.

Before the first trial, the tuner benchmarks the base header as it is and adds it to every study as trial 0. A step's best trial is therefore never worse than its default. If no trial beats the default, `o2gpu-analyze` says so and keeps that step's defaults. Some defaults are outside the search space: on the MI50, `NeighboursFinder 960, 8` asks for 8 blocks of 960 threads per CU, but at most 2 fit. On AMD, such a request means more waves per EU than the hardware has, and `hipcc` ignores it (`failed to meet occupancy target`): `960, 8` compiles exactly like `960`. For the sampler, trial 0 therefore holds 0 blocks per CU (no minimum) for those kernels, and otherwise the closest values it can produce; its user attributes hold the exact defaults, which `o2gpu-analyze` writes. If the defaults fail to compile or run, the tuning goes on without trial 0. With a time budget, trial 0 counts as one of the iterations; `--trials N` runs N trials after it.

Before tuning, every entry of the tune spaces is checked against the base header (also a header given with `--parameter-file`). An entry without a `#define` would be silently ignored, so the tuner stops and suggests the current names, e.g. when O2 renames or splits a kernel.

### Analyzing
`o2gpu-analyze` extracts the best configuration of every step, writes a header with the optimised parameters (`optimized.h`) and the `.par` dumps (`optimized.par`, `default.par`), and then validates the result against the defaults, using the dataset and number of events of the tuning run.

Validation runs `ca` alternately with the default and optimised parameters (ABBA order, so drift affects both equally). Each run gives one sample: the mean wall time of the events it processed. The two configurations are compared with Welch's t-test, and the verdict is only `IMPROVEMENT` (or `SLOWDOWN`) if the confidence interval of the gain excludes zero.
- `--repeats` measurement rounds per configuration (default 5; at least 2 for a confidence interval).
- `--warmup` discarded warm-up rounds (default 1).
- `--confidence` confidence level of the interval (default 0.95).
- `--env-setup` command that loads the environment of `ca` (default: the one saved by `o2gpu-tune` in `run_config.yaml`, else `$TUNER_ENV_SETUP`).
- `--workdir` / `--gpu` the standalone build and the GPU to validate with (default: those of the tuning, saved in `run_config.yaml`).

Every round recompiles the kernels (RTC), so each round costs a compilation plus a run per configuration.
Raw samples are saved to `validation_samples.csv` and the statistics to `validation_summary.yaml`. The exit code is 1 on a significant slowdown or an error.

Example output (illustrative numbers):
```
========== TIMING RESULTS ==========
[DEFAULT]   mean = 4735.640 ms | std = 4.258 ms | n = 5
[OPTIMIZED] mean = 4396.780 ms | std = 4.258 ms | n = 5

Gain        = 338.860 ms  (95% CI: [332.650, 345.070] ms)
Improvement = 7.16%  (95% CI: [7.02, 7.29] %)
Speedup     = 1.077x
p-value     = 1.78e-14  (Welch's t-test, df = 8.0)

Verdict: IMPROVEMENT
====================================
```

#### Deterministic check
Launch bounds must not change the results. A normal build varies slightly from run to run, so a difference can't be told from noise; a build in deterministic mode gives identical results every time, so any difference between the defaults and the tuned parameters is a bug, in O2 or in the parameters. With `--deterministic-workdir <build>` (or `$TUNER_DETERMINISTIC_WORKDIR`), `o2gpu-analyze` also runs the `ca` of a standalone build compiled with `set(GPUCA_DETERMINISTIC_MODE GPU)`, with `--PROCdeterministicGPUReconstruction 1`:
1. the defaults twice: they must agree, otherwise the deterministic mode is not effective and the verdict is `NOT DETERMINISTIC`;
2. the tuned parameters once, compared with the defaults.

It compares the per-event cluster and track counts and the hash of `ca`'s full output dump (`--PROCdebugDumpFinal 1 --PROCdebugDumpChecksum 1`); the verdict is `IDENTICAL` or `DIFFERENT`, with the differing lines. Both parameter sets are dumped with the deterministic build's headers, using the dataset and number of events of the tuning, and that build needs the dataset in its `events/`. The outputs are in `<output>/logs/deterministic_*.log` and the result in `deterministic_summary.yaml`. The exit code is 1 unless the verdict is `IDENTICAL`.
- `--deterministic-only` skips the timing validation.
- `--deterministic-counts-only` compares only the counts, for an O2 without `--PROCdebugDumpFinal`.

### Tune spaces
The tuners optimises multiple ensemble of kernels (steps) at the same time. For a correct optimisation, these steps must be independent, i.e. they must not run at the same time on the GPU. The kernels within the same step can run concurrently. By default `o2gpu-tune` finds the steps itself (see [Finding the steps automatically](#finding-the-steps-automatically)). To give them instead, create a directory containing one `yaml` file for each step and pass it with `--tune-spaces` (or export `TUNE_SPACE_DIR`). The hand-written steps of `O2GPU_autotuner/tune_spaces` are used with `--tune-spaces bundled`. \
The `block_size` parameter can be of two types:
- `type: values`: it expects also the field `values` that specifies the admissible values. Only multiples of warp size will be accepted. \
  Example where `CompressionKernels_step0attached` will be tested with these values for `block size` (on AMD GPUs, only multiples of 64 will be evaluated):
  ```
  CompressionKernels_step0attached:
    block_size:
      type: values
      values: [32, 64, 96, 128, 160, 192]
  ```
- `type: range`: it expects three variables:
  - `min`: the minimum multiple of the warpsize
  - `max_value`: the maximum value block size can have
  - `step`: step (in multiples of warp size) of the range \
  Example where `GMMergerFollowLoopers` will be evaluated with `block size` in a range from 32 to 256 for Nvidia, and from 64 to 256 for AMD GPUs (with step of 32 and 64, respectively):
  ```
  GMMergerFollowLoopers:
    block_size:
      type: range
      min: 1
      max_value: 256
      step: 1
  ```

#### Parameters that are never tuned
`O2GPU_autotuner/do_not_tune.yaml` lists parameters the tuner must never change, each with its reason. Currently: `PAR_TPC_MERGER_REBUILD_CONSTRAINED_ROW_MEMORY` (selects another algorithm and memory layout for the track rebuild), `PAR_AMD_EUS_PER_CU` (describes the hardware), `PAR_DEDX_STORAGE_TYPE` and `PAR_MERGER_INTERPOLATION_ERROR_TYPE` (numeric precision, which changes the physics by design). `o2gpu-tune` refuses a tune space holding one of them, `o2gpu-steps` leaves them out of the spaces it writes, and the header rewrite refuses to change them, so they always keep the defaults of `ca`.

### Finding the steps automatically
By default (`--tune-spaces auto`) `o2gpu-tune` derives the steps from a kernel trace of `ca`, so they follow O2 when kernels are added, split or rescheduled. Before the first trial it profiles `ca` once with the defaults of the base header, writes the steps to `<output>/tune_spaces` (with that trace, `defaults_times_raw.csv`) and uses the time of that run to estimate the number of trials. A continued run reuses `<output>/tune_spaces`, so it tunes the same steps; delete it to find them again. An output already tuned with other tune spaces is refused. `o2gpu-steps` does the same on its own, to look at the steps before tuning or to try other settings:
```bash
o2gpu-steps --dataset tpc_data_dump --output steps_run    # profiles ca once with its defaults, like o2gpu-tune
o2gpu-tune --tune-spaces steps_run/tune_spaces --dataset tpc_data_dump --output tuning_result_dir
```
1. **Units.** Each kernel in the trace is mapped to the macro of the base header that sets its launch bounds, through the links (the StreamCompaction kernels to `PAR_CF_SCAN_WORKGROUP_SIZE`, both NoiseSuppression kernels to `CFNoiseSuppression`). That macro is the unit the tuner can change. Kernels ending at another macro (`GPUCA_WARP_SIZE`, `GPUCA_LB_COMPRESSION_GATHER`) or without one (rocprim, runtime copies and memsets) are listed but not tuned.
2. **Steps.** Two units are in the same step when their kernels run at the same time: two launches overlap for more than `--min-overlap` (default 1 %) of the shorter one and for more than `--min-shared-us` (default 1 µs), in any event. The absolute minimum keeps apart kernels that run one after the other, whose timestamps can overlap by a fraction of a microsecond. Such kernels share the GPU, so the time of one depends on the launch bounds of the other. The steps are the connected components of these overlaps. Units that never run at the same time get separate steps: all steps are tuned in the same iterations, so this costs no extra compilation or `ca` run. A step that would split without the overlaps seen in fewer than half of the events is reported, with those overlaps. Steps are named from the busiest down, so a small step never takes the name of a bigger one.
3. **Threshold.** A step whose busy time is below `--threshold` (default 0.01) of the busy time of all kernels of an event is dropped: its units keep their defaults.
4. **Names.** A step containing an anchor of `tune_spaces/_step_names.yaml` gets its name (`clusterizer` for `CFClusterizer`, `tracklet` for `TrackletConstructor`). A step of one unit is named after it (`GMMergerTrackFit_def`), variants of one kernel class after the class (`GMMergerHitWeights`), anything else `<first unit>_plus<N>`.
5. **Entries.** Each unit gets its entry from the tune spaces of `--templates` (default: the bundled ones), e.g. `CFDecodeZSDenseLink` stays at one warp; a kernel without one gets the full block-size range, and a note lists those kernels per step (a kernel with constraints, e.g. a fixed block size, needs an entry in the hand-written spaces). `PAR` parameters that change a kernel's code are added to the step of that kernel as listed in `tune_spaces/_par_kernels.yaml` (the trace cannot show them).

The tune spaces go to `<output>/tune_spaces` (or `--spaces-out`), each with a comment listing its units and busy time, plus the report `_steps.yaml` with every step, the dropped ones, the overlaps and the kernels that are not units. Running it again replaces the generated files and prints how the steps changed; it refuses a directory with tune spaces it did not write. With `--trace times_raw.csv --parameter-file <run>/baseParams.h` it uses an existing trace of the tuner's profiling (rocprofv3/rocprofv2 CSV or nsys JSON lines) instead of running `ca`.

## Testing
The unit tests need no GPU, `ca`, ROOT or profiler: they run on static fixtures and fake backends. Run them from a clean shell, without the O2 environment loaded.

Install the package with the test dependencies once (needs pip >= 21.3):
```bash
cd O2GPU-autotuner
python3 -m pip install --user -e ".[dev]"
```
Run the tests from the repository root (the `TUNER_*`, `TUNE_SPACE_DIR` and `OUTPUT_DIR` variables of your shell are ignored by the unit tests):
```bash
python3 -m pytest                          # whole unit suite (~20 s)
python3 -m pytest -v                       # one line per test
python3 -m pytest tests/test_analyze.py    # a single file
python3 -m pytest -k orchestrator          # tests whose name matches
python3 -m pytest -x --lf                  # rerun only the last failures, stop at the first
```
A successful run ends with `N passed, 8 deselected`; the **deselected** tests are the GPU tests below.

The code is checked with [Ruff](https://docs.astral.sh/ruff/), a linter (configured in `pyproject.toml`: syntax errors, unused or undefined names, import order). `ruff check .` lists the problems, `ruff check --fix .` fixes the simple ones.

#### Continuous integration
`.github/workflows/tests.yml` runs `ruff check .` and the unit tests on GitHub at every push and pull request, with Python 3.12 (that of epn035). The result is shown as a check mark (or a cross) next to the commit and in the pull request; the logs are in the **Actions** tab of the repository. The GPU tests do not run there.

| Test file | Covers |
|---|---|
| `test_tune_cli.py` | time-budget parsing, number of trials and startup trials |
| `test_param_header.py` | rewriting launch bounds and `PAR_` macros in the parameter headers |
| `test_trace_parsing.py` | nsys / rocprof trace parsing (every trace in `tests/fixtures` is checked) |
| `test_step_timing.py` | splitting traces into events, step busy times, exact kernel matching (also of kernels set through links) |
| `test_logs.py` | detection of kernels failing RTC, wall-time parsing, `ca`/`root` commands (run in the build directory, on the selected GPU, writing only to the run's own folder) |
| `test_step_tuner.py` | sampling of block sizes / blocks per SM, block-size cap, pruning, resuming studies, the default configuration as trial 0 |
| `test_orchestrator.py` | every failure path of a tuning iteration and of the trial-0 baseline |
| `test_analyze.py` | best-config extraction, interleaved validation, `o2gpu-analyze` end to end |
| `test_comparison.py` | Welch's t-test wiring, verdicts, confidence-interval coverage |
| `test_base_header.py` | base header generated from `ca`'s printout: parsing, links from `GPUParameters.csv` and `_kernel_groups.yaml`, tune spaces checked against it |
| `test_environment.py` | environment of `ca`: capture, `TUNER_ENV_SETUP` / `TUNER_O2_DIR` / CMake-cache derivation, use for child processes; GPU vendor detection and device queries |
| `test_step_finder.py` | automatic step finder: units from the header links, grouping by real overlap, busy time, threshold, names, `PAR` attachments, generated tune spaces (also from a real AMD trace), refusal of a study made with another tune space |
| `test_deterministic.py` | deterministic check: result lines, verdicts, mode detection, the three runs |
| `test_do_not_tune.py` | parameters never tuned: refused in tune spaces and in the header rewrite |
| `test_o2_checks.py` | alarm about known O2 bugs of the `ca` build, read from its GPU library, else from the O2 checkout |
| `test_config.py` | settings: option, else environment variable, else default, resolved when a command starts; `run_config.yaml` |

The fixtures in `tests/fixtures` are real AMD traces and logs and synthetic NVIDIA ones; see `tests/fixtures/README.md`. To create a fixture from a new profiler output, use `tools/make_fixtures.py`.

### Checking what the tuner detects on a GPU node
To see what the tuner finds on a node, run this quick opt-in check from a clean shell. It reports the GPU vendor and model, where the GPU tools resolve in your environment and in the prepared one, the device limits it queries, and the profiler:
```bash
python3 -m pytest -m gpu -s tests/test_gpu_detect.py
```
It finds the environment of `ca` the same way `o2gpu-tune` does, so set `TUNER_WORKDIR` (or `TUNER_O2_DIR` / `TUNER_ENV_SETUP`) as you would for a tuning. It fails if no vendor is detected, if a device query falls back to a default value, if the profiler doesn't run, or if the base header can't be generated from `ca` or doesn't match the tune spaces.

### End-to-end test on a GPU
An opt-in smoke test runs a 2-trial tuning (plus trial 0, the default configuration) on 1 event and validates it with `o2gpu-analyze` (a few minutes). It needs a GPU, `ca` and a dataset. Run it from a clean shell as well: the environment of `ca` is found as described in [Environment for `ca`](#environment-for-ca).
```bash
O2GPU_SMOKE_DATASET=<dataset> TUNER_WORKDIR=<dir containing ca> python3 -m pytest -m gpu
```
Without `O2GPU_SMOKE_DATASET` and `TUNER_WORKDIR` the smoke test is skipped.

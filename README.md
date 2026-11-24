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
- `TUNER_WORKDIR` to set the directory containing the `ca` executable.
- `TUNER_PARAMETER_FILE` to set the parameter header file which will be used as base for the tuning. By default, the header bundled for the detected GPU vendor is used: `O2GPU_autotuner/defaults/defaultParamsAMD.h` or `O2GPU_autotuner/defaults/defaultParamsNVIDIA.h`. On an AMD GPU, a header without `GPUCA_PAR_AMD_EUS_PER_CU` (i.e. an NVIDIA one) is rejected, because `ca` aborts with it.
- `TUNER_DATASET` to set the tpc data dump to be used during tuning.
- `TUNER_ENV_SETUP` to set the shell command that loads the environment of `ca`, or `none` (see below).
- `TUNER_O2_DIR` to set the O2 checkout whose `prepare.sh` loads the environment of `ca` (see below).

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
- `--parameter-file` to set the parameter header used as the base of the tuning (default: `$TUNER_PARAMETER_FILE`, else the bundled header of the detected GPU vendor).
- `--env-setup` to set the command that loads the environment of `ca` (default: `$TUNER_ENV_SETUP`).

### Analyzing
`o2gpu-analyze` extracts the best configuration of every step, writes a header with the optimised parameters (`optimized.h`) and the `.par` dumps (`optimized.par`, `default.par`), and then validates the result against the defaults, using the dataset and number of events of the tuning run.

Validation runs `ca` alternately with the default and optimised parameters (ABBA order, so drift affects both equally). Each run gives one sample: the mean wall time of the events it processed. The two configurations are compared with Welch's t-test, and the verdict is only `IMPROVEMENT` (or `SLOWDOWN`) if the confidence interval of the gain excludes zero.
- `--repeats` measurement rounds per configuration (default 5; at least 2 for a confidence interval).
- `--warmup` discarded warm-up rounds (default 1).
- `--confidence` confidence level of the interval (default 0.95).
- `--env-setup` command that loads the environment of `ca` (default: the one saved by `o2gpu-tune` in `run_config.yaml`, else `$TUNER_ENV_SETUP`).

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
### Tune spaces
The tuners optimises multiple ensemble of kernels (steps) at the same time. For a correct optimisation, these steps must be independent, i.e. they must not run at the same time on the GPU. The kernels within the same step can run concurrently. To specify a step, it is necesassary to create a directory containing one `yaml` file for each step. The default steps are present in `O2GPU_autotuner/tune_spaces`. To specify a new tune space directory, it is necessary to export the `TUNE_SPACE_DIR` env variable. \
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

## Testing
The unit tests need no GPU, `ca`, ROOT or profiler: they run on static fixtures and fake backends. Run them from a clean shell, without the O2 environment loaded.

Install the package with the test dependencies once (needs pip >= 21.3):
```bash
cd O2GPU-autotuner
python3 -m pip install --user -e ".[dev]"
```
Run the tests from the repository root (`TUNER_ENV_SETUP` and `TUNER_O2_DIR` from your shell are ignored by the unit tests):
```bash
python3 -m pytest                          # whole unit suite (~20 s)
python3 -m pytest -v                       # one line per test
python3 -m pytest tests/test_analyze.py    # a single file
python3 -m pytest -k orchestrator          # tests whose name matches
python3 -m pytest -x --lf                  # rerun only the last failures, stop at the first
python3 -m pytest -rx                      # also show the reason of the expected failures
```
A successful run ends with `N passed, 2 deselected, 2 xfailed`:
- **xfailed** tests document known issues (substring kernel matching, `PAR_LB_*` step keys). They are strict: once an issue is fixed, its test reports `XPASS` and fails, so the marker can be removed.
- **deselected** are the GPU tests below.

| Test file | Covers |
|---|---|
| `test_tune_cli.py` | time-budget parsing, number of trials and startup trials |
| `test_param_header.py` | rewriting launch bounds and `PAR_` macros in the parameter headers |
| `test_trace_parsing.py` | nsys / rocprof trace parsing (every trace in `tests/fixtures` is checked) |
| `test_step_timing.py` | splitting traces into events, step durations |
| `test_logs.py` | detection of kernels failing RTC, wall-time parsing |
| `test_step_tuner.py` | sampling of block sizes / blocks per SM, block-size cap, pruning, resuming studies |
| `test_orchestrator.py` | every failure path of a tuning iteration |
| `test_analyze.py` | best-config extraction, interleaved validation, `o2gpu-analyze` end to end |
| `test_comparison.py` | Welch's t-test wiring, verdicts, confidence-interval coverage |
| `test_environment.py` | environment of `ca`: capture, `TUNER_ENV_SETUP` / `TUNER_O2_DIR` / CMake-cache derivation, use for child processes; GPU vendor detection |

The fixtures in `tests/fixtures` are real AMD traces and logs and synthetic NVIDIA ones; see `tests/fixtures/README.md`. To create a fixture from a new profiler output, use `tools/make_fixtures.py`.

### Checking what the tuner detects on a GPU node
To see what the tuner finds on a node, run this quick opt-in check from a clean shell. It reports the GPU vendor and model, where the GPU tools resolve in your environment and in the prepared one, the device limits it queries, and the profiler:
```bash
python3 -m pytest -m gpu -s tests/test_gpu_detect.py
```
It finds the environment of `ca` the same way `o2gpu-tune` does, so set `TUNER_WORKDIR` (or `TUNER_O2_DIR` / `TUNER_ENV_SETUP`) as you would for a tuning. It fails if no vendor is detected, if a device query falls back to a default value, or if the profiler doesn't run.

### End-to-end test on a GPU
An opt-in smoke test runs a 2-trial tuning on 1 event and validates it with `o2gpu-analyze` (a few minutes). It needs a GPU, `ca` and a dataset. Run it from a clean shell as well: the environment of `ca` is found as described in [Environment for `ca`](#environment-for-ca).
```bash
O2GPU_SMOKE_DATASET=<dataset> TUNER_WORKDIR=<dir containing ca> python3 -m pytest -m gpu
```
Without `O2GPU_SMOKE_DATASET` and `TUNER_WORKDIR` the smoke test is skipped.

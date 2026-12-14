# O2GPU-autotuner
Tunes the launch bounds (and some `GPUCA_PAR_*` parameters) of the O2 TPC GPU kernels with Optuna, by profiling the standalone `ca` benchmark.

## Installation
Requires Python >= 3.9. Install from a shell where the O2/ALICE environment is **not** loaded (see [Environment for `ca`](#environment-for-ca)):
```bash
git clone https://github.com/cima22/O2GPU-autotuner.git
cd O2GPU-autotuner
python3 -m pip install --user -e .
```

## Quickstart
```bash
export TUNER_WORKDIR=~/alice/standalone          # the directory containing ca
o2gpu-tune --dataset tpc_data_dump --output tuning_result_dir --time-budget 2h30m
o2gpu-analyze tuning_result_dir
```

## Settings
Each setting is taken from the command-line option, else the environment variable, else the default (`config.py`).

| `o2gpu-tune` option | Variable | Default |
|---|---|---|
| `--workdir`: the standalone build (`ca`, `events/`, `include/GPU`, `share/GPU`); the tuner never writes there | `TUNER_WORKDIR` | `../standalone` next to this repository |
| `--dataset`: a directory in `<workdir>/events/` | `TUNER_DATASET` | none: the tuner lists the available ones |
| `--output`: the only directory a run writes to | `OUTPUT_DIR` | `./tuning_results` |
| `--gpu`: device index for `ca --gpuDevice` and the device query | `TUNER_GPU` | `ca`'s choice |
| `--env-setup`: shell command loading the environment of `ca`, or `none` | `TUNER_ENV_SETUP` | see [Environment for `ca`](#environment-for-ca) |
| `--parameter-file`: the base header | `TUNER_PARAMETER_FILE` | generated from `ca`, see [Base header](#base-header) |
| `--tune-spaces`: `auto`, `bundled` (the hand-written steps) or a directory | `TUNE_SPACE_DIR` | `auto`, see [Steps](#steps) |
| `--time-budget`: accepts several formats like `30m`, `1h`, `1h30m` or `1:30` | | `30m` |
| `--trials` / `--startup`: number of trials / TPE startup trials, instead of those derived from the time budget | | |
| `--nEvents`: events of the dataset per `ca` run, `0` all | | 3 |
| `--runs`: runs of each event per `ca` run (`ca --runs`); the first is a warm-up, left out of the times | | 4 |
| `--sync`: run `ca` with `--sync`, the settings of the synchronous reconstruction | | off |
| `--backend`: `amd` or `nvidia` | | from the PCI vendor ids in sysfs |
| `--step-threshold`: with automatic steps, drop the steps below this fraction of the GPU busy time | | 0.002 |
| `--dropout-units`: entries TPE samples per trial in a step of more entries, see [Unit dropout](#unit-dropout); `0` samples all | | 3 |

Several runs can share a build and a node, each with its own `--output` and `--gpu`:
```bash
for g in 0 1 2 3; do
  nohup o2gpu-tune --dataset reference_20kHz --gpu $g --output tuning_gpu$g --time-budget 8h > tuning_gpu$g.log 2>&1 &
done
```

### Continuing a run
To tune longer, run `o2gpu-tune` again with the same `--output` and settings. The time budget (or `--trials`) is added to what was already done:
```bash
o2gpu-tune --dataset tpc_data_dump --output tuning_result_dir --time-budget 10h
o2gpu-tune --dataset tpc_data_dump --output tuning_result_dir --time-budget 10h   # 10 more hours
```
The studies, the steps and the baseline are reused, so TPE learns from all earlier trials; these also count as startup trials. TPE can still propose a configuration again: its runs are then averaged.

The tuner stops if `--workdir`, `--dataset`, `--nEvents`, `--runs`, `--sync`, `--gpu` or a tune space differs from the earlier run, since the times would not be comparable. It does not notice a rebuilt `ca` or another node: use a new `--output` for those.

### Environment for `ca`
**By default there is nothing to set up**: run the tuner from a plain shell, and it loads the environment `ca` needs by itself.

`ca`, `root`, the profilers and `hipcc`/`nvcc` need the environment of O2's `GPU/GPUTracking/Standalone/cmake/prepare.sh`. The tuner finds the O2 checkout from the `src` link that the standalone install creates in `<workdir>`, sources its `prepare.sh` once in a separate shell (from the parent directory of the checkout, which holds `sw/`), and passes the resulting environment to every program it starts. The same checkout provides `GPUParameters.csv` and the code checked for [O2 bugs](#o2-bugs). The tuner prints which setup it used, `o2gpu-tune` saves it in `run_config.yaml`, and `o2gpu-analyze` reuses it.

**Do not source `prepare.sh` in the shell running the tuner**: it sets `PYTHONHOME`/`PYTHONPATH` for ALICE's Python, which breaks any other Python, including this tool. To run `ca` by hand, use a subshell: `( cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh && cd - && ./ca ... )`.

Only when `prepare.sh` does not load everything `ca` needs, give the setup command yourself with `--env-setup` or `TUNER_ENV_SETUP`; it is used as is, instead of the automatic one. For example, a ROCm built with aliBuild that the architecture's `gpu-system` does not load:
```bash
export TUNER_ENV_SETUP='cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh && source sw/slc10_x86-64/ROCm/latest/etc/profile.d/init.sh'
```
`--env-setup none` uses the current environment as is. Without the `src` link, the tuner also uses the current environment.

## How a tuning works
### Base header
By default the tuning starts from the defaults of your `ca` build on your GPU. `ca --RTCTECHprintLaunchBounds 2` prints its launch bounds and `GPUCA_PAR_*` values without compiling. They are already resolved, so the links between parameters (e.g. the StreamCompaction kernels following `GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE`) are restored from O2's `GPUParameters.csv` and from `tune_spaces/_kernel_groups.yaml`; a kernel is linked only if its default equals the target's, so the header reproduces `ca`'s defaults exactly. The result is `<output>/baseParams.h`. Every tune-space entry must have a `#define` in it, otherwise the tuner stops and suggests the current names (e.g. after O2 renames a kernel).

### Steps
A step is a group of kernels tuned by one Optuna study. Steps must not run at the same time on the GPU; kernels within a step can. All steps change in every iteration (one compile and one `ca` run). A step's time in an event is the busy time of its kernels (the union of their intervals): the kernel of each entry plus every kernel whose `#define` links to an entry, matched by exact name. So a step's time depends only on its own parameters.

With `--tune-spaces auto` (the default), `o2gpu-tune` profiles `ca` once with the defaults and derives the steps from that trace, writing them to `<output>/tune_spaces` (reused when the run is continued; delete it to find them again). `o2gpu-steps` does the same on its own, also from an existing trace (`--trace times_raw.csv --parameter-file <run>/baseParams.h`):
```bash
o2gpu-steps --dataset tpc_data_dump --output steps_run
o2gpu-tune --tune-spaces steps_run/tune_spaces --dataset tpc_data_dump --output tuning_result_dir
```
1. **Units.** Each kernel maps to the macro that sets its launch bounds, through the links of the base header. Kernels ending at another macro (`GPUCA_WARP_SIZE`) or without one (rocprim, copies) are not tuned.
2. **Grouping.** Two units are in the same step when two of their launches overlap for more than 1 % of the shorter one and more than 1 µs, in any event (`MIN_OVERLAP`, `MIN_SHARED_US` in `step_finder.py`); the steps are the connected components.
3. **Threshold.** Steps below `--threshold` (default 0.002) of an event's GPU busy time are dropped; their units keep their defaults.
4. **Names.** From `tune_spaces/_step_names.yaml` (`clusterizer`, `tracklet`, `mergerTrackFit`), else the unit, the kernel class, or `<first unit>_plus<N>`.
5. **Entries.** Each kernel takes its search space from the hand-written tune spaces (`--templates`), else the full block-size range (listed in a note). `PAR` parameters take theirs from [`pars.yaml`](#pars), and join the step of their kernel.

The report `_steps.yaml` lists every step, the dropped ones and the overlaps.

### Tune spaces
A tune space is one `<step>.yaml` per step, mapping each entry to its search space. For a kernel, `block_size` is one of:
```yaml
TrackletConstructor:
  block_size: {type: range, min: 1, max_value: max_block_size, step: 1}   # min and step in warps
CompressionKernels_step0attached:
  block_size: {type: values, values: [64, 128, 192, 256]}                 # non-multiples of the warp size are dropped
CFDecodeZSDenseLink:
  block_size: {type: single, values: {nvidia: 32, amd: warp}}             # fixed; warp: one warp of the device
```
The minimum blocks per SM/CU is always sampled, up to what fits. A `PAR_*` entry is `{type: range, min, max}`, `{type: values, values}`, `{type: block_size_range, min, max_value, step}` or `{type: shared_memory_range, min, max, kernel, bytes_per_thread}`. The last is for a PAR sizing shared-memory arrays of `kernel` by its block size: like the minimum blocks per SM/CU, a fraction is sampled and mapped to `min` up to what fits in the shared memory of a block (`max_shared_per_block` of the GPU, less 1 KB), so no value fails to compile. Each study records its tune space, and a continued run stops if a step's space has changed.

To set the search space by hand, write the files in a directory of your own and pass it with `--tune-spaces`:
```bash
mkdir my_spaces
cat > my_spaces/tracklet.yaml <<'EOF'
TrackletConstructor:
  block_size: {type: range, min: 1, max_value: 512, step: 1}   # max_value in threads
ExtrapolationTracking:
  block_size: {type: values, values: [192, 256]}
PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL: {type: values, values: [2, 4, 8]}
EOF
o2gpu-tune --tune-spaces my_spaces --dataset tpc_data_dump --output tuning_my_spaces
```
Only the listed entries are tuned and timed; the rest keeps its defaults. Put kernels that overlap on the GPU in the same file. To change only a few entries, edit the files written by `o2gpu-steps` instead, which are already grouped.

### PARs
`O2GPU_autotuner/pars.yaml` sets the status of every `GPUCA_PAR_*` parameter:
```yaml
PAR_NEIGHBOURS_FINDER_UNROLL_GLOBAL:          # tuned by o2gpu-steps in the step of its kernel
  kernel: NeighboursFinder
  space: {type: values, values: [2, 4, 8]}
PAR_NO_ATOMIC_PRECHECK:                       # several kernels: joined into one step
  kernel: [GMMergerTrackFit_def, GMMergerTrackFit_rebuild, GMMergerTrackFit_retry, GMMergerFollowLoopers]
  space: {type: values, values: [0, 1]}
PAR_CF_SCAN_WORKGROUP_SIZE:                   # no kernel: kernels follow it through the header, found from the trace
  space: {type: block_size_range, min: 1, max_value: max_block_size, step: 1}
PAR_AMD_EUS_PER_CU:                           # never changed
  do_not_tune: Describes the hardware ...
```
A PAR changes the code of its kernels, which the trace cannot show, so `kernel` names the units whose step tunes it. Several units are joined into one step, even if they never overlap, since the PAR changes the time of all of them. Tune spaces holding a `do_not_tune` entry are refused, and the header rewrite refuses to change it; kernels can be listed there too. The hand-written tune spaces set their own values.

### Trial 0
Before the first trial the tuner benchmarks the base header and adds it to every study as trial 0, so TPE knows the default of every step. `o2gpu-analyze` always measures the defaults again in its validation. Defaults outside the search space are mapped to the closest sampled values; e.g. on AMD, `960, 8` asks for more waves per EU than fit, which `hipcc` ignores, so trial 0 holds no minimum there. Its user attributes keep the exact defaults.

### Unit dropout
Large steps have many dimensions (clusterizer 13, tracklet 18), too many for TPE to model jointly from a few hundred trials. After the startup trials, a step of more than `--dropout-units` entries (default 3) samples only that many entries per trial, chosen at random; the others keep the values of the step's best trial so far (Dropout-Copy, Li et al., IJCAI 2017). TPE then models only the sampled parameters, from all trials, while the step stays one study. An entry's block size and minimum blocks per SM are sampled or kept together, since they interact; a `PAR_*` entry counts as one entry. A trial sampled this way records the sampled entries in `tuned_entries`. 

### What a trial records
Besides its value, each trial has these user attributes in the study:
- `measured_ms`: the step time of its own run. TPE often proposes a configuration again; the trial's value is then the mean of all runs of that configuration, so one lucky run does not stay the best.
- `own_ms:<entry>` and `rest_ms:<entry>` (steps of several entries): the busy time of the entry's kernels, and of the step's other kernels. They show how much an entry's launch bounds move its own time, and whether they also move the rest of the step.
- `run_start` (unix time of the run, the same in every step's trial of an iteration) and the GPU during the reconstruction: `gpu_sclk_mhz_mean`, `gpu_sclk_mhz_min`, `gpu_mclk_mhz_mean`, `gpu_temp_c_max`, `gpu_power_w_mean`, `gpu_samples`. On AMD they come from the amdgpu sysfs files of the GPU (found by its PCI address), on NVIDIA from `nvidia-smi`, sampled every 0.5 s. Throttling or a clock state shows up there.

### O2 bugs
`o2gpu-tune` and `o2gpu-analyze` check the RTC source in the build's `libGPUTrackingHIP.so` / `libGPUTrackingCUDA.so` (else the O2 checkout) for known O2 bugs that make some launch bounds give wrong results (`o2_checks.py`), and print an alarm. Currently: in older O2, `GPUResolveSharedMemory` of `GMMergerResolve_step4` is sized by the threads of `step3`.

### Files of a run
- `<output>/logs/`: `tune.log` (everything `o2gpu-tune` prints, with timestamps; `analyze.log` for `o2gpu-analyze`), `ca.log` (the output of every `ca` and `root` run) and `last_run.log` (the latest), `rtc.log` (latest compile) and `rtc_history.log`, `ca_launch_bounds.log`, `gpu_samples.csv` (every GPU sample of every profiled run, by `run_start`).
- `<output>/work/`: the header and parameter dump of the current trial, the RTC cache.
- `<output>/`: one `<step>.db` study and `<step>_step_stats.csv` per step, `baseParams.h`, `run_config.yaml`, `tune_spaces/`.

## Analyzing
`o2gpu-analyze <output>` selects the best configuration of every step, writes it as `optimized.h` and the dumps `optimized.par` / `default.par`, then validates it against the defaults with the dataset, events, build and GPU of the tuning (`run_config.yaml`; `--workdir`, `--gpu`, `--env-setup` override them).

### Applying the result to O2
`o2gpu-analyze` also writes the selected values in the layout of O2's `GPUParameters.csv`, for the architecture of the build (e.g. `VEGA`, read from its GPU library):
- `GPUParameters.csv`: a copy of the file of the O2 checkout with the tuned rows of that architecture's column replaced. Copy it over O2's file and check `git diff`; if O2's file changed since the analysis, paste the column of the report instead.
- `optimized_params.csv`: a report with the same rows, so that its second column can be pasted over the architecture's column. The others:

| Column | Content |
|---|---|
| `default` | `ca`'s default, empty if the parameter is not in the build |
| `changed` | whether the selected value differs from `ca`'s default |
| `status` | `tuned`, `linked` (follows a tuned parameter), `not tuned`, `do not tune` (`pars.yaml`) or `not in build` |
| `explored_values` | block sizes (or `PAR` values) of the finished trials: `2\|4\|8`, or `64..1024` for more than 5 |
| `explored_min_blocks` | the same for the minimum blocks per SM/CU |

Rows that are not tuned keep their cell of O2's file; an empty one means O2's `default` column. Without the `src` link to O2 or a known architecture, both files are skipped with a warning.

### Selection
The best trial of a study is the luckiest of many noisy runs, so it is measured again instead of trusted:
- **Finalists.** The distinct configurations of each step are ranked by the mean of all their runs. Finalist *i* combines the *i*-th best of every step (`--finalists`, default 3). Steps are timed on their own kernels, so one profiled run measures every step's finalist at once.
- **Measurement.** Each candidate is compiled once into an RTC cache of its own. Then `ca` runs under the profiler with each finalist in turn, loading its cache: `--warmup` discarded rounds, then `--selection-rounds` rounds (default 5), the order rotating between rounds.
- **Choice.** Each step takes its fastest finalist. The defaults are not a candidate: a step's time depends on the output of the steps before it (e.g. a tuned tracklet step slows `GMMergerTrackFit_def` by 5 ms), so defaults measured with untuned upstream steps are no fair reference. The validation compares the whole configuration with the defaults.

Results: `selection_samples.csv` (busy time of every step in every run, with the GPU clocks) and `selection_summary.yaml`. `--finalists 0` or `1` skips the runs and takes each step's best mean; so does `--deterministic-only`, unless an earlier selection wrote `selection_summary.yaml`, whose choice it checks.

### Refinement
`--refine` runs two more phases between the selection and the validation, on the selected configuration:
- **Block size ±warp.** In steps with at least 5 tuned entries, the kernels with at least 20 % of the step's busy time (one profiled run) are moved by one warp. Each iteration measures the current configuration and two candidates, +warp and −warp of one such kernel in every step, as the selection does. A step takes a move whose gain has a confidence interval above zero and continues in that direction (at most 3 moves), else goes to its next kernel.
- **Gather mode and stack size.** `PAR_COMP_GATHER_MODE` 2 vs 3 (`--PROCtpcCompressionGatherMode`), then `PAR_RTC_STACK_SIZE` among its default and 1, 2 and 4 times the largest scratch per thread of the trace, rounded up to 1 KiB (`--BACKENDoverrideStackSize`). These are run-time options: all runs load one RTC cache. They are measured on wall time, with rotating order, and changed only on a significant gain.

`--refine-rounds` sets the measured rounds per candidate (default 5). The changes go into `optimized.h`, `optimized.par` and the CSV files. Results: `refine_samples.csv`, `refine_summary.yaml`; `--deterministic-only` also checks the changes of an earlier refinement.

### Validation
It runs `ca` alternately with both configurations (ABBA order, against drift); each run gives one sample, the mean wall time of its events. Welch's t-test compares them, and the verdict is `IMPROVEMENT` or `SLOWDOWN` only if the confidence interval of the gain excludes zero. Options: `--repeats` (rounds, default 5), `--warmup` (default 1), `--confidence` (default 0.95), `--runs` (runs of each event, the first discarded; default: those of the tuning). Results: `validation_samples.csv`, `validation_summary.yaml`; exit code 1 on a slowdown.
```
[DEFAULT]   mean = 4735.640 ms | std = 4.258 ms | n = 5
[OPTIMIZED] mean = 4396.780 ms | std = 4.258 ms | n = 5
Gain        = 338.860 ms  (95% CI: [332.650, 345.070] ms)
Improvement = 7.16%  (95% CI: [7.02, 7.29] %)
Verdict: IMPROVEMENT
```

### Deterministic check
Launch bounds must not change the results. With `--deterministic-workdir <build>` (or `TUNER_DETERMINISTIC_WORKDIR`), `o2gpu-analyze` also runs a standalone build compiled with `set(GPUCA_DETERMINISTIC_MODE GPU)`, with `--PROCdeterministicGPUReconstruction 1`: the defaults twice (they must agree, else `NOT DETERMINISTIC`) and the tuned parameters once. It compares the per-event cluster and track counts and the hash of the full output (`--PROCdebugDumpFinal 1 --PROCdebugDumpChecksum 1`): `IDENTICAL` or `DIFFERENT`, with the differing lines. That build needs the dataset in its `events/`. Outputs: `logs/deterministic_*.log`, `deterministic_summary.yaml`; exit code 1 unless `IDENTICAL`. `--deterministic-only` skips the timing validation.

## Development
The unit tests need no GPU, `ca`, ROOT or profiler (static fixtures in `tests/fixtures`, fake backends) and ignore the tuner's variables of your shell:
```bash
python3 -m pip install --user -e ".[dev]"
python3 -m pytest                # e.g. -k orchestrator, -x --lf
ruff check .                     # linter (pyproject.toml); --fix fixes the simple problems
```
To run the linter before every commit, enable the hook once per clone with `git config core.hooksPath .githooks` (`git commit --no-verify` skips it).

GitHub runs both at every push and pull request (`.github/workflows/tests.yml`, Python 3.12); results are in the **Actions** tab. To make a fixture from a new profiler output, use `tools/make_fixtures.py`.

The GPU tests are opt-in (they are the "deselected" ones), for a GPU node with the same settings as a tuning:
```bash
python3 -m pytest -m gpu -s tests/test_gpu_detect.py                       # vendor, tools, device limits, profiler, base header
O2GPU_SMOKE_DATASET=<dataset> python3 -m pytest -m gpu tests/test_gpu_smoke.py   # 2-trial tuning + o2gpu-analyze, a few minutes
```

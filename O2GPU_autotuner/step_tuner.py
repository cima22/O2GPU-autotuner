# step_tuner.py
import collections
import csv
import json
import logging
import math
import os
import random
import warnings

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

from O2GPU_autotuner import base_header, traces

log = logging.getLogger(__name__)

BASELINE_ATTR = "baseline"   # user attribute of the trial holding the default configuration (see record_baseline)
TUNE_SPACE_ATTR = "tune_space"   # user attribute of the study: the tune space its trials were sampled from
MEASURED_ATTR = "measured_ms"    # user attribute of a trial: the step time of its own run (its value is the mean of
                                 # all runs of its configuration, see StepTuner.tell)
OWN_ATTR = "own_ms:"             # + entry: busy time of the entry's kernels in the trial's run
REST_ATTR = "rest_ms:"           # + entry: busy time of the step's other kernels in the trial's run
TUNED_ATTR = "tuned_entries"     # user attribute of a trial sampled with unit dropout: the entries TPE sampled (the
                                 # others kept the values of the best trial, see StepTuner._dropout_sampler)
DEFAULT_DROPOUT_UNITS = 3
SHARED = "shared_memory_range"   # PAR type: the size of shared-memory arrays of its kernel, value x block size
FRACTION = "_fraction"           # + PAR of type SHARED: its sampled fraction (its value: user attribute)
SHARED_RESERVE = 1024            # bytes of a kernel's shared memory outside those arrays (scalars, rows)


def trial_config(params, user_attrs):
    """The configuration a trial ran, as StepTuner.get_flat_params gives it ({kernel: {"block_size", "blocks_per_sm"},
    "PAR_X": value}): PAR values from the params, or from the user attributes where the baseline trial stores the exact
    defaults; the launch bounds from the user attributes only (the params hold the sampled fractions)."""
    kernels, macros = {}, {}
    for key, value in params.items():
        if key.startswith("PAR_") and not key.endswith(FRACTION):
            macros[key] = value
    for key, value in user_attrs.items():
        if key.startswith("PAR_"):
            macros[key] = value
        elif key.endswith("_block_size"):
            kernels.setdefault(key[:-len("_block_size")], {})["block_size"] = value
        elif key.endswith("_blocks_per_sm"):
            kernels.setdefault(key[:-len("_blocks_per_sm")], {})["blocks_per_sm"] = value
    for k, v in kernels.items():
        if "block_size" not in v or "blocks_per_sm" not in v:
            raise RuntimeError(f"Incomplete kernel config: {k}")
    return {**kernels, **macros}


def config_key(config):
    """A string identifying a configuration (trial_config / get_flat_params): equal for equal configurations."""
    return json.dumps(config, sort_keys=True)


def measured_value(trial):
    """The step time measured in a finished trial's own run (studies before MEASURED_ATTR: its value)."""
    return trial.user_attrs.get(MEASURED_ATTR, trial.value)


def closest_value(distribution, value):
    """The value of `distribution` closest to `value` (`value` itself when the sampler can produce it)."""
    if isinstance(distribution, CategoricalDistribution):
        if value in distribution.choices:
            return value
        numeric = [c for c in distribution.choices if isinstance(c, (int, float)) and not isinstance(c, bool)]
        if isinstance(value, (int, float)) and numeric:
            return min(numeric, key=lambda c: abs(c - value))
        return distribution.choices[0]
    low, high, step = distribution.low, distribution.high, distribution.step
    value = min(max(value, low), high)
    return min(high, low + round((value - low) / step) * step)


class StepTuner:
    def __init__(self, name: str, tune_config: dict, backend, output_dir: str, startup: int, storage="sqlite", kernels=None,
                 dropout_units=DEFAULT_DROPOUT_UNITS):
        """storage: "sqlite" (default) persists the study to <output_dir>/<name>.db;
        None keeps it in memory; any other value is passed to Optuna as a storage URL.
        kernels: {kernel name in the trace: tune-space entry} of the kernels this step sets the launch bounds of
        (base_header.step_kernels); default: the kernel of each entry.
        dropout_units: entries TPE samples per trial in a step of more entries (see _dropout_sampler); 0: all."""
        self.name = name
        self.config = tune_config
        self.kernels = kernels if kernels is not None else \
            {base_header.kernel_for(n): n for n in tune_config if not n.startswith("PAR_")}
        self.units = collections.defaultdict(list)   # entry -> its kernels in the trace
        for kernel, entry in self.kernels.items():
            self.units[entry].append(kernel)
        self.backend = backend
        self.output_dir = output_dir
        if storage == "sqlite":
            storage = f"sqlite:///{output_dir}/{name}.db"
        self.startup = startup
        self.dropout_units = dropout_units
        self.sampler = optuna.samplers.TPESampler(n_startup_trials=startup, multivariate=True)
        self.study = optuna.create_study(study_name=name, direction="minimize", sampler=self.sampler, storage=storage, load_if_exists=True)
        self._check_tune_space(storage)
        self.measurements = collections.defaultdict(list)   # config_key -> step times of all its runs (see tell)
        for t in self.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
            if math.isfinite(measured_value(t)):
                self.measurements[config_key(trial_config(t.params, t.user_attrs))].append(measured_value(t))
        self.measured_attrs = {}   # user attributes of the last measure(), set on the trial by tell / record_baseline
        self.trial = None
        self.params = {}   # param_name -> {block_size, blocks_per_sm}
        self.par_params = {}   # PAR_* -> value
        self.bad_iteration = False
        self.pruned = False
        self.cache_block_size_limit = {}

    def _check_tune_space(self, storage):
        """Record the tune space in a new study; refuse to continue a study recorded with another one (e.g. a step
        regenerated by o2gpu-steps with other kernels), since its trials were sampled from that space."""
        current = json.loads(json.dumps(self.config))
        recorded = self.study.user_attrs.get(TUNE_SPACE_ATTR)
        if recorded is None:
            self.study.set_user_attr(TUNE_SPACE_ATTR, current)
        elif recorded != current:
            changed = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
            raise ValueError(f"The study of step {self.name} ({storage}) was made with another tune space (differing "
                             f"entries: {', '.join(changed)}). Use another --output, or delete the study to start over.")

    def ask(self):
        self.study.sampler, tuned = self._dropout_sampler()
        self.trial  = self.study.ask()
        if tuned is not None:
            self.trial.set_user_attr(TUNED_ATTR, tuned)
        self.params = {}
        self.par_params = {}
        self.pruned = False
        self.measured_attrs = {}

    def _dropout_sampler(self):
        """(sampler, sampled entries or None) for the next trial. Unit dropout (Li et al., IJCAI 2017, Dropout-Copy):
        after the startup trials, in a step of more than dropout_units entries, TPE samples the parameters of
        dropout_units random entries and the other entries keep the parameters of the best trial. TPE then models
        only the sampled parameters (from all trials), so each trial searches a few dimensions while the step stays
        one study. An entry's block size and min blocks per SM are sampled or kept together, since they interact."""
        entries = list(self.config)
        complete = self.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if not 0 < self.dropout_units < len(entries) or len(complete) < self.startup:
            return self.sampler, None
        best = self.study.best_trial
        rng = random.Random(f"{self.name}:{len(self.study.trials)}")   # reproducible when a run is continued
        tuned = set(rng.sample(entries, self.dropout_units))
        fixed = {}
        for entry in entries:
            if entry in tuned:
                continue
            names = [entry, entry + FRACTION] if entry.startswith("PAR_") else \
                [f"{entry}_block_size", f"{entry}_blocks_per_sm_fraction"]
            values = {k: best.params[k] for k in names if k in best.params}
            limit = self.cache_block_size_limit.get(entry)
            if limit is not None and values.get(f"{entry}_block_size", 0) > limit:
                tuned.add(entry)   # its best block size no longer compiles: sample it
                continue
            fixed.update(values)
        tuned = sorted(tuned)
        log.info(f"{self.name}: sampling {', '.join(tuned)}; the other entries as in trial {best.number}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            return optuna.samplers.PartialFixedSampler(fixed, self.sampler), tuned

    def measure(self):
        """Mean busy time (ms) per event of this step's kernels in the last profiled run (NaN if they did not run).
        Also appended, with the configuration, to <output_dir>/<step>_step_stats.csv.
        The trial gets (in measured_attrs) the GPU's clocks of the run and, in a step of several entries, the busy
        time of each entry's kernels (OWN_ATTR) and of the step's other kernels (REST_ATTR): they show how much each
        entry's own launch bounds move its own time, and whether they also move the rest of the step."""
        mean, std = traces.mean_std(self.backend.busy_times_ms(list(self.kernels)))
        self.measured_attrs = dict(self.backend.last_run)
        if len(self.units) > 1:
            for entry, kernels in self.units.items():
                rest = [k for k in self.kernels if k not in kernels]
                for attr, timed in ((OWN_ATTR, kernels), (REST_ATTR, rest)):
                    busy = traces.mean_std(self.backend.busy_times_ms(timed))[0]
                    if math.isfinite(busy):     # NaN: the kernels did not run
                        self.measured_attrs[attr + entry] = busy
        path = os.path.join(self.output_dir, f"{self.name}_step_stats.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["kernels_config", "dataset", "mean", "std_dev"])
            writer.writerow([self.get_flat_params(), self.backend.dataset, mean, std])
        return mean

    def tell(self, value: float):
        """Report the step time of the trial's run. TPE often proposes a configuration again: its trial then gets the
        mean of all runs of that configuration (its own run in MEASURED_ATTR), so a lucky run does not stay the best."""
        if self.pruned:
            self.study.tell(self.trial, state=optuna.trial.TrialState.PRUNED)
            return
        for k, v in self.measured_attrs.items():
            self.trial.set_user_attr(k, v)
        if math.isfinite(value):
            runs = self.measurements[config_key(self.get_flat_params())]
            runs.append(value)
            self.trial.set_user_attr(MEASURED_ATTR, value)
            if len(runs) > 1:
                value = sum(runs) / len(runs)
                log.info(f"{self.name}: configuration run {len(runs)} times, told their mean {value:.3f} "
                         f"(this run {runs[-1]:.3f})")
        self.study.tell(self.trial, value)

    def sample_params(self):
        try:
            for param_name, spec in self.config.items():
                if param_name.startswith("PAR_"):
                    self.par_params[param_name] = self._sample_par(param_name, spec)
                    continue
                block_size, min_blocks_per_sm = self._sample_launch_bounds(param_name, spec)
                self.params[param_name] = {"block_size": block_size, "blocks_per_sm": min_blocks_per_sm}
            for param_name, spec in self.config.items():   # SHARED fractions to values: the block sizes are known
                if param_name.startswith("PAR_") and spec["type"] == SHARED:
                    low, high = self._shared_range(spec)
                    value = min(high, low + int(math.floor(self.par_params[param_name] * (high - low + 1))))
                    self.par_params[param_name] = value
                    self.trial.set_user_attr(param_name, value)
        except optuna.TrialPruned:
            # No valid value left for some kernel: run this step with defaults and report PRUNED.
            self.pruned = True
            self.bad_iteration = True
            self.params = {}
            self.par_params = {}

    def get_flat_params(self) -> dict:
        merged = dict(self.par_params)
        merged.update(self.params)
        return merged

    def entry_of_kernel(self, kernel):
        """The tune-space entry setting the launch bounds of `kernel` (trace name, e.g. krnl_GPUTPCGMMergerTrackFit_def),
        or None if this step does not set them."""
        return self.kernels.get(kernel)

    # ------------------------------------------------------------ search space

    def _par_distribution(self, param_name, spec):
        warp = self.backend.warp_size
        if spec["type"] == "range":
            return IntDistribution(spec["min"], spec["max"])
        if spec["type"] == "values":
            return CategoricalDistribution(spec["values"])
        if spec["type"] == "block_size_range":
            effective_max = spec.get("max_value")
            if effective_max == "max_block_size":
                effective_max = self.backend.limits["max_threads_per_block"]
                if effective_max < spec["min"] * warp:
                    raise optuna.TrialPruned()
            return IntDistribution(spec["min"] * warp, effective_max, step=spec.get("step", 1) * warp)
        raise ValueError(f"Unknown type '{spec['type']}' for {param_name}")

    def _block_size_distribution(self, param_name, bs_spec):
        """Distribution of the block size of a kernel, or None for "single" (not sampled).
        Raises optuna.TrialPruned when the block-size cap leaves no value."""
        warp = self.backend.warp_size
        cached_max = self.cache_block_size_limit.get(param_name)
        if bs_spec["type"] == "single":
            return None
        if bs_spec["type"] == "range":
            effective_max = bs_spec.get("max_value")
            if effective_max == "max_block_size":
                effective_max = int(self.backend.limits["max_threads_per_block"])
            if cached_max is not None:
                effective_max = min(effective_max, cached_max)
            if effective_max < bs_spec["min"] * warp:
                raise optuna.TrialPruned()
            return IntDistribution(bs_spec["min"] * warp, effective_max, step=bs_spec.get("step", 1) * warp)
        if bs_spec["type"] == "values":
            warp_values = [v for v in bs_spec["values"] if v % warp == 0]
            if cached_max is not None:
                warp_values = [v for v in warp_values if v <= cached_max]
            if not warp_values:
                raise optuna.TrialPruned()
            return CategoricalDistribution(warp_values)
        raise ValueError(f"Unknown block_size type '{bs_spec['type']}' for {param_name}")

    def _shared_range(self, spec):
        """(min, max) of a SHARED PAR: at most what fits in the shared memory of a block with its kernel's block size
        (in this step, else the largest), and at least min (that compile fails and caps the block size)."""
        block_size = self.params.get(spec["kernel"], {}).get("block_size") or self.backend.limits["max_threads_per_block"]
        fit = (self.backend.limits["max_shared_per_block"] - SHARED_RESERVE) // (spec["bytes_per_thread"] * block_size)
        return spec["min"], max(spec["min"], min(spec["max"], fit))

    def _max_bpsm(self, block_size):
        lim = self.backend.limits
        return min(lim["max_threads_per_sm"] // block_size, lim["max_blocks_per_sm"])

    # ------------------------------------------------------------ sampling

    def _suggest(self, name, distribution):
        if isinstance(distribution, IntDistribution):
            return self.trial.suggest_int(name, distribution.low, distribution.high, step=distribution.step)
        return self.trial.suggest_categorical(name, distribution.choices)

    def _sample_par(self, param_name, spec):
        if spec["type"] == SHARED:   # like the min blocks per SM: a fraction, made a value in sample_params
            return self.trial.suggest_float(param_name + FRACTION, 0.0, 1.0)
        return self._suggest(param_name, self._par_distribution(param_name, spec))

    def _sample_launch_bounds(self, param_name, spec):
        bs_spec = spec.get("block_size")
        if bs_spec is None:
            raise ValueError(f"block_size not defined for {param_name}")
        distribution = self._block_size_distribution(param_name, bs_spec)
        if distribution is None:
            block_size = bs_spec["values"][self.backend.vendor]
            if block_size == "warp":   # the kernel needs exactly one warp
                block_size = self.backend.warp_size
        else:
            block_size = self._suggest(f"{param_name}_block_size", distribution)
        block_size = (block_size // self.backend.warp_size) * self.backend.warp_size
        min_blocks_per_sm = self._sample_kernel_bpsm(param_name, block_size)
        self.trial.set_user_attr(f"{param_name}_block_size", block_size)
        self.trial.set_user_attr(f"{param_name}_blocks_per_sm", min_blocks_per_sm)
        return block_size, min_blocks_per_sm

    def _sample_kernel_bpsm(self, param_name, block_size):
        max_bpsm = self._max_bpsm(block_size)
        if max_bpsm < 1:
            return None
        fraction = self.trial.suggest_float(f"{param_name}_blocks_per_sm_fraction", 0.0, 1.0)
        return min(max_bpsm, int(math.floor(fraction * (max_bpsm + 1))))

    # ------------------------------------------------------------ baseline (trial 0)

    def has_baseline(self):
        return any(t.user_attrs.get(BASELINE_ATTR) for t in self.study.get_trials(deepcopy=False))

    def set_baseline(self, config):
        """Use `config`, the default configuration of this step (base_header.default_config), for the next
        compile and benchmark, outside any Optuna trial."""
        self.trial = None
        self.pruned = False
        self.measured_attrs = {}
        self.par_params = {k: v for k, v in config.items() if k.startswith("PAR_")}
        self.params = {k: dict(v) for k, v in config.items() if not k.startswith("PAR_")}

    def record_baseline(self, value):
        """Add the configuration given to set_baseline, measured as `value`, to the study as a completed trial.
        Its params are the closest values the sampler can produce: a default can be outside the search space, e.g.
        AMD defaults asking for more min blocks per CU than fit (960, 8 on the MI50: at most 2 blocks of 960
        threads). The user attributes hold the exact defaults, which o2gpu-analyze writes if this trial is the best."""
        lim = self.backend.limits
        params, distributions, attrs = {}, {}, {BASELINE_ATTR: True}
        for name, spec in self.config.items():
            if name.startswith("PAR_"):
                value_default = self.par_params[name]
                attrs[name] = value_default
                if spec["type"] == SHARED:   # the fraction giving the closest value in _sample_par
                    low, high = self._shared_range(spec)
                    params[name + FRACTION] = (min(max(value_default, low), high) - low + 0.5) / (high - low + 1)
                    distributions[name + FRACTION] = FloatDistribution(0.0, 1.0)
                    continue
                distribution = self._par_distribution(name, spec)
                params[name], distributions[name] = closest_value(distribution, value_default), distribution
                continue
            block_size, blocks_per_sm = self.params[name]["block_size"], self.params[name]["blocks_per_sm"]
            sampled_block_size = block_size
            distribution = self._block_size_distribution(name, spec["block_size"])
            if distribution is not None:
                sampled_block_size = closest_value(distribution, block_size)
                params[f"{name}_block_size"], distributions[f"{name}_block_size"] = sampled_block_size, distribution
            max_bpsm = self._max_bpsm(sampled_block_size)
            if max_bpsm >= 1:   # the fraction giving `sampled` blocks per SM in _sample_kernel_bpsm
                if self.backend.vendor == "amd" and block_size * blocks_per_sm > lim["max_threads_per_sm"]:
                    # More waves per EU than the hardware has: hipcc ignores the request (with a -Wpass-failed
                    # warning), so the code is the same as with no minimum (checked on the MI50: 960, 8 = 960).
                    sampled = 0
                else:
                    sampled = min(blocks_per_sm, max_bpsm)
                params[f"{name}_blocks_per_sm_fraction"] = (sampled + 0.5) / (max_bpsm + 1)
                distributions[f"{name}_blocks_per_sm_fraction"] = FloatDistribution(0.0, 1.0)
            attrs.update({f"{name}_block_size": block_size, f"{name}_blocks_per_sm": blocks_per_sm})
        attrs.update(self.measured_attrs)
        attrs[MEASURED_ATTR] = value
        self.measurements[config_key(self.get_flat_params())].append(value)
        self.study.add_trial(optuna.trial.create_trial(params=params, distributions=distributions,
                                                       user_attrs=attrs, value=value))

    def update_cache_block_size_limit(self, kernel_name):
        """`kernel_name` failed to compile with its current block size (e.g. local memory, which grows with the block
        size, over the limit): from now on, sample only block sizes below it."""
        current_block_size = self.params.get(kernel_name, {}).get("block_size")
        if current_block_size is None:
            return
        limit = current_block_size - self.backend.warp_size   # the failing size itself is excluded
        previous = self.cache_block_size_limit.get(kernel_name)
        self.cache_block_size_limit[kernel_name] = limit if previous is None else min(previous, limit)

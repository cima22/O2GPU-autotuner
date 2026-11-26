# step_tuner.py
import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
import math

from O2GPU_autotuner import base_header

BASELINE_ATTR = "baseline"   # user attribute of the trial holding the default configuration (see record_baseline)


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
    def __init__(self, name: str, tune_config: dict, backend, output_dir: str, startup: int, storage="sqlite", kernels=None):
        """storage: "sqlite" (default) persists the study to <output_dir>/<name>.db;
        None keeps it in memory; any other value is passed to Optuna as a storage URL.
        kernels: {kernel name in the trace: tune-space entry} of the kernels this step sets the launch bounds of
        (base_header.step_kernels); default: the kernel of each entry."""
        self.name = name
        self.config = tune_config
        self.kernels = kernels if kernels is not None else \
            {base_header.kernel_for(n): n for n in tune_config if not n.startswith("PAR_")}
        self.backend = backend
        if storage == "sqlite":
            storage = f"sqlite:///{output_dir}/{name}.db"
        self.study = optuna.create_study(study_name=name, direction="minimize", sampler=optuna.samplers.TPESampler(n_startup_trials=startup, multivariate=True), storage=storage, load_if_exists=True)
        self.trial = None
        self.params = {}   # param_name -> {block_size, blocks_per_sm}
        self.par_params = {}   # PAR_* -> value
        self.bad_iteration = False
        self.pruned = False
        self.cache_block_size_limit = {}

    def ask(self):
        self.trial  = self.study.ask()
        self.params = {}
        self.par_params = {}
        self.pruned = False

    def tell(self, value: float):
        if self.pruned:
            self.study.tell(self.trial, state=optuna.trial.TrialState.PRUNED)
        else:
            self.study.tell(self.trial, value)

    def sample_params(self):
        try:
            for param_name, spec in self.config.items():
                if param_name.startswith("PAR_"):
                    self.par_params[param_name] = self._sample_par(param_name, spec)
                    continue
                block_size, min_blocks_per_sm = self._sample_launch_bounds(param_name, spec)
                self.params[param_name] = {"block_size": block_size, "blocks_per_sm": min_blocks_per_sm}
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

    @property
    def best_trial(self):
        return self.study.best_trial

    # ------------------------------------------------------------ search space

    def _par_distribution(self, param_name, spec):
        warp = self.backend.warpSize
        if spec["type"] == "range":
            return IntDistribution(spec["min"], spec["max"])
        if spec["type"] == "values":
            return CategoricalDistribution(spec["values"])
        if spec["type"] == "block_size_range":
            effective_max = spec.get("max_value")
            if effective_max == "max_block_size":
                effective_max = self.backend.GPUlimits["max_threads_per_block"]
                if effective_max < spec["min"] * warp:
                    raise optuna.TrialPruned()
            return IntDistribution(spec["min"] * warp, effective_max, step=spec.get("step", 1) * warp)
        raise ValueError(f"Unknown type '{spec['type']}' for {param_name}")

    def _block_size_distribution(self, param_name, bs_spec):
        """Distribution of the block size of a kernel, or None for "single" (not sampled).
        Raises optuna.TrialPruned when the block-size cap leaves no value."""
        warp = self.backend.warpSize
        cached_max = self.cache_block_size_limit.get(param_name)
        if bs_spec["type"] == "single":
            return None
        if bs_spec["type"] == "range":
            effective_max = bs_spec.get("max_value")
            if effective_max == "max_block_size":
                effective_max = int(self.backend.GPUlimits["max_threads_per_block"])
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

    def _max_bpsm(self, block_size):
        lim = self.backend.GPUlimits
        return min(lim["max_threads_per_sm"] // block_size, lim["max_blocks_per_sm"])

    # ------------------------------------------------------------ sampling

    def _suggest(self, name, distribution):
        if isinstance(distribution, IntDistribution):
            return self.trial.suggest_int(name, distribution.low, distribution.high, step=distribution.step)
        return self.trial.suggest_categorical(name, distribution.choices)

    def _sample_par(self, param_name, spec):
        return self._suggest(param_name, self._par_distribution(param_name, spec))

    def _register_kernel_attrs(self, param_name, block_size, blocks_per_sm=1, max_bpsm=1):
        self.trial.set_user_attr(f"{param_name}_block_size", block_size)
        self.trial.set_user_attr(f"{param_name}_blocks_per_sm", blocks_per_sm)
        self.trial.set_user_attr(f"{param_name}_max_bpsm", max_bpsm)

    def _sample_launch_bounds(self, param_name, spec):
        bs_spec = spec.get("block_size")
        if bs_spec is None:
            raise ValueError(f"block_size not defined for {param_name}")
        distribution = self._block_size_distribution(param_name, bs_spec)
        if distribution is None:
            block_size = bs_spec["values"][self.backend.backend]
        else:
            block_size = self._suggest(f"{param_name}_block_size", distribution)
        block_size = (block_size // self.backend.warpSize) * self.backend.warpSize
        min_blocks_per_sm, max_bpsm = self._sample_kernel_bpsm(param_name, block_size)
        self._register_kernel_attrs(param_name, block_size, blocks_per_sm=min_blocks_per_sm, max_bpsm=max_bpsm)
        return block_size, min_blocks_per_sm

    def _sample_kernel_bpsm(self, param_name, block_size):
        max_bpsm = self._max_bpsm(block_size)
        if max_bpsm < 1:
            return None, None
        fraction = self.trial.suggest_float(f"{param_name}_blocks_per_sm_fraction", 0.0, 1.0)
        blocks_per_sm = min(max_bpsm, int(math.floor(fraction * (max_bpsm + 1))))
        return blocks_per_sm, max_bpsm

    # ------------------------------------------------------------ baseline (trial 0)

    def has_baseline(self):
        return any(t.user_attrs.get(BASELINE_ATTR) for t in self.study.get_trials(deepcopy=False))

    def set_baseline(self, config):
        """Use `config`, the default configuration of this step (base_header.default_config), for the next
        compile and benchmark, outside any Optuna trial."""
        self.trial = None
        self.pruned = False
        self.par_params = {k: v for k, v in config.items() if k.startswith("PAR_")}
        self.params = {k: dict(v) for k, v in config.items() if not k.startswith("PAR_")}

    def record_baseline(self, value):
        """Add the configuration given to set_baseline, measured as `value`, to the study as a completed trial.
        Its params are the closest values the sampler can produce: a default can be outside the search space, e.g.
        AMD defaults asking for more min blocks per CU than fit (960, 8 on the MI50: at most 2 blocks of 960
        threads). The user attributes hold the exact defaults, which o2gpu-analyze writes if this trial is the best."""
        lim = self.backend.GPUlimits
        params, distributions, attrs = {}, {}, {BASELINE_ATTR: True}
        for name, spec in self.config.items():
            if name.startswith("PAR_"):
                value_default = self.par_params[name]
                distribution = self._par_distribution(name, spec)
                params[name], distributions[name] = closest_value(distribution, value_default), distribution
                attrs[name] = value_default
                continue
            block_size, blocks_per_sm = self.params[name]["block_size"], self.params[name]["blocks_per_sm"]
            sampled_block_size = block_size
            distribution = self._block_size_distribution(name, spec["block_size"])
            if distribution is not None:
                sampled_block_size = closest_value(distribution, block_size)
                params[f"{name}_block_size"], distributions[f"{name}_block_size"] = sampled_block_size, distribution
            max_bpsm = self._max_bpsm(sampled_block_size)
            if max_bpsm >= 1:   # the fraction giving `sampled` blocks per SM in _sample_kernel_bpsm
                if self.backend.backend == "amd" and block_size * blocks_per_sm > lim["max_threads_per_sm"]:
                    # More waves per EU than the hardware has: hipcc ignores the request (with a -Wpass-failed
                    # warning), so the code is the same as with no minimum (checked on the MI50: 960, 8 = 960).
                    sampled = 0
                else:
                    sampled = min(blocks_per_sm, max_bpsm)
                params[f"{name}_blocks_per_sm_fraction"] = (sampled + 0.5) / (max_bpsm + 1)
                distributions[f"{name}_blocks_per_sm_fraction"] = FloatDistribution(0.0, 1.0)
            attrs.update({f"{name}_block_size": block_size, f"{name}_blocks_per_sm": blocks_per_sm,
                          f"{name}_max_bpsm": self._max_bpsm(block_size)})
        self.study.add_trial(optuna.trial.create_trial(params=params, distributions=distributions,
                                                       user_attrs=attrs, value=value))

    def update_cache_block_size_limit(self, kernel_name):
        """`kernel_name` failed to compile with its current block size (e.g. local memory, which grows with the block
        size, over the limit): from now on, sample only block sizes below it."""
        current_block_size = self.params.get(kernel_name, {}).get("block_size")
        if current_block_size is None:
            return
        limit = current_block_size - self.backend.warpSize   # the failing size itself is excluded
        previous = self.cache_block_size_limit.get(kernel_name)
        self.cache_block_size_limit[kernel_name] = limit if previous is None else min(previous, limit)

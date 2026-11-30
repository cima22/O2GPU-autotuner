import math
import os
from datetime import datetime

from O2GPU_autotuner import config


class Orchestrator:
    def __init__(self, workdir, steps, backend, header_file):
        self.workdir = workdir
        self.stepTuners = steps
        self.backend = backend
        self.steps = list(steps.values())
        self.timings = {s.name: None for s in self.steps}
        self.header_file = header_file
        os.makedirs(self.workdir, exist_ok=True)
        self.log_dir = config.log_dir(self.workdir)
        self.log_file = os.path.join(self.log_dir, "tune.log")
        self._log(f"===== NEW RUN {datetime.now()} =====")

    def _log(self, msg):
        line = f"[ORCHESTRATOR] {msg}"
        print(line)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def _collect_params(self, tuners):
        global_config = {}
        for sTuner in tuners:
            global_config.update(sTuner.get_flat_params())
        return global_config

    @staticmethod
    def _tail(path, lines=5):
        try:
            with open(path, errors="replace") as f:
                return [line.rstrip() for line in f.read().strip().splitlines()[-lines:]]
        except OSError:
            return []

    def _active_tuners(self):
        return [s for s in self.steps if not s.bad_iteration]

    def _mark_all_bad(self):
        for sTuner in self.steps:
            sTuner.bad_iteration = True

    def ask(self):
        for sTuner in self.steps:
            sTuner.ask()

    def sample_params(self):
        for sTuner in self.steps:
            sTuner.sample_params()
            if sTuner.pruned:
                self._log(f"Step {sTuner.name} pruned: no valid configuration left in its search space")

    def _compile(self, tuners, rtc_log):
        global_config = self._collect_params(tuners)
        self.backend.update_param_file(global_config, self.header_file, log_file=self.log_file)
        self.backend.rtc(log_file=rtc_log)

    def rt_compile(self):
        """Compile the sampled configuration. On failure, mark the offending steps as bad
        and retry with the remaining ones. Returns True if the parameter file now holds a
        configuration that compiles, False if no step is left to benchmark."""
        rtc_log = os.path.join(self.log_dir, "rtc.log")
        active = self._active_tuners()
        if not active:
            self._log("No active steps, skipping RTC.")
            return False
        self._log(f"RTC compile with {len(active)} active steps")
        try:
            self._compile(active, rtc_log)
            return True
        except (RuntimeError, TimeoutError) as e:
            self._log(f"RTC compile failed: {e}")

        bad_kernels = self.backend.detectFailingKernels(rtc_log)
        if not bad_kernels:
            self._log("[WARN] Could not detect failing kernels, marking all as bad. Last lines of rtc.log:")
            for line in self._tail(rtc_log):
                self._log(f"    {line}")
            self._mark_all_bad()
            return False

        for kernel_name in bad_kernels:
            self._log(f"Detected failing kernel: {kernel_name}")
            for sTuner in active:
                entry = sTuner.entry_of_kernel(f"krnl_GPUTPC{kernel_name}")
                if entry is None:
                    continue
                if entry in sTuner.params:   # a kernel entry (not PAR_*): cap its block size
                    sTuner.update_cache_block_size_limit(entry)
                sTuner.bad_iteration = True
                self._log(f"Marking tuner as BAD: {sTuner.name} ({entry})")

        active = self._active_tuners()
        if not active:
            self._log("[WARN] All tuners marked bad after RTC failure.")
            return False

        try:
            self._compile(active, rtc_log)
        except (RuntimeError, TimeoutError) as e:
            self._log(f"RTC retry failed: {e}")
            self._mark_all_bad()
            return False

        self._log("RTC retry successful")
        return True

    def run_with_full_bounds(self):
        self.timings = {s.name: None for s in self.steps}
        active = self._active_tuners()
        self._log(f"Benchmark run with {len(active)} active steps")
        try:
            self.backend.profile_benchmark()
        except (RuntimeError, TimeoutError) as e:
            self._log(f"Benchmark failed: {e}")
            self._mark_all_bad()
            return False

        for sTuner in self.steps:
            if sTuner.bad_iteration:
                self.timings[sTuner.name] = float("inf")
                continue
            mean, _ = self.backend.compute_step_mean_time(sTuner.name, sTuner.get_flat_params(), kernel_names=list(sTuner.kernels))
            self.timings[sTuner.name] = mean
        self._log("Timing summary:")
        for k, v in self.timings.items():
            self._log(f"  {k}: {v}")
        return True

    def run_baseline(self, defaults):
        """Trial 0 of every study: benchmark the default configuration (`defaults`: {step: base_header.default_config})
        and add it to the studies, so a study's best trial is never worse than the default. Steps without defaults or
        already holding them (a resumed run) are skipped. A failure is logged and the tuning goes on without it.
        Returns the number of studies that got the baseline."""
        tuners = [s for s in self.steps if s.name in defaults and not s.has_baseline()]
        if not tuners:
            return 0
        self._log(f"Baseline: benchmarking the default configuration of {len(tuners)} steps")
        for sTuner in tuners:
            sTuner.set_baseline(defaults[sTuner.name])
        try:
            self._compile(tuners, os.path.join(self.log_dir, "rtc.log"))
            self.backend.profile_benchmark()
        except (RuntimeError, TimeoutError) as e:
            self._log(f"[WARN] The default configuration failed ({e}): tuning without a baseline")
            return 0
        recorded = 0
        for sTuner in tuners:
            mean, _ = self.backend.compute_step_mean_time(sTuner.name, sTuner.get_flat_params(), kernel_names=list(sTuner.kernels))
            if mean is None or not math.isfinite(mean):
                self._log(f"[WARN] No time measured for {sTuner.name} with its defaults: no baseline for it")
                continue
            sTuner.record_baseline(mean)
            recorded += 1
            self._log(f"  {sTuner.name}: {mean} (default)")
        return recorded

    def run_iteration(self):
        """One full ask -> sample -> compile -> benchmark -> tell cycle.
        Never raises because of a bad configuration: failures are reported to the
        studies as inf (or PRUNED) so the tuning loop keeps going."""
        self.ask()
        self.sample_params()
        self.timings = {s.name: None for s in self.steps}
        if self.rt_compile():
            self.run_with_full_bounds()
        else:
            self._log("Skipping benchmark: no compilable configuration this iteration.")
        self.tell()
        self.reset_bad_iterations()

    def tell(self):
        for sTuner in self.steps:
            value = self.timings.get(sTuner.name)
            if sTuner.bad_iteration or value is None or math.isnan(value):
                value = float("inf")
            sTuner.tell(value)

    def reset_bad_iterations(self):
        for sTuner in self.steps:
            sTuner.bad_iteration = False

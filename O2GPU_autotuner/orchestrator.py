"""One tuning iteration over all steps: sample every step, compile once, benchmark once, report each step's time."""
import logging
import math

log = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, tuners, backend, header_file):
        """tuners: {step: StepTuner}."""
        self.backend = backend
        self.steps = list(tuners.values())
        self.timings = {s.name: None for s in self.steps}
        self.header_file = header_file

    def _collect_params(self, tuners):
        global_config = {}
        for tuner in tuners:
            global_config.update(tuner.get_flat_params())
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
        for tuner in self.steps:
            tuner.bad_iteration = True

    def ask(self):
        for tuner in self.steps:
            tuner.ask()

    def sample_params(self):
        for tuner in self.steps:
            tuner.sample_params()
            if tuner.pruned:
                log.info(f"Step {tuner.name} pruned: no valid configuration left in its search space")

    def _compile(self, tuners):
        global_config = self._collect_params(tuners)
        self.backend.update_param_file(global_config, self.header_file)
        self.backend.rtc()

    def rt_compile(self):
        """Compile the sampled configuration. On failure, mark the offending steps as bad
        and retry with the remaining ones. Returns True if the parameter file now holds a
        configuration that compiles, False if no step is left to benchmark."""
        active = self._active_tuners()
        if not active:
            log.info("No active steps, skipping RTC.")
            return False
        log.info(f"RTC compile with {len(active)} active steps")
        try:
            self._compile(active)
            return True
        except (RuntimeError, TimeoutError) as e:
            log.info(f"RTC compile failed: {e}")

        bad_kernels = self.backend.detect_failing_kernels()
        if not bad_kernels:
            tail = "".join("\n    " + line for line in self._tail(self.backend.rtc_log))
            log.warning(f"Could not detect failing kernels, marking all as bad. Last lines of rtc.log:{tail}")
            self._mark_all_bad()
            return False

        for kernel_name in bad_kernels:
            log.info(f"Detected failing kernel: {kernel_name}")
            for tuner in active:
                entry = tuner.entry_of_kernel(f"krnl_GPUTPC{kernel_name}")
                if entry is None:
                    continue
                if entry in tuner.params:   # a kernel entry (not PAR_*): cap its block size
                    tuner.update_cache_block_size_limit(entry)
                tuner.bad_iteration = True
                log.info(f"Marking tuner as BAD: {tuner.name} ({entry})")

        active = self._active_tuners()
        if not active:
            log.warning("All tuners marked bad after RTC failure.")
            return False

        try:
            self._compile(active)
        except (RuntimeError, TimeoutError) as e:
            log.info(f"RTC retry failed: {e}")
            self._mark_all_bad()
            return False

        log.info("RTC retry successful")
        return True

    def run_with_full_bounds(self):
        self.timings = {s.name: None for s in self.steps}
        active = self._active_tuners()
        log.info(f"Benchmark run with {len(active)} active steps")
        try:
            self.backend.profile_benchmark()
        except (RuntimeError, TimeoutError) as e:
            log.info(f"Benchmark failed: {e}")
            self._mark_all_bad()
            return False

        for tuner in self.steps:
            if tuner.bad_iteration:
                self.timings[tuner.name] = float("inf")
                continue
            self.timings[tuner.name] = tuner.measure()
        log.info("Timing summary:" + "".join(f"\n  {k}: {v}" for k, v in self.timings.items()))
        return True

    def run_baseline(self, defaults):
        """Trial 0 of every study: benchmark the default configuration (`defaults`: {step: base_header.default_config})
        and add it to the studies, so a study's best trial is never worse than the default. Steps without defaults or
        already holding them (a resumed run) are skipped. A failure is logged and the tuning goes on without it.
        Returns the number of studies that got the baseline."""
        tuners = [s for s in self.steps if s.name in defaults and not s.has_baseline()]
        if not tuners:
            return 0
        log.info(f"Baseline: benchmarking the default configuration of {len(tuners)} steps")
        for tuner in tuners:
            tuner.set_baseline(defaults[tuner.name])
        try:
            self._compile(tuners)
            self.backend.profile_benchmark()
        except (RuntimeError, TimeoutError) as e:
            log.warning(f"The default configuration failed ({e}): tuning without a baseline")
            return 0
        recorded = 0
        for tuner in tuners:
            mean = tuner.measure()
            if mean is None or not math.isfinite(mean):
                log.warning(f"No time measured for {tuner.name} with its defaults: no baseline for it")
                continue
            tuner.record_baseline(mean)
            recorded += 1
            log.info(f"  {tuner.name}: {mean} (default)")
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
            log.info("Skipping benchmark: no compilable configuration this iteration.")
        self.tell()
        self.reset_bad_iterations()

    def tell(self):
        for tuner in self.steps:
            value = self.timings.get(tuner.name)
            if tuner.bad_iteration or value is None or math.isnan(value):
                value = float("inf")
            tuner.tell(value)

    def reset_bad_iterations(self):
        for tuner in self.steps:
            tuner.bad_iteration = False

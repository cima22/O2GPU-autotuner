"""Running the ca of a standalone build: parameter dumps, RTC compiles, profiled runs and their kernel traces."""
import csv
import glob
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import numpy as np

from O2GPU_autotuner import base_header, config, environment, o2_checks, traces
from O2GPU_autotuner import gpu as gpu_info  # `gpu` is the device index below

log = logging.getLogger(__name__)

# GPU memory ca allocates (--memSize). It must fit in the GPU's memory.
GPU_MEMORY = 13_000_000_000
EVENTS, RUNS = 3, 4   # default events per ca run and runs of each (the first discarded)
STARTUP_S = 120   # allowance for ca's start-up in the stall timeout of a profiled run


def detect_failing_kernels_amd(log_text):
    """Kernel names (without the krnl_GPUTPC prefix) that hipcc rejected during RTC."""
    if "error:" not in log_text:
        return set()
    return set(re.findall(r"error:.*?'krnl_GPUTPC(\w+)'", log_text))


def detect_failing_kernels_nvidia(log_text):
    """Kernel names (without the krnl_GPUTPC prefix) that ptxas rejected during RTC."""
    if "ptxas error" not in log_text:
        return set()
    return set(re.findall(r"ptxas error.*?Entry function 'krnl_GPUTPC(\w+)'", log_text, re.DOTALL))


def parse_wall_times_ms(output):
    """All `Total Wall Time: <N> us` values printed by `ca` (one per processed event), in ms."""
    return np.array([int(x) for x in re.findall(r"Total Wall Time:\s+([0-9]+) us", output)], dtype=float) / 1000.0


@dataclass(frozen=True)
class Vendor:
    lang: str                       # ca --gpuType
    trace_file: str                 # kernel trace of a profiled run, in the output folder (read by traces.read_trace)
    failing_kernels: Callable       # RTC output -> {kernel that failed to compile}


VENDORS = {
    "amd": Vendor("HIP", "times_raw.csv", detect_failing_kernels_amd),
    "nvidia": Vendor("CUDA", "times_raw.jsonl", detect_failing_kernels_nvidia),
}


def which(program, env=None):
    """shutil.which, but searching the PATH of `env` (the environment the program will run in)."""
    return shutil.which(program, path=(env or os.environ).get("PATH"))


def profiler_command(vendor, output_folder):
    """(profiler, its options before the ca command) writing the kernel trace to `output_folder`."""
    if vendor == "nvidia":
        return "nsys", ["profile", "-o", os.path.join(output_folder, "report.nsys-rep"), "--force-overwrite", "true"]
    return "rocprofv3", ["--kernel-trace", "--output-format", "csv", "-d", output_folder, "-o", "times_raw", "--"]


def run_and_log(cmd, global_log_path, run_log_path=None, timeout=None, env=None, cwd=None):
    """Run `cmd` with its output in `run_log_path` (default: last_run.log next to `global_log_path`), then
    append that to `global_log_path`. Raises TimeoutError / RuntimeError on a stall / non-zero exit."""
    run_fpath = run_log_path or os.path.join(os.path.dirname(os.path.abspath(global_log_path)), "last_run.log")
    try:
        with open(run_fpath, "w") as run_f:
            try:
                result = subprocess.run(cmd, stdout=run_f, stderr=subprocess.STDOUT, timeout=timeout, check=True,
                                        text=True, env=env, cwd=cwd)
                return result.returncode
            except subprocess.TimeoutExpired:
                run_f.write("ERROR: Benchmark stalled and timed out.\n")
                raise TimeoutError("Benchmark timed out")
            except subprocess.CalledProcessError as e:
                run_f.write(f"ERROR: Benchmark crashed. Return code: {e.returncode}\n")
                raise RuntimeError(f"Benchmark crashed with return code {e.returncode}")
    finally:
        # Keep the output of failed runs too; never append a log onto itself.
        if os.path.abspath(run_fpath) != os.path.abspath(global_log_path):
            with open(global_log_path, "a") as global_f, open(run_fpath, "r") as run_f:
                shutil.copyfileobj(run_f, global_f)


class BenchmarkBackend:
    def __init__(self, output_folder, backend="auto", num_runs=RUNS, env=None, ca_dir=None, gpu=None, dataset=None,
                 num_events=None, sync=False):
        """dataset: directory in <ca_dir>/events that ca runs on. num_events: `ca -n`, None or <= 0: all its events.
        ca processes each event `num_runs` times in a row (`ca --runs`); the first of them is a warm-up (warm).
        env: environment for every external program (ca, root, profilers, compilers), e.g. from
        O2GPU_autotuner.environment.capture_env(). None means: inherit this process' environment.
        ca_dir: directory of the standalone build (./ca, events/, include/GPU, share/GPU; default: config.workdir()).
        ca and root run with it as current directory; this process never changes its own.
        gpu: device index passed to ca (--gpuDevice) and used by the device query; None: ca's automatic choice.
        sync: run ca with --sync (settings of the synchronous reconstruction).
        A run writes only to output_folder, its scratch files to <output_folder>/work/ (rewritten header, parameter
        dump, RTC cache) and its logs to <output_folder>/logs/, so several runs can share a build and a node."""
        self.env = env
        self.output_folder = os.path.realpath(output_folder)
        self.ca_dir = os.path.realpath(ca_dir) if ca_dir else config.workdir()
        self.gpu = gpu
        self.scratch = os.path.join(self.output_folder, "work")
        os.makedirs(self.scratch, exist_ok=True)
        self.log_dir = config.log_dir(self.output_folder)
        self.ca_log = os.path.join(self.log_dir, "ca.log")       # output of every ca and root run
        self.rtc_log = os.path.join(self.log_dir, "rtc.log")     # output of the last RTC
        self.param_dump = os.path.join(self.scratch, "parameters.out")
        self.rtc_cache_dir = os.path.join(self.scratch, "rtccache")
        shutil.rmtree(self.rtc_cache_dir, ignore_errors=True)   # start from a clean cache, as before
        os.makedirs(self.rtc_cache_dir, exist_ok=True)
        self.num_runs = num_runs
        self.num_events = num_events
        self.dataset = dataset
        self.sync = sync
        self.mem_size = GPU_MEMORY
        self.vendor = backend if backend != "auto" else gpu_info.detect_vendor()   # "amd" or "nvidia"
        if self.vendor not in VENDORS:
            raise RuntimeError(f"Unknown GPU backend {self.vendor!r}: could not detect the GPU vendor (see the warnings above). "
                               "Pass --backend amd or --backend nvidia to set it explicitly.")
        self.warp_size, self.limits, self.pci = gpu_info.device_limits(self.vendor, self.env, self.gpu or 0)
        self.monitor = gpu_info.Monitor(self.vendor, self.pci, self.env)
        self.gpu_samples_csv = os.path.join(self.log_dir, "gpu_samples.csv")   # every sample of every profiled run
        self.last_run = {}    # of the last profiled run: its start time (run_start, unix s) and gpu.summarize stats
        self._views = None    # the events of the last profiled run's trace, read once (trace_views)
        self.gpu_lang = VENDORS[self.vendor].lang
        self.trace_file = os.path.join(self.output_folder, VENDORS[self.vendor].trace_file)
        self.profiler, self.profiler_options = profiler_command(self.vendor, self.output_folder)
        if not which(self.profiler, self.env):
            log.warning(f"{self.profiler} not found in the environment of ca: profiled runs will fail.")

    def detect_failing_kernels(self):
        """{kernel} that failed to compile in the last RTC (rtc_log)."""
        if not os.path.exists(self.rtc_log):
            return set()
        with open(self.rtc_log, errors="replace") as f:
            return VENDORS[self.vendor].failing_kernels(f.read())

    # ------------------------------------------------------------------ ca

    def _ca(self, *args):
        """Command running the ca of ca_dir on the selected GPU, with `args`. Run it with cwd=self.ca_dir:
        ca reads events/<dataset> relative to its current directory."""
        command = [os.path.join(self.ca_dir, "ca"), *(["--sync"] if self.sync else []),
                   "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.mem_size)]
        if self.gpu is not None:
            command += ["--gpuDevice", str(self.gpu)]
        return command + list(args)

    def _rtc_cache_options(self, cache_dir=None):
        return ["--RTCcacheOutput", "1", "--RTCTECHcacheFolder", os.path.join(cache_dir or self.rtc_cache_dir, "")]

    def _events_options(self):
        """-e <dataset>, the number of events (-n, default all) and of runs of each event (--runs)."""
        options = ["-e", self.dataset, "--preloadEvents", "--runs", str(self.num_runs)]
        return options + (["-n", str(self.num_events)] if self.num_events and self.num_events > 0 else [])

    def _processings(self):
        """Events times runs, for the stall timeouts (an unknown number of events counts as one)."""
        return (self.num_events if self.num_events and self.num_events > 0 else 1) * self.num_runs

    def warm(self, values):
        """`values` per processing (ca's order: each event num_runs times in a row) without the first run of each event,
        a warm-up; all of them with a single run."""
        return values if self.num_runs < 2 else [v for i, v in enumerate(values) if i % self.num_runs]

    def _dataset_command(self, dump, *options, cache_dir=None):
        """ca on the dataset with the launch bounds of the parameter dump `dump`, RTC-compiled (or loaded from the RTC
        cache in `cache_dir`, default this run's)."""
        return self._ca(*self._events_options(), "--RTCenable", "1", *self._rtc_cache_options(cache_dir),
                        "--RTCTECHloadLaunchBoundsFromFile", dump, *options)

    def rtc(self, dump=None, cache_dir=None):
        """Run-time compile the kernels with the launch bounds of the parameter dump `dump` (default: this run's) into
        the RTC cache in `cache_dir` (default: this run's), which profile_benchmark then loads without compiling.
        Raises RuntimeError / TimeoutError if compilation fails. rtc_log holds only this attempt's output, so the failing
        kernels can be read from it (detect_failing_kernels); every attempt is also appended to rtc_history.log."""
        history = os.path.join(self.log_dir, "rtc_history.log")
        # Empty cache: this configuration is always compiled, so rtc_log shows its failing kernels
        cache_dir = cache_dir or self.rtc_cache_dir
        shutil.rmtree(cache_dir, ignore_errors=True)
        os.makedirs(cache_dir)
        # With the dataset, whose settings are compiled in (with --noEvents, ca disables dE/dx). No event is read:
        # runTest 2 exits after compiling.
        command = self._dataset_command(dump or self.param_dump, "--RTCTECHrunTest", "2", cache_dir=cache_dir)
        with open(history, "a") as f:
            f.write(f"\n===== RTC {datetime.now().isoformat(sep=' ', timespec='seconds')}: {' '.join(command)}\n")
        run_and_log(command, history, run_log_path=self.rtc_log, timeout=120, env=self.env, cwd=self.ca_dir)

    def print_launch_bounds(self, timeout=300):
        """ca's output listing the launch bounds and GPUCA_PAR_* values this build uses on this GPU
        (`--RTCTECHprintLaunchBounds 2` prints them and exits before compiling). Parse it with
        base_header.parse_printed_defines; ca's return code is not meaningful here."""
        command = self._ca("--noEvents", "--RTCenable", "1", "--RTCTECHrunTest", "2", "--RTCTECHprintLaunchBounds", "2")
        result = subprocess.run(command, capture_output=True, text=True, env=self.env, timeout=timeout, cwd=self.ca_dir)
        return result.stdout + result.stderr

    def run_ca(self, dump, *options, log_path, timeout, global_log=None):
        """Run ca on the dataset with the launch bounds of `dump` and the extra `options`. Its output goes to `log_path`
        and is appended to `global_log` (default: ca.log). Raises RuntimeError / TimeoutError."""
        run_and_log(self._dataset_command(dump, *options), global_log or self.ca_log, run_log_path=log_path,
                    timeout=timeout, env=self.env, cwd=self.ca_dir)

    def profile_benchmark(self, dump=None, cache_dir=None):
        """Run ca on the dataset under the profiler with the parameter dump `dump` (default: this run's) and the RTC cache
        in `cache_dir` (default: this run's; a cache holds one compiled configuration, so give each dump its own when
        alternating between them). The kernel trace is in trace_file; the GPU's clocks, temperature and power during
        the run in last_run and gpu_samples.csv."""
        command = [self.profiler, *self.profiler_options,
                   *self._dataset_command(dump or self.param_dump, cache_dir=cache_dir)]
        # stall check: start-up (loading the RTC cache, preloading the events) + a budget per event or run
        timeout = STARTUP_S + 60 * self._processings()
        self._views = None
        self.last_run = {"run_start": round(time.time(), 3)}
        self.monitor.start()
        try:
            run_and_log(command, self.ca_log, timeout=timeout, env=self.env, cwd=self.ca_dir)
        finally:
            self._record_gpu_samples(self.monitor.stop())
        self._postprocess_profiler_output()

    def _record_gpu_samples(self, samples):
        """Summarize a run's GPU samples into last_run (logged), and append them to gpu_samples.csv."""
        if not samples:
            return
        self.last_run.update(gpu_info.summarize(samples))
        log.info("GPU during the run: " + ", ".join(f"{k[len('gpu_'):]} {v}" for k, v in self.last_run.items()
                                                     if k.startswith("gpu_")))
        new = not os.path.exists(self.gpu_samples_csv)
        with open(self.gpu_samples_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run_start", "t", *gpu_info.SAMPLE_FIELDS])
            if new:
                writer.writeheader()
            writer.writerows({"run_start": self.last_run["run_start"], **s} for s in samples)

    def _postprocess_profiler_output(self):
        """Bring the profiler's kernel trace to trace_file."""
        if self.profiler == "rocprofv3":
            written = os.path.join(self.output_folder, "times_raw_kernel_trace.csv")
            if not os.path.isfile(written):      # another output layout: take the newest kernel trace below the folder
                found = glob.glob(os.path.join(self.output_folder, "**", "*kernel_trace.csv"), recursive=True)
                written = max(found, key=os.path.getmtime) if found else None
            if written is None:
                raise RuntimeError(f"rocprofv3 wrote no kernel trace (*kernel_trace.csv) below {self.output_folder}")
            os.replace(written, self.trace_file)
        else:   # nsys
            report_file = os.path.join(self.output_folder, "report.nsys-rep")
            if os.path.isfile(report_file):
                command = ["nsys", "export", "--type", "jsonlines", "--output", self.trace_file, "--include-json", "1",
                           "-f", "1", report_file]
                with open(self.ca_log, "a") as f:
                    subprocess.run(command, cwd=self.output_folder, stdout=f, stderr=f, env=self.env)

    def trace_views(self):
        """The kernel trace of the last profiled run, split into events (traces.split_events) without the warm-up runs
        (warm); read once per run."""
        if self._views is None:
            self._views = self.warm(traces.split_events(traces.read_trace(self.trace_file)))
        return self._views

    def busy_times_ms(self, kernel_names):
        """Per event of the last profiled run, the busy time (ms) of the kernels `kernel_names` (trace names)."""
        return traces.step_durations_ms(self.trace_views(), kernel_names)

    def max_scratch_bytes(self):
        """Largest scratch (stack) memory per thread of a kernel in the last profiled run's trace, 0 if unknown."""
        return traces.max_scratch_bytes(self.trace_file)

    def get_wall_times(self, dump=None, cache_dir=None, options=()):
        """Run `ca` once without profiler, with the extra `options`, and return the wall times (ms) it prints, without
        the warm-up runs (warm). With `cache_dir`, the kernels of `dump` are loaded from that RTC cache."""
        if cache_dir:
            command = self._dataset_command(dump, *options, cache_dir=cache_dir)
        else:
            command = self._ca(*self._events_options(), "--RTCenable", "1", *options)
            if dump:
                command += ["--RTCTECHloadLaunchBoundsFromFile", dump]
        # stall timeout check: RTC compilation + per event/run budget
        timeout = 120 + 60 * self._processings()
        last_run = os.path.join(self.log_dir, "last_run.log")
        run_and_log(command, self.ca_log, run_log_path=last_run, timeout=timeout, env=self.env, cwd=self.ca_dir)
        with open(last_run, errors="replace") as f:
            return np.array(self.warm(parse_wall_times_ms(f.read())))

    # ------------------------------------------------------------------ parameter dumps

    def update_param_file(self, kernels_config, filename, modified_header_path=None, dump_path=None):
        """Write `filename` with `kernels_config` applied (base_header.rewrite_header) to this run's scratch folder, and
        dump it with ROOT to the binary parameter file ca loads: `dump_path`, default this run's parameter dump.
        `modified_header_path`: also keep a copy of the rewritten header there. ROOT's output goes to ca.log."""
        header = os.path.join(self.scratch, os.path.basename(filename))
        with open(filename, "r") as f:
            text = f.read()
        with open(header, "w") as f:
            f.write(base_header.rewrite_header(text, kernels_config))
        if modified_header_path is not None:
            shutil.copyfile(header, modified_header_path)
        output = os.path.abspath(dump_path) if dump_path else self.param_dump
        command = ["root", "-l", "-b"]
        macro_input = self.dump_macro_input(header, output)
        with open(self.ca_log, "a") as f:
            subprocess.run(command, input=macro_input, text=True, check=True, env=self.env, cwd=self.ca_dir,
                           stdout=f, stderr=subprocess.STDOUT)

    def dump_macro_input(self, header, output):
        """Lines given to `root -l -b` to dump `header` into the binary parameter file `output`, as in the usage notes
        of share/GPU/tools/dumpGPUDefParam.C (the header is included through the PARAMETER_FILE define)."""
        include = os.path.join(self.ca_dir, "include", "GPU")
        macro = os.path.join(self.ca_dir, "share", "GPU", "tools", "dumpGPUDefParam.C")
        return (f'#define PARAMETER_FILE "{header}"\n'
                f'gInterpreter->AddIncludePath("{include}");\n'
                f'.x {macro}("{output}")\n'
                '.q\n')


# --------------------------------------------------------------------------- setup of o2gpu-tune and o2gpu-steps

def add_run_options(parser):
    """The options of o2gpu-tune and o2gpu-steps that choose the build, the GPU, the dataset and the base header."""
    parser.add_argument("--dataset", default=None,
                        help=f"Dataset to run on: a directory in <workdir>/events (default: ${config.DATASET_VAR})")
    parser.add_argument("--nEvents", type=int, default=EVENTS,
                        help=f"Events of the dataset per ca run, 0: all (default: {EVENTS})")
    parser.add_argument("--runs", type=int, default=RUNS,
                        help=f"Runs of each event per ca run; the first is a discarded warm-up (default: {RUNS})")
    parser.add_argument("--sync", action="store_true",
                        help="Run ca with --sync, the settings of the synchronous reconstruction (default: without)")
    parser.add_argument("--backend", default="auto", help="Force a backend: auto, nvidia, amd")
    parser.add_argument("--workdir", default=None,
                        help=f"Directory of the standalone build containing ca, events/, include/GPU and share/GPU "
                             f"(default: ${config.WORKDIR_VAR}, else ../standalone next to this repository)")
    parser.add_argument("--gpu", default=None,
                        help=f"GPU device index used by ca (--gpuDevice) and the device queries (default: ${config.GPU_VAR}, "
                             "else ca's automatic choice). Runs on different GPUs can share a build: give each its own --output.")
    parser.add_argument("--parameter-file", default=None,
                        help="Base header: the defaults, and the links between kernels and parameters. "
                             f"Default: ${config.PARAMETER_FILE_VAR}, else generated from the defaults of ca "
                             f"(--RTCTECHprintLaunchBounds) into <output>/{base_header.HEADER_NAME}.")
    parser.add_argument("--env-setup", default=None,
                        help="Shell snippet preparing the environment for ca/root/profilers, e.g. "
                             "'cd ~/alice && source O2/GPU/GPUTracking/Standalone/cmake/prepare.sh', or 'none'. "
                             f"Default: ${environment.ENV_VAR}, else prepare.sh of the O2 checkout that the src "
                             "link in the workdir points to, else the current environment.")


def prepare_run(args, output_dir):
    """(backend, base header, environment setup used) from the options of add_run_options: the environment is loaded,
    the build checked for known O2 bugs, and the base header generated from ca's defaults unless one is given.
    Raises RuntimeError, ValueError, OSError or subprocess.SubprocessError."""
    workdir = config.workdir(args.workdir)
    gpu = config.gpu(args.gpu)
    dataset = config.dataset(args.dataset)
    explicit_parameter_file = config.parameter_file(args.parameter_file)
    env, env_setup = environment.resolve_and_load(args.env_setup, workdir)
    config.check_dataset(workdir, dataset)
    if args.runs < 1:
        raise ValueError("--runs must be >= 1")
    backend = BenchmarkBackend(output_dir, backend=args.backend, env=env, ca_dir=workdir, gpu=gpu, dataset=dataset,
                               num_events=args.nEvents, num_runs=args.runs, sync=args.sync)
    o2_dir = environment.find_o2_dir(workdir)
    o2_checks.warn_about_bugs(workdir, o2_dir, backend.vendor)
    if explicit_parameter_file:
        if not os.path.isfile(explicit_parameter_file):
            raise ValueError(f"Parameter file not found: {explicit_parameter_file}")
        parameter_file = explicit_parameter_file
    else:
        parameter_file = base_header.generate_base_header(backend, output_dir, o2_dir)
    return backend, parameter_file, env_setup

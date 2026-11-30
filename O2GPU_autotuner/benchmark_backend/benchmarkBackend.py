"""Running the ca of a standalone build: parameter dumps, RTC compiles, profiled runs and their kernel traces."""
import glob
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from O2GPU_autotuner import config
from O2GPU_autotuner import gpu as gpu_info  # `gpu` is the device index below
from O2GPU_autotuner.benchmark_backend import parsing

# GPU memory ca allocates (--memSize). It must fit in the GPU's memory.
GPU_MEMORY = 13_000_000_000


@dataclass(frozen=True)
class Vendor:
    lang: str                       # ca --gpuType
    trace_file: str                 # kernel trace of a profiled run, in the output folder
    parse_trace: Callable           # trace file -> kernel table (parsing.TRACE_COLUMNS)
    failing_kernels: Callable       # RTC output -> {kernel that failed to compile}


VENDORS = {
    "amd": Vendor("HIP", "times_raw.csv", parsing.parse_amd_trace, parsing.detect_failing_kernels_amd),
    "nvidia": Vendor("CUDA", "times_raw.jsonl", parsing.parse_nvidia_trace, parsing.detect_failing_kernels_nvidia),
}


def profiler_command(vendor, env, output_folder):
    """(profiler, its options before the ca command) writing the kernel trace to `output_folder`. On AMD rocprofv3
    (ROCm >= 7 has no rocprofv2), else rocprofv2."""
    if vendor == "nvidia":
        return "nsys", ["profile", "-o", os.path.join(output_folder, "report.nsys-rep"), "--force-overwrite", "true"]
    if gpu_info.which("rocprofv3", env) or not gpu_info.which("rocprofv2", env):
        return "rocprofv3", ["--kernel-trace", "--output-format", "csv", "-d", output_folder, "-o", "times_raw", "--"]
    return "rocprofv2", ["--hip-activity", "-o", "times_raw", "-d", output_folder]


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
    def __init__(self, output_folder, backend="auto", num_runs=3, env=None, ca_dir=None, gpu=None):
        """num_runs: `ca --runs` when no number of events is set.
        env: environment for every external program (ca, root, profilers, compilers), e.g. from
        O2GPU_autotuner.environment.capture_env(). None means: inherit this process' environment.
        ca_dir: directory of the standalone build (./ca, events/, include/GPU, share/GPU; default: config.workdir()).
        ca and root run with it as current directory; this process never changes its own.
        gpu: device index passed to ca (--gpuDevice) and used by the device query; None: ca's automatic choice.
        A run writes only to output_folder, its scratch files to <output_folder>/work/ (rewritten header, parameter
        dump, RTC cache) and its logs to <output_folder>/logs/, so several runs can share a build and a node."""
        self.env = env
        self.output_folder = os.path.realpath(output_folder)
        self.ca_dir = os.path.realpath(ca_dir) if ca_dir else config.workdir()
        self.gpu = gpu
        self.scratch = os.path.join(self.output_folder, "work")
        os.makedirs(self.scratch, exist_ok=True)
        self.log_dir = config.log_dir(self.output_folder)
        self.benchmark_backend_log = os.path.join(self.log_dir, 'benchmark_backend.log')
        self.param_dump = os.path.join(self.scratch, "parameters.out")
        self.rtc_cache_dir = os.path.join(self.scratch, "rtccache")
        shutil.rmtree(self.rtc_cache_dir, ignore_errors=True)   # start from a clean cache, as before
        os.makedirs(self.rtc_cache_dir, exist_ok=True)
        self.num_runs = num_runs
        self.num_events = None
        self.dataset = None
        self.vRAM = GPU_MEMORY
        self.backend = backend if backend != "auto" else gpu_info.detect_vendor(self.env)
        if self.backend not in VENDORS:
            raise RuntimeError(f"Unknown GPU backend {self.backend!r}: could not detect the GPU vendor (see the warnings above). "
                               "Pass --backend amd or --backend nvidia to set it explicitly.")
        self.warpSize, self.GPUlimits = gpu_info.device_limits(self.backend, self.env, self.gpu or 0)
        self.vendor = VENDORS[self.backend]
        self.gpu_lang = self.vendor.lang
        self.trace_file = os.path.join(self.output_folder, self.vendor.trace_file)
        self.profiler, self.profiler_options = profiler_command(self.backend, self.env, self.output_folder)
        if not gpu_info.which(self.profiler, self.env):
            print(f"[WARN] {self.profiler} not found in the environment of ca: profiled runs will fail.")

    def detectFailingKernels(self, log_file):
        """{kernel} that failed to compile, from the RTC output in `log_file`."""
        if not os.path.exists(log_file):
            return set()
        with open(log_file, errors="replace") as f:
            return self.vendor.failing_kernels(f.read())

    # ------------------------------------------------------------------ ca

    def _ca(self, *args):
        """Command running the ca of ca_dir on the selected GPU, with `args`. Run it with cwd=self.ca_dir:
        ca reads events/<dataset> relative to its current directory."""
        command = [os.path.join(self.ca_dir, "ca"), "--sync", "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.vRAM)]
        if self.gpu is not None:
            command += ["--gpuDevice", str(self.gpu)]
        return command + list(args)

    def _rtc_cache_options(self):
        return ["--RTCcacheOutput", "1", "--RTCTECHcacheFolder", os.path.join(self.rtc_cache_dir, "")]

    def _events_options(self):
        """-e <dataset> and the number of events (-n) or of runs over the dataset (--runs)."""
        options = ["-e", self.dataset, "--preloadEvents"]
        if self.num_events and self.num_events > 0:
            return options + ["-n", str(self.num_events)]
        return options + ["--runs", str(self.num_runs)]

    def _dataset_command(self, dump, *options, rtc_cache=True):
        """ca on the dataset with the launch bounds of the parameter dump `dump`, RTC-compiled."""
        return self._ca(*self._events_options(), "--RTCenable", "1",
                        *(self._rtc_cache_options() if rtc_cache else []),
                        "--RTCTECHloadLaunchBoundsFromFile", dump, *options)

    def rtc(self, dump=None, rtc_cache=True, log_file=None):
        """Run-time compile the kernels with the launch bounds in `dump` (default: this run's parameter dump).
        Raises RuntimeError / TimeoutError if compilation fails.
        `log_file` (default rtc.log) holds only this attempt's output, so the failing kernels can be read from it;
        every attempt is also appended to rtc_history.log; both are in the log folder."""
        rtc_log = log_file or os.path.join(self.log_dir, "rtc.log")
        history = os.path.join(self.log_dir, "rtc_history.log")
        command = self._ca("--noEvents", "--RTCenable", "1", "--RTCTECHrunTest", "2",
                           "--RTCTECHloadLaunchBoundsFromFile", dump or self.param_dump)
        if rtc_cache:
            command += self._rtc_cache_options()
        with open(history, "a") as f:
            f.write(f"\n===== RTC {datetime.now().isoformat(sep=' ', timespec='seconds')}: {' '.join(command)}\n")
        run_and_log(command, history, run_log_path=rtc_log, timeout=120, env=self.env, cwd=self.ca_dir)

    def print_launch_bounds(self, timeout=300):
        """ca's output listing the launch bounds and GPUCA_PAR_* values this build uses on this GPU
        (`--RTCTECHprintLaunchBounds 2` prints them and exits before compiling). Parse it with
        base_header.parse_printed_defines; ca's return code is not meaningful here."""
        command = self._ca("--noEvents", "--RTCenable", "1", "--RTCTECHrunTest", "2", "--RTCTECHprintLaunchBounds", "2")
        result = subprocess.run(command, capture_output=True, text=True, env=self.env, timeout=timeout, cwd=self.ca_dir)
        return result.stdout + result.stderr

    def run_ca(self, dump, *options, log, timeout, global_log=None):
        """Run ca on the dataset with the launch bounds of `dump` and the extra `options`. Its output goes to `log`
        and is appended to `global_log` (default: benchmark_backend.log). Raises RuntimeError / TimeoutError."""
        run_and_log(self._dataset_command(dump, *options), global_log or self.benchmark_backend_log, run_log_path=log,
                    timeout=timeout, env=self.env, cwd=self.ca_dir)

    def profile_benchmark(self):
        """Run ca on the dataset under the profiler with this run's parameter dump: the kernel trace is in trace_file."""
        command = [self.profiler, *self.profiler_options, *self._dataset_command(self.param_dump)]
        timeout = 60 * self.num_events if self.num_events and self.num_events > 1 else 60 * self.num_runs  # stall check
        run_and_log(command, self.benchmark_backend_log, timeout=timeout, env=self.env, cwd=self.ca_dir)
        self._postprocess_profiler_output()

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
        elif self.profiler == "rocprofv2":
            api_trace = os.path.join(self.output_folder, "hip_api_trace_times_raw.csv")
            if os.path.isfile(api_trace):
                os.remove(api_trace)
            hcc_ops_file = os.path.join(self.output_folder, "hcc_ops_trace_times_raw.csv")
            if os.path.isfile(hcc_ops_file):
                os.rename(hcc_ops_file, self.trace_file)
        else:   # nsys
            report_file = os.path.join(self.output_folder, "report.nsys-rep")
            if os.path.isfile(report_file):
                command = ["nsys", "export", "--type", "jsonlines", "--output", self.trace_file, "--include-json", "1",
                           "-f", "1", report_file]
                with open(self.benchmark_backend_log, "a") as f:
                    subprocess.run(command, cwd=self.output_folder, stdout=f, stderr=f, env=self.env)

    def trace_views(self):
        """The kernel trace of the last profiled run, split into events (parsing.split_events)."""
        return parsing.split_events(self.vendor.parse_trace(self.trace_file))

    def busy_times_ms(self, kernel_names):
        """Per event of the last profiled run, the busy time (ms) of the kernels `kernel_names` (trace names)."""
        return parsing.step_durations_ms(self.trace_views(), kernel_names)

    def get_sync_wall_times(self, dump=None):
        """Run `ca` once without profiler and return the per-event wall times (ms) it prints."""
        command = self._ca(*self._events_options(), "--RTCenable", "1")
        if dump:
            command += ["--RTCTECHloadLaunchBoundsFromFile", dump]
        # stall timeout check: RTC compilation (no cache here) + per event/run budget
        timeout = 120 + 60 * (self.num_events if self.num_events and self.num_events > 0 else self.num_runs)
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True, env=self.env,
                                    cwd=self.ca_dir)
            output = result.stdout
        except subprocess.TimeoutExpired:
            with open(self.benchmark_backend_log, 'a') as f:
                f.write("ERROR: Benchmark stalled and timed out.\n")
            raise TimeoutError("Benchmark timed out")
        except subprocess.CalledProcessError as e:
            with open(self.benchmark_backend_log, 'a') as f:
                f.write(f"ERROR: Benchmark crashed. Return code: {e.returncode}\n")
            raise RuntimeError(f"Benchmark crashed with return code {e.returncode}")

        with open(self.benchmark_backend_log, 'a') as f:
            f.write(output)
        return parsing.parse_wall_times_ms(output)

    # ------------------------------------------------------------------ parameter dumps

    def update_param_file(self, kernels_config, filename, modified_header_path=None, dump_path=None, log_file=None):
        """Write `filename` with `kernels_config` applied (parsing.rewrite_header) to this run's scratch folder, and
        dump it with ROOT to the binary parameter file ca loads: `dump_path`, default this run's parameter dump.
        `modified_header_path`: also keep a copy of the rewritten header there."""
        header = os.path.join(self.scratch, os.path.basename(filename))
        with open(filename, "r") as f:
            text = f.read()
        with open(header, "w") as f:
            f.write(parsing.rewrite_header(text, kernels_config))
        if modified_header_path is not None:
            shutil.copyfile(header, modified_header_path)
        output = os.path.abspath(dump_path) if dump_path else self.param_dump
        command = ["root", "-l", "-b"]
        macro_input = self.dump_macro_input(header, output)
        if log_file:
            with open(log_file, "a") as f:
                subprocess.run(command, input=macro_input, text=True, check=True, env=self.env, cwd=self.ca_dir,
                               stdout=f, stderr=subprocess.STDOUT)
        else:
            subprocess.run(command, input=macro_input, text=True, check=True, env=self.env, cwd=self.ca_dir)

    def dump_macro_input(self, header, output):
        """Lines given to `root -l -b` to dump `header` into the binary parameter file `output`, as in the usage notes
        of share/GPU/tools/dumpGPUDefParam.C (the header is included through the PARAMETER_FILE define)."""
        include = os.path.join(self.ca_dir, "include", "GPU")
        macro = os.path.join(self.ca_dir, "share", "GPU", "tools", "dumpGPUDefParam.C")
        return (f'#define PARAMETER_FILE "{header}"\n'
                f'gInterpreter->AddIncludePath("{include}");\n'
                f'.x {macro}("{output}")\n'
                '.q\n')

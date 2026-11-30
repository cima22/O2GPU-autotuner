import csv
import glob
import os
import shutil
import subprocess
import tempfile
from datetime import datetime

from O2GPU_autotuner import base_header, config
from O2GPU_autotuner.benchmark_backend import parsing

def _describe_failure(error):
    """Short reason for a failed subprocess (not the whole command, which can be a long shell snippet)."""
    if isinstance(error, subprocess.CalledProcessError):
        return f"exit status {error.returncode}"
    if isinstance(error, subprocess.TimeoutExpired):
        return f"timed out after {error.timeout} s"
    return str(error)


def _stderr_tail(error, lines=5):
    """The last lines of a failed subprocess' stderr, formatted for a warning (empty when there is none)."""
    stderr = getattr(error, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    tail = (stderr or "").strip().splitlines()[-lines:]
    return "".join("\n    " + line for line in tail)


# Device properties printed by the query program (see _device_query), in this order.
DEVICE_FIELDS = ("warp_size", "multiprocessors", "max_threads_per_sm", "max_threads_per_block", "registers_per_sm",
                 "shared_mem_per_sm", "max_blocks_per_sm")
DEFAULT_LIMITS = {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "registers_per_sm": 65536,
                  "shared_mem_per_sm": 102400, "max_blocks_per_sm": 24}
_QUERY = {   # vendor: (header, property struct, getter, compiler, source extension)
    "amd": ("hip/hip_runtime.h", "hipDeviceProp_t", "hipGetDeviceProperties", "hipcc", ".cpp"),
    "nvidia": ("cuda_runtime.h", "cudaDeviceProp", "cudaGetDeviceProperties", "nvcc", ".cu"),
}
_QUERY_SOURCE = """#include <{header}>
#include <stdio.h>
int main() {{
  {prop} p;
  if ({get}(&p, {device}) != 0) return 1;
  printf("%d %d %d %d %d %d %d\\n", p.warpSize, p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock,
         p.regsPerMultiprocessor, (int)p.sharedMemPerMultiprocessor, p.maxBlocksPerMultiProcessor);
  return 0;
}}
"""


class BenchmarkBackend:
    def __init__(self, output_folder, backend="auto", debug=False, num_runs=3, env=None, ca_dir=None, gpu=None):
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
        self.debug = debug
        self.vRAM = 13000000000
        self.backend = backend if backend != "auto" else BenchmarkBackend._detect_GPUs_vendor(self.debug, self.env)
        if self.backend not in ["amd", "nvidia"]:
            raise RuntimeError(f"Unknown GPU backend {self.backend!r}: could not detect the GPU vendor (see the warnings above). "
                               "Pass --backend amd or --backend nvidia to set it explicitly.")
        self.warpSize, self.GPUlimits = BenchmarkBackend.device_limits(self.backend, self.env, self.gpu or 0)
        if self.backend == "amd":
            # ROCm >= 7 ships only rocprofv3; rocprofv2 for older ROCm. Both end as <output>/times_raw.csv.
            self.profiler = "rocprofv3" if self._which("rocprofv3", self.env) or not self._which("rocprofv2", self.env) else "rocprofv2"
            if self.profiler == "rocprofv3":
                self.profiler_options = ["--kernel-trace", "--output-format", "csv", "-d", self.output_folder,
                                         "-o", "times_raw", "--"]
            else:
                self.profiler_options = ["--hip-activity", "-o", "times_raw", "-d", self.output_folder]
            self.gpu_lang = "HIP"
            self._get_df_from_raw = self._AMD_get_df_from_raw
            self.detectFailingKernels = self._AMD_detectFailingKernels
        if self.backend == "nvidia":
            self.profiler = "nsys"
            self.profiler_options = ["profile", "-o", os.path.join(self.output_folder, 'report.nsys-rep'), "--force-overwrite", "true"]
            self.gpu_lang = "CUDA"
            self._get_df_from_raw = self._NVIDIA_get_df_from_raw
            self.detectFailingKernels = self._NVIDIA_detectFailingKernels
        try:
            BenchmarkBackend._detect_profiler(self.profiler, self.env)
        except FileNotFoundError as e:
            print("Profiler not found! Please ensure it is installed and in your PATH.")

    @staticmethod
    def _which(program, env=None):
        """shutil.which, but searching the PATH of `env` (the environment the program will run in)."""
        return shutil.which(program, path=(env or os.environ).get("PATH"))

    PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd"}
    GPU_PCI_CLASSES = ("0x03", "0x12")      # display controllers, processing accelerators

    @staticmethod
    def _read_id(path):
        try:
            with open(path) as f:
                return f.read().strip().lower()
        except OSError:
            return ""

    @staticmethod
    def _vendors_from_sysfs(drm_root="/sys/class/drm", pci_root="/sys/bus/pci/devices"):
        """GPU vendors from the PCI vendor ids of the DRM devices and of the PCI display / accelerator devices (found
        even if no DRM node is set up for them). Needs no external program, so no environment."""
        ids = [BenchmarkBackend._read_id(v) for v in glob.glob(os.path.join(drm_root, "card*", "device", "vendor"))]
        for device in glob.glob(os.path.join(pci_root, "*")):
            if BenchmarkBackend._read_id(os.path.join(device, "class")).startswith(BenchmarkBackend.GPU_PCI_CLASSES):
                ids.append(BenchmarkBackend._read_id(os.path.join(device, "vendor")))
        return {BenchmarkBackend.PCI_VENDORS[i] for i in ids if i in BenchmarkBackend.PCI_VENDORS}

    @staticmethod
    def _vendor_from_smi(env=None):
        """The vendor whose management tool (nvidia-smi, rocm-smi) runs successfully in `env`, else None."""
        for vendor, tool, args in (("nvidia", "nvidia-smi", []), ("amd", "rocm-smi", []), ("amd", "amd-smi", ["list"])):
            if not BenchmarkBackend._which(tool, env):
                continue
            try:
                subprocess.run([tool, *args], capture_output=True, text=True, check=True, env=env, timeout=120)
                return vendor
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
                where = "the prepared environment" if env is not None else "the tuner's environment"
                print(f"[WARN] {tool} found but failed in {where}: {_describe_failure(e)}{_stderr_tail(e)}")
        return None

    @staticmethod
    def _detect_GPUs_vendor(debug=False, env=None, drm_root="/sys/class/drm", pci_root="/sys/bus/pci/devices"):
        """The GPU vendor: from sysfs when unambiguous, else from nvidia-smi / rocm-smi / amd-smi. Those are system
        tools, so they run in this process' environment first and only then in `env` (the prepared ALICE environment,
        where rocm-smi, a Python script, would run with ALICE's python3)."""
        vendors = BenchmarkBackend._vendors_from_sysfs(drm_root, pci_root)
        if len(vendors) == 1:
            vendor = vendors.pop()
        else:
            vendor = BenchmarkBackend._vendor_from_smi(None)
            if vendor is None and env is not None:
                vendor = BenchmarkBackend._vendor_from_smi(env)
            if vendor is None:
                print(f"[WARN] GPU vendor: sysfs shows {', '.join(sorted(vendors)) or 'no AMD or NVIDIA GPU'} "
                      f"({drm_root}, {pci_root}), and no nvidia-smi, rocm-smi or amd-smi ran successfully.")
        if debug and vendor:
            print(f"Detected {vendor.upper()} GPU(s)")
        return vendor

    @staticmethod
    def _device_query(vendor, env=None, device=0, timeout=300):
        """{field: value} (DEVICE_FIELDS) of GPU `device`, from a small program compiled with hipcc / nvcc in a private
        temporary directory. On failure, warns with the error and returns None."""
        header, prop, getter, compiler, ext = _QUERY[vendor]
        with tempfile.TemporaryDirectory(prefix="o2gpu_device_query_") as tmp:
            source, program = os.path.join(tmp, "query" + ext), os.path.join(tmp, "query")
            with open(source, "w") as f:
                f.write(_QUERY_SOURCE.format(header=header, prop=prop, get=getter, device=int(device)))
            try:
                subprocess.run([compiler, source, "-o", program], capture_output=True, text=True, check=True, env=env, timeout=timeout)
                out = subprocess.run([program], capture_output=True, text=True, check=True, env=env, timeout=60).stdout
                values = [int(v) for v in out.split()]
                if len(values) != len(DEVICE_FIELDS):
                    raise ValueError(f"unexpected output {out.strip()!r}")
                return dict(zip(DEVICE_FIELDS, values))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, OSError) as e:
                print(f"[WARN] Could not query the properties of GPU {device} with {compiler} ({_describe_failure(e)}); "
                      f"using defaults.{_stderr_tail(e)}")
                return None

    @staticmethod
    def device_limits(vendor, env=None, device=0):
        """(warp size, GPUlimits) of GPU `device`; defaults where the query fails. On AMD, registers_per_sm and
        max_blocks_per_sm are not taken from the device (as before)."""
        props = BenchmarkBackend._device_query(vendor, env, device)
        warp = props["warp_size"] if props else (64 if vendor == "amd" else 32)
        limits = {k: props[k] for k in DEFAULT_LIMITS} if props else dict(DEFAULT_LIMITS)
        if vendor == "amd":
            limits.update(registers_per_sm=-1, max_blocks_per_sm=24)
        return warp, limits

    @staticmethod
    def _read_log(log_file):
        if not os.path.exists(log_file):
            return ""
        with open(log_file, "r", errors="replace") as f:
            return f.read()

    @staticmethod
    def _AMD_detectFailingKernels(log_file):
        return parsing.detect_failing_kernels_amd(BenchmarkBackend._read_log(log_file))

    @staticmethod
    def _NVIDIA_detectFailingKernels(log_file):
        return parsing.detect_failing_kernels_nvidia(BenchmarkBackend._read_log(log_file))
    
    @staticmethod
    def _detect_profiler(profiler, env=None):
        try:
            subprocess.run([profiler, "--version"], capture_output=True, text=True, check=True, env=env)
        except subprocess.CalledProcessError as e:
            raise FileNotFoundError(f"{profiler} not found or not working properly.") from e
	
    @staticmethod
    def _run_and_log(cmd, global_log_path, run_log_path=None, timeout=None, env=None, cwd=None):
        """Run `cmd` with its output in `run_log_path` (default: last_run.log next to `global_log_path`), then
        append that to `global_log_path`. Raises TimeoutError / RuntimeError on a stall / non-zero exit."""
        run_fpath = run_log_path or os.path.join(os.path.dirname(os.path.abspath(global_log_path)), "last_run.log")
        try:
            with open(run_fpath, "w") as run_f:
                try:
                    result = subprocess.run(cmd, stdout=run_f, stderr=subprocess.STDOUT, timeout=timeout, check=True, text=True, env=env, cwd=cwd)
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

    def _events_options(self, dataset):
        """-e <dataset> and the number of events (-n) or of runs over the dataset (--runs)."""
        options = ["-e", dataset, "--preloadEvents"]
        if self.num_events and self.num_events > 0:
            return options + ["-n", str(self.num_events)]
        return options + ["--runs", str(self.num_runs)]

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
        self._run_and_log(command, history, run_log_path=rtc_log, timeout=120, env=self.env, cwd=self.ca_dir)

    def print_launch_bounds(self, timeout=300):
        """ca's output listing the launch bounds and GPUCA_PAR_* values this build uses on this GPU
        (`--RTCTECHprintLaunchBounds 2` prints them and exits before compiling). Parse it with
        base_header.parse_printed_defines; ca's return code is not meaningful here."""
        command = self._ca("--noEvents", "--RTCenable", "1", "--RTCTECHrunTest", "2", "--RTCTECHprintLaunchBounds", "2")
        result = subprocess.run(command, capture_output=True, text=True, env=self.env, timeout=timeout, cwd=self.ca_dir)
        return result.stdout + result.stderr

    def profile_benchmark(self, dataset=None, dump=None, run_log_file=None):
        self.dataset = dataset or self.dataset
        self.param_dump = dump or self.param_dump
        command = [self.profiler] + self.profiler_options + self._ca(
            *self._events_options(self.dataset), "--RTCenable", "1", *self._rtc_cache_options(),
            "--RTCTECHloadLaunchBoundsFromFile", self.param_dump)
        timeout = 60 * self.num_events if self.num_events and self.num_events > 1 else 60 * self.num_runs # stall timeout check
        self._run_and_log(command, self.benchmark_backend_log, run_log_file, timeout=timeout, env=self.env, cwd=self.ca_dir)
        self._postprocess_profiler_output()

    def _postprocess_profiler_output(self):
        if self.backend == "amd" and self.profiler == "rocprofv3":
            trace = os.path.join(self.output_folder, "times_raw.csv")
            written = os.path.join(self.output_folder, "times_raw_kernel_trace.csv")
            if not os.path.isfile(written):      # another output layout: take the newest kernel trace below the folder
                found = glob.glob(os.path.join(self.output_folder, "**", "*kernel_trace.csv"), recursive=True)
                written = max(found, key=os.path.getmtime) if found else None
            if written is None:
                raise RuntimeError(f"rocprofv3 wrote no kernel trace (*kernel_trace.csv) below {self.output_folder}")
            os.replace(written, trace)
            return
        if self.backend == "amd":
            if os.path.isfile(os.path.join(self.output_folder, 'hip_api_trace_times_raw.csv')):
                os.remove(os.path.join(self.output_folder, 'hip_api_trace_times_raw.csv'))
            hcc_ops_file = os.path.join(self.output_folder, 'hcc_ops_trace_times_raw.csv')
            if os.path.isfile(hcc_ops_file):
                os.rename(hcc_ops_file, os.path.join(self.output_folder, 'times_raw.csv'))
        if self.backend == "nvidia":
            report_file = os.path.join(self.output_folder, "report.nsys-rep")
            json_file = os.path.join(self.output_folder, "times_raw.jsonl")
            if os.path.isfile(report_file):
                command = ["nsys", "export", "--type", "jsonlines", "--output", json_file, "--include-json", "1", "-f", "1", report_file]
                with open(self.benchmark_backend_log, 'a') as f:
                    subprocess.run(command, cwd=self.output_folder, stdout=f, stderr=f, env=self.env)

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

    @staticmethod
    def _write_stats_to_csv(output_file, fieldnames, rows):
        file_exists = os.path.exists(output_file)
        with open(output_file, 'a', newline='') as outfile:
            writer = csv.writer(outfile)
            if not file_exists:
                writer.writerow(fieldnames)
            writer.writerows(rows)

    def _AMD_get_df_from_raw(self):
        return parsing.parse_amd_trace(os.path.join(self.output_folder, 'times_raw.csv'))

    def _NVIDIA_get_df_from_raw(self):
        return parsing.parse_nvidia_trace(os.path.join(self.output_folder, 'times_raw.jsonl'))

    def _get_views(self):
        self.views = parsing.split_events(self._get_df_from_raw())
        return self.views

    def compute_step_mean_time(self, step_name, kernels_config, dataset=None, write_to_csv=True, kernel_names=None):
        """Mean and std over the events of the last profiled run of the step's busy time (see parsing.step_durations_ms).
        kernel_names: the step's kernels as named in the trace (StepTuner.kernels); default: the kernel of each
        tune-space entry in `kernels_config`."""
        dataset = dataset or self.dataset
        if kernel_names is None:
            kernel_names = [base_header.kernel_for(k) for k in kernels_config if not k.startswith("PAR_")]
        self._get_views()
        mean, std_dev = parsing.mean_std(parsing.step_durations_ms(self.views, kernel_names))
        if write_to_csv:
            output_file = os.path.join(self.output_folder, f'{step_name}_step_stats.csv')
            row = [[kernels_config, dataset, mean, std_dev]]
            BenchmarkBackend._write_stats_to_csv(output_file, ["kernels_config", "dataset", "mean", "std_dev"], row)
        return (mean, std_dev)
    
    def get_sync_wall_times(self, dump=None, dataset=None):
        """Run `ca` once without profiler and return the per-event wall times (ms) it prints."""
        command = self._ca(*self._events_options(dataset or self.dataset), "--RTCenable", "1")
        if dump:
            command += ["--RTCTECHloadLaunchBoundsFromFile", dump]
        # stall timeout check: RTC compilation (no cache here) + per event/run budget
        timeout = 120 + 60 * (self.num_events if self.num_events and self.num_events > 0 else self.num_runs)
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True, env=self.env, cwd=self.ca_dir)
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

from fileinput import filename
import os
import subprocess
import csv
import numpy as np
from collections import defaultdict
import re
import shutil
import pandas as pd
import glob
import shutil
import json
from pathlib import Path
import re
import tempfile
from datetime import datetime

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


class BenchmarkBackend:
    def __init__(self, output_folder, backend="auto", debug=False, num_runs=3, env=None):
        """num_runs: `ca --runs` when no number of events is set.
        env: environment for every external program (ca, root, profilers, compilers), e.g. from
        O2GPU_autotuner.environment.capture_env(). None means: inherit this process' environment."""
        self.env = env
        self.output_folder = output_folder
        self.benchmark_backend_log = os.path.join(self.output_folder, 'benchmark_backend.log')
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
        self.num_runs = num_runs
        self.num_events = None
        self.dataset = None
        self.param_dump = "parameters.out"
        self.debug = debug
        self.vRAM = 13000000000
        self.backend = backend if backend != "auto" else BenchmarkBackend._detect_GPUs_vendor(self.debug, self.env)
        if os.path.exists("rtccache"):
            shutil.rmtree("rtccache", ignore_errors=True)
        if self.backend not in ["amd", "nvidia"]:
            raise RuntimeError(f"Unknown GPU backend {self.backend!r}: could not detect the GPU vendor (see the warnings above). "
                               "Pass --backend amd or --backend nvidia to set it explicitly.")
        if self.backend == "amd":
            self.profiler = "rocprofv2"
            self.profiler_options = ["--hip-activity",  "-o", "times_raw", "-d", f"{self.output_folder}"]
            self.gpu_lang = "HIP"
            self.warpSize = BenchmarkBackend._AMD_get_warp_size(self.env)
            self.nSMs = BenchmarkBackend._AMD_get_number_of_compute_units(self.env)
            self.GPUlimits = BenchmarkBackend._AMD_get_sm_limits(self.env)
            self._get_df_from_raw = self._AMD_get_df_from_raw
            self.detectFailingKernels = self._AMD_detectFailingKernels
        if self.backend == "nvidia":
            self.profiler = "nsys"
            self.profiler_options = ["profile", "-o", f"{os.path.join(self.output_folder, 'report.nsys-rep')}", "--force-overwrite", "true"]
            self.gpu_lang = "CUDA"
            self.warpSize = BenchmarkBackend._NVIDIA_get_warp_size()
            self.nSMs = BenchmarkBackend._NVIDIA_get_number_of_streaming_multiprocessors(self.env)
            self.GPUlimits = BenchmarkBackend._NVIDIA_get_sm_limits(self.env)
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

    @staticmethod
    def _vendors_from_sysfs(drm_root="/sys/class/drm"):
        """GPU vendors from the PCI vendor ids of the DRM devices. Needs no external program, so no environment."""
        vendors = set()
        for vfile in glob.glob(os.path.join(drm_root, "card*", "device", "vendor")):
            try:
                with open(vfile) as f:
                    vendor = BenchmarkBackend.PCI_VENDORS.get(f.read().strip().lower())
            except OSError:
                continue
            if vendor:
                vendors.add(vendor)
        return vendors

    @staticmethod
    def _vendor_from_smi(env=None):
        """The vendor whose management tool (nvidia-smi, rocm-smi) runs successfully in `env`, else None."""
        for vendor, tool in (("nvidia", "nvidia-smi"), ("amd", "rocm-smi")):
            if not BenchmarkBackend._which(tool, env):
                continue
            try:
                subprocess.run([tool], capture_output=True, text=True, check=True, env=env, timeout=120)
                return vendor
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
                where = "the prepared environment" if env is not None else "the tuner's environment"
                print(f"[WARN] {tool} found but failed in {where}: {_describe_failure(e)}{_stderr_tail(e)}")
        return None

    @staticmethod
    def _detect_GPUs_vendor(debug=False, env=None, drm_root="/sys/class/drm"):
        """The GPU vendor: from sysfs when unambiguous, else from nvidia-smi / rocm-smi. Those are system tools, so they
        run in this process' environment first and only then in `env` (the prepared ALICE environment, where rocm-smi,
        a Python script, would run with ALICE's python3)."""
        vendors = BenchmarkBackend._vendors_from_sysfs(drm_root)
        if len(vendors) == 1:
            vendor = vendors.pop()
        else:
            vendor = BenchmarkBackend._vendor_from_smi(None)
            if vendor is None and env is not None:
                vendor = BenchmarkBackend._vendor_from_smi(env)
        if debug and vendor:
            print(f"Detected {vendor.upper()} GPU(s)")
        return vendor

    @staticmethod
    def _device_query(cmd, env, what, parse, default):
        """Run a device-query shell command and parse its output. On failure, warn with the error and return `default`."""
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True, env=env, timeout=300)
            return parse(result.stdout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as e:
            print(f"[WARN] Could not query the GPU's {what} ({_describe_failure(e)}); using the default {default}.{_stderr_tail(e)}")
            return default

    @staticmethod
    def _AMD_get_warp_size(env=None):
        cmd = "echo '#include <hip/hip_runtime.h>\n#include <stdio.h>\nint main(){hipDeviceProp_t p;hipGetDeviceProperties(&p,0);printf(\"%d\\n\",p.warpSize);return 0;}' > /tmp/warp.cpp && hipcc /tmp/warp.cpp -o /tmp/warp && /tmp/warp"
        return BenchmarkBackend._device_query(cmd, env, 'warp size', lambda out: int(out.strip()), 64)

    @staticmethod
    def _AMD_get_number_of_compute_units(env=None):
        cmd = "rocminfo | grep -A15 'GPU' | grep 'Compute Unit' | head -n1 | awk '{print $3}'"
        cmd = "echo '#include <hip/hip_runtime.h>\n#include <stdio.h>\nint main(){hipDeviceProp_t p;hipGetDeviceProperties(&p,0);printf(\"%d\\n\",p.multiProcessorCount);return 0;}' > /tmp/sm.cpp && hipcc /tmp/sm.cpp -o /tmp/sm && /tmp/sm"
        return BenchmarkBackend._device_query(cmd, env, 'number of compute units', lambda out: int(out.strip()), 1)

    @staticmethod
    def _AMD_get_max_threads_per_cu(env=None):
        cmd = "echo '#include <hip/hip_runtime.h>\n#include <stdio.h>\nint main(){hipDeviceProp_t p;hipGetDeviceProperties(&p,0);printf(\"%d\\n\",p.maxThreadsPerMultiProcessor);return 0;}' > /tmp/maxThreads.cpp && hipcc /tmp/maxThreads.cpp -o /tmp/maxThreads && /tmp/maxThreads"
        return BenchmarkBackend._device_query(cmd, env, 'max threads per CU', lambda out: int(out.strip()), 2560)

    @staticmethod
    def _AMD_get_sm_limits(env=None):
        cmd = ("echo -e '#include <hip/hip_runtime.h>\\n#include <stdio.h>\\nint main(){hipDeviceProp_t p;hipGetDeviceProperties(&p,0);"
            "printf(\"%d %d %d %d %d\\\\n\",p.maxThreadsPerMultiProcessor,p.maxThreadsPerBlock,p.regsPerMultiprocessor,p.sharedMemPerMultiprocessor,p.maxBlocksPerMultiProcessor);return 0;}' "
            "> /tmp/sm_limits.cpp && hipcc /tmp/sm_limits.cpp -o /tmp/sm_limits && /tmp/sm_limits")
        limits = BenchmarkBackend._device_query(cmd, env, 'SM limits', BenchmarkBackend._parse_sm_limits, {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "registers_per_sm": 65536, "shared_mem_per_sm": 102400, "max_blocks_per_sm": 24})
        return {**limits, "registers_per_sm": -1, "max_blocks_per_sm": 24}   # as before: not taken from the device on AMD

    @staticmethod
    def _parse_sm_limits(out):
        max_threads, max_threads_per_block, regs, shm, max_blocks = map(int, out.split())
        return {"max_threads_per_sm": max_threads, "max_threads_per_block": max_threads_per_block,
                "registers_per_sm": regs, "shared_mem_per_sm": shm, "max_blocks_per_sm": max_blocks}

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
    def _NVIDIA_get_warp_size():
        return 32
    
    @staticmethod
    def _NVIDIA_get_number_of_streaming_multiprocessors(env=None):
        cmd = "echo '#include <cuda_runtime.h>\n#include <stdio.h>\nint main(){cudaDeviceProp p;cudaGetDeviceProperties(&p,0);printf(\"%d\\n\",p.multiProcessorCount);return 0;}' > /tmp/count_sm.cu && nvcc /tmp/count_sm.cu -o /tmp/count_sm && /tmp/count_sm"
        return BenchmarkBackend._device_query(cmd, env, 'number of SMs', lambda out: int(out.strip()), 1)
    
    @staticmethod
    def _NVIDIA_get_max_threads_per_sm(env=None):
        cmd = "echo '#include <cuda_runtime.h>\n#include <stdio.h>\nint main(){cudaDeviceProp p;cudaGetDeviceProperties(&p,0);printf(\"%d\\n\",p.maxThreadsPerMultiProcessor);return 0;}' > /tmp/max_threads.cu && nvcc /tmp/max_threads.cu -o /tmp/max_threads && /tmp/max_threads"
        return BenchmarkBackend._device_query(cmd, env, 'max threads per SM', lambda out: int(out.strip()), 2048)

    @staticmethod
    def _NVIDIA_get_sm_limits(env=None):
        cmd = ("echo '#include <cuda_runtime.h>\n#include <stdio.h>\nint main(){cudaDeviceProp p;cudaGetDeviceProperties(&p,0);"
            "printf(\"%d %d %d %d %d\\n\",p.maxThreadsPerMultiProcessor,p.maxThreadsPerBlock,p.regsPerMultiprocessor,p.sharedMemPerMultiprocessor,p.maxBlocksPerMultiProcessor);return 0;}' "
            "> /tmp/sm_limits.cu && nvcc /tmp/sm_limits.cu -o /tmp/sm_limits && /tmp/sm_limits")
        return BenchmarkBackend._device_query(cmd, env, 'SM limits', BenchmarkBackend._parse_sm_limits, {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "registers_per_sm": 65536, "shared_mem_per_sm": 102400, "max_blocks_per_sm": 24})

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
    def _run_and_log(cmd, global_log_path, run_log_path=None, timeout=None, env=None):
        run_fpath = run_log_path or "tmp_run.log"
        try:
            with open(run_fpath, "w") as run_f:
                try:
                    result = subprocess.run(cmd, stdout=run_f, stderr=subprocess.STDOUT, timeout=timeout, check=True, text=True, env=env)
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
            
    def rtc(self, dump=None, rtc_cache=True, log_file=None):
        """Run-time compile the kernels with the launch bounds in `dump`.
        Raises RuntimeError / TimeoutError if compilation fails.
        `log_file` (default rtc.log) holds only this attempt's output, so the failing kernels can be read from it;
        every attempt is also appended to rtc_history.log in the output folder."""
        rtc_log = log_file or os.path.join(self.output_folder, "rtc.log")
        history = os.path.join(self.output_folder, "rtc_history.log")
        dump_path = dump or self.param_dump
        command = ["./ca", "--noEvents", "--sync", "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.vRAM), "--RTCenable", "1", "--RTCTECHrunTest", "2", "--RTCTECHloadLaunchBoundsFromFile", dump_path]
        if rtc_cache:
            command += ["--RTCcacheOutput", "1"]
        with open(history, "a") as f:
            f.write(f"\n===== RTC {datetime.now().isoformat(sep=' ', timespec='seconds')}: {' '.join(command)}\n")
        self._run_and_log(command, history, run_log_path=rtc_log, timeout=120, env=self.env)

    def print_launch_bounds(self, timeout=300):
        """ca's output listing the launch bounds and GPUCA_PAR_* values this build uses on this GPU
        (`--RTCTECHprintLaunchBounds 2` prints them and exits before compiling). Parse it with
        base_header.parse_printed_defines; ca's return code is not meaningful here."""
        command = ["./ca", "--noEvents", "--sync", "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.vRAM),
                   "--RTCenable", "1", "--RTCTECHrunTest", "2", "--RTCTECHprintLaunchBounds", "2"]
        result = subprocess.run(command, capture_output=True, text=True, env=self.env, timeout=timeout)
        return result.stdout + result.stderr

    def profile_benchmark(self, dataset=None, dump=None, RTC=True, run_log_file=None):
        self.dataset = dataset or self.dataset
        self.param_dump = dump or self.param_dump
        if RTC and self.backend == "nvidia":
            rtc_dump = ["./ca", "--noEvents", "--sync", "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.vRAM), "--RTCenable", "1", "--RTCcacheOutput", "1", "--RTCTECHrunTest", "2", "--RTCTECHloadLaunchBoundsFromFile", self.param_dump]
        command = [self.profiler] + self.profiler_options
        command += ["./ca", "-e", self.dataset, "--sync", "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.vRAM), "--preloadEvents"]
        if self.num_events and self.num_events > 0:
            command += ["-n", str(self.num_events)]
        else:
            command += ["--runs", str(self.num_runs)]
        if RTC:
            command += ["--RTCenable", "1", "--RTCcacheOutput", "1", "--RTCTECHloadLaunchBoundsFromFile", self.param_dump]
        #if RTC and self.backend == "nvidia":
            #self._run_and_log(rtc_dump, self.benchmark_backend_log, run_log_file, timeout=120)
        timeout = 60 * self.num_events if self.num_events and self.num_events > 1 else 60 * self.num_runs # stall timeout check
        self._run_and_log(command, self.benchmark_backend_log, run_log_file, timeout=timeout, env=self.env)
        self._postprocess_profiler_output()

    def _postprocess_profiler_output(self):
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
                command = f"nsys export --type jsonlines --output {json_file} --include-json 1 -f 1 {report_file}"
                with open(self.benchmark_backend_log, 'a') as f:
                    subprocess.run(command, shell=True, cwd=self.output_folder, stdout=f, stderr=f, env=self.env)

    def update_param_file(self, kernels_config, filename, modified_header_path = None, dump_path=None, log_file=None):
        tmp_file = f"/tmp/{os.path.basename(filename)}"
        with open(filename, "r") as f:
            text = f.read()
        with open(tmp_file, "w") as f:
            f.write(parsing.rewrite_header(text, kernels_config))
        saved_copy = None
        if dump_path is not None:
            out_dir = os.path.dirname(os.path.abspath(dump_path))
            saved_copy = os.path.join(out_dir, os.path.basename(tmp_file))
            shutil.copyfile(tmp_file, saved_copy)
        if modified_header_path is not None:
            shutil.copyfile(tmp_file, modified_header_path)
        output = dump_path if dump_path else "parameters.out"
        root_command = (
            f"echo -e '#define PARAMETER_FILE \"{tmp_file}\"\\n"
            f"gInterpreter->AddIncludePath(\"'`pwd`'/include/GPU\");\\n"
            f".x share/GPU/tools/dumpGPUDefParam.C(\"{output}\")\\n.q\\n' | root -l -b"
        )
        if log_file:
            with open(log_file, "a") as f:
                subprocess.run(root_command, shell=True, stdout=f, stderr=subprocess.STDOUT, check=True, env=self.env)
        else:
            subprocess.run(root_command, shell=True, check=True, env=self.env)

    def get_launch_bounds_from_param(self, kernel_name, filename):
        tmp_file = f"/tmp/{os.path.basename(filename)}"

        if not os.path.exists(tmp_file):
            raise FileNotFoundError(f"Temporary parameter file not found: {tmp_file}")

        define_name = f"GPUCA_LB_GPUTPC{kernel_name}"

        pattern = re.compile(rf"^\s*#define\s+{define_name}\s+(.*)")

        with open(tmp_file, "r") as f:
            for line in f:
                match = pattern.match(line)
                if match:
                    values = [v.strip() for v in match.group(1).split(",") if v.strip()]
                
                    block_size = int(values[0]) if len(values) >= 1 else None
                    blocks_per_sm = int(values[1]) if len(values) >= 2 else None

                    return block_size, blocks_per_sm

        # Not found
        return None, None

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

    def compute_kernel_mean_time(self, kernel_name, block_size, grid_size, dataset=None, write_to_csv=True):
        dataset = dataset or self.dataset
        kernel_stats = self._get_df_from_raw()
        filtered = kernel_stats[kernel_stats["Kernel_Name"].str.contains(kernel_name)]
        if filtered.empty:
            return float('inf'), 0.0
        data = filtered["DurationMs"].to_numpy()
        mean = np.mean(data)
        std_dev = np.std(data)
        if write_to_csv:
            output_file = os.path.join(self.output_folder, f'{kernel_name}_stats.csv')
            row = [[block_size, grid_size, self.dataset, mean, std_dev]]
            BenchmarkBackend._write_stats_to_csv(output_file, ["block_size", "grid_size", "dataset", "mean", "std_dev"], row)
        return (mean, std_dev)

    def compute_step_mean_time(self, step_name, kernels_config, dataset=None, write_to_csv=True):
        dataset = dataset or self.dataset
        self._get_views()
        mean, std_dev = parsing.mean_std(parsing.step_durations_ms(self.views, kernels_config.keys()))
        if write_to_csv:
            output_file = os.path.join(self.output_folder, f'{step_name}_step_stats.csv')
            row = [[kernels_config, dataset, mean, std_dev]]
            BenchmarkBackend._write_stats_to_csv(output_file, ["kernels_config", "dataset", "mean", "std_dev"], row)
        return (mean, std_dev)
    
    def get_kernel_mean_time(self, kernel_name, block_size, grid_size, dataset=None, filename="defaultParams.h"):
        dataset = dataset or self.dataset
        kernels_config = {kernel_name: {"block_size": block_size, "grid_size": grid_size}}
        self.update_param_file(kernels_config, filename, log_file=self.benchmark_backend_log)
        try:
            self.profile_benchmark(dataset)
        except (TimeoutError, RuntimeError) as e:
            print(f"Error during benchmark: {e}")
            return (float('inf'), 0.0)
        return self.compute_kernel_mean_time(kernel_name, block_size, grid_size, dataset)

    def get_step_mean_time(self, step_name, kernels_config, dataset=None, filename="defaultParams.h"):
        self.update_param_file(kernels_config, filename, log_file=self.benchmark_backend_log)
        dataset = dataset or self.dataset
        try:
            self.profile_benchmark(dataset)
        except (TimeoutError, RuntimeError) as e:
            print(f"Error during step benchmark: {e}")
            return (float('inf'), 0.0)
        return self.compute_step_mean_time(step_name, kernels_config, dataset)

    def get_sync_mean_time(self, dump=None, dataset=None):
        wall_times_ms = self.get_sync_wall_times(dump=dump, dataset=dataset)
        if wall_times_ms.size == 0:
            return float('inf'), 0.0
        return float(np.mean(wall_times_ms)), float(np.std(wall_times_ms))

    def get_sync_wall_times(self, dump=None, dataset=None):
        """Run `ca` once without profiler and return the per-event wall times (ms) it prints."""
        dataset = dataset or self.dataset
        command = [
            "./ca", "-e", dataset, "--sync", "-g", "--gpuType", self.gpu_lang, "--memSize", str(self.vRAM), "--preloadEvents", "--RTCenable", "1"]
        if self.num_events and self.num_events > 0:
            command += ["-n", str(self.num_events)]
        else:
            command += ["--runs", str(self.num_runs)]
        if dump:
            command += ["--RTCTECHloadLaunchBoundsFromFile", dump]
        # stall timeout check: RTC compilation (no cache here) + per event/run budget
        timeout = 120 + 60 * (self.num_events if self.num_events and self.num_events > 0 else self.num_runs)
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True, env=self.env)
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

    def get_step_mean_time_no_RTC(self, step_name, kernels_config, arch, dataset=None, filename="src/GPU/GPUTracking/Definitions/Parameters/GPUParameters.csv"):
        try:
            self.update_csv_param_file(kernels_config, filename, arch, compile=True)
        except subprocess.CalledProcessError:
            print("[WARNING] Compilation failed")
            return (float('inf'), 0.0)
        dataset = dataset or self.dataset
        try:
            self.profile_benchmark(dataset, RTC=False)
        except (TimeoutError, RuntimeError) as e:
            print(f"Error during step benchmark: {e}")
            return (float('inf'), 0.0)
        return self.compute_step_mean_time(step_name, kernels_config, dataset)

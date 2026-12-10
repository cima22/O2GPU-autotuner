"""The GPU of the node: its vendor (AMD or NVIDIA, from sysfs), the limits the tuner samples launch bounds within, and
its clocks, temperature and power during a run (Monitor)."""
import glob
import logging
import os
import subprocess
import tempfile
import threading
import time

log = logging.getLogger(__name__)

PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd"}
GPU_PCI_CLASSES = ("0x03", "0x12")      # display controllers, processing accelerators

# Device properties printed by the query program (see device_query), in this order.
DEVICE_FIELDS = ("warp_size", "max_threads_per_sm", "max_threads_per_block", "max_blocks_per_sm",
                 "max_shared_per_block", "pci_domain", "pci_bus", "pci_device")
DEFAULT_LIMITS = {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "max_blocks_per_sm": 24,
                  "max_shared_per_block": 49152}   # bytes of static shared memory per block
# HIP reports no limit of blocks per CU: the tuner caps the minimum blocks per CU it samples at this value.
AMD_MAX_BLOCKS_PER_CU = 24
_QUERY = {   # vendor: (header, property struct, getter, compiler, source extension)
    "amd": ("hip/hip_runtime.h", "hipDeviceProp_t", "hipGetDeviceProperties", "hipcc", ".cpp"),
    "nvidia": ("cuda_runtime.h", "cudaDeviceProp", "cudaGetDeviceProperties", "nvcc", ".cu"),
}
_QUERY_SOURCE = """#include <{header}>
#include <stdio.h>
int main() {{
  {prop} p;
  if ({get}(&p, {device}) != 0) return 1;
  printf("%d %d %d %d %d %d %d %d\\n", p.warpSize, p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock,
         p.maxBlocksPerMultiProcessor, (int)p.sharedMemPerBlock, p.pciDomainID, p.pciBusID, p.pciDeviceID);
  return 0;
}}
"""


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


# --------------------------------------------------------------------------- vendor

def _read_id(path):
    try:
        with open(path) as f:
            return f.read().strip().lower()
    except OSError:
        return ""


def detect_vendor(drm_root="/sys/class/drm", pci_root="/sys/bus/pci/devices"):
    """The GPU vendor ("amd" or "nvidia") from the PCI vendor ids of the DRM devices and of the PCI display /
    accelerator devices (found even if no DRM node is set up for them); None, with a warning, if there is no such GPU
    or both vendors are present."""
    ids = [_read_id(v) for v in glob.glob(os.path.join(drm_root, "card*", "device", "vendor"))]
    for device in glob.glob(os.path.join(pci_root, "*")):
        if _read_id(os.path.join(device, "class")).startswith(GPU_PCI_CLASSES):
            ids.append(_read_id(os.path.join(device, "vendor")))
    vendors = {PCI_VENDORS[i] for i in ids if i in PCI_VENDORS}
    if len(vendors) == 1:
        return vendors.pop()
    log.warning(f"GPU vendor: {' and '.join(sorted(vendors)) or 'no AMD or NVIDIA GPU'} found in {drm_root} and "
                f"{pci_root}.")
    return None


# --------------------------------------------------------------------------- limits

def device_query(vendor, env=None, device=0, timeout=300):
    """{field: value} (DEVICE_FIELDS) of GPU `device`, from a small program compiled with hipcc / nvcc in a private
    temporary directory. On failure, warns with the error and returns None."""
    header, prop, getter, compiler, ext = _QUERY[vendor]
    with tempfile.TemporaryDirectory(prefix="o2gpu_device_query_") as tmp:
        source, program = os.path.join(tmp, "query" + ext), os.path.join(tmp, "query")
        with open(source, "w") as f:
            f.write(_QUERY_SOURCE.format(header=header, prop=prop, get=getter, device=int(device)))
        try:
            subprocess.run([compiler, source, "-o", program], capture_output=True, text=True, check=True, env=env,
                           timeout=timeout)
            out = subprocess.run([program], capture_output=True, text=True, check=True, env=env, timeout=60).stdout
            values = [int(v) for v in out.split()]
            if len(values) != len(DEVICE_FIELDS):
                raise ValueError(f"unexpected output {out.strip()!r}")
            return dict(zip(DEVICE_FIELDS, values))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, OSError) as e:
            log.warning(f"Could not query the properties of GPU {device} with {compiler} ({_describe_failure(e)}); "
                        f"using defaults.{_stderr_tail(e)}")
            return None


def device_limits(vendor, env=None, device=0):
    """(warp size, limits, PCI address) of GPU `device`; defaults and no address (None) where the query fails. On AMD,
    max_blocks_per_sm is not taken from the device (see AMD_MAX_BLOCKS_PER_CU). The PCI address (e.g. 0000:63:00.0)
    finds the GPU ca runs on in sysfs and nvidia-smi, whose numbering can differ from the HIP / CUDA device index."""
    props = device_query(vendor, env, device)
    warp = props["warp_size"] if props else (64 if vendor == "amd" else 32)
    limits = {k: props[k] for k in DEFAULT_LIMITS} if props else dict(DEFAULT_LIMITS)
    if vendor == "amd":
        limits["max_blocks_per_sm"] = AMD_MAX_BLOCKS_PER_CU
    pci = f"{props['pci_domain']:04x}:{props['pci_bus']:02x}:{props['pci_device']:02x}.0" if props else None
    return warp, limits, pci


# --------------------------------------------------------------------------- monitoring

SAMPLE_FIELDS = ("sclk_mhz", "mclk_mhz", "temp_c", "power_w", "busy_pct")
BUSY_PCT = 50          # samples with the GPU busier than this are the ones of the reconstruction (not start-up)


def _read_number(path):
    try:
        with open(path) as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _current_dpm_mhz(path):
    """Current level of an amdgpu pp_dpm_* file ("1: 1000Mhz *"), in MHz."""
    try:
        with open(path) as f:
            for line in f:
                if line.rstrip().endswith("*"):
                    return float(line.split(":")[1].strip().lower().split("mhz")[0])
    except (OSError, ValueError, IndexError):
        pass
    return None


class _AmdSysfs:
    """Reads the amdgpu sysfs files of the GPU at a PCI address: clocks from hwmon (freq*_input, else the current
    pp_dpm level), junction temperature (else edge), average power and gpu_busy_percent."""

    def __init__(self, pci, root="/sys/bus/pci/devices"):
        self.device = os.path.join(root, pci)
        hwmons = glob.glob(os.path.join(self.device, "hwmon", "hwmon*"))
        hwmon = hwmons[0] if hwmons else None

        def labelled(kind, wanted):   # hwmon file <kind>N_input whose <kind>N_label is the first of `wanted` found
            labels = {}
            for label in glob.glob(os.path.join(hwmon or "", f"{kind}*_label")):
                try:
                    with open(label) as f:
                        labels[f.read().strip()] = label[:-len("_label")] + "_input"
                except OSError:
                    pass
            return next((labels[w] for w in wanted if w in labels), None)

        self.sclk = labelled("freq", ["sclk"])
        self.mclk = labelled("freq", ["mclk"])
        self.temp = labelled("temp", ["junction", "edge"]) or (os.path.join(hwmon, "temp1_input") if hwmon else None)
        power = [os.path.join(hwmon, n) for n in ("power1_average", "power1_input")] if hwmon else []
        self.power = next((p for p in power if os.path.exists(p)), None)
        self.available = os.path.isdir(self.device)

    def _scaled(self, path, scale):
        value = _read_number(path) if path else None
        return value / scale if value is not None else None

    def __call__(self):
        sclk = self._scaled(self.sclk, 1e6)        # Hz
        mclk = self._scaled(self.mclk, 1e6)
        return {"sclk_mhz": sclk if sclk is not None else _current_dpm_mhz(os.path.join(self.device, "pp_dpm_sclk")),
                "mclk_mhz": mclk if mclk is not None else _current_dpm_mhz(os.path.join(self.device, "pp_dpm_mclk")),
                "temp_c": self._scaled(self.temp, 1000),       # millidegrees
                "power_w": self._scaled(self.power, 1e6),      # microwatts
                "busy_pct": _read_number(os.path.join(self.device, "gpu_busy_percent"))}


class _NvidiaSmi:
    """Queries nvidia-smi for the GPU at a PCI address."""
    QUERY = "clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"

    def __init__(self, pci, env=None):
        domain, rest = pci.split(":", 1)
        self.command = ["nvidia-smi", "-i", f"{int(domain, 16):08X}:{rest.upper()}", f"--query-gpu={self.QUERY}",
                        "--format=csv,noheader,nounits"]
        self.env = env
        self.available = True

    def __call__(self):
        try:
            out = subprocess.run(self.command, capture_output=True, text=True, timeout=5, env=self.env).stdout
            values = [v.strip() for v in out.strip().splitlines()[0].split(",")]
        except (OSError, subprocess.SubprocessError, IndexError):
            return dict.fromkeys(SAMPLE_FIELDS)

        def number(v):
            try:
                return float(v)
            except ValueError:   # "[N/A]"
                return None
        return dict(zip(SAMPLE_FIELDS, (number(v) for v in values)))


class Monitor:
    """Samples the clocks, temperature, power and load of one GPU every `period` seconds in a background thread,
    between start() and stop(). Without a PCI address (the device query failed) or the vendor's interface, it records
    nothing."""

    def __init__(self, vendor, pci, env=None, period=0.5):
        self.period = period
        self.read = None
        if pci is not None:
            read = _AmdSysfs(pci) if vendor == "amd" else _NvidiaSmi(pci, env)
            self.read = read if read.available else None
        if self.read is None:
            log.warning(f"GPU monitoring off: no {'sysfs device' if vendor == 'amd' else 'nvidia-smi'} for the GPU "
                        f"(PCI address {pci})")
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.samples = []
        if self.read is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        t0 = time.monotonic()
        while not self._stop.is_set():
            self.samples.append({"t": round(time.monotonic() - t0, 3), **self.read()})
            self._stop.wait(self.period)

    def stop(self):
        """Stop sampling; returns the samples [{t, SAMPLE_FIELDS...}]."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        return self.samples


def summarize(samples):
    """{gpu_<stat>: value} of a run's samples (Monitor.stop): the clocks, temperature and power while the GPU was busy
    (the reconstruction, not the start-up), or over all samples when the load is unknown or never high."""
    loaded = [s for s in samples if (s.get("busy_pct") or 0) > BUSY_PCT] or samples

    def values(field):
        return [s[field] for s in loaded if s.get(field) is not None]
    def mean(v):
        return sum(v) / len(v)
    stats = {"gpu_samples": len(loaded)}
    for name, field, reduce in (("sclk_mhz_mean", "sclk_mhz", mean), ("sclk_mhz_min", "sclk_mhz", min),
                                ("mclk_mhz_mean", "mclk_mhz", mean), ("temp_c_max", "temp_c", max),
                                ("power_w_mean", "power_w", mean)):
        v = values(field)
        if v:
            stats[f"gpu_{name}"] = round(reduce(v), 1)
    return stats

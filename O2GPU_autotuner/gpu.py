"""The GPU of the node: its vendor (AMD or NVIDIA, from sysfs) and the limits the tuner samples launch bounds within."""
import glob
import logging
import os
import subprocess
import tempfile

log = logging.getLogger(__name__)

PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd"}
GPU_PCI_CLASSES = ("0x03", "0x12")      # display controllers, processing accelerators

# Device properties printed by the query program (see device_query), in this order.
DEVICE_FIELDS = ("warp_size", "max_threads_per_sm", "max_threads_per_block", "max_blocks_per_sm")
DEFAULT_LIMITS = {"max_threads_per_sm": 2048, "max_threads_per_block": 1024, "max_blocks_per_sm": 24}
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
  printf("%d %d %d %d\\n", p.warpSize, p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock, p.maxBlocksPerMultiProcessor);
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
    """(warp size, limits) of GPU `device`; defaults where the query fails. On AMD, max_blocks_per_sm is not taken
    from the device (see AMD_MAX_BLOCKS_PER_CU)."""
    props = device_query(vendor, env, device)
    warp = props["warp_size"] if props else (64 if vendor == "amd" else 32)
    limits = {k: props[k] for k in DEFAULT_LIMITS} if props else dict(DEFAULT_LIMITS)
    if vendor == "amd":
        limits["max_blocks_per_sm"] = AMD_MAX_BLOCKS_PER_CU
    return warp, limits

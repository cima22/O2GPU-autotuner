"""Checks of the O2 code a ca build was made from, for O2 bugs that make some launch bounds give wrong results.

The GPU libraries of the standalone build embed the source their RTC compiles (GPUReconstruction<HIP|CUDA>rtc.src), so
the code ca really runs is read from them. Without a library holding that source, the O2 checkout of the build is read
instead, which may differ from what was built.
"""
import logging
import os
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)

LIBRARIES = {"amd": "libGPUTrackingHIP.so", "nvidia": "libGPUTrackingCUDA.so"}


@dataclass
class Bug:
    name: str
    source: str      # file of the O2 checkout holding the code, if no library embeds it
    marker: bytes    # present in any version of the code
    buggy: bytes     # regex matching the buggy version
    effect: str


BUGS = [
    Bug(name="MergerResolve shared memory",
        source="GPU/GPUTracking/Merger/GPUTPCGMMergerTypes.h",
        marker=rb"struct GPUResolveSharedMemory",
        buggy=rb"struct GPUResolveSharedMemory\s*:[^{]*GPUCA_GET_THREAD_COUNT\(\s*GPUCA_LB_GPUTPCGMMergerResolve_step3\s*\)",
        effect="GPUResolveSharedMemory, used by GMMergerResolve_step4, is sized by the thread count of "
               "GMMergerResolve_step3. Trials where step4 has more threads than step3 write past that shared memory: "
               "they find wrong tracks and a wrong (often much shorter) time, and the tuner may pick them. "
               "Fixed in O2 by sizing it by step4 (GPU/GPUTracking/Merger/GPUTPCGMMergerTypes.h): update O2 and "
               "rebuild the standalone ca."),
]


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def find_bugs(workdir, o2_dir=None, backend=None):
    """[(Bug, where it was found)] of the BUGS in the code of the ca build in `workdir`, and [notes] about the bugs
    that could not be checked."""
    libraries = [LIBRARIES[backend]] if backend in LIBRARIES else list(LIBRARIES.values())
    found, notes = [], []
    blobs = [(os.path.join(workdir, lib), None) for lib in libraries if os.path.isfile(os.path.join(workdir, lib))]
    for bug in BUGS:
        where = None
        for path, _ in blobs:
            data = _read(path)
            if data is not None and bug.marker in data:
                where = (path, data)
                break
        if where is None and o2_dir:
            path = os.path.join(o2_dir, bug.source)
            data = _read(path)
            if data is not None and bug.marker in data:
                where = (f"{path} (the O2 checkout: the build may differ)", data)
        if where is None:
            notes.append(f"Could not check for the O2 {bug.name} bug: its code is neither in a GPU library of "
                         f"{workdir} nor in the O2 checkout.")
        elif re.search(bug.buggy, where[1]):
            found.append((bug, where[0]))
    return found, notes


def warn_about_bugs(workdir, o2_dir=None, backend=None):
    """Print an alarm for each O2 bug of the ca build in `workdir`. Returns the number of bugs found."""
    found, notes = find_bugs(workdir, o2_dir, backend)
    for note in notes:
        log.info(note)
    for bug, where in found:
        bar = "!" * 100
        log.warning(f"{bar}\n[WARN] This ca build has the O2 {bug.name} bug (found in {where}).\n"
                    f"[WARN] {bug.effect}\n[WARN] {bar}")
    return len(found)

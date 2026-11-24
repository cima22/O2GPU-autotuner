#!/usr/bin/env python3
"""Trim a real profiler trace into a small test fixture, keeping its original format.

    python tools/make_fixtures.py amd    times_raw.csv   tests/fixtures/amd/times_raw_3events.csv
    python tools/make_fixtures.py nvidia times_raw.jsonl tests/fixtures/nvidia/times_raw_nsys<version>.jsonl

Keeps the first --events events (split on the TPC chain's last kernel). In each event it keeps
the first --per-kernel launches of every O2 kernel (krnl_*), the event delimiter, and a couple
of foreign kernels (e.g. rocprim/cub) so the tests also cover rows that must not match a step.
A few non-kernel rows (memcpy, API) are kept too, to check that the parsers filter them out.

Regenerate the fixtures whenever a profiler changes its export format (e.g. nsys 2026.4.1).
"""
import argparse
import csv
import json
from collections import Counter

LAST_KERNEL = "krnl_GPUTPCCompressionGatherKernels_multiBlock"


def select(kernels, n_events, per_kernel, foreign_per_event=2):
    """kernels: list of (name, start, payload) sorted by start. Returns kept payloads."""
    kept = []
    event = 0
    counts = Counter()
    foreign = 0
    for name, _, payload in kernels:
        if event >= n_events:
            break
        if name == LAST_KERNEL:
            kept.append(payload)
            event += 1
            counts.clear()
            foreign = 0
            continue
        if name.startswith("krnl_"):
            if counts[name] < per_kernel:
                counts[name] += 1
                kept.append(payload)
        elif foreign < foreign_per_event:
            foreign += 1
            kept.append(payload)
    return kept


def trim_amd(src, dst, n_events, per_kernel, n_other=3):
    with open(src, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    kernels = sorted(((r["Kernel_Name"], int(r["Start_Timestamp"]), r) for r in rows if r["Operation"] == "KernelExecution"),
                     key=lambda k: k[1])
    kept = select(kernels, n_events, per_kernel)
    others = [r for r in rows if r["Operation"] != "KernelExecution"][:n_other]
    out = sorted(kept + others, key=lambda r: int(r["Start_Timestamp"]))
    with open(dst, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(out)
    print(f"{dst}: {len(out)} rows ({len(kept)} kernels)")


def trim_nvidia(src, dst, n_events, per_kernel, n_other=3):
    strings = {}
    kernel_rows = []
    others = []
    with open(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            table = row.get("table") if isinstance(row, dict) else None
            if table == "StringIds":
                strings[row["id"]] = row
            elif table == "CUPTI_ACTIVITY_KIND_KERNEL":
                kernel_rows.append(row)
            elif len(others) < n_other:
                others.append(row)
    kernels = sorted(((strings.get(r["demangledName"], {}).get("value", ""), r["start"], r) for r in kernel_rows), key=lambda k: k[1])
    kept = select(kernels, n_events, per_kernel)
    used = {r["demangledName"] for r in kept}
    with open(dst, "w") as f:
        for sid in sorted(used):
            f.write(json.dumps(strings[sid]) + "\n")
        for row in others + kept:
            f.write(json.dumps(row) + "\n")
    print(f"{dst}: {len(used)} strings, {len(kept)} kernels")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vendor", choices=["amd", "nvidia"])
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--events", type=int, default=3)
    p.add_argument("--per-kernel", type=int, default=3)
    a = p.parse_args()
    (trim_amd if a.vendor == "amd" else trim_nvidia)(a.src, a.dst, a.events, a.per_kernel)


if __name__ == "__main__":
    main()

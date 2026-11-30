# Test fixtures

| File | Provenance |
|---|---|
| `amd/times_raw_3events.csv` | **Real** kernel trace (MI100, Pb-Pb, 3 events), trimmed with `tools/make_fixtures.py amd ... --events 3 --per-kernel 3`. Captured with rocprofv2 and converted to the `rocprofv3 --kernel-trace` CSV layout: same kernels and timestamps, the other columns zero. |
| `amd/rtc_error.log` | **Real** HIP RTC failure log (MI100) with two kernels exceeding local memory. Paths/IPs scrubbed. |
| `amd/ca_sync_output.txt` | **Real** `ca --sync` stdout excerpt with three `Total Wall Time` lines. Paths/IPs scrubbed. |
| `amd/ca_print_launch_bounds.txt` | **Real** `ca --RTCTECHprintLaunchBounds` output (MI50, gfx906): the defaults the base header is generated from. Paths/IPs scrubbed. |
| `GPUParameters_excerpt.csv` | **Real** excerpt of O2's `GPU/GPUTracking/Definitions/Parameters/GPUParameters.csv`: every row linking to another macro, plus a few plain ones. |
| `nvidia/times_raw_synthetic.jsonl` | **Synthetic**, hand-written in the `nsys export --type jsonlines` layout the parser expects (nsys >= 2026.4.1). Contains a malformed line, a non-kernel table, an unreferenced string and concurrent kernels on two streams. |
| `nvidia/rtc_ptxas_error.log` | **Synthetic**, standard ptxas error format with two failing kernels. |

Replace or complement the synthetic NVIDIA files with real captures when available:

    python tools/make_fixtures.py nvidia <out>/times_raw.jsonl tests/fixtures/nvidia/times_raw_nsys<version>.jsonl

Every `*.csv` / `*.jsonl` trace in these folders is picked up automatically by the generic
parser invariants in `tests/test_trace_parsing.py`.

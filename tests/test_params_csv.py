import csv

import pytest

from O2GPU_autotuner import analyze, base_header, params_csv

O2_CSV = '''\
Architecture,default,VEGA,AMPERE
,,,
CORE:,,,
WARP_SIZE,0,64,32
THREAD_COUNT_DEFAULT,256,256,512
,,,
LB:,,,
GPUTPCTrackletConstructor,256,"[512, 10]",1024
GPUTPCCFGather,256,"[128, 1]",
GPUTPCGMMergerTrackFit_retry,256,"[64, 7]","[32, 16]"
GPUTPCCFDecodeZSLink,"""GPUCA_WARP_SIZE""","""GPUCA_WARP_SIZE""",
GPUTPCCFStreamCompaction_scanUp,"""GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE""",,
GPUTPCCFNoiseSuppression_updatePeaks,256,448,
,,,
PAR:,,,
AMD_EUS_PER_CU,0,4,
CF_SCAN_WORKGROUP_SIZE,512,,224
'''
# CFGather: the checkout is newer than the build. TrackFit_retry: 64, 7 came back as 64, 8 from the waves per EU.
HEADER = '''\
#define GPUCA_LB_GPUTPCCFNoiseSuppression 448
#define GPUCA_LB_GPUTPCTrackletConstructor 512, 10
#define GPUCA_LB_GPUTPCCFGather 256, 2
#define GPUCA_LB_GPUTPCGMMergerTrackFit_retry 64, 8
#define GPUCA_LB_GPUTPCCFDecodeZSLink GPUCA_WARP_SIZE
#define GPUCA_LB_GPUTPCCFStreamCompaction_scanUp GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE
#define GPUCA_LB_GPUTPCCFNoiseSuppression_updatePeaks GPUCA_LB_GPUTPCCFNoiseSuppression
#define GPUCA_PAR_AMD_EUS_PER_CU 4
#define GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE 512
#define GPUCA_WARP_SIZE 64
'''


def bounds(block_size, blocks_per_sm):
    return {"block_size": block_size, "blocks_per_sm": blocks_per_sm}


TUNED = {"TrackletConstructor": bounds(256, 2), "CFGather": bounds(256, 2), "CFNoiseSuppression": bounds(320, 0),
         "PAR_CF_SCAN_WORKGROUP_SIZE": 256}


def write(tmp_path, tuned=TUNED, configs=None, o2_csv=O2_CSV):
    source = tmp_path / "o2.csv"
    source.write_text(o2_csv)
    paths, missing = params_csv.write(str(tmp_path), str(source), "VEGA", HEADER, tuned, configs or [tuned])
    tables = []
    for path in paths:
        with open(path, newline="") as f:
            tables.append(list(csv.reader(f)))
    return (*tables, missing)


def test_report_has_the_rows_of_the_o2_file(tmp_path):
    configs = [{"TrackletConstructor": bounds(64 * i, i), "PAR_CF_SCAN_WORKGROUP_SIZE": 128 * (1 + i % 2)}
               for i in range(1, 9)]
    report, copy, missing = write(tmp_path, configs=[TUNED, *configs])
    assert [r[0] for r in report] == [r[0] for r in copy] == [line.split(",")[0] for line in O2_CSV.splitlines()]
    assert {len(r) for r in report} == {7}
    assert report[0] == ["Architecture", "VEGA", *params_csv.REPORT_COLUMNS]
    assert [r[1] for r in report] == [r[2] for r in copy]       # the column to paste is the one of the copy
    assert missing == []
    rows = {r[0]: r[1:] for r in report}
    scan = '"GPUCA_PAR_CF_SCAN_WORKGROUP_SIZE"'
    assert rows["GPUTPCTrackletConstructor"] == ["[256, 2]", "[512, 10]", "true", "tuned", "64..512", "1..8"]
    assert rows["CF_SCAN_WORKGROUP_SIZE"] == ["256", "512", "true", "tuned", "128|256", ""]
    assert rows["GPUTPCCFStreamCompaction_scanUp"] == [scan, "512", "true", "linked", "", ""]
    assert rows["AMD_EUS_PER_CU"] == ["4", "4", "false", "do not tune", "", ""]
    assert rows["THREAD_COUNT_DEFAULT"] == ["256", "", "false", "not in build", "", ""]
    assert rows["GPUTPCCFDecodeZSLink"] == ['"GPUCA_WARP_SIZE"', "64", "false", "not tuned", "", ""]


def test_rows_not_tuned_keep_the_cell_of_the_o2_file(tmp_path):
    report, _, _ = write(tmp_path)
    assert {r[0]: r[1:5] for r in report}["GPUTPCGMMergerTrackFit_retry"] == ["[64, 7]", "[64, 8]", "false", "not tuned"]
    # nothing selected: the copy is O2's file, byte for byte, and a step explored but left at its defaults is "tuned"
    report, _, _ = write(tmp_path, tuned={}, configs=[TUNED])
    assert (tmp_path / params_csv.COPY_NAME).read_text() == O2_CSV
    assert {r[0]: r[3:5] for r in report}["GPUTPCTrackletConstructor"] == ["false", "tuned"]


def test_a_tuned_value_equal_to_the_default_of_ca_replaces_another_cell(tmp_path):
    report, _, _ = write(tmp_path)
    assert {r[0]: r[1:4] for r in report}["GPUTPCCFGather"] == ["[256, 2]", "[256, 2]", "false"]


def test_a_link_to_a_macro_without_a_row_is_written_as_its_value(tmp_path):
    report, _, _ = write(tmp_path)
    assert {r[0]: r[1:5] for r in report}["GPUTPCCFNoiseSuppression_updatePeaks"] == ["320", "448", "true", "linked"]


def test_tuned_parameters_without_a_row_are_returned(tmp_path):
    o2_csv = "".join(line for line in O2_CSV.splitlines(True) if not line.startswith("GPUTPCTrackletConstructor"))
    assert write(tmp_path, o2_csv=o2_csv)[2] == ["GPUCA_LB_GPUTPCTrackletConstructor"]


def test_unknown_column(tmp_path):
    (tmp_path / "o2.csv").write_text(O2_CSV)
    with pytest.raises(ValueError, match="No column MI300"):
        params_csv.write(str(tmp_path), str(tmp_path / "o2.csv"), "MI300", HEADER, {}, [])


def ca_build(tmp_path, flags=b"-DGPUCA_GPUTYPE_VEGA"):
    """A fake ca directory: its GPU library and the src link to an O2 checkout."""
    o2_csv = tmp_path / "O2" / base_header.CSV_IN_O2
    o2_csv.parent.mkdir(parents=True)
    o2_csv.write_text(O2_CSV)
    ca_dir = tmp_path / "standalone"
    ca_dir.mkdir()
    (ca_dir / "src").symlink_to(tmp_path / "O2")
    (ca_dir / "libGPUTrackingHIP.so").write_bytes(b"\0hipcc " + flags + b" -O3\0")
    return ca_dir


def test_analyze_writes_both_files(tmp_path, capsys):
    ca_dir = ca_build(tmp_path)
    analyze.write_params_csv(str(tmp_path), str(ca_dir), "amd", HEADER, TUNED, [analyze.StepResult("s", [], [(TUNED, 1.0, 1)])])
    assert "[WARN" not in capsys.readouterr().out
    assert (tmp_path / params_csv.REPORT_NAME).is_file() and (tmp_path / params_csv.COPY_NAME).is_file()


@pytest.mark.parametrize("flags", [b"", b"-DGPUCA_GPUTYPE_VEGA -DGPUCA_GPUTYPE_MI100"])
def test_analyze_goes_on_when_the_architecture_is_unknown(tmp_path, capsys, flags):
    ca_dir = ca_build(tmp_path, flags)
    analyze.write_params_csv(str(tmp_path), str(ca_dir), "amd", HEADER, TUNED, [])
    assert "GPU architecture not found" in capsys.readouterr().out
    assert not (tmp_path / params_csv.COPY_NAME).exists()

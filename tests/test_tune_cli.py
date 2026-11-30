import pytest

from O2GPU_autotuner.base_header import AMD_MARKER, BUNDLED, bundled_parameter_file, resolve_parameter_file
from O2GPU_autotuner.config import check_dataset
from O2GPU_autotuner.tune import parse_time_budget, resolve_trials, step_defaults


@pytest.mark.parametrize("text, seconds", [
    ("30", 30 * 60),
    ("30m", 30 * 60),
    ("90m", 90 * 60),
    ("1h", 3600),
    ("2h30m", 2 * 3600 + 30 * 60),
    ("2h0m", 2 * 3600),
    ("1:30", 3600 + 30 * 60),
    ("0:05", 5 * 60),
    (" 2H30M ", 2 * 3600 + 30 * 60),
])
def test_parse_time_budget(text, seconds):
    assert parse_time_budget(text) == seconds


@pytest.mark.parametrize("text", ["", "h", "m", "abc", "1d", "30s", "1:30:00", "-5m", "1.5h"])
def test_parse_time_budget_rejects(text):
    with pytest.raises(ValueError):
        parse_time_budget(text)


def _no_estimate():
    raise AssertionError("estimate() must not run when --trials is given")


def test_resolve_trials_explicit_trials_default_startup():
    assert resolve_trials(100, None, _no_estimate) == (100, 15)


def test_resolve_trials_explicit_startup_kept():
    assert resolve_trials(100, 30, _no_estimate) == (100, 30)


def test_resolve_trials_estimates_when_trials_missing():
    assert resolve_trials(None, None, lambda: 40) == (40, 6)


def test_resolve_trials_clamps_startup(capsys):
    # Regression: the clamp used to be overwritten by the raw --startup value.
    assert resolve_trials(10, 50, _no_estimate) == (10, 2)
    assert "adjusting startup to 2" in capsys.readouterr().out


@pytest.mark.parametrize("trials", [1, 2, 4])
def test_resolve_trials_startup_at_least_one(trials):
    _, startup = resolve_trials(trials, None, _no_estimate)
    assert startup == 1
    _, startup = resolve_trials(trials, 99, _no_estimate)
    assert startup == 1


# ---------------------------------------------------------------- parameter file

@pytest.mark.parametrize("vendor, name", [("amd", "defaultParamsAMD.h"), ("nvidia", "defaultParamsNVIDIA.h")])
def test_bundled_parameter_file_follows_vendor(vendor, name):
    path = resolve_parameter_file(BUNDLED, vendor)
    assert path == bundled_parameter_file(vendor) and path.endswith(name)


def test_bundled_headers_carry_the_vendor_marker():
    assert AMD_MARKER in open(bundled_parameter_file("amd")).read()
    assert AMD_MARKER not in open(bundled_parameter_file("nvidia")).read()


def test_nvidia_header_on_amd_is_rejected():
    # Regression: the NVIDIA header was the default on every GPU; ca aborted on the AMD EPNs
    # ("AMD_EUS_PER_CU not set ..."), every RTC failed and the whole tuning was wasted.
    with pytest.raises(ValueError, match=AMD_MARKER):
        resolve_parameter_file(bundled_parameter_file("nvidia"), "amd")


def test_amd_header_on_nvidia_warns(capsys):
    assert resolve_parameter_file(bundled_parameter_file("amd"), "nvidia") == bundled_parameter_file("amd")
    assert "looks like a parameter header for AMD" in capsys.readouterr().out


def test_explicit_parameter_file(tmp_path):
    header = tmp_path / "mine.h"
    header.write_text(f"#define {AMD_MARKER} 4\n")
    assert resolve_parameter_file(str(header), "amd") == str(header)
    with pytest.raises(ValueError, match="not found"):
        resolve_parameter_file(str(tmp_path / "missing.h"), "amd")


# ---------------------------------------------------------------- dataset

def test_check_dataset(tmp_path):
    # Regression: the default dataset (47kHz) did not exist; every benchmark failed with
    # "Error reading event config file" and the whole tuning was wasted.
    for name in ("50kHz", "lhc24ar_raw"):
        (tmp_path / "events" / name).mkdir(parents=True)
    (tmp_path / "events" / "50kHz.tar.xz").write_text("")
    check_dataset(str(tmp_path), "50kHz")
    with pytest.raises(ValueError, match=r"'47kHz' not found.*Available: 50kHz, lhc24ar_raw\. Pass --dataset"):
        check_dataset(str(tmp_path), "47kHz")
    with pytest.raises(ValueError, match="Available: none"):
        check_dataset(str(tmp_path / "nowhere"), "50kHz")


# ---------------------------------------------------------------- baseline defaults

def test_step_defaults_skips_steps_it_cannot_read(capsys):
    header = "#define GPUCA_LB_GPUTPCA 256, 2\n#define GPUCA_PAR_X 4\n"
    spaces = {"good": {"A": {}, "PAR_X": {}}, "bad": {"A": {}, "B": {}}}
    assert step_defaults(header, spaces, ["good", "bad"]) == {"good": {"A": {"block_size": 256, "blocks_per_sm": 2}, "PAR_X": 4}}
    assert "[WARN] No baseline for step bad: B: no #define GPUCA_LB_GPUTPCB" in capsys.readouterr().out

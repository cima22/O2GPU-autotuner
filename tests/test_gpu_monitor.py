"""GPU monitoring (gpu.Monitor, gpu.summarize) on a fake amdgpu sysfs tree: no GPU needed."""
import time

from O2GPU_autotuner import gpu

PCI = "0000:63:00.0"


def fake_amdgpu(root, labels=True):
    device = root / PCI
    hwmon = device / "hwmon" / "hwmon3"
    hwmon.mkdir(parents=True)
    (device / "gpu_busy_percent").write_text("87\n")
    (device / "pp_dpm_sclk").write_text("0: 700Mhz\n1: 1400Mhz *\n2: 1725Mhz\n")
    (device / "pp_dpm_mclk").write_text("0: 350Mhz\n1: 1000Mhz *\n")
    (hwmon / "temp1_input").write_text("51000\n")
    (hwmon / "temp2_input").write_text("63000\n")
    (hwmon / "power1_average").write_text("221000000\n")
    if labels:
        (hwmon / "temp1_label").write_text("edge\n")
        (hwmon / "temp2_label").write_text("junction\n")
        (hwmon / "freq1_label").write_text("sclk\n")
        (hwmon / "freq1_input").write_text("1725000000\n")
    return device


def test_amd_sysfs_reads_hwmon(tmp_path):
    fake_amdgpu(tmp_path)
    assert gpu._AmdSysfs(PCI, root=str(tmp_path))() == {
        "sclk_mhz": 1725.0, "mclk_mhz": 1000.0, "temp_c": 63.0, "power_w": 221.0, "busy_pct": 87.0}


def test_amd_sysfs_without_hwmon_clocks_uses_the_dpm_level(tmp_path):
    fake_amdgpu(tmp_path, labels=False)
    sample = gpu._AmdSysfs(PCI, root=str(tmp_path))()
    assert (sample["sclk_mhz"], sample["temp_c"]) == (1400.0, 51.0)


def test_amd_sysfs_of_a_missing_device_is_unavailable(tmp_path):
    assert not gpu._AmdSysfs(PCI, root=str(tmp_path)).available


def test_monitor_samples_in_the_background(tmp_path):
    m = gpu.Monitor("amd", None, period=0.01)          # no PCI address: off
    m.read = lambda: {"sclk_mhz": 1700.0, "mclk_mhz": 1000.0, "temp_c": 60.0, "power_w": 200.0, "busy_pct": 90.0}
    m.start()
    time.sleep(0.05)
    samples = m.stop()
    assert len(samples) >= 2 and samples[0]["t"] == 0 and samples[-1]["sclk_mhz"] == 1700.0


def test_monitor_without_address_records_nothing(capsys):
    m = gpu.Monitor("amd", None)
    m.start()
    assert m.stop() == [] and "GPU monitoring off" in capsys.readouterr().out


def test_summary_is_over_the_busy_samples():
    idle = {"sclk_mhz": 300.0, "mclk_mhz": 350.0, "temp_c": 40.0, "power_w": 30.0, "busy_pct": 0.0}
    busy = [{"sclk_mhz": s, "mclk_mhz": 1000.0, "temp_c": t, "power_w": 200.0, "busy_pct": 95.0}
            for s, t in ((1725.0, 60.0), (1600.0, 70.0))]
    assert gpu.summarize([idle, *busy, idle]) == {
        "gpu_samples": 2, "gpu_sclk_mhz_mean": 1662.5, "gpu_sclk_mhz_min": 1600.0, "gpu_mclk_mhz_mean": 1000.0,
        "gpu_temp_c_max": 70.0, "gpu_power_w_mean": 200.0}


def test_summary_without_load_uses_all_samples():
    samples = [{"sclk_mhz": 1000.0, "mclk_mhz": None, "temp_c": 50.0, "power_w": None, "busy_pct": None}] * 3
    assert gpu.summarize(samples) == {"gpu_samples": 3, "gpu_sclk_mhz_mean": 1000.0, "gpu_sclk_mhz_min": 1000.0,
                                      "gpu_temp_c_max": 50.0}

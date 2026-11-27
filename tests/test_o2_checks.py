"""The alarm about O2 bugs of the ca build: read from the RTC source embedded in its GPU library, else from O2."""
from O2GPU_autotuner import o2_checks

OLD = (b"\x00\x7fELF...struct GPUResolveSharedMemory : public GPUKernelTemplate::GPUSharedMemoryScan64<int16_t, "
       b"GPUCA_GET_THREAD_COUNT(GPUCA_LB_GPUTPCGMMergerResolve_step3)> {\n  int32_t iTrack1[...];\x00")
FIXED = OLD.replace(b"Resolve_step3", b"Resolve_step4")


def test_old_o2_in_the_library_is_reported(tmp_path, capsys):
    (tmp_path / "libGPUTrackingHIP.so").write_bytes(OLD)
    assert o2_checks.warn_about_bugs(str(tmp_path), None, "amd") == 1
    out = capsys.readouterr().out
    assert "[WARN]" in out and "MergerResolve shared memory" in out and "libGPUTrackingHIP.so" in out


def test_fixed_o2_is_silent(tmp_path, capsys):
    (tmp_path / "libGPUTrackingHIP.so").write_bytes(FIXED)
    assert o2_checks.warn_about_bugs(str(tmp_path), None, "amd") == 0
    assert "[WARN]" not in capsys.readouterr().out


def test_the_library_wins_over_the_o2_checkout(tmp_path):
    # The build is what ca runs: an updated checkout does not help until ca is rebuilt.
    (tmp_path / "libGPUTrackingHIP.so").write_bytes(OLD)
    source = tmp_path / "O2" / o2_checks.BUGS[0].source
    source.parent.mkdir(parents=True)
    source.write_bytes(FIXED)
    found, _ = o2_checks.find_bugs(str(tmp_path), str(tmp_path / "O2"), "amd")
    assert len(found) == 1


def test_o2_checkout_when_no_library_embeds_the_source(tmp_path):
    source = tmp_path / "O2" / o2_checks.BUGS[0].source
    source.parent.mkdir(parents=True)
    source.write_bytes(OLD)
    found, notes = o2_checks.find_bugs(str(tmp_path), str(tmp_path / "O2"), "amd")
    assert len(found) == 1 and "O2 checkout" in found[0][1] and notes == []


def test_nothing_to_read_is_a_note(tmp_path):
    found, notes = o2_checks.find_bugs(str(tmp_path), None, "nvidia")
    assert found == [] and len(notes) == 1

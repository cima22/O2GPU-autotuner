"""Settings: command-line option, else environment variable, else default, resolved when called (not at import)."""
import os

import pytest
import yaml

from O2GPU_autotuner import backend, base_header, config, tune
from O2GPU_autotuner import step_finder as sf


def test_precedence(monkeypatch, tmp_path):
    assert config.workdir() == os.path.realpath(config.DEFAULT_WORKDIR)
    monkeypatch.setenv(config.WORKDIR_VAR, str(tmp_path / "env"))
    assert config.workdir() == str(tmp_path / "env")             # read now, not when the module was imported
    assert config.workdir(str(tmp_path / "cli")) == str(tmp_path / "cli")
    monkeypatch.setenv(config.WORKDIR_VAR, "")
    assert config.workdir() == os.path.realpath(config.DEFAULT_WORKDIR)   # empty counts as unset


def test_output_dir_is_relative_to_the_call(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.output_dir() == str(tmp_path / "tuning_results")
    assert config.output_dir("x") == str(tmp_path / "x")


def test_dataset_has_no_default(monkeypatch):
    assert config.dataset() is None
    monkeypatch.setenv(config.DATASET_VAR, "reference_20kHz")
    assert config.dataset() == "reference_20kHz" and config.dataset("other") == "other"


def test_parameter_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.parameter_file() is None
    assert config.parameter_file("bundled") == "bundled"
    assert config.parameter_file("h.h") == str(tmp_path / "h.h")


@pytest.mark.parametrize("value, expected", [(None, None), ("", None), ("0", 0), ("3", 3), (2, 2)])
def test_gpu(value, expected):
    assert config.gpu(value) == expected


@pytest.mark.parametrize("value", ["a", "-1", "1.5"])
def test_gpu_invalid(value):
    with pytest.raises(ValueError, match="Invalid GPU index"):
        config.gpu(value)


def test_run_config_round_trip(tmp_path):
    run = config.RunConfig(output=str(tmp_path), dataset="ds", nEvents=3, trials=None, startup=None, time_budget="1h",
                           parameter_file="/p.h", backend="amd", env_setup="none", workdir="/build", gpu=2)
    run.save(str(tmp_path))
    loaded = config.load_run_config(str(tmp_path))
    assert loaded == yaml.safe_load((tmp_path / "run_config.yaml").read_text()) and loaded["gpu"] == 2


def test_old_run_config_loads(tmp_path):
    (tmp_path / "run_config.yaml").write_text(yaml.safe_dump({"output": "o", "dataset": "d", "backend": "amd", "obsolete": 1}))
    assert config.load_run_config(str(tmp_path)) == {"output": "o", "dataset": "d", "backend": "amd"}
    with pytest.raises(FileNotFoundError):
        config.load_run_config(str(tmp_path / "missing"))


def test_tune_rejects_invalid_gpu(capsys):
    assert tune.main(["--gpu", "x", "--env-setup", "none"]) == 1
    assert "Invalid GPU index" in capsys.readouterr().out


def test_tune_without_dataset_lists_the_available_ones(tmp_path, capsys):
    (tmp_path / "events" / "reference_20kHz").mkdir(parents=True)
    assert tune.main(["--workdir", str(tmp_path), "--env-setup", "none", "--output", str(tmp_path / "out")]) == 1
    assert "No dataset given. Available: reference_20kHz" in capsys.readouterr().out


def test_tune_and_steps_set_up_the_run_alike(tmp_path, monkeypatch):
    (tmp_path / "events" / "ds").mkdir(parents=True)
    created = []

    class Fake:
        def __init__(self, output, **kwargs):
            created.append(kwargs)
            self.backend = "amd"

    monkeypatch.setattr(backend, "BenchmarkBackend", Fake)
    options = ["--workdir", str(tmp_path), "--env-setup", "none", "--dataset", "ds", "--nEvents", "4", "--gpu", "1",
               "--parameter-file", "bundled"]
    for args in (tune.parse_args(options), sf.parse_args(options)):
        _, header, _ = backend.prepare_run(args, str(tmp_path / "out"))
        assert header == base_header.bundled_parameter_file("amd")
    assert created[0] == created[1]
    assert {k: created[0][k] for k in ("ca_dir", "gpu", "dataset", "num_events")} == \
        {"ca_dir": os.path.realpath(tmp_path), "gpu": 1, "dataset": "ds", "num_events": 4}

"""Settings of o2gpu-tune / o2gpu-analyze, resolved once per run: command-line option, else environment variable,
else default. Nothing is read at import time, so the values follow the environment of the call (and tests).

The settings of a tuning run are saved in <output>/run_config.yaml (RunConfig), which o2gpu-analyze reads back.
"""
import os
from dataclasses import asdict, dataclass, fields
from typing import Optional

import yaml

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))

WORKDIR_VAR = "TUNER_WORKDIR"             # directory of the standalone build: ./ca, events/, include/GPU, share/GPU
TUNE_SPACE_DIR_VAR = "TUNE_SPACE_DIR"
DATASET_VAR = "TUNER_DATASET"
PARAMETER_FILE_VAR = "TUNER_PARAMETER_FILE"
OUTPUT_DIR_VAR = "OUTPUT_DIR"
GPU_VAR = "TUNER_GPU"

DEFAULT_WORKDIR = os.path.join(PACKAGE_DIR, "..", "..", "standalone")
DEFAULT_TUNE_SPACE_DIR = os.path.join(PACKAGE_DIR, "tune_spaces")
RUN_CONFIG = "run_config.yaml"
DO_NOT_TUNE_FILE = os.path.join(PACKAGE_DIR, "do_not_tune.yaml")
LOG_DIR = "logs"                          # <output>/logs: every log of a run


def setting(cli_value, var, default=None):
    """`cli_value` if given, else $`var` if set and not empty, else `default`."""
    if cli_value is not None:
        return cli_value
    return os.environ.get(var) or default


def do_not_tune(path=None):
    """{tune-space entry name: reason} of the parameters never tuned (do_not_tune.yaml)."""
    with open(path or DO_NOT_TUNE_FILE) as f:
        return {str(k): str(v).strip() for k, v in (yaml.safe_load(f) or {}).items()}


def forbidden_entries(spaces, forbidden=None):
    """[(step, entry, reason)] of the entries of `spaces` ({step: tune space}) that must not be tuned."""
    forbidden = do_not_tune() if forbidden is None else forbidden
    return [(step, entry, forbidden[entry]) for step, space in spaces.items() for entry in (space or {})
            if entry in forbidden]


def log_dir(output_dir):
    """<output_dir>/logs, created if needed."""
    path = os.path.join(output_dir, LOG_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def workdir(cli_value=None):
    return os.path.realpath(os.path.expanduser(setting(cli_value, WORKDIR_VAR, DEFAULT_WORKDIR)))


def tune_space_dir(cli_value=None):
    return os.path.realpath(os.path.expanduser(setting(cli_value, TUNE_SPACE_DIR_VAR, DEFAULT_TUNE_SPACE_DIR)))


def output_dir(cli_value=None):
    """Relative to the current directory of the call (default ./tuning_results)."""
    return os.path.realpath(os.path.expanduser(setting(cli_value, OUTPUT_DIR_VAR, "tuning_results")))


def dataset(cli_value=None):
    """None when neither --dataset nor $TUNER_DATASET is given (tune.check_dataset then lists the available ones)."""
    return setting(cli_value, DATASET_VAR)


def parameter_file(cli_value=None):
    """None: generate the base header from ca's defaults; "bundled": the bundled header; else a path, made absolute
    relative to the current directory of the call."""
    value = setting(cli_value, PARAMETER_FILE_VAR)
    if value and value != "bundled":
        value = os.path.realpath(os.path.expanduser(value))
    return value


def gpu(cli_value=None):
    """GPU device index for ca (--gpuDevice) and the device queries; None: ca's automatic choice (device 0)."""
    value = setting(cli_value, GPU_VAR)
    if value is None or value == "":
        return None
    try:
        index = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid GPU index {value!r} (from --gpu or ${GPU_VAR}): expected an integer >= 0")
    if index < 0:
        raise ValueError(f"Invalid GPU index {index} (from --gpu or ${GPU_VAR}): expected an integer >= 0")
    return index


@dataclass
class RunConfig:
    """What a tuning run used, saved to <output>/run_config.yaml so o2gpu-analyze validates the same way."""
    output: str
    dataset: str
    nEvents: Optional[int]
    trials: Optional[int]
    startup: Optional[int]
    time_budget: str
    parameter_file: str
    backend: str
    env_setup: Optional[str] = None   # shell snippet preparing the environment of ca/root (see environment.py)
    workdir: Optional[str] = None     # directory of ca (missing in runs made before it was recorded)
    gpu: Optional[int] = None
    tune_spaces: Optional[str] = None  # directory of the tune spaces (<output>/tune_spaces with automatic steps)

    def save(self, directory):
        with open(os.path.join(directory, RUN_CONFIG), "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)


def load_run_config(directory):
    """The run_config.yaml of a tuning run as a dict (older runs lack some keys). Raises FileNotFoundError."""
    path = os.path.join(directory, RUN_CONFIG)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No config found in {directory}")
    with open(path) as f:
        values = yaml.safe_load(f) or {}
    known = {f.name for f in fields(RunConfig)}
    return {k: v for k, v in values.items() if k in known}

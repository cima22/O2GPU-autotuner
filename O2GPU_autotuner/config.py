"""Settings of o2gpu-tune / o2gpu-analyze, resolved once per run: command-line option, else environment variable,
else default. Nothing is read at import time, so the values follow the environment of the call (and tests).

The settings of a tuning run are saved in <output>/run_config.yaml (RunConfig), which o2gpu-analyze reads back.
"""
import logging
import os
import sys
from dataclasses import MISSING, asdict, dataclass, fields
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
LOG_DIR = "logs"                          # <output>/logs: every log of a run


def setting(cli_value, var, default=None):
    """`cli_value` if given, else $`var` if set and not empty, else `default`."""
    if cli_value is not None:
        return cli_value
    return os.environ.get(var) or default


def log_dir(output_dir):
    """<output_dir>/logs, created if needed."""
    path = os.path.join(output_dir, LOG_DIR)
    os.makedirs(path, exist_ok=True)
    return path


class _ConsoleFormat(logging.Formatter):
    """Info as is (progress and reports read like plain output), warnings and errors with [WARN] / [ERROR]."""
    PREFIX = {logging.WARNING: "[WARN] ", logging.ERROR: "[ERROR] ", logging.CRITICAL: "[ERROR] "}

    def format(self, record):
        return self.PREFIX.get(record.levelno, "") + super().format(record)


class _StdoutHandler(logging.StreamHandler):
    """Writes to the current sys.stdout, also after it was replaced (e.g. by pytest's output capture)."""

    def __init__(self):
        super().__init__()

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass


def setup_logging(log_file=None):
    """Send the messages of the tuner (loggers O2GPU_autotuner.*) to stdout and, if given, also to `log_file`, with
    timestamps. Called once by each command; calling it again replaces the handlers. Each message is flushed at once,
    also when stdout is redirected (`nohup o2gpu-tune ... > log &`)."""
    logger = logging.getLogger("O2GPU_autotuner")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    console = _StdoutHandler()
    console.setFormatter(_ConsoleFormat())
    logger.addHandler(console)
    if log_file:
        file = logging.FileHandler(log_file)
        file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(file)


def workdir(cli_value=None):
    return os.path.realpath(os.path.expanduser(setting(cli_value, WORKDIR_VAR, DEFAULT_WORKDIR)))


def tune_space_dir(cli_value=None):
    return os.path.realpath(os.path.expanduser(setting(cli_value, TUNE_SPACE_DIR_VAR, DEFAULT_TUNE_SPACE_DIR)))


def output_dir(cli_value=None):
    """Relative to the current directory of the call (default ./tuning_results)."""
    return os.path.realpath(os.path.expanduser(setting(cli_value, OUTPUT_DIR_VAR, "tuning_results")))


def dataset(cli_value=None):
    """None when neither --dataset nor $TUNER_DATASET is given (check_dataset then lists the available ones)."""
    return setting(cli_value, DATASET_VAR)


def check_dataset(workdir, dataset):
    """`ca -e <dataset>` reads <workdir>/events/<dataset>/. Raises ValueError listing the available datasets if none
    is given or it does not exist (otherwise every benchmark run fails with "Error reading event config file")."""
    events = os.path.join(workdir, "events")
    if dataset and os.path.isdir(os.path.join(events, dataset)):
        return
    available = sorted(d for d in os.listdir(events) if os.path.isdir(os.path.join(events, d))) if os.path.isdir(events) else []
    problem = f"Dataset '{dataset}' not found: no directory {os.path.join(events, dataset)}." if dataset else "No dataset given."
    raise ValueError(f"{problem} Available: {', '.join(available) or 'none'}. "
                     f"Pass --dataset <name> or set {DATASET_VAR}.")


def parameter_file(cli_value=None):
    """None: generate the base header from ca's defaults; else a path, made absolute relative to the current
    directory of the call."""
    value = setting(cli_value, PARAMETER_FILE_VAR)
    return os.path.realpath(os.path.expanduser(value)) if value else None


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
    env_setup: str                    # shell snippet preparing the environment of ca/root, or "none" (environment.py)
    workdir: str                      # directory of the standalone build
    gpu: Optional[int]
    tune_spaces: str                  # directory of the tune spaces (<output>/tune_spaces with automatic steps)
    runs: int = 1                     # ca --runs: runs of each event, the first discarded (1 in older run configs)
    sync: bool = True                 # ca --sync (always used by older run configs)

    def save(self, directory):
        with open(os.path.join(directory, RUN_CONFIG), "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)


def load_run_config(directory):
    """The run_config.yaml of a tuning run as a dict. Raises FileNotFoundError, or ValueError if it lacks a setting
    (written by an older o2gpu-tune)."""
    path = os.path.join(directory, RUN_CONFIG)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No config found in {directory}")
    with open(path) as f:
        values = yaml.safe_load(f) or {}
    missing = [f.name for f in fields(RunConfig) if f.name not in values and f.default is MISSING]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}: it was written by an older o2gpu-tune.")
    return values


def check_continued_run(output_dir, **settings):
    """Refuse to continue the studies in `output_dir` with other `settings` (RunConfig fields) than those recorded in its
    run_config.yaml: their times would not be comparable. Raises ValueError."""
    path = os.path.join(output_dir, RUN_CONFIG)
    if not os.path.exists(path) or not any(f.endswith(".db") for f in os.listdir(output_dir)):
        return
    with open(path) as f:
        recorded = yaml.safe_load(f) or {}
    changed = [f"{k}: {recorded[k]} before, {v} now" for k, v in settings.items() if k in recorded and recorded[k] != v]
    if changed:
        raise ValueError(f"{output_dir} holds studies tuned with other settings ({'; '.join(changed)}). Continue it with "
                         "the same settings, or use a new --output.")

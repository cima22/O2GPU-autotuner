"""Tune spaces: one <step>.yaml per step in a directory ({entry: search space}), and the parameters never tuned.

Files starting with "_" in a tune-space directory are not steps (_steps.yaml, _par_kernels.yaml, ...).
"""
import os

import yaml

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DO_NOT_TUNE_FILE = os.path.join(PACKAGE_DIR, "do_not_tune.yaml")


def discover_steps(directory):
    """Sorted names of the steps of a tune-space directory."""
    return sorted(os.path.splitext(f)[0] for f in os.listdir(directory) if f.endswith(".yaml") and not f.startswith("_"))


def load_spaces(directory, steps):
    """{step: tune space} of the `steps` of a tune-space directory."""
    spaces = {}
    for step in steps:
        with open(os.path.join(directory, f"{step}.yaml")) as f:
            spaces[step] = yaml.safe_load(f)
    return spaces


def do_not_tune(path=None):
    """{tune-space entry name: reason} of the parameters never tuned (do_not_tune.yaml)."""
    with open(path or DO_NOT_TUNE_FILE) as f:
        return {str(k): str(v).strip() for k, v in (yaml.safe_load(f) or {}).items()}


def forbidden_entries(spaces, forbidden=None):
    """[(step, entry, reason)] of the entries of `spaces` ({step: tune space}) that must not be tuned."""
    forbidden = do_not_tune() if forbidden is None else forbidden
    return [(step, entry, forbidden[entry]) for step, space in spaces.items() for entry in (space or {})
            if entry in forbidden]


def check_not_forbidden(spaces):
    """Raise ValueError if a tune space ({step: space}) holds a parameter of do_not_tune.yaml."""
    forbidden = forbidden_entries(spaces)
    if forbidden:
        raise ValueError(f"Tune spaces hold parameters that must not be tuned ({DO_NOT_TUNE_FILE}): "
                         + "; ".join(f"{entry} in {step}.yaml: {reason}" for step, entry, reason in forbidden))

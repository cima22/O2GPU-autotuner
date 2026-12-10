"""Tune spaces: one <step>.yaml per step in a directory ({entry: search space}), and the status of the PARs (pars.yaml).

Files starting with "_" in a tune-space directory are not steps (_steps.yaml, _step_names.yaml, ...).
"""
import os

import yaml

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PARS_FILE = os.path.join(PACKAGE_DIR, "pars.yaml")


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


def pars(path=None):
    """{entry: {"do_not_tune": reason} or {"space": search space[, "kernel": unit or [units]]}} of pars.yaml (see there)."""
    path = path or PARS_FILE
    with open(path) as f:
        entries = {str(k): v for k, v in (yaml.safe_load(f) or {}).items()}
    for name, entry in entries.items():
        keys = set(entry) if isinstance(entry, dict) else set()
        if keys not in ({"do_not_tune"}, {"space"}, {"space", "kernel"}) or ("space" in keys and not name.startswith("PAR_")):
            raise ValueError(f"{name} in {path}: give do_not_tune: <reason>, or space: <search space> (PAR_ only) "
                             "with an optional kernel: <unit>")
    return entries


def do_not_tune(path=None):
    """{tune-space entry name: reason} of the parameters never tuned."""
    return {k: str(v["do_not_tune"]).strip() for k, v in pars(path).items() if "do_not_tune" in v}


def tuned_pars(path=None):
    """{PAR entry: ([units whose step tunes it], search space)} of the PARs o2gpu-steps tunes."""
    units = lambda v: [v] if isinstance(v, str) else list(v or [])   # noqa: E731
    return {k: (units(v.get("kernel")), v["space"]) for k, v in pars(path).items() if "space" in v}


def forbidden_entries(spaces, forbidden=None):
    """[(step, entry, reason)] of the entries of `spaces` ({step: tune space}) that must not be tuned."""
    forbidden = do_not_tune() if forbidden is None else forbidden
    return [(step, entry, forbidden[entry]) for step, space in spaces.items() for entry in (space or {})
            if entry in forbidden]


def check_not_forbidden(spaces):
    """Raise ValueError if a tune space ({step: space}) holds a parameter that must not be tuned."""
    forbidden = forbidden_entries(spaces)
    if forbidden:
        raise ValueError(f"Tune spaces hold parameters that must not be tuned ({PARS_FILE}): "
                         + "; ".join(f"{entry} in {step}.yaml: {reason}" for step, entry, reason in forbidden))

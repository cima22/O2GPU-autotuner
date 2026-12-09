"""The tuned parameters in the layout of O2's GPUParameters.csv, written by o2gpu-analyze:
  - optimized_params.csv: a report with the rows of GPUParameters.csv, its second column ready to be pasted there;
  - GPUParameters.csv: a copy of O2's file with that column already replaced.

Rows that are not tuned keep their cell of O2's file, not the value printed by ca: ca does not print all parameters,
and on AMD the minimum blocks do not survive the conversion to waves per EU (base_header.waves_to_min_blocks).
"""
import csv
import json
import os
import re

from O2GPU_autotuner import base_header, o2_checks, spaces

REPORT_NAME = "optimized_params.csv"
COPY_NAME = "GPUParameters.csv"
REPORT_COLUMNS = ["default", "changed", "status", "explored_values", "explored_min_blocks"]
SECTIONS = {"CORE:": "GPUCA_", "LB:": "GPUCA_LB_", "PAR:": "GPUCA_PAR_"}   # section row -> macro prefix of its rows
MAX_LISTED = 5   # explored values: listed up to this many, else min..max


def architecture(ca_dir, vendor):
    """The O2 architecture (column of GPUParameters.csv) of a ca build, from the RTC compile flags in its GPU library."""
    path = os.path.join(ca_dir, o2_checks.LIBRARIES[vendor])
    with open(path, "rb") as f:
        found = {m.decode() for m in re.findall(rb"-DGPUCA_GPUTYPE_(\w+)", f.read())}
    if len(found) != 1:
        raise ValueError(f"GPU architecture not found in {path} (-DGPUCA_GPUTYPE_*: {sorted(found) or 'none'})")
    return found.pop()


def cell(value):
    """A header value as a cell of GPUParameters.csv (JSON): 256 -> 256, "256, 2" -> [256, 2], MACRO -> "MACRO"."""
    parts = [int(p) if re.fullmatch(r"-?\d+", p) else p for p in map(str.strip, value.split(","))]
    return json.dumps(parts if len(parts) > 1 else parts[0])


def explored(values):
    """The distinct values, "2|4|8" or "64..1024" (not "64-1024": spreadsheets read "2-4" as a date)."""
    values = sorted({v for v in values if v is not None})
    return "|".join(map(str, values)) if len(values) <= MAX_LISTED else f"{values[0]}..{values[-1]}"


def explored_ranges(configs):
    """{macro: (explored values, explored min blocks)} of the entries of the configurations run in the tuning."""
    runs = {}
    for config in configs:
        for name, value in config.items():
            runs.setdefault(name, []).append(value)
    return {base_header.macro_for(name): (explored(values), "") if name.startswith("PAR_") else
            (explored(v["block_size"] for v in values), explored(v["blocks_per_sm"] for v in values))
            for name, values in runs.items()}


def link_chain(raw, macro):
    """The macros `macro` links to in the header defines `raw`, nearest first."""
    chain = []
    while raw.get(macro) in raw and raw[macro] not in chain:
        macro = raw[macro]
        chain.append(macro)
    return chain


def write(output_dir, csv_path, arch, header_text, tuned_config, configs):
    """Write both files to `output_dir` and return (their paths, tuned macros without a row in GPUParameters.csv).
    header_text: the base header; tuned_config: the selected configuration; configs: all configurations run."""
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    if arch not in rows[0]:
        raise ValueError(f"No column {arch} in {csv_path}")
    column = rows[0].index(arch)

    tuned_text = base_header.rewrite_header(header_text, tuned_config)
    raw = dict(base_header.parse_defines(tuned_text))
    default, selected = base_header.resolved_defines(header_text), base_header.resolved_defines(tuned_text)
    tuned = {base_header.macro_for(name) for name in tuned_config}
    ranges = explored_ranges(configs)
    fixed = {base_header.macro_for(name) for name in spaces.do_not_tune()}

    macros, prefix = [], None     # the macro of each row, None for the header, section and empty rows
    for row in rows:
        prefix = SECTIONS.get(row[0] if row else "", prefix)
        macros.append(prefix + row[0] if prefix and row and row[0] and row[0] not in SECTIONS else None)

    report, written = [[rows[0][0], arch, *REPORT_COLUMNS]], set()
    for row, macro in zip(rows[1:], macros[1:]):
        if macro is None:
            report.append([row[0] if row else "", *[""] * (1 + len(REPORT_COLUMNS))])
            continue
        chain = link_chain(raw, macro)
        if macro in tuned or tuned.intersection(chain):
            # a link to a macro without a row (tune_spaces/_kernel_groups.yaml) does not exist in O2: write its value
            row[column] = cell(raw[macro] if not chain or chain[0] in macros else selected[macro])
            written.update([macro, *chain])
        if macro not in default:
            status = "not in build"
        elif macro in ranges:
            status = "tuned"
        elif any(m in ranges for m in chain):
            status = "linked"
        else:
            status = "do not tune" if macro in fixed else "not tuned"
        changed = default.get(macro) != selected.get(macro)
        report.append([row[0], row[column], cell(default[macro]) if macro in default else "", str(changed).lower(),
                       status, *ranges.get(macro, ("", ""))])

    paths = []
    for name, table in ((REPORT_NAME, report), (COPY_NAME, rows)):
        paths.append(os.path.join(output_dir, name))
        with open(paths[-1], "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(table)
    return paths, sorted(tuned - written)

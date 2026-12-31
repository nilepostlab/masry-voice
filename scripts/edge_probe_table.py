#!/usr/bin/env python3
"""Collect every probe.json under a directory into one table.

    python scripts/edge_probe_table.py artifacts --expect ubuntu-22.04,windows-2022,...

A runner that produced no file at all (a label the plan does not have, or a job that died before
the probe) is a row too: "no result" is the answer for that runner, and hiding it would make the
table look cleaner than the run was.
"""
from __future__ import annotations

import argparse
import json
import os


def find(root: str) -> dict:
    found = {}
    for base, _, files in os.walk(root):
        if "probe.json" in files:
            with open(os.path.join(base, "probe.json"), encoding="utf-8") as fh:
                data = json.load(fh)
            label = data.get("label") or os.path.basename(base).replace("probe-", "")
            found[label] = data
    return found


def row(label: str, data: dict | None) -> str:
    if not data:
        return f"| `{label}` | no result | — | — | — | — | — | — |"
    if not data.get("sentences_ok"):
        first = (data.get("errors") or [{}])[0]
        return (f"| `{label}` | **refused** | — | — | — | — | — | "
                f"{first.get('type', '?')}: {str(first.get('message', ''))[:60]} |")
    errs = len(data.get("errors") or [])
    status = "ok" if not errs else f"ok, {errs} refused"
    return (f"| `{label}` | {status} | {data['seconds']:.1f} s | {data['chars_per_second']:.2f} | "
            f"{data['silence_ratio']*100:.0f}% | {data['longest_pause_s']:.2f} s | "
            f"{data['median_f0_hz']:.0f} Hz | {data.get('realtime_factor', 0):.2f} |")


def spread(rows: dict, key: str, pct: float = 5.0) -> str:
    """How far the runners disagree, and which one is the outlier.

    The same clip through the same service should come back the same length at the same pitch.
    A runner more than `pct` away from the median is not a rounding difference, it is a different
    answer, and it is named.
    """
    values = {label: data[key] for label, data in rows.items()
              if data.get("sentences_ok") and isinstance(data.get(key), (int, float)) and data[key]}
    if len(values) < 3:
        return f"- {key}: not enough results to compare ({len(values)})"
    median = sorted(values.values())[len(values) // 2]
    outliers = {label: v for label, v in values.items() if median and abs(v - median) / median * 100 > pct}
    span = max(values.values()) - min(values.values())
    line = (f"- {key}: median {median:g}, span {span:g} "
            f"({span / median * 100:.1f}% of the median) across {len(values)} runners")
    if outliers:
        worst = ", ".join(f"`{label}` {v:g}" for label, v in outliers.items())
        line += f" — **outside {pct:g}%: {worst}**"
    return line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--expect", default="", help="comma separated runner labels, in run order")
    args = ap.parse_args()

    found = find(args.root)
    order = [l for l in args.expect.split(",") if l.strip()] or sorted(found)
    lines = [
        "| runner | result | duration | chars/s | silence | longest pause | median F0 | wall/audio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [row(label.strip(), found.get(label.strip())) for label in order]
    missing = [l for l in order if l.strip() not in found]
    if missing:
        lines.append("")
        lines.append(f"No file came back from: {', '.join(missing)}")
    lines.append("")
    lines.append("**Spread across runners**")
    for key in ("seconds", "median_f0_hz", "silence_ratio", "chars_per_second"):
        lines.append(spread(found, key))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

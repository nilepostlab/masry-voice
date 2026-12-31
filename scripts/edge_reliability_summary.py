#!/usr/bin/env python3
"""Both reliability results as one short page, with the verdicts spelled out."""
from __future__ import annotations

import argparse
import json
import os


def load(root: str, mode: str) -> dict | None:
    for base, _, files in os.walk(root):
        if "reliability.json" in files:
            with open(os.path.join(base, "reliability.json"), encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("mode") == mode:
                return data
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()
    out = []

    rep = load(args.root, "repeat")
    out.append("## Repeat: a 2000-character text, five times")
    if not rep:
        out.append("No result came back from the repeat job.")
    else:
        rate = rep["total_connection_closed"] / max(rep["total_attempts"], 1) * 100
        out.append(f"- characters per pass: {rep['chars']}")
        out.append(f"- sentences: {rep['total_sentences']}, attempts: {rep['total_attempts']}, "
                   f"retries: {rep['total_retries']}, ConnectionClosed: {rep['total_connection_closed']} "
                   f"({rate:.1f}% of attempts)")
        out.append(f"- every pass reached the end: **{'yes' if rep['complete_every_pass'] else 'no'}**")
        for p in rep["passes"]:
            out.append(f"  - pass {p['pass']}: {p['ok']}/{p['sentences']} sentences, "
                       f"{p['seconds']} s, {p['retries']} retries, complete={p['complete']}")

    ep = load(args.root, "episode")
    out.append("")
    out.append("## One episode: ~74 minutes, once")
    if not ep:
        out.append("No result came back from the episode job.")
    else:
        st = ep["stats"]
        tail = ep["tail"]
        cuts = ep["cuts_over_4s"]
        out.append(f"- audio: {ep['audio_minutes']} min from {ep['chars']} characters")
        out.append(f"- sentences: {st['ok']}/{st['sentences']}, retries: {st['retries']}, "
                   f"ConnectionClosed: {st['connection_closed']}, wall: {st['wall_seconds']} s "
                   f"(realtime factor {ep['realtime_factor']})")
        out.append(f"- reached the end: **{'yes' if st['complete'] else 'no'}**")
        out.append(f"- last 30 s: speech {tail.get('speech_ratio_last_30s')}, "
                   f"trailing silence {tail.get('trailing_silence_s')} s")
        out.append(f"- silences over 4 s inside the speech: **{len(cuts)}**"
                   + (f" — first at {cuts[0][0]} s for {cuts[0][1]} s" if cuts else ""))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

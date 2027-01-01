#!/usr/bin/env python3
"""Pick the cleanest take of one chunk, not the cleanest whole render.

    python scripts/pick_take.py --dir out --index 5 --takes 3

Each take was rendered from the same chunk text and audited against that chunk's text alone. The
take with the fewest differences wins; ties go to the higher match ratio, then to the earlier take.
Writes `chunk-00N.wav` (the winner) and `pick-00N.json` (every take's score).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--takes", type=int, default=3)
    a = ap.parse_args()

    out = Path(a.dir)
    scores = []
    for k in range(1, a.takes + 1):
        wav = out / f"chunk-{a.index:03d}-take{k}.wav"
        audit = out / f"take-{k}" / "audit.json"
        if not wav.exists():
            continue
        if not audit.exists():
            # nothing to compare against: a take that could not be audited is not a candidate
            scores.append(dict(take=k, errors=None, match_ratio=None, file=str(wav), audited=False))
            continue
        d = json.loads(audit.read_text(encoding="utf-8"))
        scores.append(dict(take=k, errors=d["errors"], match_ratio=d["match_ratio"],
                           differences=d["differences"][:6], file=str(wav), audited=True))
    if not scores:
        raise SystemExit(f"no takes for chunk {a.index}")

    ranked = sorted([s for s in scores if s["audited"]],
                    key=lambda s: (s["errors"], -s["match_ratio"], s["take"]))
    if not ranked:
        raise SystemExit(f"chunk {a.index}: no take could be audited")
    best = ranked[0]
    shutil.copyfile(best["file"], out / f"chunk-{a.index:03d}.wav")
    summary = dict(index=a.index, chosen=best["take"], chosen_errors=best["errors"],
                   takes=scores)
    (out / f"pick-{a.index:03d}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("index", "chosen", "chosen_errors")}))
    for s in scores:
        print(f"  take {s['take']}: errors={s['errors']} ratio={s['match_ratio']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

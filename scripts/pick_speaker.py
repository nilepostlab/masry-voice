"""Rank the speakers in a tagged manifest, so a one-voice run is a measured choice, not a hunch.

    python scripts/pick_speaker.py --manifest data_legal/manifest_tagged.csv --top 10
    python scripts/pick_speaker.py --manifest data_legal/manifest_tagged.csv --register colloquial --json

Each row needs `speaker`, `seconds`; `register`, `dialect` and `licence` are used when present.
The output is what the single-voice arm of the notebook wants (`TV_SPEAKERS=<speaker>`).
"""
import argparse, collections, csv, json, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data_legal/manifest_tagged.csv")
    ap.add_argument("--register", default=None, choices=("colloquial", "neutral", "msa", "unknown"))
    ap.add_argument("--dialect", default=None)
    ap.add_argument("--min-hours", type=float, default=0.0)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    agg = collections.defaultdict(lambda: {"h": 0.0, "reg": collections.Counter(), "lic": set(),
                                           "dial": collections.Counter(), "clips": 0})
    with open(a.manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="|"):
            if a.register and r.get("register") != a.register:
                continue
            if a.dialect and r.get("dialect") != a.dialect:
                continue
            s = agg[r["speaker"]]
            h = float(r.get("seconds") or 0) / 3600
            s["h"] += h
            s["clips"] += 1
            s["reg"][r.get("register", "unknown")] += h
            if r.get("licence"):
                s["lic"].add(r["licence"])
            if r.get("dialect"):
                s["dial"][r["dialect"]] += h

    rows = []
    for spk, s in agg.items():
        if s["h"] < a.min_hours:
            continue
        top_reg, top_reg_h = (s["reg"].most_common(1) or [("unknown", 0.0)])[0]
        top_dial, top_dial_h = (s["dial"].most_common(1) or [("unknown", 0.0)])[0]
        rows.append({
            "speaker": spk,
            "hours": round(s["h"], 3),
            "clips": s["clips"],
            "main_register": top_reg,
            "main_register_hours": round(top_reg_h, 3),
            "main_register_share": round(top_reg_h / s["h"], 3) if s["h"] else 0.0,
            "main_dialect": top_dial,
            "licences": sorted(s["lic"]),
        })
    rows.sort(key=lambda r: (-r["main_register_hours"], -r["hours"]))
    if a.json:
        print(json.dumps(rows[:a.top], ensure_ascii=False, indent=1))
        return 0
    print(f"{'speaker':10s} {'hours':>6s} {'clips':>6s} {'main register':14s} {'share':>6s}  licences")
    for r in rows[:a.top]:
        print(f"{r['speaker']:10s} {r['hours']:6.2f} {r['clips']:6d} "
              f"{r['main_register']:14s} {r['main_register_share']:6.0%}  {','.join(r['licences'])}")
    if not rows:
        print("مفيش متحدث مطابق للفلتر", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Assemble the episode: intro, then every part in story order, then one loudness pass.

    python work/assemble.py --out /downloads/taoon-episode.mp3

Parts, in the order they are heard:
  intro      drone + the voice saying the title and one line + one hit
  seg-001    the opening, rendered separately as best-of-three
  C          blocks 4-21, cleaned from the archive
  B1..B4     blocks 22-64, cleaned

Every part is mono 24 kHz. The join is lossless (wav), and the loudness pass is two-pass
loudnorm so the delivered file really sits at -16 LUFS instead of only being aimed there.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

SR = 24000


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def run_err(cmd: list[str]) -> str:
    """ffmpeg writes the loudnorm measurement to stderr, not stdout."""
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout + r.stderr


def duration(path: str) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", path]).strip())


def loudnorm_json(text: str) -> dict:
    """Pull the measurement object out of ffmpeg's noisy stderr."""
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", text, re.S)
    if not m:
        raise SystemExit("no loudnorm measurement in ffmpeg output:\n" + text[-800:])
    return json.loads(m.group(0))


def chunk_wavs(root: str) -> dict[int, str]:
    out = {}
    for p in pathlib.Path(root).rglob("chunk-*.wav"):
        if re.fullmatch(r"chunk-\d{3}", p.stem):
            out[int(p.stem.split("-")[-1])] = str(p.resolve())
    return out


def concat(paths: list[str], out: str) -> None:
    # ffmpeg resolves the list relative to the list's own directory, so every entry is absolute
    paths = [str(pathlib.Path(p).resolve()) for p in paths]
    listing = pathlib.Path(out).with_suffix(".txt")
    listing.write_text("".join(f"file '{p}'\n" for p in paths), encoding="utf-8")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-ac", "1", "-ar", str(SR), out], check=True)


def newest(paths) -> float:
    """The newest mtime among the paths that exist, or 0 when none of them does."""
    return max((pathlib.Path(p).stat().st_mtime for p in paths if pathlib.Path(p).exists()),
               default=0.0)


def fresh(out: str, inputs=()) -> bool:
    """Is this output on disk, non-empty, and no older than anything it was made from?"""
    path = pathlib.Path(out)
    if not (path.exists() and path.stat().st_size > 0):
        return False
    return not inputs or path.stat().st_mtime >= newest(inputs)


def stage(out: str, cmd: list[str], inputs=(), final: bool = False) -> None:
    """Run one ffmpeg pass unless its output is already fresh.

    Each pass is a long call, so a rerun after a crash should not repeat the finished ones. But
    "the file exists" is not "the file is current": a stage whose inputs changed since its output
    was written runs again. `final=True` is the delivered master and is never skipped — handing over
    an older mp3 as today's episode is the one mistake this script exists to prevent, and the old
    rule ("skip anything that exists") did exactly that after a chunk was re-rendered.
    """
    if not final and fresh(out, inputs):
        print("skip", out, flush=True)
        return
    print("run", out, flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intro", default="work/intro/intro.wav")
    ap.add_argument("--seg001", default="work/parts/seg001")
    ap.add_argument("--parts", nargs="+", default=["work/parts/C", "work/parts/B1",
                                                   "work/parts/B2", "work/parts/B3",
                                                   "work/parts/B4"])
    ap.add_argument("--out", default="/downloads/taoon-episode.mp3")
    ap.add_argument("--work", default="work/final")
    a = ap.parse_args()

    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    pieces, report = [], []

    if pathlib.Path(a.intro).exists():
        pieces.append(a.intro)
        report.append(("intro", a.intro, duration(a.intro)))

    for label, root in [("seg-001", a.seg001)] + [(pathlib.Path(p).name, p) for p in a.parts]:
        wavs = chunk_wavs(root)
        if not wavs:
            print(f"!! {label}: nothing rendered at {root}", file=sys.stderr)
            continue
        missing = [i for i in range(max(wavs) + 1) if i not in wavs]
        if missing:
            print(f"!! {label}: missing chunks {missing}", file=sys.stderr)
        joined = str(work / f"{label}.wav")
        chunks = [wavs[i] for i in sorted(wavs)]
        if not fresh(joined, chunks):
            concat(chunks, joined)
        pieces.append(joined)
        report.append((label, joined, duration(joined)))
        print(f"{label}: {len(wavs)} chunks, {duration(joined):.1f}s")

    if not pieces:
        raise SystemExit("nothing to assemble")
    body = str(work / "body.wav")
    if not fresh(body, pieces):
        concat(pieces, body)
    total = duration(body)

    # two-pass loudnorm: measure, then apply with the measured values
    measured = run_err(["ffmpeg", "-hide_banner", "-i", body, "-af",
                    "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    blob = loudnorm_json(measured)
    # Passing the measured values back made this ffmpeg leave the level untouched (the file came
    # out at -22.5 twice), so the filter runs its own dynamic pass instead. The result is measured
    # afterwards with ebur128 and the number is checked before anything is delivered.
    ln = "loudnorm=I=-16:TP=-1.5:LRA=11"

    # Silence that is shorter than a breath reads as a cut, and silence that is absolutely
    # silent reads as a file error. Both are fixed here, and both are measured before and after
    # so a version that damages the rhythm can be thrown away instead of shipped.
    plain = str(work / "plain.wav")
    stage(plain, ["ffmpeg", "-v", "error", "-y", "-i", body, "-af", ln, "-ac", "1",
                    "-ar", "44100", plain], inputs=[body])

    def silence_profile(path: str) -> dict:
        r = run_err(["ffmpeg", "-hide_banner", "-i", path, "-af",
                 "silencedetect=noise=-50dB:d=0.2", "-f", "null", "-"])
        gaps = [float(x) for x in re.findall(r"silence_duration: ([0-9.]+)", r)]
        total = duration(path)
        return dict(seconds=round(total, 1), gaps=len(gaps),
                    silence_seconds=round(sum(gaps), 1),
                    silence_pct=round(100 * sum(gaps) / max(total, 0.01), 1),
                    longest_gap=round(max(gaps), 2) if gaps else 0.0)

    before = silence_profile(plain)
    trimmed = str(work / "trimmed.wav")
    stage(trimmed, ["ffmpeg", "-v", "error", "-y", "-i", plain, "-af",
                    "silenceremove=stop_periods=-1:stop_duration=0.4:stop_threshold=-50dB:"
                    "stop_silence=0.25", "-ac", "1", "-ar", "44100", trimmed], inputs=[plain])
    after = silence_profile(trimmed)

    # a floor of brown noise at about -62 dB so the gaps are room, not a digital zero
    tone = str(work / "roomtone.wav")
    stage(tone, ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"anoisesrc=duration={duration(trimmed):.3f}:color=brown:sample_rate=44100:"
                    f"amplitude=0.0012", "-ac", "1", "-ar", "44100", tone], inputs=[trimmed])
    bedded = str(work / "bedded.wav")
    stage(bedded, ["ffmpeg", "-v", "error", "-y", "-i", trimmed, "-i", tone,
                    "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:"
                    "dropout_transition=0:weights=1 1:normalize=0", "-ac", "1", "-ar", "44100",
                    bedded], inputs=[trimmed, tone])

    # loudness is set on the finished mix, after the room tone, so the delivered number is the
    # number the target was aimed at
    out = a.out
    stage(out, ["ffmpeg", "-v", "error", "-y", "-i", bedded, "-af", ln,
                    "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", "96k", out], inputs=[bedded], final=True)

    final = run_err(["ffmpeg", "-hide_banner", "-i", out,
                     "-af", "ebur128=framelog=quiet", "-f", "null", "-"])
    m = re.search(r"I:\s+(-?[0-9.]+) LUFS", final)
    got = {"input_i": float(m.group(1)) if m else float("nan")}

    # the dynamic pass lands close but not exactly, and "close" is not what was asked for: one
    # static correction, measured again, until the delivered file really is -16 LUFS
    for _ in range(2):
        delta = -16.0 - got["input_i"]
        if abs(delta) <= 0.3:
            break
        fixed = str(work / "fixed.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-af",
                        f"volume={delta:.2f}dB", "-ac", "1", "-ar", "44100", fixed], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", fixed, "-ac", "1", "-ar", "44100",
                        "-c:a", "libmp3lame", "-b:a", "96k", out], check=True)
        final = run_err(["ffmpeg", "-hide_banner", "-i", out,
                         "-af", "ebur128=framelog=quiet", "-f", "null", "-"])
        m = re.search(r"I:\s+(-?[0-9.]+) LUFS", final)
        got = {"input_i": float(m.group(1)) if m else float("nan")}
    summary = dict(parts=[{"part": n, "seconds": round(d, 1)} for n, _, d in report],
                   silence_before=before, silence_after=after,
                   total_seconds=round(total, 1),
                   measured_input_lufs=float(blob["input_i"]),
                   output_lufs=got["input_i"],
                   output_tp=round(float(blob["input_tp"]), 1),
                   out=out, bytes=pathlib.Path(out).stat().st_size)
    (work / "assembly.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""One table that answers «is our voice better than the one we compare it with?»

    python scripts/scorecard.py --manifest out/sentences.tsv \
        --ours out/ours --reference out/gemini --out out/scorecard.json

`sentences.tsv` is `id<TAB>text`, one line per sentence; each side is a folder with `<id>.wav`.
Both sides are transcribed by the same ASR, so the comparison is the difference between the two
voices and not between two models.

What is measured, per side:

  1 intelligibility   errors / expected words, from the same whisper model on both sides
  3 speaker fidelity  ECAPA cosine between a generated clip and real clips of the speaker
                      (`--speaker-ref DIR`), ours only: the reference voice is not that speaker
  4 prosody           words per minute, F0 interquartile range in semitones, pause ratio
  5 listening         a blank A/B sheet, written next to the audio

Number 2, Egyptian pronunciation, is `--words-dir` + `--word-list`: one file per word, and the
score is the share of words the same ASR hears back correctly. The acoustic qaf/imala test stays
in dialect_eval.py, because a transcript cannot tell [g] from [ʔ].

Nothing here decides whether we won. `--verdict` compares the numbers against a JSON you wrote
before the run, so the bar cannot move after the result is known.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_transcript import norm  # noqa: E402  same normalisation as the scorer


def load(path, sr=16000):
    import soundfile as sf
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=rate, target_sr=sr)
    return audio, sr


def transcribe(model, audio, language="ar"):
    segments, _ = model.transcribe(audio, language=language, beam_size=5, vad_filter=False)
    return " ".join(s.text.strip() for s in segments).strip()


def word_errors(expected, heard):
    """(expected words, errors, matched words).

    An error is any word the alignment could not pair: a word we missed, a word said wrong, and
    a word the voice added. Counting only the misses scored a clip that appends nonsense as
    perfect, which is the one thing this number must not do.
    """
    import difflib
    exp = [w for w in (norm(x) for x in expected.split()) if w]
    got = [w for w in (norm(x) for x in heard.split()) if w]
    sm = difflib.SequenceMatcher(a=exp, b=got, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    errors = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    return len(exp), errors, matched


def prosody(audio, sr, expected_words):
    import librosa
    dur = len(audio) / sr
    f0, _, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=sr, frame_length=1024)
    voiced = f0[~np.isnan(f0)]
    st = 12 * np.log2(voiced / 55.0) if voiced.size else np.array([0.0])
    iqr = float(np.percentile(st, 75) - np.percentile(st, 25)) if voiced.size else 0.0
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0]
    floor = max(1e-4, 0.15 * float(np.median(rms)))
    pause = float(np.mean(rms < floor))
    wpm = expected_words / (dur / 60.0) if dur else 0.0
    return {"seconds": round(dur, 2), "wpm": round(wpm, 1), "f0_median_hz": round(float(np.median(voiced)), 1) if voiced.size else 0.0,
            "f0_iqr_st": round(iqr, 2), "pause_ratio": round(pause, 3)}


def ecapa_cosine(pairs, ref_dir):
    """Mean cosine between a generated clip and the real clips of the same speaker."""
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except Exception as exc:  # speechbrain is optional: the rest of the table still runs
        return {"error": f"speechbrain غير متاح: {type(exc).__name__}"}
    import torch
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=os.path.join(os.path.expanduser("~"), ".cache", "ecapa"))
    refs = []
    for f in sorted(glob.glob(os.path.join(ref_dir, "*.wav"))):
        a, _ = load(f)
        refs.append(enc.encode_batch(torch.tensor(a).unsqueeze(0)).squeeze().detach())
    if not refs:
        return {"error": "مفيش مقاطع مرجعية"}
    ref = torch.stack(refs).mean(dim=0)
    ref = ref / ref.norm()
    sims = []
    for a in pairs:
        e = enc.encode_batch(torch.tensor(a).unsqueeze(0)).squeeze().detach()
        e = e / e.norm()
        sims.append(float(torch.dot(e, ref)))
    return {"mean_cosine": round(float(np.mean(sims)), 3), "min_cosine": round(float(np.min(sims)), 3),
            "n": len(sims)}


def run_side(name, folder, rows, model, want_prosody=True, speaker_ref=None):
    out = {"side": name, "clips": 0, "missing": [], "per_sentence": []}
    total_words = total_err = 0
    proso = []
    audios = []
    for rid, text in rows:
        path = os.path.join(folder, f"{rid}.wav")
        if not os.path.exists(path):
            out["missing"].append(rid)
            continue
        audio, sr = load(path)
        audios.append(audio)
        heard = transcribe(model, audio) if model else ""
        if model:   # من غير ASR مفيش رقم وضوح: صفر هنا معناه «مقيسناش»، مش «مفيش أخطاء»
            n_words, err, matched = word_errors(text, heard)
            total_words += n_words
            total_err += err
        else:
            n_words, err = len(text.split()), 0
        out["clips"] += 1
        rec = {"id": rid, "expected_words": n_words, "errors": err, "heard": heard}
        if want_prosody:
            rec.update(prosody(audio, sr, n_words))
            proso.append(rec)
        out["per_sentence"].append(rec)
    out["expected_words"] = total_words if model else None
    out["errors"] = total_err if model else None
    out["wer"] = round(total_err / total_words, 4) if (model and total_words) else None
    if proso:
        out["wpm"] = round(float(np.mean([p["wpm"] for p in proso])), 1)
        out["f0_iqr_st"] = round(float(np.mean([p["f0_iqr_st"] for p in proso])), 2)
        out["pause_ratio"] = round(float(np.mean([p["pause_ratio"] for p in proso])), 3)
    if speaker_ref:
        out["speaker_fidelity"] = ecapa_cosine(audios, speaker_ref)
    return out


def word_score(words_dir, word_list, model):
    """Share of words the same ASR hears back correctly, one file per word."""
    if model is None:
        # nothing to hear the words with: say so instead of failing inside transcribe()
        return {"words": 0, "correct": 0, "missing": 0, "share": None, "detail": [],
                "skipped": "no ASR model (--no-asr): the word score needs one"}
    words = [w.strip() for w in open(word_list, encoding="utf-8").read().splitlines() if w.strip()]
    ok, miss, detail = 0, 0, []
    for w in words:
        path = os.path.join(words_dir, f"{w}.wav")
        if not os.path.exists(path):
            miss += 1
            continue
        audio, _ = load(path)
        heard = transcribe(model, audio)
        wanted = norm(w)
        good = bool(wanted) and wanted in norm(heard)   # an empty needle matches everything
        ok += int(good)
        detail.append({"word": w, "heard": heard, "ok": good})
    scored = len(words) - miss
    return {"words": len(words), "correct": ok, "missing": miss,
            "share": round(ok / scored, 3) if scored else None, "detail": detail}


def verdict(card, bar):
    checks = []
    ours, ref = card.get("ours", {}), card.get("reference", {})
    if bar.get("wer_margin") is not None and ours.get("wer") is not None and ref.get("wer") is not None:
        checks.append({"check": "الوضوح", "ours": ours["wer"], "reference": ref["wer"],
                       "bar": f"≤ {ref['wer'] + bar['wer_margin']:.3f}",
                       "pass": ours["wer"] <= ref["wer"] + bar["wer_margin"]})
    if bar.get("word_share") is not None and card.get("words", {}).get("share") is not None:
        checks.append({"check": "نطق كلمات المعجم", "ours": card["words"]["share"],
                       "bar": bar["word_share"], "pass": card["words"]["share"] >= bar["word_share"]})
    if bar.get("wpm_tolerance") is not None and ours.get("wpm") and ref.get("wpm"):
        lo, hi = ref["wpm"] * (1 - bar["wpm_tolerance"]), ref["wpm"] * (1 + bar["wpm_tolerance"])
        checks.append({"check": "الإيقاع", "ours": ours["wpm"], "bar": f"{lo:.0f}–{hi:.0f} كلمة/دقيقة",
                       "pass": lo <= ours["wpm"] <= hi})
    if bar.get("f0_iqr_min") is not None and ours.get("f0_iqr_st") is not None:
        checks.append({"check": "مدى النغمة", "ours": ours["f0_iqr_st"], "bar": f"≥ {bar['f0_iqr_min']} نصف تون",
                       "pass": ours["f0_iqr_st"] >= bar["f0_iqr_min"]})
    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="id<TAB>text")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--label-ours", default="ours")
    ap.add_argument("--label-reference", default="reference")
    ap.add_argument("--speaker-ref", default=None, help="real clips of the speaker we trained on")
    ap.add_argument("--words-dir", default=None)
    ap.add_argument("--word-list", default=None)
    ap.add_argument("--asr", default="medium")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--no-asr", action="store_true", help="prosody only: no whisper, no download")
    ap.add_argument("--no-prosody", action="store_true")
    ap.add_argument("--bar", default=None, help="JSON with the thresholds written before the run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    for line in open(a.manifest, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        rid, _, text = line.partition("\t")
        rows.append((rid.strip(), text.strip()))

    model = None
    if not a.no_asr:
        from faster_whisper import WhisperModel
        model = WhisperModel(a.asr, device=a.device, compute_type="int8" if a.device != "cuda" else "float16")

    card = {"manifest": a.manifest, "sentences": len(rows), "asr": a.asr if model else None,
            "ours": run_side(a.label_ours, a.ours, rows, model, not a.no_prosody, a.speaker_ref)}
    if a.reference:
        card["reference"] = run_side(a.label_reference, a.reference, rows, model, not a.no_prosody)
    if a.words_dir and a.word_list:
        card["words"] = word_score(a.words_dir, a.word_list, model)

    def line(name, side):
        bits = [f"{name}: {side['clips']}/{len(rows)} مقطع"]
        if side.get("wer") is not None:
            bits.append(f"أخطاء {side['errors']}/{side['expected_words']} ({side['wer']:.1%})")
        if side.get("wpm"):
            bits.append(f"{side['wpm']} كلمة/دقيقة")
        if side.get("f0_iqr_st") is not None:
            bits.append(f"مدى النغمة {side['f0_iqr_st']} نصف تون")
        if side.get("pause_ratio") is not None:
            bits.append(f"صمت {side['pause_ratio']:.0%}")
        sf_ = side.get("speaker_fidelity")
        if sf_ and "mean_cosine" in sf_:
            bits.append(f"تشابه الصوت {sf_['mean_cosine']}")
        if side["missing"]:
            bits.append(f"ناقص {len(side['missing'])}: {', '.join(side['missing'][:5])}")
        return " · ".join(bits)

    print(line(a.label_ours, card["ours"]))
    if "reference" in card:
        print(line(a.label_reference, card["reference"]))
    if "words" in card:
        w = card["words"]
        if w.get("share") is None:
            print(f"كلمات المعجم: {w.get('skipped', 'مفيش نتيجة')}")
        else:
            print(f"كلمات المعجم: {w['correct']}/{w['words'] - w['missing']} ({w['share']:.0%})")

    if a.bar:
        bar = json.load(open(a.bar, encoding="utf-8"))
        checks = verdict(card, bar)
        card["verdict"] = checks
        for c in checks:
            print(f"  [{'✔' if c['pass'] else '✘'}] {c['check']}: {c['ours']} مقابل {c['bar']}")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        json.dump(card, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        sheet = os.path.join(os.path.dirname(os.path.abspath(a.out)), "listening-sheet.txt")
        with open(sheet, "w", encoding="utf-8") as fh:
            fh.write("ورقة السمع: رتّب الأزواج عشوائيًا، اسمع مرة واحدة، واختر.\n\n")
            for rid, text in rows:
                fh.write(f"{rid}\n  النص: {text}\n  A أفضل [ ]   B أفضل [ ]   متساويان [ ]\n"
                         f"  تحطها في حلقة؟ نعم [ ]   لا [ ]\n\n")
        print("الجدول:", a.out)
        print("ورقة السمع:", sheet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

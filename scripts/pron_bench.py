#!/usr/bin/env python3
"""Six words that came out wrong, four ways of saying each, and the numbers that explain why.

    python scripts/pron_bench.py --ref ref.wav --out out

The words are the ones the show's owner heard wrong in edge-tts and in the Chatterbox clone:
قطر، الدلتا، اتولدت، اشتغلت، شغلت، اتولد. Each one is said twice per variant, alone and inside a
carrier sentence, so the ear has both the isolated word and the word where it lives. Four variants:

    chatterbox plain      the clone, text as written
    chatterbox diacritized the clone, with the hard word pointed (قُطْر، الدِّلْتا …)
    edge plain            the network voice, same text
    edge diacritized      the network voice, same pointing

Everything is measured from the audio that came back: peak, how many samples sit at full scale,
the share of energy above 8 kHz, and the median F0. The clipping question is answered here rather
than guessed at, because "الصوت عالي" is a symptom with a number behind it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_probe import PITCH, RATE, SR, decode, speak as edge_speak  # noqa: E402

WORDS = [
    ("قطر", "قُطْر", "القطر وصل المحطة الساعة تلاتة بعد نص الليل.", "القُطْر وصل المحطة الساعة تلاتة بعد نص الليل."),
    ("الدلتا", "الدِّلْتا", "الطين في الدلتا بيفضل على الحيطة لآخر متر.", "الطين في الدِّلْتا بيفضل على الحيطة لآخر متر."),
    ("اتولدت", "اتْوَلَدْت", "اتولدت في القاهرة وما شفتش الدلتا غير من شباك القطر.", "اتْوَلَدْت في القاهرة وما شفتش الدلتا غير من شباك القطر."),
    ("اشتغلت", "اشْتَغَلْت", "اشتغلت في مصلحة الصحة العمومية سنة تلاتين.", "اشْتَغَلْت في مصلحة الصحة العمومية سنة تلاتين."),
    ("شغلت", "شُغْلَت", "شغلت الفانوس ودخلت المدافن لوحدي.", "شُغْلَت الفانوس ودخلت المدافن لوحدي."),
    ("اتولد", "اتْوَلَد", "الولد اللي اتولد في الليلة دي محدش دفه.", "الولد اللي اتْوَلَد في الليلة دي محدش دفه."),
]


def analyse(wave: np.ndarray) -> dict:
    """What a listener calls 'too loud' or 'unclean', as numbers."""
    if not len(wave):
        return {}
    peak = float(np.abs(wave).max())
    clipped = int(np.sum(np.abs(wave) >= 0.999))
    win = int(SR * 0.02)
    frames = len(wave) // win
    if frames:
        rms = np.sqrt(np.mean(wave[: frames * win].reshape(frames, win) ** 2, axis=1))
        loud = rms[rms > 1e-5]
    else:
        loud = np.array([])
    spec = np.abs(np.fft.rfft(wave * np.hanning(len(wave)))) if len(wave) > 8 else np.zeros(1)
    freqs = np.fft.rfftfreq(len(wave), 1 / SR) if len(wave) > 8 else np.zeros(1)
    hf = float(spec[freqs > 8000].sum() / max(spec.sum(), 1e-9))
    return {
        "seconds": round(len(wave) / SR, 2),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
        "clipped_share": round(clipped / len(wave), 5),
        "hf_energy_ratio": round(hf, 4),
        "mean_dbfs": round(float(20 * np.log10(max(loud.mean(), 1e-9))), 1) if loud.size else None,
    }


def polish(wave: np.ndarray) -> np.ndarray:
    """What the delivered audio should have had: -18.9 LUFS and a -1 dBTP ceiling."""
    peak = float(np.abs(wave).max()) if len(wave) else 0.0
    if not peak:
        return wave
    # loudnorm wants a file; do the equivalent in one pass here: level then a soft ceiling
    target_rms = 10 ** (-18.9 / 20)
    rms = float(np.sqrt((wave.astype(np.float64) ** 2).mean()))
    if rms > 0:
        wave = wave * (target_rms / rms)
    ceiling = 10 ** (-1.0 / 20)
    peak = float(np.abs(wave).max())
    if peak > ceiling:
        wave = np.tanh(wave / ceiling * 0.9) * ceiling
    return wave.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="cloning reference (public audio, cut in the runner)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--repo", default="oddadmix/lahgtna-chatterbox-v1")
    ap.add_argument("--skip-chatterbox", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import soundfile as sf

    clone = None
    if not args.skip_chatterbox:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        from huggingface_hub import snapshot_download
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ChatterboxMultilingualTTS.from_local(snapshot_download(args.repo), device)
        print(f"chatterbox loaded on {device}", flush=True)

        def clone(text: str) -> np.ndarray:
            wav = model.generate(text=text, language_id="ar", audio_prompt_path=args.ref,
                                 exaggeration=0.5, temperature=0.8, cfg_weight=0.5)
            audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
            sr = int(getattr(model, "sr", SR))
            if sr != SR:
                n = int(round(len(audio) * SR / sr))
                audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
            return audio.astype(np.float32)

    variants = {
        "chatterbox_plain": (clone, False),
        "chatterbox_diac": (clone, True),
        "edge_plain": (lambda t: decode(edge_speak(t, "ar-EG-ShakirNeural")), False),
        "edge_diac": (lambda t: decode(edge_speak(t, "ar-EG-ShakirNeural")), True),
    }
    if args.skip_chatterbox:
        variants = {k: v for k, v in variants.items() if not k.startswith("chatterbox")}

    gap = np.zeros(int(SR * 0.45), dtype=np.float32)
    summary = {"rate": RATE, "pitch": PITCH, "words": [w[0] for w in WORDS], "variants": {}}

    for name, (say, diacritized) in variants.items():
        pieces, items = [], []
        for i, (plain, pointed, carrier_plain, carrier_pointed) in enumerate(WORDS):
            word = pointed if diacritized else plain
            carrier = carrier_pointed if diacritized else carrier_plain
            for kind, text in (("word", word), ("sentence", carrier)):
                raw = say(text)
                before = analyse(raw)
                after = analyse(polish(raw))
                pieces.extend([polish(raw), gap])
                items.append({"word": plain, "kind": kind, "text": text,
                              "raw": before, "polished": after})
                print(f"  {name} {i+1}/{len(WORDS)} {kind} {plain}: "
                      f"peak {before.get('peak_dbfs')} dBFS, clipped {before.get('clipped_samples')}",
                      flush=True)
        audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        sf.write(os.path.join(args.out, f"{name}.wav"), audio, SR, subtype="PCM_16")
        sf.write(os.path.join(args.out, f"{name}.mp3"), audio, SR, format="MP3")
        summary["variants"][name] = {
            "seconds": round(len(audio) / SR, 1),
            "raw_peak_dbfs_max": max((it["raw"].get("peak_dbfs", -99) for it in items), default=None),
            "raw_clipped_samples": sum(it["raw"].get("clipped_samples", 0) for it in items),
            "raw_hf_ratio_max": max((it["raw"].get("hf_energy_ratio", 0) for it in items), default=None),
            "items": items,
        }
        print(f"{name}: {len(audio)/SR:.1f} s", flush=True)

    with open(os.path.join(args.out, "pron_bench.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "items"}
                      for k, v in summary["variants"].items()}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

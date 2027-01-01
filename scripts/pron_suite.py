#!/usr/bin/env python3
"""Twelve tests on six words, in one file, with the labels spoken.

    python scripts/pron_suite.py main   --ref ref.wav --out out          # tests 1-9, 11, 12
    python scripts/pron_suite.py runner --ref ref.wav --out out --label ubuntu-22.04   # test 10
    python scripts/pron_suite.py merge  --out out                        # one mp3 + one table

The point is that the file can be listened to from beginning to end without a second document: a
voice says the name of each test, then the test speaks the same six words in the same order. The
label voice is Microsoft's female ar-EG voice, deliberately not any voice under test.

Every segment is measured as it is made (peak, clipped samples, high-frequency energy, level) and
the merge writes the table next to the audio, so a claim about "الصوت عالي" or "النطق غلط" can be
checked against a number in the same folder.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pron_bench import WORDS, analyse, polish  # noqa: E402

SR = 24000
LABEL_VOICE = "ar-EG-SalmaNeural"
GAP = 0.45

# what each test is called out loud, in order
TESTS = [
    (1, "الاختبار الأول: تشاتربوكس، الكلمة لوحدها"),
    (2, "الاختبار التاني: إيدج، الكلمة لوحدها"),
    (3, "الاختبار التالت: سيلمة، الكلمة لوحدها"),
    (4, "الاختبار الرابع: تشاتربوكس، الكلمة جوه جملة"),
    (5, "الاختبار الخامس: إيدج، الكلمة جوه جملة"),
    (6, "الاختبار السادس: تشاتربوكس، الكلمة مشكّلة بإيدينا"),
    (7, "الاختبار السابع: إيدج، الكلمة مشكّلة بإيدينا"),
    (8, "الاختبار التامن: تشاتربوكس، الكلمة بتشكيل مشكال التلقائي"),
    (9, "الاختبار التاسع: المرجع الأصلي من الحلقة المنزّلة"),
    (10, "الاختبار العاشر: نفس العينة على تلات رانرز مختلفة"),
    (11, "الاختبار الحداشر: خرج تشاتربوكس الخام، وبعده بعد التطبيع"),
    (12, "الاختبار الاتناشر: تلات مراجع كلون من مواضع مختلفة من الحلقة"),
]


def edge(text: str, voice: str = "ar-EG-ShakirNeural", attempts: int = 4) -> np.ndarray:
    """The network voice drops a request now and then; a test suite should not die of it."""
    import time
    from edge_probe import decode, speak
    last = None
    for attempt in range(attempts):
        try:
            return decode(speak(text, voice))
        except Exception as exc:
            last = exc
            if attempt < attempts - 1:
                time.sleep(1.5 * (attempt + 1))
    raise last


def load_clone(ref: str, repo: str):
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from huggingface_hub import snapshot_download
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxMultilingualTTS.from_local(snapshot_download(repo), device)
    print(f"chatterbox on {device}", flush=True)

    def say(text: str, reference: str | None = None) -> np.ndarray:
        wav = model.generate(text=text, language_id="ar", audio_prompt_path=reference or ref,
                             exaggeration=0.5, temperature=0.8, cfg_weight=0.5)
        audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
        sr = int(getattr(model, "sr", SR))
        if sr != SR:
            n = int(round(len(audio) * SR / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        return audio.astype(np.float32)

    return say


def load_silma(ref: str):
    from silma_tts.api import SilmaTTS
    tts = SilmaTTS()

    def say(text: str) -> np.ndarray:
        wav, sr, _ = tts.infer(ref_file=ref, ref_text=None, gen_text=text)
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != SR:
            n = int(round(len(audio) * SR / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        return audio

    return say


def mishkal(text: str) -> str:
    from mishkal.tashkeel import TashkeelClass
    return TashkeelClass().tashkeel(text).strip()


def save(out: str, name: str, audio: np.ndarray, meta: dict) -> dict:
    import soundfile as sf
    path = os.path.join(out, f"{name}.wav")
    sf.write(path, audio, SR, subtype="PCM_16")
    return {"file": f"{name}.wav", "seconds": round(len(audio) / SR, 2), **meta}


def main_part(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    say = load_clone(args.ref, args.repo)
    silma = None
    try:
        silma = load_silma(args.ref)
    except Exception as exc:
        print(f"silma unavailable: {type(exc).__name__}: {exc}", flush=True)

    segments = []

    failures = []

    def render(name: str, test: int, maker) -> None:
        try:
            _render(name, test, maker)
        except Exception as exc:
            failures.append({"test": test, "segment": name, "error": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"{name} failed: {type(exc).__name__}: {exc}", flush=True)

    def _render(name: str, test: int, maker) -> None:
        pieces, items = [], []
        for plain, diac, carrier_plain, carrier_diac in WORDS:
            for kind, text in maker(plain, diac, carrier_plain, carrier_diac):
                raw = maker.say(text)
                before, after = analyse(raw), analyse(polish(raw))
                pieces.extend([polish(raw), np.zeros(int(SR * GAP), dtype=np.float32)])
                items.append({"word": plain, "kind": kind, "text": text,
                              "raw": before, "polished": after})
        audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        segments.append(save(args.out, name, audio, {"test": test, "items": items}))
        print(f"{name}: {len(audio)/SR:.1f} s", flush=True)

    # 1 chatterbox, word alone
    def t1(plain, diac, cp, cd):
        return [("word", plain)]
    t1.say = lambda text: say(text)
    render("t01", 1, t1)

    # 2 edge, word alone
    def t2(plain, diac, cp, cd):
        return [("word", plain)]
    t2.say = lambda text: edge(text)
    render("t02", 2, t2)

    # 3 silma, word alone
    if silma:
        def t3(plain, diac, cp, cd):
            return [("word", plain)]
        t3.say = lambda text: silma(text)
        render("t03", 3, t3)

    # 4 chatterbox, word in a sentence
    def t4(plain, diac, cp, cd):
        return [("sentence", cp)]
    t4.say = lambda text: say(text)
    render("t04", 4, t4)

    # 5 edge, word in a sentence
    def t5(plain, diac, cp, cd):
        return [("sentence", cp)]
    t5.say = lambda text: edge(text)
    render("t05", 5, t5)

    # 6 chatterbox, pointed by hand
    def t6(plain, diac, cp, cd):
        return [("word", diac)]
    t6.say = lambda text: say(text)
    render("t06", 6, t6)

    # 7 edge, pointed by hand
    def t7(plain, diac, cp, cd):
        return [("word", diac)]
    t7.say = lambda text: edge(text)
    render("t07", 7, t7)

    # 8 mishkal's own pointing, through chatterbox
    def t8(plain, diac, cp, cd):
        return [("word", mishkal(plain))]
    t8.say = lambda text: say(text)
    render("t08", 8, t8)

    # 9 the reference itself, from the published episode
    import soundfile as sf
    ref_audio, sr = sf.read(args.ref, dtype="float32")
    if ref_audio.ndim > 1:
        ref_audio = ref_audio.mean(axis=1)
    segments.append(save(args.out, "t09", ref_audio.astype(np.float32),
                         {"test": 9, "note": "the reference clip itself: the show's own narrator"}))

    # 11 raw versus limited, on the first word
    raw = say(WORDS[0][2])
    segments.append(save(args.out, "t11_raw", raw, {"test": 11, "items": [{"raw": analyse(raw)}]}))
    segments.append(save(args.out, "t11_limited", polish(raw),
                         {"test": 11, "items": [{"polished": analyse(polish(raw))}]}))

    # 12 three references from different places in the episode
    refs = [args.ref] + list(args.ref_other)
    for i, clip in enumerate(refs):
        try:
            audio = say(WORDS[1][2], reference=clip)
        except Exception as exc:
            print(f"reference {i} failed: {exc}", flush=True)
            continue
        segments.append(save(args.out, f"t12_ref{i+1}", polish(audio),
                             {"test": 12, "reference": os.path.basename(clip)}))

    json.dump({"segments": segments, "failures": failures},
              open(os.path.join(args.out, "suite_main.json"), "w"), indent=1)
    return 0


def runner_part(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    say = load_clone(args.ref, args.repo)
    audio = polish(say(WORDS[0][2]))
    save(args.out, f"t10_{args.label.replace('.', '_')}", audio,
         {"test": 10, "runner": args.label})
    json.dump({"runner": args.label, "seconds": round(len(audio) / SR, 2),
               "analysis": analyse(audio)},
              open(os.path.join(args.out, f"t10_{args.label.replace('.', '_')}.json"), "w"), indent=1)
    return 0


def merge_part(args) -> int:
    import soundfile as sf
    import glob

    def load(path: str) -> np.ndarray:
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            n = int(round(len(audio) * SR / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        return audio.astype(np.float32)

    found = {}
    for path in glob.glob(os.path.join(args.dir, "**", "*.wav"), recursive=True):
        found[os.path.splitext(os.path.basename(path))[0]] = path

    def label(text: str) -> np.ndarray:
        return polish(edge(text, LABEL_VOICE))

    order = []
    for number, spoken in TESTS:
        order.append((number, "label", spoken))
    pieces, rows = [], []
    gap = np.zeros(int(SR * 0.6), dtype=np.float32)

    for number, _, spoken in order:
        pieces.extend([label(spoken), gap])
        names = []
        if number == 11:
            names = ["t11_raw", "t11_limited"]
        elif number == 12:
            names = [f"t12_ref{i}" for i in (1, 2, 3)]
        elif number == 10:
            names = sorted(n for n in found if n.startswith("t10_"))
        else:
            names = [f"t{number:02d}"]
        for name in names:
            path = found.get(name)
            if not path:
                print(f"missing segment {name}", flush=True)
                continue
            audio = load(path)
            pieces.extend([audio, gap])
            rows.append({"test": number, "segment": name, "seconds": round(len(audio) / SR, 2),
                         "analysis": analyse(audio)})

    audio = np.concatenate(pieces)
    wav = os.path.join(args.dir, "pron-suite.wav")
    sf.write(wav, audio, SR, subtype="PCM_16")
    mp3 = os.path.join(args.dir, "pron-suite.mp3")
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-c:a", "libmp3lame",
                    "-b:a", "96k", mp3], check=True)
    json.dump({"tests": [t[0] for t in TESTS], "rows": rows,
               "minutes": round(len(audio) / SR / 60, 2)},
              open(os.path.join(args.dir, "pron-suite.json"), "w"), indent=1, ensure_ascii=False)
    print(f"pron-suite: {len(audio)/SR/60:.1f} min, {len(rows)} segments")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["main", "runner", "merge"])
    ap.add_argument("--ref", default="")
    ap.add_argument("--ref-start", type=float, default=4.5)
    ap.add_argument("--ref-other", nargs="*", default=[])
    ap.add_argument("--repo", default="oddadmix/lahgtna-chatterbox-v1")
    ap.add_argument("--out", default="out")
    ap.add_argument("--dir", default="out")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if args.part == "main":
        return main_part(args)
    if args.part == "runner":
        return runner_part(args)
    return merge_part(args)


if __name__ == "__main__":
    raise SystemExit(main())

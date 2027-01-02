"""Speech engines. All of them expose speak(text, voice) -> float32 mono @ 24 kHz.

tiny-voca    5.7M params, Apache-2.0, runs on a CPU at about 38x realtime on one core.
             Two trained speakers (arzcs_male, arzcs_female); everything else is
             derived from them and is honestly labelled as a variation, not a voice.
voicetut     612M, Apache-2.0, 15 built-in Egyptian voices + cloning. Needs a GPU
             (or Hugging Face's ZeroGPU, which has a daily quota).
edge         Microsoft ar-EG neural voices. Free, no key, no GPU, network only.
             Flatter delivery, but a reliable fallback that never needs a quota.
"""
from __future__ import annotations
import os
import re
import numpy as np

SR = 24000

_RATE = re.compile(r"^([+-]?\d+)%$")


def edge_rate(speed: float = 1.0, base: str = "+0%") -> str:
    """A pace multiplier as the signed percentage edge-tts takes.

    `--speed 1.1` was parsed, passed through render._speak and dropped: Edge.speak accepted the
    argument and never used it, so the engine the README tells a first-timer to try was the one
    engine where the pace did nothing. edge-tts speaks the pace as rate="+10%", inside its own
    -50%..+100% window, so a pace on top of the engine's own rate adds up and clamps there.
    """
    m = _RATE.match(base.strip()) if base else None
    total = (int(m.group(1)) if m else 0) + round((float(speed) - 1.0) * 100)
    return f"{max(-50, min(100, total)):+d}%"


def voice_seed(voice: str) -> int:
    """A stable seed for a character. Same name, same seed, in every run and every line."""
    import zlib
    return zlib.crc32(voice.encode("utf-8")) % (2 ** 31)


class TinyVoca:
    """Local CPU engine. Needs the forked espeak-ng build: scripts/setup_tinyvoca.sh

    Voice consistency: the speaker embedding is fixed by the checkpoint, and the sampler seed
    is pinned per voice with voice_seed(). Text is read sentence by sentence so a long line and
    a short one draw from the same randomness instead of drifting with the sentence count.
    """

    def __init__(self, checkpoint: str | None = None, espeak_root: str | None = None):
        self.espeak_root = espeak_root or os.environ.get("ARZ_ESPEAK_ROOT", "build/espeak-arz")
        os.environ["ARZ_ESPEAK_ROOT"] = self.espeak_root
        import sys
        from huggingface_hub import snapshot_download
        repo = "oddadmix/tiny-voca-neural-egyptian-code-switching"
        path = snapshot_download(repo) if checkpoint is None else os.path.dirname(checkpoint)
        # The model reads a Latin run (an English word, a URL) through dizione, which resolves
        # DIZIONE_DATA as a *path*. The old default was the bare word "phonemizer", so it only
        # worked when the process happened to run inside the checkpoint's own directory; from
        # anywhere else the first English word ended the render with "no phonemizer data in
        # phonemizer". The checkpoint ships the built data next to its weights: point at that,
        # and leave a value the user set alone.
        self.english_data = os.path.join(path, "phonemizer")
        if not os.environ.get("DIZIONE_DATA"):
            os.environ["DIZIONE_DATA"] = (self.english_data if os.path.isdir(self.english_data)
                                          else "phonemizer")
        sys.path.insert(0, path)
        sys.path.insert(0, os.path.join(path, "code"))
        import tiny_voca_neural as tvn  # noqa: E402
        self._tvn = tvn
        self.model = tvn.load(checkpoint or os.path.join(path,
                            "tiny-voca-neural-egyptian-code-switching.pt"))

    @property
    def voices(self):
        return list(self.model.config.speakers)

    def speak(self, text: str, voice: str = "arzcs_male", speed: float = 1.0) -> np.ndarray:
        import re
        seed = voice_seed(voice)
        parts = [p for p in re.split(r"(?<=[.!؟?])\s+", text.strip()) if p.strip()]
        if not parts:
            parts = [text]
        # only pass a pace when it is not the default, so the call is unchanged at 1.0
        kw = {"seed": seed} if speed == 1.0 else {"seed": seed, "speed": speed}
        try:
            chunks = [np.asarray(self._tvn.speak(self.model, p, voice, **kw), dtype=np.float32)
                      for p in parts]
        except FileNotFoundError as exc:
            if "phonemizer data" not in str(exc):
                raise
            latin = sorted({w for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", text)})
            raise SystemExit(
                "tiny-voca has no English phonemiser data, and this line carries Latin text: "
                + (", ".join(latin[:8]) or "?")
                + f".\n  looked in {self.english_data}\n"
                "  scripts/setup_tinyvoca.sh fetches the checkpoint that ships it. If the weights\n"
                "  came from somewhere else, point DIZIONE_DATA at the checkpoint's `phonemizer`\n"
                "  directory, or take the Latin words out of the line.") from None
        if len(chunks) == 1:
            return chunks[0]
        from .render import join   # the same 30 ms equal-power join the numeral cut uses
        return join(chunks)


class VoiceTut:
    """15 built-in Egyptian voices; GPU. Fetched from the Hub on first use."""

    # The cast belongs to voicetut-tts, and its own registry is the only authority on the names.
    # This list used to be nineteen names remembered from somewhere: sixteen of them do not exist
    # in voicetut-tts 0.1.1 (which ships Abdelrahman, Aly, Abdullah, Kamal, Hossam, Mohamed, Omar,
    # Sayed, Zaki, Asmaa, Esraa, Hanan, Sarah, Yasmin, Omnia), so `voices --engine voicetut`
    # printed a cast that fails with KeyError on the first line, and "Ali"/"Mohammed" were
    # one-letter misspellings of "Aly"/"Mohamed".
    FALLBACK_VOICES = ["Abdelrahman", "Aly", "Abdullah", "Kamal", "Hossam", "Mohamed", "Omar",
                       "Sayed", "Zaki", "Asmaa", "Esraa", "Hanan", "Sarah", "Yasmin", "Omnia"]

    def __init__(self, device: str = "cuda"):
        from voicetut_tts import VoiceTutTTS
        self.tts = VoiceTutTTS.from_pretrained("mohammedaly22/VoiceTut-TTS", device=device)

    @property
    def voices(self):
        try:
            names = [s.speaker_name for s in self.tts.list_speakers()]
        except Exception:
            names = []
        return names or list(self.FALLBACK_VOICES)

    def speak(self, text: str, voice: str = "Ahmed", speed: float = 1.0) -> np.ndarray:
        import soundfile as sf, tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        self.tts.synthesize(text, speaker=voice, speed=speed, output=path)
        audio, _ = sf.read(path, dtype="float32")
        os.unlink(path)
        return audio


class Edge:
    """Free network engine, no key, no quota of ours. ar-EG voices only."""

    VOICES = ["ar-EG-ShakirNeural", "ar-EG-SalmaNeural"]

    def __init__(self, rate: str = "+0%"):
        self.rate = rate

    @property
    def voices(self):
        return list(self.VOICES)

    def speak(self, text: str, voice: str = "ar-EG-ShakirNeural", speed: float = 1.0,
              attempts: int = 2) -> np.ndarray:
        import io, time, edge_tts, soundfile as sf
        async def go():
            c = edge_tts.Communicate(text, voice, rate=edge_rate(speed, self.rate))
            buf = io.BytesIO()
            async for chunk in c.stream():
                if chunk["type"] == "audio":
                    buf.write(chunk["data"])
            buf.seek(0)
            return buf
        # the endpoint drops connections now and then; one line should not cost the episode
        for attempt in range(attempts):
            try:
                audio, sr = sf.read(go_sync(go()), dtype="float32")
                break
            except Exception:
                if attempt == attempts - 1:
                    raise
                time.sleep(1.5)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            audio = resample(audio, sr, SR)
        return audio.astype(np.float32)


def go_sync(coro):
    import asyncio
    return asyncio.new_event_loop().run_until_complete(coro)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


from .engines_open import OPEN_ENGINES  # noqa: E402  (lazy: torch stays out of import time)
from .engines_gemini import Gemini  # noqa: E402  (lazy: the SDK stays out of import time)

ENGINES = {"tinyvoca": TinyVoca, "voicetut": VoiceTut, "edge": Edge,
           "gemini": Gemini, **OPEN_ENGINES}


def build(name: str, **kw):
    if name not in ENGINES:
        raise SystemExit(f"unknown engine {name!r}; choose from {', '.join(ENGINES)}")
    return ENGINES[name](**kw)

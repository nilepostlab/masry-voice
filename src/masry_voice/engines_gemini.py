"""Gemini TTS as a masry-voice engine.

`gemini-3.8-flash-tts` speaks Egyptian Arabic and the studio voice `Sadaltager`
is the one the show was recorded with. The API is the same model the built-in
tool used, without that tool's 30-minute daily ceiling: your own key, your own
quota (there is a free tier; the paid tier is $18 / 1M audio tokens, which is
$0.0045 per 10 s of audio, about $2.27 for an 84-minute episode).

Two things the API wants that a local engine does not:

* `api_version="v1beta"`. The SDK defaults to `v1` now, and a TTS model asked
  for on `v1` answers 404 not_found.
* Delivery is steered with `speech_metadata.style`, not with text in the
  transcript: the text field is read verbatim, so stage directions written into
  it are read out loud.

Docs: https://ai.google.dev/gemini-api/docs/speech-generation
"""
from __future__ import annotations

import base64
import io
import os
import time

import numpy as np

SR = 24000
MODEL = "gemini-3.8-flash-tts"

# The 30 studio voices the docs list. Any other name has to come from the
# Extended Voice Library (`client.voices.list()`), and a typo there fails at the
# API instead of here, so the list is only used for a friendly early error.
STUDIO_VOICES = [
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede",
    "Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
    "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]


class Gemini:
    """`speak(text, voice)` -> float32 mono at 24 kHz, through the Gemini API."""

    def __init__(self, api_key: str | None = None, model: str = MODEL,
                 style: str | None = None, timeout: float = 180.0):
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise SystemExit("the gemini engine needs GEMINI_API_KEY in the environment")
        # v1beta is not optional: the TTS models are not served on v1.
        self.client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        self.model = model
        self.style = style or ("Egyptian Arabic, a real person telling a story out loud: "
                               "warm, conversational, unhurried, small hesitations, "
                               "quiet intensity where the story tightens")
        self.timeout = timeout

    @property
    def voices(self):
        return list(STUDIO_VOICES)

    def speak(self, text: str, voice: str = "Sadaltager", speed: float = 1.0,
              attempts: int = 3) -> np.ndarray:
        import soundfile as sf

        if speed != 1.0:
            raise SystemExit(f"gemini has one pace: --speed {speed:g} is not supported by this "
                             f"engine (tiny-voca and edge take a pace)")
        text = text.strip()
        if not text:
            return np.zeros(0, dtype=np.float32)

        payload = [{
            "type": "user_input",
            "content": [{
                "type": "text",
                "text": text,
                "annotations": [{"type": "speech_metadata", "style": self.style}],
            }],
        }]

        last = None
        for attempt in range(attempts):
            try:
                interaction = self.client.interactions.create(
                    model=self.model,
                    input=payload,
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": voice}]},
                )
                raw = base64.b64decode(interaction.output_audio.data)
                audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != SR:
                    from .engines import resample
                    audio = resample(audio, sr, SR)
                return audio.astype(np.float32)
            except Exception as exc:  # 429 and 5xx are worth one more try
                last = exc
                if attempt == attempts - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        raise last  # pragma: no cover

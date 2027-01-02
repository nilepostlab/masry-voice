"""Open-weight engines added on top of the three the pipeline shipped with.

KemeTone  82M, Apache-2.0, Egyptian (Cairene), CPU, one female voice, 24 kHz.
          Measured on a 2-core box: 0.55x realtime (a 163 s render took 90 s).
Chatterbox 0.5B, MIT, multilingual with Egyptian dialect fine-tunes, GPU or a
          patient CPU. Clones a voice from ~6-10 s of reference audio; without
          one it speaks the checkpoint's own built-in voice.

Both are lazy: importing this module costs nothing, and a model is only
downloaded when the engine is built.
"""
from __future__ import annotations

import os
import re

import numpy as np

SR = 24000

def _refuse_a_pace(engine: str, speed: float) -> None:
    """These two engines have one pace. Saying so beats ignoring `--speed 1.1` in silence.

    The pipeline passes `speed` to any engine whose `speak` accepts it, and both of these accept
    it for the sake of that signature. A flag that is read and dropped is the bug we spent a night
    fixing in `edge`; a sentence is cheaper than a user who thinks the pace took.
    """
    if speed != 1.0:
        raise SystemExit(f"{engine} has one pace: --speed {speed:g} is not supported by this "
                         f"engine (tiny-voca and edge take a pace)")

KEMETONE_REPO = "Rabe3/kemetone"
CHATTERBOX_REPO = "oddadmix/lahgtna-chatterbox-v1"  # MIT, upstream file layout


def _kemetone_key(k: str) -> str:
    """One state-dict key in the shape the installed Kokoro runtime expects.

    KemeTone's checkpoint was saved by a torch where weight_norm had already
    moved to parametrizations (`.parametrizations.weight.original0/1`), and the
    Kokoro runtime installed from PyPI still builds the older `.weight_g/.weight_v`
    modules. Kokoro's own loader swallows that mismatch (`except: ... strict=False`),
    so the model comes up with random weights and the only symptom is audio that
    sounds like noise. Remapping the two key shapes is what makes it speak.
    """
    k = (k.replace(".parametrizations.weight.original0", ".weight_g")
          .replace(".parametrizations.weight.original1", ".weight_v"))
    return k.replace(".norm.", ".")


def _match_keys(module, sub: dict) -> tuple[dict, list[str]]:
    """The tensors of one sub-state this module can take, and the parameters left over.

    The key shapes differ (see _kemetone_key), so each wanted key is looked for as itself and then
    under its remapped name. What comes back is what the module can load, and what it still needs:
    a parameter in `missing` is a weight that would keep its random initialisation.
    """
    by_key = {}
    for k, v in sub.items():
        by_key.setdefault(_kemetone_key(k), v)
    loaded = {}
    for want in module.state_dict():
        if want in sub:
            loaded[want] = sub[want]
        elif _kemetone_key(want) in by_key:
            loaded[want] = by_key[_kemetone_key(want)]
    missing = [k for k, _ in module.named_parameters() if k not in loaded]
    return loaded, missing


def _load_verified(module, name: str, sub: dict) -> int:
    """Load one sub-state, and refuse a partial load. Returns how many parameters were wanted.

    Kokoro's own loader passes `strict=False`, so a checkpoint whose key shape moved loads a model
    whose unmatched parameters keep their random initialisation, and the only symptom is audio that
    sounds like noise. A missing parameter is an error here, not a warning.
    """
    loaded, missing = _match_keys(module, sub)
    wanted = len(list(module.named_parameters()))
    if missing:
        raise SystemExit(
            f"kemetone: {name} would load {wanted - len(missing)} of {wanted} parameter tensors and "
            f"keep {len(missing)} at random initialisation: {', '.join(missing[:6])}"
            + (" …" if len(missing) > 6 else "")
            + "\n  The checkpoint's key shape has moved again. _kemetone_key() is where the two\n"
              "  shapes are reconciled; refusing to speak with a half-loaded model.")
    # buffers and any other non-parameter key may still be absent, which is why this stays strict=False
    module.load_state_dict(loaded, strict=False)
    return wanted


class KemeTone:
    """Egyptian (Cairene) voice, CPU, Apache-2.0. One speaker: `kemetone`."""

    def __init__(self, espeak_lib: str | None = None, espeak_data: str | None = None):
        import torch
        from huggingface_hub import snapshot_download

        if espeak_lib:
            os.environ["KEMETONE_ESPEAK_LIB"] = espeak_lib
        if espeak_data:
            os.environ["KEMETONE_ESPEAK_DATA"] = espeak_data
        self._torch = torch
        self.dir = snapshot_download(KEMETONE_REPO)

        import sys
        sys.path.insert(0, self.dir)
        from kokoro import KModel
        from kemetone import EgyptianG2P

        self.model = KModel(repo_id=KEMETONE_REPO,
                            config=os.path.join(self.dir, "config.json"),
                            model=os.path.join(self.dir, "kemetone.pth")).eval()
        state = torch.load(os.path.join(self.dir, "kemetone.pth"),
                           map_location="cpu", weights_only=True)
        for name, sub in state.items():
            _load_verified(getattr(self.model, name), name, sub)
        self.model.eval()
        self.voice = torch.load(os.path.join(self.dir, "voices", "kemetone.pt"),
                                map_location="cpu", weights_only=True)
        self.g2p = EgyptianG2P()

    @property
    def voices(self):
        return ["kemetone"]

    def speak(self, text: str, voice: str = "kemetone", speed: float = 1.0) -> np.ndarray:
        """A line of Egyptian text -> float32 mono at 24 kHz.

        The model's context is 510 phonemes, so a long line is split at sentence
        boundaries and joined with the pipeline's own 30 ms crossfade.
        """
        _refuse_a_pace("kemetone", speed)   # before torch: a pace question needs no model
        import torch
        from .render import join

        parts = [p.strip() for p in re.split(r"(?<=[.!؟?])\s+", text.strip()) if p.strip()] or [text]
        chunks = []
        for part in parts:
            ipa = self.g2p(part)
            if not ipa.strip():
                continue
            with torch.no_grad():
                audio = self.model(ipa, self.voice[min(len(ipa), 509)])
            chunks.append(audio.numpy().astype(np.float32))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return chunks[0] if len(chunks) == 1 else join(chunks)


class Chatterbox:
    """Chatterbox Multilingual fine-tuned on Arabic dialects (Egyptian among them), MIT.

    Needs `chatterbox-tts`, which pins its own torch; a GPU is what it wants. On a
    CPU it works but it is slow, so the workflow measures it before anything is
    committed to it. `voice` is a path to a 6-10 s reference clip, or "default"
    for the checkpoint's built-in voice.
    """

    def __init__(self, device: str | None = None, repo: str = CHATTERBOX_REPO,
                 exaggeration: float = 0.5, temperature: float = 0.8, cfg_weight: float = 0.5):
        import torch
        from huggingface_hub import snapshot_download
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.exaggeration = exaggeration
        self.temperature = temperature
        self.cfg_weight = cfg_weight
        ckpt = snapshot_download(repo)
        self.model = ChatterboxMultilingualTTS.from_local(ckpt, self.device)

    @property
    def voices(self):
        return ["default"]

    def speak(self, text: str, voice: str = "default", speed: float = 1.0) -> np.ndarray:
        _refuse_a_pace("chatterbox", speed)   # before the model, before anything heavy
        from .engines import resample  # defined next to the other engines

        prompt = None if voice in ("", "default", None) else voice
        wav = self.model.generate(
            text=text,
            language_id="ar",
            audio_prompt_path=prompt,
            exaggeration=self.exaggeration,
            temperature=self.temperature,
            cfg_weight=self.cfg_weight,
        )
        audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
        # upstream does not promise a .sr attribute; the checkpoint's rate is 24 kHz
        sr = int(getattr(self.model, "sr", SR))
        return resample(audio, sr, SR) if sr != SR else audio


OPEN_ENGINES = {"kemetone": KemeTone, "chatterbox": Chatterbox}

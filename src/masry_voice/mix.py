"""Timeline mix: narration + ambience beds + one-shot effects -> one master.

Everything is float32 at 24 kHz mono internally; the master is written at 48 kHz
stereo, -16 LUFS-ish (approximate integrated loudness, peak limited to -1.5 dBFS).
"""
from __future__ import annotations
import os
import numpy as np

SR = 24000
OUT_SR = 48000

# --- the mix rules, in one place -------------------------------------------------
# Chosen by ear on 31 Dec 2026: the voice always wins, the bed is felt more than heard
# while anyone is speaking, and an effect only lands where the story has an event.
DUCK_DB = 25.0        # how far the bed drops under dialogue (single config value;
                      # the sound design sheet says 25 dB — audible only in pauses)
DUCK_FLOOR_DB = -60.0  # below this the bed is silent, not just quiet
SFX_GAIN = 0.45       # effects sit under the voice, never over it
SFX_DUCK_DB = 6.0     # the bed drops a little further while an effect plays


def load_asset(path: str, sr: int = SR) -> np.ndarray:
    import soundfile as sf
    audio, file_sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if file_sr != sr:
        n = int(round(len(audio) * sr / file_sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)


def bed(audio: np.ndarray, need: int, xfade_ms: float = 50) -> np.ndarray:
    """Loop or trim a bed to the needed length.

    The loop point is crossfaded, not butted: two copies spliced on a hard sample
    boundary click whenever the source length is not a whole number of periods. A
    short fade at both ends of the result keeps the bed from starting or stopping
    on a step.
    """
    if len(audio) == 0:
        return np.zeros(need, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32)
    xf = min(int(SR * xfade_ms / 1000), len(audio) // 4)
    out = audio.copy()
    while len(out) < need:
        if xf > 0:
            ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            out = np.concatenate([out[:-xf],
                                  out[-xf:] * np.sqrt(1 - ramp) + audio[:xf] * np.sqrt(ramp),
                                  audio[xf:]])
        else:
            out = np.concatenate([out, audio])
    out = out[:need]
    fade = min(int(SR * 0.5), need // 2)
    if fade:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out


def duck(amb: np.ndarray, speech: np.ndarray, depth_db: float = DUCK_DB, attack_ms: float = 40,
         release_ms: float = 220) -> np.ndarray:
    """Pull the bed down while someone is speaking."""
    env = np.abs(speech)
    a = int(SR * attack_ms / 1000)
    r = int(SR * release_ms / 1000)
    kernel = np.ones(max(a, 1), dtype=np.float32) / max(a, 1)
    env = np.convolve(env, kernel, mode="same")
    if r > 1:
        k2 = np.ones(r, dtype=np.float32) / r
        env = np.convolve(env, k2, mode="same")
    env = np.clip(env / (np.percentile(env[env > 0], 90) + 1e-9), 0, 1) if env.any() else env
    gain = np.maximum(10 ** (-depth_db / 20 * env), 10 ** (DUCK_FLOOR_DB / 20))
    return amb * gain


def loudness_normalize(x: np.ndarray, target_db: float = -16.0, peak_db: float = -1.5) -> np.ndarray:
    """Approximate integrated loudness (RMS over speech-like frames) then a peak limit."""
    if not len(x):
        return x
    frame = int(SR * 0.4)
    rms = np.array([np.sqrt(np.mean(x[i:i + frame] ** 2))
                    for i in range(0, max(1, len(x) - frame), frame)])
    cur = 20 * np.log10(np.median(rms[rms > 1e-6]) + 1e-9) if (rms > 1e-6).any() else -70
    x = x * (10 ** ((target_db - cur) / 20))
    peak = np.abs(x).max()
    if peak > 10 ** (peak_db / 20):
        x = x * (10 ** (peak_db / 20) / peak)
    return x


def to_stereo(x: np.ndarray, sr_in: int = SR, sr_out: int = OUT_SR) -> np.ndarray:
    n = int(round(len(x) * sr_out / sr_in))
    y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32) if n else x
    return np.stack([y, y], axis=1)


def write(path: str, x: np.ndarray, sr: int = OUT_SR):
    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    sf.write(path, x, sr, subtype="PCM_16")

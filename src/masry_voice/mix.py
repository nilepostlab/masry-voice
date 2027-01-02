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
SFX_LEVEL_REF = 0.7   # the cue level SFX_GAIN is the gain at: a bare [sfx: name] (see script.py)
SFX_DUCK_DB = 6.0     # the bed drops a little further while an effect plays


def sfx_gain(level: float = SFX_LEVEL_REF) -> float:
    """The gain for one effect at a cue level, 0..1.

    The format's default level is the reference, so `[sfx: door]` mixes exactly as it did when the
    level was parsed and then dropped, and `[sfx: door 0.2]` is the quieter effect the script asked
    for. Before this, `cue.level` never reached the mix: 0.05 and 0.9 rendered identical audio.
    """
    return SFX_GAIN * (float(level) / SFX_LEVEL_REF)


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

    One tile of the whole bed, then one patch per loop point: the old version grew the result with
    a concatenate per repetition, which copied the whole bed again every time and made a long bed
    quadratic in its own length (a 1 s asset looped to 8 min took 1.35 s; 30 min took ~19 s and
    allocated ~150 GB of memcpy). The seams land at the same samples as before.
    """
    if len(audio) == 0:
        return np.zeros(need, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32)
    xf = min(int(SR * xfade_ms / 1000), len(audio) // 4)
    if len(audio) >= need:
        out = audio[:need].copy()
    elif xf <= 0:
        out = np.tile(audio, -(-need // len(audio)))[:need]
    else:
        period = len(audio) - xf
        reps = -(-(need - len(audio)) // period) + 1
        out = np.concatenate([audio, np.tile(audio[xf:], reps)])[:need]
        ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        head, tail = np.sqrt(1 - ramp), np.sqrt(ramp)
        for seam in range(len(audio), need, period):
            out[seam - xf:seam] = out[seam - xf:seam] * head + audio[:xf] * tail
    fade = min(int(SR * 0.5), need // 2)
    if fade:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out


def _box_mean(x: np.ndarray, width: int) -> np.ndarray:
    """A centred box average over `width` samples, in linear time, always len(x) long.

    np.convolve with a box kernel is O(n * width). On a 30-minute episode the two envelope passes
    (960 and 5280 samples) were 8.3 s of duck's 11.8 s; a running sum does the same window with one
    addition per sample in 0.3 s. The window is the one np.convolve(mode="same") uses,
    [n - width//2, n + (width-1)//2], so the envelope is unchanged to float32 rounding (measured
    max difference 2.2e-7 relative on random input).

    It also returns len(x) for every width. np.convolve returned max(len(x), width), so duck()
    raised a broadcast error on any track shorter than the 220 ms release window.
    """
    n = len(x)
    if width <= 1 or n == 0:
        return np.array(x, dtype=np.float32, copy=True)
    left, right = width // 2, (width - 1) // 2
    out = np.empty(n, dtype=np.float32)
    block = max(1 << 16, width * 8)          # float64 running sums, a block at a time
    for start in range(0, n, block):
        stop = min(n, start + block)
        lo, hi = max(0, start - left), min(n, stop + right)
        sums = np.empty(hi - lo + 1, dtype=np.float64)
        sums[0] = 0.0
        np.cumsum(x[lo:hi], dtype=np.float64, out=sums[1:])
        idx = np.arange(start, stop, dtype=np.int64)
        a = np.clip(idx - left, lo, hi) - lo
        b = np.clip(idx + right + 1, lo, hi) - lo
        out[start:stop] = (sums[b] - sums[a]) / width
    return out


def duck(amb: np.ndarray, speech: np.ndarray, depth_db: float = DUCK_DB, attack_ms: float = 40,
         release_ms: float = 220) -> np.ndarray:
    """Pull the bed down while someone is speaking."""
    a = int(SR * attack_ms / 1000)
    r = int(SR * release_ms / 1000)
    env = _box_mean(_box_mean(np.abs(speech), max(a, 1)), r)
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
    """Resample mono to the output rate and duplicate it into two channels, a block at a time.

    np.interp over the whole track built a float64 copy of every sample (twice the memory of the
    master) and then another one for the astype, so a 30-minute episode needed ~2 GB just to become
    stereo and died with MemoryError on a 1.5 GB machine. Same sample positions and the same linear
    interpolation as load_asset(); only the temporaries are now one 30 s block at a time.
    """
    x = np.asarray(x, dtype=np.float32)
    n_in, n_out = len(x), int(round(len(x) * sr_out / sr_in))
    if n_out == 0:
        return np.zeros((0, 2), dtype=np.float32)
    out = np.empty((n_out, 2), dtype=np.float32)
    scale = (n_in - 1) / (n_out - 1) if n_out > 1 and n_in > 1 else 0.0
    block = max(1, int(sr_out * 30))
    for start in range(0, n_out, block):
        stop = min(n_out, start + block)
        pos = np.arange(start, stop, dtype=np.float64) * scale
        i0 = pos.astype(np.int64)
        np.clip(i0, 0, n_in - 1, out=i0)
        i1 = np.minimum(i0 + 1, n_in - 1)
        frac = (pos - i0).astype(np.float32)
        y = x[i0] * (1 - frac) + x[i1] * frac
        out[start:stop, 0] = y
        out[start:stop, 1] = y
    return out


def write(path: str, x: np.ndarray, sr: int = OUT_SR):
    """Write the master through a temporary file in the same directory, then rename it.

    A render that died halfway used to leave a truncated wav at the destination, and two renders
    running at once (the default -o is the same out/episode.wav for every run) interleaved their
    writes and produced a corrupt file with exit code 0. os.replace is atomic on one filesystem, so
    a reader sees either the old file or the whole new one.

    mkstemp creates its file 0600, and a rename keeps that mode: every master came out readable by
    its owner only, where a plain sf.write gave 0644. The episode is a deliverable — it gets handed
    to a publisher, a web root, a shared drive — so the temporary file is given the mode a normal
    create would have, 0666 minus the umask.
    """
    import soundfile as sf
    import tempfile
    folder = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".masry-voice-", suffix=".wav")
    os.close(fd)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    try:
        sf.write(tmp, x, sr, subtype="PCM_16")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

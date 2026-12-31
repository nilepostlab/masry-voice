"""The mixer: beds, ducking, loudness, the master format. No ffmpeg, no model."""
import numpy as np
import pytest

from masry_voice import mix
from masry_voice.render import SR


def test_load_asset_resamples_to_the_pipeline_rate(tmp_path):
    import soundfile as sf
    path = tmp_path / "48k.wav"
    sf.write(path, np.zeros(48000, dtype=np.float32), 48000)
    assert len(mix.load_asset(str(path))) == SR


def test_load_asset_mixes_stereo_to_mono(tmp_path):
    import soundfile as sf
    path = tmp_path / "st.wav"
    data = np.stack([np.full(1000, 0.2, np.float32), np.full(1000, 0.4, np.float32)], axis=1)
    sf.write(path, data, SR)
    out = mix.load_asset(str(path))
    assert out.ndim == 1
    assert abs(float(out.mean()) - 0.3) < 1e-3


def test_bed_is_exactly_the_length_asked_for(make_asset):
    audio = mix.load_asset(make_asset(seconds=1.0))
    for need in (100, SR, SR * 3 + 7):
        assert len(mix.bed(audio, need)) == need


def test_bed_starts_and_ends_at_silence(make_asset):
    audio = mix.load_asset(make_asset(seconds=1.0, amplitude=0.5))
    out = mix.bed(audio, SR * 3)
    assert abs(float(out[0])) < 1e-6
    assert abs(float(out[-1])) < 1e-6


def test_bed_loops_without_a_click():
    n = 6100                    # 53.375 periods of 210 Hz: a hard splice would land mid-cycle
    t = np.arange(n) / SR
    sine = (0.5 * np.sin(2 * np.pi * 210 * t)).astype(np.float32)
    out = mix.bed(sine, SR * 3)
    assert len(out) == SR * 3
    assert float(np.abs(np.diff(out)).max()) < 0.05, "the loop point steps"


def test_bed_of_nothing_is_silence():
    out = mix.bed(np.zeros(0, dtype=np.float32), 1000)
    assert len(out) == 1000 and not out.any()


def _bed_and_speech(seconds=4):
    bed = np.full(SR * seconds, 0.5, dtype=np.float32)
    speech = np.zeros_like(bed)
    speech[SR:SR * 3] = 0.5
    return bed, speech


def test_duck_lowers_the_bed_under_speech_by_the_configured_depth():
    bed, speech = _bed_and_speech()
    out = mix.duck(bed, speech, depth_db=mix.DUCK_DB)
    loud = float(np.median(np.abs(out[500:2000])))
    quiet = float(np.median(np.abs(out[SR * 2 - 2000:SR * 2])))
    drop = 20 * np.log10(loud / max(quiet, 1e-9))
    assert mix.DUCK_DB - 4 <= drop <= mix.DUCK_DB + 6, f"bed dropped {drop:.1f} dB"


def test_duck_leaves_the_bed_alone_when_nobody_speaks():
    bed = np.full(SR * 2, 0.4, dtype=np.float32)
    out = mix.duck(bed, np.zeros_like(bed))
    assert np.allclose(out, bed)


def test_duck_never_goes_below_the_floor():
    """The floor is a number, not whatever the constant happens to say: -60 dB of a 0.5 bed is 5e-4."""
    bed, speech = _bed_and_speech()
    out = mix.duck(bed, speech, depth_db=200)
    assert float(np.abs(out).min()) >= 0.5 * 10 ** (-60 / 20) * 0.99


def test_duck_returns_to_full_level_in_the_gaps():
    bed, speech = _bed_and_speech()
    out = mix.duck(bed, speech)
    assert float(np.median(np.abs(out[200:800]))) > 0.9 * 0.5


def test_loudness_normalize_hits_the_target():
    x = (0.1 * np.sin(2 * np.pi * 300 * np.arange(SR * 4) / SR)).astype(np.float32)
    out = mix.loudness_normalize(x)
    frame = int(SR * 0.4)
    rms = [np.sqrt(np.mean(out[i:i + frame] ** 2)) for i in range(0, len(out) - frame, frame)]
    measured = 20 * np.log10(np.median(rms))
    assert abs(measured + 16.0) < 1.0, f"master sits at {measured:.1f} dBFS RMS"


def test_loudness_normalize_limits_the_peak():
    x = np.zeros(SR * 2, dtype=np.float32)
    x[SR // 2] = 1.0
    out = mix.loudness_normalize(x)
    assert float(np.abs(out).max()) <= 10 ** (-1.5 / 20) + 1e-6


def test_loudness_normalize_of_silence_does_not_crash():
    out = mix.loudness_normalize(np.zeros(SR, dtype=np.float32))
    assert len(out) == SR


def test_to_stereo_shape_rate_and_channels():
    out = mix.to_stereo(np.zeros(SR, dtype=np.float32))
    assert out.shape == (mix.OUT_SR, 2)
    assert np.array_equal(out[:, 0], out[:, 1])


def test_write_makes_the_directory_and_a_pcm16_stereo_48k_file(tmp_path):
    import soundfile as sf
    path = tmp_path / "nested" / "ep.wav"
    mix.write(str(path), mix.to_stereo(np.zeros(SR, dtype=np.float32)))
    info = sf.info(str(path))
    assert info.samplerate == mix.OUT_SR
    assert info.channels == 2
    assert info.subtype == "PCM_16"


def test_the_mix_constants_are_sane():
    assert mix.DUCK_DB > 0
    assert mix.DUCK_FLOOR_DB < -mix.DUCK_DB
    assert 0 < mix.SFX_GAIN < 1
    assert mix.SFX_DUCK_DB > 0


def test_a_bed_is_tiled_once_not_rebuilt_at_every_loop(monkeypatch):
    """The old loop grew the result with a concatenate per repetition: quadratic in its own length.

    A 1 s asset looped to eight minutes copied the whole bed 290 times (1.35 s of memcpy, ~150 GB
    of it for a 30-minute bed). One tile, then one patch per seam.
    """
    calls = {"n": 0}
    real = np.concatenate

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(mix.np, "concatenate", counting)
    t = np.arange(SR) / SR
    mix.bed((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR * 60 * 5)
    assert calls["n"] <= 1, f"{calls['n']} concatenates: the bed is being rebuilt at every loop"


def test_ten_minutes_of_master_becomes_stereo_in_six_hundred_megabytes():
    """A 30-minute episode died with MemoryError inside to_stereo on a 1.5 GB machine.

    The old version interpolated the whole track with np.interp, which holds a float64 copy of
    every sample (110 MB for ten minutes, on top of the output), so it needed ~959 MB for ten
    minutes and ~2 GB for thirty. This runs ten minutes of conversion in a child process with a
    600 MB address-space cap: the old code raises MemoryError, the block-wise one needs 366 MB.
    """
    import os
    import subprocess
    import sys
    import textwrap

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = textwrap.dedent(f"""
        import resource, sys
        resource.setrlimit(resource.RLIMIT_AS, (600 * 1024 * 1024,) * 2)
        sys.path.insert(0, {os.path.join(root, "src")!r})
        import numpy as np
        from masry_voice import mix, render
        x = np.zeros(render.SR * 60 * 10, dtype=np.float32)
        x[::2] = 0.1
        out = mix.to_stereo(x)
        print(out.shape)
    """)
    # thread arenas are address space the cap counts but the conversion never uses: a runner with
    # more cores starts the child hundreds of megabytes further in and fails on an 11 MB block.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=120, env=env)
    assert done.returncode == 0, done.stderr[-1500:]
    assert "(28800000, 2)" in done.stdout


def test_a_failed_write_leaves_no_half_file_and_keeps_the_old_master(tmp_path, monkeypatch):
    """Two renders at once share the default -o, and a killed render used to leave a truncated wav.

    The master now goes to a temporary file in the same directory and is renamed into place, so a
    reader sees either the whole old file or the whole new one.
    """
    import soundfile as sf

    dest = tmp_path / "out" / "episode.wav"
    mix.write(str(dest), np.zeros(2400, dtype=np.float32))
    good = dest.read_bytes()

    def half_then_fail(path, x, sr, **kw):
        with open(path, "wb") as fh:
            fh.write(b"RIFF0000")            # a truncated header, as a killed process leaves it
        raise OSError("No space left on device")

    monkeypatch.setattr(sf, "write", half_then_fail)
    with pytest.raises(OSError):
        mix.write(str(dest), np.zeros(2400, dtype=np.float32))
    assert dest.read_bytes() == good                                  # the old master is untouched
    assert [p.name for p in dest.parent.iterdir()] == ["episode.wav"]  # no temp file left behind


def test_a_bed_starts_from_silence_even_when_the_asset_starts_loud(tmp_path):
    """The old fixture was a sine that starts at zero, so it passed with the fade-in deleted."""
    import soundfile as sf

    path = tmp_path / "flat.wav"
    sf.write(path, np.full(SR, 0.5, dtype=np.float32), SR)      # full level on sample zero
    out = mix.bed(mix.load_asset(str(path)), SR * 2)
    assert abs(float(out[0])) < 1e-6
    assert abs(float(out[-1])) < 1e-6


def test_the_bed_comes_back_over_a_release_not_in_one_sample():
    """The release smoothing was untested: without it the bed jumps back the instant a word ends."""
    bed = np.full(SR * 2, 0.5, dtype=np.float32)
    speech = np.zeros(SR * 2, dtype=np.float32)
    speech[SR // 2:SR // 2 + SR // 4] = 0.5                      # the voice stops at 0.75 s
    out = mix.duck(bed, speech)
    end = SR // 2 + SR // 4
    soon = float(np.median(out[end + int(SR * 0.010):end + int(SR * 0.025)]))
    later = float(np.median(out[end + int(SR * 0.400):end + int(SR * 0.450)]))
    assert soon < 0.25, f"the bed is already back at {soon:.2f} ten milliseconds after the voice"
    assert later > 0.45, f"the bed never returns: {later:.2f}"


def test_the_envelope_is_the_same_window_numpy_convolved():
    """The ducking envelope is a running sum now, not a convolution: it must be the same curve."""
    rng = np.random.default_rng(11)
    for n, width in ((6000, 960), (6000, 5280), (200000, 960), (200000, 5280), (100, 3)):
        x = np.abs(rng.standard_normal(n)).astype(np.float32)
        kernel = np.ones(width, dtype=np.float32) / width
        want = np.convolve(x, kernel, mode="same")
        got = mix._box_mean(x, width)
        rel = float(np.abs(got - want).max()) / (float(np.abs(want).max()) + 1e-12)
        assert rel < 1e-5, f"n={n} width={width}: envelope moved by {rel:.2e}"


def test_a_track_shorter_than_the_release_window_still_ducks():
    """np.convolve returns max(len(x), width), so a 100 ms track came back 220 ms long and the
    multiply raised a broadcast ValueError. It is a latent bug — episode.build always pads speech
    past a second — but mix.duck is a public function with no such contract."""
    for n in (1, 1000, 5000, 5280):
        bed = np.full(n, 0.3, dtype=np.float32)
        speech = np.full(n, 0.1, dtype=np.float32)
        out = mix.duck(bed, speech)
        assert out.shape == (n,), f"{n} samples in, {out.shape} out"
        assert np.isfinite(out).all()


def test_ducking_a_thirty_minute_episode_is_linear_not_quadratic():
    """11.8 s of the 13.4 s build for a 30-minute episode was this envelope, at ~4e10 multiply-adds."""
    import time
    n = SR * 60 * 30
    speech = np.zeros(n, dtype=np.float32)
    speech[::SR * 4] = 0.2
    bed = np.full(n, 0.3, dtype=np.float32)
    started = time.perf_counter()
    mix.duck(bed, speech)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"30 minutes of ducking took {elapsed:.1f} s"


def test_the_master_is_readable_the_way_a_plain_write_would_leave_it(tmp_path):
    """mkstemp + rename left every master 0600 where sf.write gave 0644: a publisher, a web root or
    a shared drive could not read the episode it had just been handed."""
    import os
    import stat
    old = os.umask(0o022)
    try:
        path = tmp_path / "ep.wav"
        mix.write(str(path), np.zeros((240, 2), dtype=np.float32))
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
    finally:
        os.umask(old)

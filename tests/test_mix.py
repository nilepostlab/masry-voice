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
    bed, speech = _bed_and_speech()
    out = mix.duck(bed, speech, depth_db=200)
    floor = 0.5 * 10 ** (mix.DUCK_FLOOR_DB / 20)
    assert float(np.abs(out).min()) >= floor * 0.99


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

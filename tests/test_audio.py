import numpy as np
import pytest

from asrcheck import loudness, mixing, sound

RNG = np.random.default_rng(0)


def talk(seconds=4.0, start=1.0, end=3.0, level=0.1):
    """Silence, then a loud part, then silence."""
    time = np.arange(int(seconds * 16000)) / 16000
    voice = level * np.sin(2 * np.pi * 440 * time) * ((time >= start) & (time < end))
    return voice + RNG.normal(0, 1e-5, len(time))


@pytest.mark.parametrize("snr", [5, -5])
def test_noise_is_added_at_the_stated_level(snr):
    speech, noise = talk(), RNG.normal(0, 0.03, 64000)
    mix, _ = mixing.add_noise(speech, noise, snr)
    added = mix - speech
    assert 10 * np.log10(mixing.speech_power(speech) / np.mean(added**2)) == pytest.approx(snr, abs=0.01)


def test_pauses_do_not_change_the_speech_level():
    assert mixing.speech_power(talk(4, 1, 3)) == pytest.approx(mixing.speech_power(talk(12, 1, 3)), rel=0.02)


def test_pauses_counted_in_make_the_speech_quieter():
    # Two of four seconds hold a voice, so the mean over all four is half as strong: 3 dB.
    assert sound.pauses_lower_level_by(talk(4, 1, 3)) == pytest.approx(3.01, abs=0.05)


def test_a_position_table_is_told_from_trained_weights():
    place, speed = np.arange(2000)[:, None], 10000 ** (-np.arange(8) / 8)
    table = np.empty((1, 2000, 16))
    table[0, :, 0::2], table[0, :, 1::2] = np.sin(place * speed), np.cos(place * speed)
    assert sound.is_position_table(table)
    for size in (0.05, 0.7):  # trained weights are mostly small; 0.7 has the same mean square as a sine
        assert not sound.is_position_table(RNG.normal(0, size, table.shape))
    assert not sound.is_position_table(table[:, :50])  # too short for a whole sentence


def test_a_mix_that_is_too_loud_is_turned_down_as_a_whole():
    speech, noise = talk(level=0.9), RNG.normal(0, 0.1, 64000)
    mix, peak = mixing.add_noise(speech, noise, -5)
    assert peak > 0.99 and np.abs(mix).max() == pytest.approx(0.99)


def test_low_rumble_hurts_the_voice_band_less():
    time = np.arange(64000) / 16000
    rumble = np.sin(2 * np.pi * 60 * time)
    assert mixing.voice_band_snr(talk(), rumble, 0) > 30


def test_test_and_threshold_clips_take_noise_from_different_minutes():
    low = mixing.NOISE_WINDOW
    assert low["threshold"][1] <= low["test"][0] and low["pilot"][1] <= low["test"][0]


def test_voice_span_finds_start_and_end():
    start, end = loudness.voice_span(talk(4, 1, 3))
    assert start == pytest.approx(1.0, abs=0.03) and end == pytest.approx(3.0, abs=0.03)


def test_a_short_click_is_not_the_start_of_speech():
    audio = talk(4, 1, 3)
    audio[3200:3520] = 0.1
    assert loudness.voice_span(audio)[0] == pytest.approx(1.0, abs=0.03)


def test_noise_lowers_the_voice_above_background():
    clean = talk()
    noisy, _ = mixing.add_noise(clean, RNG.normal(0, 0.03, 64000), 0)
    assert loudness.voice_above_background(noisy) < loudness.voice_above_background(clean) - 20

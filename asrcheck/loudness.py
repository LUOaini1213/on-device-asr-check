"""What a device can know without any speech model: when the voice starts and ends, and how far
it stands above the background."""
import numpy as np

from asrcheck.mixing import FRAME, RATE, frame_power

VOICE_DB = 25.0  # a frame within 25 dB of the loud frames counts as voice
RUN = 5  # five frames in a row, 100 ms


def voice_span(audio: np.ndarray) -> tuple[float, float]:
    """Start and end of the speech in seconds, measured on the recording without added noise."""
    power = frame_power(audio)
    on = power > np.percentile(power, 95) * 10 ** (-VOICE_DB / 10)
    starts = np.flatnonzero(np.convolve(on, np.ones(RUN), "valid") == RUN)
    if not len(starts):
        return 0.0, len(audio) / RATE
    return float(starts[0] * FRAME / RATE), float((starts[-1] + RUN) * FRAME / RATE)


def voice_above_background(audio: np.ndarray) -> float:
    """Loud frames minus quiet frames, in dB: the 95th minus the 10th percentile of frame level."""
    level = 10 * np.log10(frame_power(audio))
    return float(np.percentile(level, 95) - np.percentile(level, 10))

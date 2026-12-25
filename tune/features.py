"""The sound features of the recogniser, computed on the graphics card.

80 bands, 25 ms windows every 10 ms, the same as kaldi-native-fbank inside sherpa-onnx with its defaults for
Zipformer. tests/test_features.py holds the two against each other. Training and listening must see the same
features, otherwise a trained model fails for a reason that has nothing to do with training.
"""
import math

import torch

RATE = 16000
WINDOW, SHIFT, SIZE = 400, 160, 512
BANDS, LOW, HIGH = 80, 20.0, RATE / 2 - 400.0


def _mel(hz):
    return 1127.0 * math.log(1.0 + hz / 700.0)


def mel_table() -> torch.Tensor:
    """Triangles on the mel scale, one row per band."""
    bins = torch.arange(SIZE // 2 + 1, dtype=torch.float64) * RATE / SIZE
    mel = 1127.0 * torch.log(1.0 + bins / 700.0)
    step = (_mel(HIGH) - _mel(LOW)) / (BANDS + 1)
    left = _mel(LOW) + step * torch.arange(BANDS, dtype=torch.float64)[:, None]
    up, down = (mel - left) / step, (left + 2 * step - mel) / step
    table = torch.minimum(up, down).clamp(min=0)
    table[:, -1] = 0  # Kaldi leaves out the highest bin
    return table.float()


class Fbank(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ramp = torch.arange(WINDOW, dtype=torch.float64)
        window = (0.5 - 0.5 * torch.cos(2 * math.pi * ramp / (WINDOW - 1))) ** 0.85  # "povey" window
        self.register_buffer("window", window.float(), persistent=False)
        self.register_buffer("mel", mel_table().T, persistent=False)

    @staticmethod
    def frames(samples):
        """How many frames a sound of so many samples gives."""
        return (samples + SHIFT // 2) // SHIFT

    @torch.no_grad()
    def forward(self, audio: torch.Tensor, samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """audio: (clips, samples) between -1 and 1, zeros after each clip's end."""
        side = WINDOW // 2 - SHIFT // 2
        # The first and last windows reach over the edge; the sound is mirrored there, sample for sample.
        length = audio.shape[1]
        rows = torch.arange(length + 2 * WINDOW, device=audio.device)[None] - side
        ends = samples[:, None]
        rows = torch.where(rows < 0, -rows - 1, rows)
        rows = torch.where(rows >= ends, 2 * ends - 1 - rows, rows).clamp(0, length - 1)
        x = torch.gather(audio, 1, rows).unfold(1, WINDOW, SHIFT)
        counts = self.frames(samples)
        x = x[:, :int(counts.max())]
        x = x - x.mean(dim=2, keepdim=True)
        x = torch.cat([x[..., :1] * (1 - 0.97), x[..., 1:] - 0.97 * x[..., :-1]], dim=2) * self.window
        power = torch.fft.rfft(x, n=SIZE).abs() ** 2
        return torch.log((power @ self.mel).clamp(min=torch.finfo(torch.float32).eps)), counts

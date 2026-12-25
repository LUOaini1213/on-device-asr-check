"""The streaming Zipformer with a CTC head, built with the authors' own package (zipformer 0.1.3, Apache-2.0)."""
import os
import sys
import types

os.environ["K2_ONNX_EXPORT"] = "1"  # the package then leaves out torch.compile, which needs a C++ compiler on Windows


def _stand_in(name: str, **content) -> None:
    """The package imports a few tools at the top that are not used here and have no Windows version."""
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__dict__.update(content)
        sys.modules[name] = module


_stand_in("torch.utils.tensorboard", SummaryWriter=object)
_stand_in("ssentencepiece", Ssentencepiece=object)
_stand_in("kaldialign")
_stand_in("kaldifst")

import torch  # noqa: E402
from zipformer.modules.model import AsrModel, OnnxStreamingCtcWrapper  # noqa: E402

from tune.paths import MODELS  # noqa: E402

VOCABULARY = {"small2025": 1000, "small2026": 11661}
SHAPE = dict(feature_dim=80, downsampling_factor="1,2,4,8,4,2", num_encoder_layers="2,2,2,2,2,2",
             feedforward_dim="512,768,768,768,768,768", encoder_dim="192,256,256,256,256,256",
             encoder_unmasked_dim="192,192,192,192,192,192", query_head_dim="32", pos_head_dim="4", value_head_dim="12",
             num_heads="4,4,4,8,4,4", cnn_module_kernel="31,31,15,15,15,31", pos_dim=48, causal=True,
             use_ctc=True, use_transducer=False)
# The 2026 weights are read out of the published ONNX file by tune/recover.py; design, section 21, says why.
PUBLISHED = {"small2025": MODELS / "small2025" / "pretrained.pt", "small2026": MODELS / "small2026" / "from_onnx.pt"}
ONNX = {"small2025": MODELS / "small2025" / "model.onnx", "small2026": MODELS / "small2026" / "ctc-chunk-32-left-128.onnx"}
START = "small2026"  # the model with fewer errors in noise on the tuning set, results/v2/start_choice.json
LEFT = {"small2025": {32: 256, 16: 128}, "small2026": {32: 128, 16: 64}}  # frames remembered, as in the published files


def build(family: str = START, chunk: str = "16,32,64,-1", left: str = "64,128,256,-1") -> AsrModel:
    return AsrModel(**SHAPE, vocab_size=VOCABULARY[family], chunk_size=chunk, left_context_frames=left)


def weights(path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state.get("model", state)


def load(path, family: str = START, **settings) -> AsrModel:
    model = build(family, **settings)
    fill(model, weights(path))
    return model.eval()


def fill(model: AsrModel, state: dict) -> None:
    """Every weight must be there. The 2026 file also holds a second way of writing, a transducer, which is not used."""
    model.load_state_dict({k: v for k, v in state.items() if k.split(".")[0] not in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj")},
                          strict=True)


def streaming(path, chunk: int = 32, family: str = START) -> OnnxStreamingCtcWrapper:
    """The model as it runs on a device: step by step, with a memory of what came before. chunk 32 is 640 ms."""
    model = load(path, family, chunk=str(chunk), left=str(LEFT[family][chunk]))
    wrapper = OnnxStreamingCtcWrapper(encoder=model.encoder, encoder_embed=model.encoder_embed, ctc_output=model.ctc_output)
    return wrapper.eval()

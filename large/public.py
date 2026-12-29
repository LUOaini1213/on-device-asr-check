"""The publisher's own code for X-ASR, used as it is, and the public training state.

    python -m large.public state C:/some/pretrained.pt     # takes weights and settings out of the 2.56 GB training state
    python -m large.public base C:/some/pretrained.pt      # the 639 MB base file becomes the start

The code is fetched at a fixed commit (scripts/fetch_xasr.py). Two folders have to be known:
XASR_CODE, the publisher's folder "zipformer", and ICEFALL, a copy of the icefall repository.
"""
import argparse
import os
import pathlib
import sys

import torch

from tune.paths import MODELS, WORK

CODE = pathlib.Path(os.environ.get("XASR_CODE", WORK / "code" / "xasr" / "zipformer"))
ICEFALL = pathlib.Path(os.environ.get("ICEFALL", WORK / "code" / "icefall"))
BPE = CODE.parent / "data" / "lang_5000" / "bpe.model"
TOKENS = CODE.parent / "data" / "lang_5000" / "tokens.txt"
START = MODELS / "xasr" / "start.pt"
SHAPE = ("num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads", "encoder_dim", "query_head_dim", "value_head_dim",
         "pos_head_dim", "pos_dim", "encoder_unmasked_dim", "cnn_module_kernel", "decoder_dim", "joiner_dim", "causal")
# The base file holds weights only. Its settings: the shape stored in the publisher's training state (streaming_exp/pretrained.pt, which has the same
# tables), and the steps from the publisher's README (X-ASR-zh-en/zipformer/README.md).
BASE = dict(num_encoder_layers="2,2,4,5,4,2", downsampling_factor="1,2,4,8,4,2", feedforward_dim="512,768,1536,2048,1536,768", num_heads="4,4,4,8,4,4",
            encoder_dim="192,256,512,768,512,256", query_head_dim="32", value_head_dim="12", pos_head_dim="4", pos_dim=48,
            encoder_unmasked_dim="192,192,256,320,256,192", cnn_module_kernel="31,31,15,15,15,31", decoder_dim=512, joiner_dim=512, causal=True,
            chunk_size="8,24,48,96,-1", left_context_frames="96,128,256,-1", vocab_size=5000, context_size=2)
SETTLED = 100000.0  # tells the model that its early training phase, with its extra dropout, is over


def use_public_code() -> None:
    for folder in (ICEFALL, CODE):
        assert folder.is_dir(), f"{folder} is missing"
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def read(path) -> dict:
    """Weights and plain values only; nothing in the file is executed."""
    with torch.serialization.safe_globals([pathlib.PosixPath, pathlib.PurePosixPath]):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def take_out(path) -> None:
    """Keep the weights of the last step, the running average and the settings; leave out the state of the optimiser."""
    state = read(path)
    plain = {k: v for k, v in state.items() if isinstance(v, (int, float, str, bool))}
    START.parent.mkdir(parents=True, exist_ok=True)
    for name, key in (("start.pt", "model"), ("average.pt", "model_avg")):
        torch.save({"model": {k: v.float().clone() for k, v in state[key].items()}, "settings": plain}, START.with_name(name))
    print({k: plain[k] for k in ("batch_idx_train", "chunk_size", "left_context_frames", "vocab_size", "enable_musan", *SHAPE)})


def take_base(path) -> None:
    """The publisher's base file becomes the start. Loading it strictly shows that every table fits the shape above."""
    state = read(path)
    print("the file holds", {k: type(v).__name__ for k, v in state.items()} if len(state) < 20 else f"{len(state)} tables")
    model = {k: v.float().clone() for k, v in state.get("model", state).items()}
    START.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model, "settings": BASE}, START)
    load(START)
    print(len(model), "tables,", round(sum(v.numel() for v in model.values()) / 1e6, 2), "million weights, fit the model")


def build(settings: dict, chunks: str | None = None, left: str | None = None):
    """An empty model of the stored shape. chunks: the steps it may draw while training, or the one it listens with."""
    use_public_code()
    from icefall.utils import AttributeDict
    from train import get_model, get_params

    params = get_params()
    params.update({k: settings[k] for k in SHAPE})
    params.update(chunk_size=chunks or settings["chunk_size"], left_context_frames=left or settings["left_context_frames"],
                  vocab_size=settings["vocab_size"], blank_id=0, context_size=settings["context_size"], use_transducer=True, use_ctc=False)
    return get_model(AttributeDict(params))


def load(path=START, chunks: str | None = None, left: str | None = None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build(state["settings"], chunks, left)
    model.load_state_dict(state["model"], strict=True)
    return model, state["settings"]


def words():
    """The publisher's list of characters and pieces, as a sentencepiece model."""
    import sentencepiece

    out = sentencepiece.SentencePieceProcessor()
    out.load(str(BPE))
    return out


def encode(text: str, pieces) -> list[int] | None:
    """Characters as the publisher feeds them, one by one. None if one of them is not in the list."""
    ids = pieces.encode(" ".join(text))
    return None if not ids or pieces.unk_id() in ids else ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("state", "base"))
    parser.add_argument("file")
    args = parser.parse_args()
    {"state": take_out, "base": take_base}[args.kind](args.file)

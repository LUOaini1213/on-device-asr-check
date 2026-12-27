# What the third version uses

Everything of the second version that is used again is listed in [`sources_v2.md`](sources_v2.md): FLEURS, DEMAND, the phone wind, the point noises, the CHiME-3 street recordings, the Aachen wind and the published
480 ms file of X-ASR. New are the following. Training speech and the training state were only ever stored on the rented machine, not here.

| What | Used for | Licence | Size | SHA-256 |
|---|---|---|---|---|
| [X-ASR base file](https://github.com/Gilgamesh-J/X-ASR/tree/838297cd47fed858e6cf72eaf5a52f948a3edd73/X-ASR-zh-en/zipformer/checkpoint) `checkpoint/pretrained.pt` | **start of the training** | Apache 2.0 | 0.64 GB | `f5164fa16f2b11f7ceb8b391…` |
| [X-ASR training state](https://huggingface.co/GilgameshWind/X-ASR-zh-en/blob/689ff18c584d29910da37b6fe904db0c1489c9d1/streaming_exp/pretrained.pt) `streaming_exp/pretrained.pt` | checked as a start, not used in the end | Apache 2.0 | 2.56 GB | `09aac588b3bc5a1c0f07cd2f…` |
| [X-ASR code](https://github.com/Gilgamesh-J/X-ASR/tree/838297cd47fed858e6cf72eaf5a52f948a3edd73), 17 files | model, loss, optimiser, export; list of characters | Apache 2.0 | 0.7 MB | each file in [`xasr_code.json`](../scripts/xasr_code.json) |
| [icefall](https://github.com/k2-fsa/icefall/tree/bd32d395254517c309a018aab07fcef529167980) | functions that the X-ASR code calls | Apache 2.0 | 50 MB | commit |
| [AISHELL-1](https://www.openslr.org/33/), OpenSLR 33 | training speech | Apache 2.0 | 15.6 GB | `a4a0313cde0a933e0e01a451…` |
| [AISHELL-3](https://www.openslr.org/93/), OpenSLR 93 | training speech | Apache 2.0 | 19.1 GB | `be2507d431ad59419ec871e6…` |
| [THCHS-30](https://www.openslr.org/18/), OpenSLR 18 | 250 sentences of the new test, never in training | Apache 2.0 | 6.5 GB | noted when the test is mixed |
| [Generated wind](https://zenodo.org/records/6687982), 60 recordings from the archive of the phone wind | training noise | CC BY 4.0 | in the archive | see `sources_v2.md` |

- The fifth street recording of CHiME-3 (`BGD_150212_050_STR`), its pedestrian areas and buses (CC BY 4.0), and the booth recordings of the Aachen wind (MIT) are kept for the new test.
- The publisher of X-ASR says that it was trained on WenetSpeech, LibriSpeech, GigaSpeech and about a million hours of its own data, without a list
  ([issue 11](https://github.com/Gilgamesh-J/X-ASR/issues/11)), and that the weights may be used and passed on under Apache 2.0, also commercially ([issue 20](https://github.com/Gilgamesh-J/X-ASR/issues/20)).
- AISHELL-1 is under Apache 2.0; its description also says that the data is free for academic use.
- **Software:** k2 1.24.4 and lhotse 2.0.1, Apache 2.0; PyTorch 2.7.1, BSD; ONNX Runtime 1.29, MIT; sherpa-onnx 2.0.4, Apache 2.0.

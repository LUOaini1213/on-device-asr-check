# What the second version downloads

Written by `scripts/sources_page.py`. About 5.7 GB in all, none of it in this repository. The data and model files of the first
version are listed in [`scripts/downloads.json`](../scripts/downloads.json). `scripts/fetch.py --v2` stops when a hash is wrong.

| File | Used for | Licence | MB | Hash given by the source |
|---|---|---|---|---|
| [small2025/model.onnx](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-small-ctc-zh-2025-04-01/resolve/ce6c0e7342259a17015a318dee3bf4b525b4ef48/model.onnx) | starting model A, 32-bit | Apache-2.0 | 91.5 | `sha256:965221b3f80f253b2dbbd8f3…` |
| [small2025/tokens.txt](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-small-ctc-zh-2025-04-01/resolve/ce6c0e7342259a17015a318dee3bf4b525b4ef48/tokens.txt) | starting model A, 32-bit | Apache-2.0 | 0.0 | `git-sha1:cf0617eb6c2d38e5d865b3…` |
| [small2025/bbpe.model](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-small-ctc-zh-2025-04-01/resolve/ce6c0e7342259a17015a318dee3bf4b525b4ef48/bbpe.model) | starting model A, 32-bit | Apache-2.0 | 0.3 | `sha256:503204e0690eff065e30d0e0…` |
| [small2025/model.int8.onnx](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01/resolve/763e4e5169ede1a08c65ee03b20ee6adb797ad0a/model.int8.onnx) | starting model A as published, 8-bit | Apache-2.0 | 26.3 | `sha256:68c9c943840f7d9cf3e8a497…` |
| [small2025/pretrained.pt](https://huggingface.co/csukuangfj/icefall-streaming-zipformer-small-ctc-zh-2025-04-01/resolve/6768aa8b65bc68e128af2ee08a7142dd0abe4be4/pretrained.pt) | weights of model A for training | Apache-2.0 | 90.7 | `sha256:e745df2115972e0570e6f587…` |
| [small2026/ctc-chunk-16-left-64.onnx](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/ctc-chunk-16-left-64.onnx) | starting model B | Apache-2.0 | 102.5 | `sha256:3fd29827d1695676db69b78f…` |
| [small2026/ctc-chunk-16-left-64.int8.onnx](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/ctc-chunk-16-left-64.int8.onnx) | starting model B | Apache-2.0 | 29.1 | `sha256:210c84e337b2288aa09b5318…` |
| [small2026/model.pt](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/model.pt) | weights of model B for training | Apache-2.0 | 187.0 | `sha256:a7694dae3f1d39c3886d6d94…` |
| [small2026/jit_model-chunk-32-left-128.pt](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/jit_model-chunk-32-left-128.pt) | the same model B in a second format; its weights are the ones inside the ONNX file | Apache-2.0 | 189.6 | `sha256:a4b6bb79c1268aca4d2a5853…` |
| [small2026/zh-en-yue-11661.vocab](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/data/zh-en-yue-11661.vocab) | vocabulary of model B | Apache-2.0 | 0.2 | `git-sha1:165ad59ea15719a1f252cb…` |
| [small2026/ctc-chunk-32-left-128.onnx](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/ctc-chunk-32-left-128.onnx) | starting model B | Apache-2.0 | 102.5 | `sha256:a81b774a4807d84d044b2abb…` |
| [small2026/ctc-chunk-32-left-128.int8.onnx](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/ctc-chunk-32-left-128.int8.onnx) | starting model B | Apache-2.0 | 29.1 | `sha256:c82f67125c87e06b2cdb11e7…` |
| [small2026/tokens.txt](https://huggingface.co/pkufool/zipformer-small-streaming/resolve/bd3eaf0a8d400d869fab7b600bc4c626a6bebf56/data/tokens.txt) | starting model B | Apache-2.0 | 0.1 | `git-sha1:adb2444fb43e31c7aef3bb…` |
| [fleurs/train.tar.gz](https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/audio/train.tar.gz) | training speech | CC BY 4.0 | 1771.9 | `sha256:812346f79314a46347e1ed48…` |
| [fleurs/train.tsv](https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/train.tsv) | training speech | CC BY 4.0 | 1.7 | `git-sha1:bec324393c5018fbb00c48…` |
| [aishell/train/S0006.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0006.tar.gz) | training speech, against forgetting | Apache-2.0 | 33.5 | `sha256:90f1bf29e19e2ed512122896…` |
| [aishell/train/S0009.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0009.tar.gz) | training speech, against forgetting | Apache-2.0 | 41.0 | `sha256:df35e0c9ac3e28c13172ffc2…` |
| [aishell/train/S0010.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0010.tar.gz) | training speech, against forgetting | Apache-2.0 | 36.8 | `sha256:965c41ccb7e0b3faab059ab6…` |
| [aishell/train/S0013.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0013.tar.gz) | training speech, against forgetting | Apache-2.0 | 44.5 | `sha256:06a3f73739af34e2baf4da13…` |
| [aishell/train/S0020.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0020.tar.gz) | training speech, against forgetting | Apache-2.0 | 37.8 | `sha256:fdafd0add9e79de872f25938…` |
| [aishell/train/S0025.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0025.tar.gz) | training speech, against forgetting | Apache-2.0 | 38.8 | `sha256:7a8a675eb35ef03bae027a90…` |
| [aishell/train/S0044.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0044.tar.gz) | training speech, against forgetting | Apache-2.0 | 30.2 | `sha256:9a93f3fdc952446717d0744a…` |
| [aishell/train/S0046.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0046.tar.gz) | training speech, against forgetting | Apache-2.0 | 39.2 | `sha256:ec3107e8d117b9b098fb30b7…` |
| [aishell/train/S0048.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0048.tar.gz) | training speech, against forgetting | Apache-2.0 | 38.4 | `sha256:5ad73311efa07a33fa9dc92f…` |
| [aishell/train/S0054.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0054.tar.gz) | training speech, against forgetting | Apache-2.0 | 39.5 | `sha256:b47ee57cc6b75ff4b5c09fc0…` |
| [aishell/train/S0060.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0060.tar.gz) | training speech, against forgetting | Apache-2.0 | 35.7 | `sha256:757b96cbb3f27088a0161f04…` |
| [aishell/train/S0061.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0061.tar.gz) | training speech, against forgetting | Apache-2.0 | 36.9 | `sha256:c187753df1d42b873b6e5686…` |
| [aishell/train/S0062.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0062.tar.gz) | training speech, against forgetting | Apache-2.0 | 34.5 | `sha256:0c0a0d54ced2599a07b0e791…` |
| [aishell/train/S0067.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0067.tar.gz) | training speech, against forgetting | Apache-2.0 | 38.8 | `sha256:9aa6c5478c8dc2453ba052f0…` |
| [aishell/train/S0072.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0072.tar.gz) | training speech, against forgetting | Apache-2.0 | 35.4 | `sha256:c90daa38eff4cff5f039f7a9…` |
| [aishell/train/S0082.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0082.tar.gz) | training speech, against forgetting | Apache-2.0 | 36.9 | `sha256:676643859bac0f35bae2230f…` |
| [aishell/train/S0085.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0085.tar.gz) | training speech, against forgetting | Apache-2.0 | 42.6 | `sha256:933083a9acb8464c7936c63d…` |
| [aishell/train/S0088.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0088.tar.gz) | training speech, against forgetting | Apache-2.0 | 35.7 | `sha256:46f367bc31f4e707cbb38ef7…` |
| [aishell/train/S0092.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0092.tar.gz) | training speech, against forgetting | Apache-2.0 | 33.3 | `sha256:1ae3913ff60575059620c5d9…` |
| [aishell/train/S0098.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0098.tar.gz) | training speech, against forgetting | Apache-2.0 | 31.5 | `sha256:c659ea8306fe043c7c7a0845…` |
| [aishell/train/S0100.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0100.tar.gz) | training speech, against forgetting | Apache-2.0 | 40.4 | `sha256:19d7b8e94bd3e716874aa431…` |
| [aishell/train/S0101.tar.gz](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav/S0101.tar.gz) | training speech, against forgetting | Apache-2.0 | 44.4 | `sha256:48973002249c75c32cdf0e4a…` |
| [aishell/aishell_transcript_v0.8.txt](https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/transcript/aishell_transcript_v0.8.txt) | sentences | Apache-2.0 | 10.1 | `git-sha1:05217b79e3df3f9ea07f66…` |
| [demand/TBUS_16k.zip](https://zenodo.org/records/1227121/files/TBUS_16k.zip?download=1) | training noise | CC BY 4.0 | 128.9 | `md5:706b11b0d8504f9f3b3f3211e91…` |
| [demand/TCAR_16k.zip](https://zenodo.org/records/1227121/files/TCAR_16k.zip?download=1) | training noise | CC BY 4.0 | 130.0 | `md5:4d930012796bd298932245a2618…` |
| [demand/PSTATION_16k.zip](https://zenodo.org/records/1227121/files/PSTATION_16k.zip?download=1) | training noise | CC BY 4.0 | 119.4 | `md5:d7448009f6c2aeb6ba570375df1…` |
| [demand/SPSQUARE_16k.zip](https://zenodo.org/records/1227121/files/SPSQUARE_16k.zip?download=1) | training noise | CC BY 4.0 | 110.9 | `md5:205d0e7b8fe74504a2f8d252fc4…` |
| [demand/PCAFETER_16k.zip](https://zenodo.org/records/1227121/files/PCAFETER_16k.zip?download=1) | training noise | CC BY 4.0 | 107.4 | `md5:99927d148128254141a9417d051…` |
| [wind/wind_noise_dataset.zip](https://zenodo.org/records/6687982/files/wind_noise_dataset.zip?download=1) | training and tuning wind | CC BY 4.0 | 137.1 | `md5:8b9034f8a83165d44b317635ef9…` |
| [xasr/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05.tar.bz2](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05.tar.bz2) | comparison model | Apache-2.0 | 134.4 | `sha256:14919f03b74d9001fc8f2689…` |
| [denoise/dpdfnet2.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet2.onnx) | denoiser | Apache-2.0 | 10.2 | `sha256:ce35d6025fc71df0ef10d154…` |
| [denoise/gtcrn_simple.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx) | denoiser | MIT | 0.5 | `sha256:e77603ac0c23dac3227dd2d7…` (computed here, the source gives none) |
| [rwth/wind_noise_database.zip](https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/wind_noise_database.zip) | test wind | MIT | 17.5 | `sha256:d32bfa809ce4ab759613ce1a…` (computed here, the source gives none) |

Three archives are only read in part, with `scripts/fetch_parts.py`:

| Part | From | Used for | Licence | MB received | Check |
|---|---|---|---|---|---|
| BGD_150203_010_STR.CH5.wav | [CHiME-3 background noise, one of six microphones](https://zenodo.org/records/23571516) | test noise, street | CC BY 4.0 | 59 | against the list inside the archive |
| BGD_150211_020_STR.CH5.wav | [CHiME-3 background noise, one of six microphones](https://zenodo.org/records/23571516) | test noise, street | CC BY 4.0 | 59 | against the list inside the archive |
| BGD_150211_030_STR.CH5.wav | [CHiME-3 background noise, one of six microphones](https://zenodo.org/records/23571516) | test noise, street | CC BY 4.0 | 51 | against the list inside the archive |
| BGD_150212_040_STR.CH5.wav | [CHiME-3 background noise, one of six microphones](https://zenodo.org/records/23571516) | test noise, street | CC BY 4.0 | 39 | against the list inside the archive |
| 843 point noises | [SLR28, first part of rirs_noises.zip](https://www.openslr.org/28/) | training noise | Apache-2.0 | 612 | CRC-32 of every file in the zip; the sum here is ours, over all samples in one file |
| 500 sentences | [AISHELL-1 test part, copy AudioLLMs/aishell_1_zh_test](https://huggingface.co/datasets/AudioLLMs/aishell_1_zh_test) | forgetting check | Apache-2.0 (original) | 551 | computed here, the source gives none |

Notes on licences

- **AISHELL-1** is published under the Apache License 2.0; its description also says that the data is free for academic use.
- **FLEURS, DEMAND, CHiME-3 background and the phone wind** (Wind Noise Dataset, Yang, 2022) are CC BY 4.0 and need to be named.
- **RWTH wind** is MIT: Copyright (c) 2014 RWTH Aachen University, Institute of Communication Systems and Data Processing, Christoph Nelke.
- **SLR28** names no author for single sounds; the collection is Apache 2.0.
- **Models:** zipformer-small-streaming (Xiaomi, Next-gen Kaldi) and the 2025 small model are Apache 2.0, X-ASR is Apache 2.0, DPDFNet2 is Apache 2.0, GTCRN is MIT.
- **Code used to train and export:** zipformer 0.1.3 and atdataset 0.2.7, Apache 2.0; ONNX Runtime, MIT; PyTorch, BSD.
- **Weights trained here** start from the Apache 2.0 weights and would be passed on under Apache 2.0, naming FLEURS, AISHELL-1 and the noise sources.

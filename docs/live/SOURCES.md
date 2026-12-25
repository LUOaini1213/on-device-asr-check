# Where the parts of this page come from

**Recordings in `clips/`.** Sentences read aloud: FLEURS, Mandarin Chinese (`cmn_hans_cn`), test part. Alexis Conneau et al., "FLEURS: Few-shot
Learning Evaluation of Universal Representations of Speech", 2022, Google. <https://huggingface.co/datasets/google/fleurs>,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: a piece of noise was mixed in by computer (not in the file named `quiet`) and the sound was
stored with 16 bits. The files are passed on under CC BY 4.0. The sentences in `clips.js` are unchanged; beside them stands the
form used for comparing.

| In files named | Noise | Licence |
|---|---|---|
| `street` | CHiME-3 background noise, street, microphone 5. Barker, Marxer, Vincent and Watanabe, "The third CHiME Speech Separation and Recognition Challenge", 2015. <https://zenodo.org/records/23571516> | CC BY 4.0 |
| `metro` | DEMAND, `TMETRO`, microphone 1. Thiemann, Ito and Vincent, 2013. <https://zenodo.org/records/1227121> | CC BY 4.0 |
| `wind` | Wind Noise Database, outdoor recordings. Copyright (c) 2014 RWTH Aachen University, Institute of Communication Systems and Data Processing (IND), Christoph Nelke. <https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/wind-noise-database/> | MIT, text below |

**Engine in `engine/`.** Built from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 2.0.4 with Emscripten 4.0.23 by
[`tools/build_engine.sh`](../../tools/build_engine.sh). sherpa-onnx is under the Apache License 2.0
([text](engine/sherpa-onnx-LICENSE.txt)); `sherpa-onnx-asr.js` is an unchanged copy of its file. The program contains ONNX Runtime (MIT, Microsoft), OpenFst,
kaldi-native-fbank, kaldi-decoder, kaldifst, kaldi-native-io, kaldi-hmm-gmm, simple-sentencepiece (all Apache 2.0), Eigen (MPL 2.0), KISS FFT (BSD),
nlohmann/json and utf8proc (MIT) and hclust-cpp (BSD).

**Models in `models/`** are not part of the repository. Left: the weights of
[zipformer-small-streaming](https://huggingface.co/pkufool/zipformer-small-streaming) (Xiaomi, Next-gen Kaldi, Apache 2.0), made smaller here.
Right: the same weights after training in this project on FLEURS, AISHELL-1 and recorded noise (see [`docs/sources_v2.md`](../sources_v2.md)).

None of these authors has checked or approved this work.

---

MIT License for the wind recordings:

```
MIT License

Copyright (c) 2014 RWTH Aachen University
              Institute of Communication Systems and Data Processing (IND)
              https://www.iks.rwth-aachen.de/forschung/tools-downloads/databases/aachen-impulse-response-database/
              Christoph Nelke, nelke@ind.rwth-aachen.de

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

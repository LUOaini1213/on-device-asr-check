# Where these sound files come from

Every `test-NNN_<condition>.mp3` in this folder is made from two sources, both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are passed on under the same licence.

- Speech: FLEURS, Mandarin Chinese (`cmn_hans_cn`), test part. Alexis Conneau et al., "FLEURS: Few-shot Learning
  Evaluation of Universal Representations of Speech", 2022, Google. <https://huggingface.co/datasets/google/fleurs>
- Noise in the files named `street` and `metro`: DEMAND, recordings `STRAFFIC` and `TMETRO`, microphone 1. Joachim
  Thiemann, Nobutaka Ito and Emmanuel Vincent, 2013. <https://zenodo.org/records/1227121>

Changes made: a piece of the noise was added to the speech by calculation, 5 dB below it (`mild`) or 5 dB above it
(`strong`), and all files were stored as 40 kbit/s MP3. `quiet` is the recording without added noise. The original
FLEURS file name of each sentence is in `results/clips.json`.

The authors of FLEURS and DEMAND have not checked or approved this work.

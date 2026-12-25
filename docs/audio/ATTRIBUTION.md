# Where these sound files and the sentences come from

Every `test-NNN_<condition>.mp3` in this folder is made from two sources, both under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are passed on under the same licence.

- Speech: FLEURS, Mandarin Chinese (`cmn_hans_cn`), test part. Alexis Conneau et al., "FLEURS: Few-shot Learning
  Evaluation of Universal Representations of Speech", 2022, Google. <https://huggingface.co/datasets/google/fleurs>
- Noise in the files named `street` and `metro`: DEMAND, recordings `STRAFFIC` and `TMETRO`, microphone 1. Joachim
  Thiemann, Nobutaka Ito and Emmanuel Vincent, 2013. <https://zenodo.org/records/1227121>

Changes made: a piece of the noise was mixed into the speech by computer, 5 dB below it (`mild`) or 5 dB above it
(`strong`), and all files were stored as 40 kbit/s MP3. `quiet` is the recording without added noise. The original
FLEURS file name of each sentence is in `results/clips.json`.

The reference sentences in `results/clips.json`, `results/ten_pairs.md` and `docs/data.js` are also from FLEURS, CC BY 4.0,
unchanged. The last two files show a second form beside them, written out for comparing. The MIT licence of this
project covers only its code and the text written for it.

The authors of FLEURS and DEMAND have not checked or approved this work.

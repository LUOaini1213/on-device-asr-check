# Design: does speech recognition on the device still hear well in the street and on the metro?

Written and committed before any test recording was scored. Later changes are listed in section 10.

## 1. Who this is for, and the questions

For a team choosing a Mandarin speech model that runs on the device itself, without a network.

1. How many characters go wrong in quiet, in street noise and in metro noise, for three kinds of model?
2. What does the compressed (8-bit) version cost in errors, and what does it save in size and time?
3. How long after a person starts talking does the first character appear?
4. Can the device tell when it has misheard, and ask the person to say it again?

## 2. Models, and what a comparison between them can show

| | Streaming Zipformer | Whole-sentence Conformer | Whisper small |
|---|---|---|---|
| How it writes | while the person talks | after the sentence ends | after the sentence ends |
| Decoder | RNN-T | RNN-T | attention encoder-decoder |
| Trained on | an internal set the public card does not name; the model list says "tens of thousands hours", the training settings say "12k_hour" | WenetSpeech, L subset (about 10,000 hours) | 99 languages, Chinese is one of them |
| Languages | Chinese and English | Chinese only | 99 |
| Date | January to March 2023 | 2022, converted May 2023 | September 2022 |
| Versions run | original (32-bit) and compressed (8-bit) | original and compressed | compressed only |
| Licence | Apache 2.0 | Apache 2.0 | MIT |

**A fair comparison:** the original against the compressed version of the same model. Only the number
format changes, so a difference in errors comes from the compression.

**Not a fair test of ideas:** Zipformer against Conformer against Whisper. They differ in training data,
size and date as well as in design. The table can say which of these *released files* made fewer errors on
these recordings. It cannot say that streaming, RNN-T or attention is better or worse. None of the
publishers says these recordings were used for training; for the internal set nobody outside can check.

All models run on the processor with two threads and pick the single best next token (greedy search), so
none gets more search effort. Whisper is told that the language is Chinese, gets no prompt, and does not
retry. As a side check, Whisper is run once more on the quiet and the strong street recordings with its
usual beam of 5. *(Changed after the first outputs: section 10, point 2.)*

The 8-bit transducers use the published set: 8-bit encoder and joiner, 32-bit decoder (the decoder is
12 to 14 MB either way).

## 3. Recordings

- Google FLEURS, Mandarin (`cmn_hans_cn`), CC BY 4.0. People read written
  sentences aloud; this is not free talk. "Quiet" means as recorded: some already contain room noise.
- Fixed seed 20261225. 100 sentences from the test part, one recording each. From the validation part,
  30 sentences for choosing thresholds and 8 more for a pilot.
- Left out before drawing: sentences with a foreign name in Latin letters inside brackets, such as
  "摩尔多瓦 (Moldova)", because the text cannot say whether the reader read the bracket aloud; and
  recordings over 30 seconds (Whisper's window). 299 of 349 test sentences and 131 of 150 validation
  sentences remain.
- `python -m asrcheck.sampling --check` stops if a file, a sentence number, a text or an audio hash
  appears twice. FLEURS does not name its readers and says only that *training* readers are separate, so
  the same person may be in both the test and the threshold set.

## 4. Noise

- DEMAND, CC BY 4.0: `STRAFFIC` (a busy crossing) and `TMETRO` (a metro), microphone 1 of 16. Each is
  one five-minute recording at one place.
- Added by calculation. Threshold and pilot recordings take noise from the first minute, test recordings
  from the rest, so a threshold never sees noise it is tested on. The place in the recording is drawn at
  random with a fixed seed and is the same for both strengths.
- Level: mean power of the frames that contain a voice, against mean power of the noise, over the whole
  frequency range. Both noises are mostly low rumble, so in the 300 to 3400 Hz band, where most of a word
  is, the voice stands higher than the nominal figure. Both figures are reported.
- **Mild is +5 dB** (voice stronger) and **strong is -5 dB** (noise stronger). Chosen on the 8 pilot
  recordings, which are in neither set:

  | Compressed Zipformer, pilot (315 characters) | +10 dB | +5 dB | 0 dB | -5 dB | -10 dB |
  |---|---|---|---|---|---|
  | street | 6.0% | 7.9% | 16.5% | 35.2% | 57.8% |
  | metro | 6.0% | 5.7% | 7.9% | 13.3% | 26.7% |

  (7.0% without added noise; `scripts/pilot.py`.)

  At +5 dB errors hardly move, at -5 dB the models struggle but are not lost. Together with the recording
  as it is, that makes five conditions.

## 5. Writing both texts the same way

The same function (`asrcheck/textnorm.py`) is applied to the reference and to every model.

- Full-width to half-width, lower case, accents dropped, traditional characters to simplified (OpenCC).
- Single Latin letters with dots or spaces between them are one abbreviation: "U.S.A.", "U S A" and "usa" are the
  same one unit.
- Digits to the spoken words: years digit by digit (1978年 to 一九七八年), all else as a quantity; %, decimals,
  clock times, scores (3:2), ranges and fractions have rules with tests.
- 两/二, 〇/零 and 幺/一 count as the same, because one spoken number has two spellings.
- Punctuation and spaces are dropped.
- One unit is one Chinese character or one whole Latin word. The Conformer cannot write Latin letters at
  all; 10 of the 3,587 test units are Latin words, so this can cost it at most 0.3 points.
- Not merged: characters that sound the same (他/她, 的/地). They count as errors for every model.

The report prints ten normalised pairs, picked by the seed and not by hand, and a second score without the
sentences that contain digits or Latin letters, to show whether these rules drive the result.

## 6. Score and interval

- **Character error rate (CER)**: wrong, missing and extra characters divided by reference characters, all
  clips added up. Extra characters can push it over 100% on one clip; nothing is capped.
- 95% interval: percentile bootstrap, 5,000 rounds, seed 20261227, drawing whole clips. The same draws
  are used for all models and conditions, so differences are paired.
- The interval covers the choice of sentences and readers. It does not cover other streets, other metros
  or other microphones: there is one noise recording of each kind.

## 7. Speed and the first character

- **Time per second of audio**: processing time over audio length, 20 quiet test recordings, three
  passes, two threads. The load from other programs is written beside each pass; over 15% the figure is
  marked provisional. `python -m asrcheck.speed` repeats it.
- **First character**: measured on the clock of the speaker, not of the file. Sound arrives in 20 ms
  packets at the speed of speech. The delay runs from the start of the voice (found on the recording
  without added noise) to the moment text shows. It has two parts: waiting for sound, which depends only
  on the model's chunk settings and not on the processor, and computing.
- The streaming model moves in steps of 320 ms and looks at 390 ms of sound for each step (the chunk
  settings stored in the model file: 32 frames per step, 39 frames seen, 10 ms per frame). 0.66 s of
  silence is added at the end so that it can finish.
- The whole-sentence models show nothing until the sentence ends. Their first character comes after the
  length of the sentence plus computing time, assuming the device notices the end at once, which is the
  best case for them.

## 8. "Please say it again"

- **Badly recognised**: more than 30% of the characters wrong (CER over 0.30) in one recording. 20% and
  50% are reported too.
- **Confidence**: the geometric mean of the probabilities the model gave to the tokens it wrote. No text
  gives 0.
- **Rule**: stop and ask when confidence is under the threshold. For each model the threshold is the one
  that catches the most badly recognised recordings among the 30 threshold clips in five conditions (150
  recordings), while stopping at most 10% of the good ones. It is then used unchanged on the 500 test
  recordings.
- **Reported**: how many it stops, how many of those were really bad, how many good ones it stops by
  mistake, how many bad ones slip through.
- **Simple rules to beat**: (a) loudness only: stop when the voice does not stand far enough above the
  background (95th minus 10th percentile of frame level), threshold chosen the same way on the same
  recordings; (b) stopping the same share of recordings at random.
- The main result is the compressed streaming model, because it is the one that writes while the person talks
  *(reason corrected: section 10, point 8)*. The rule is worth having if it catches more bad recordings than rule (a) with a 95% interval for the
  difference above zero.

## 9. What would count as failure

- An overlap between the threshold and the test set, or a cell of the 25 without a score.
- The normalisation deciding the order of the models: the second score of section 5 ranks them differently.
- The rule not beating loudness. Then the simple rule wins and the README says so.

## 10. Changes after this page was first committed

1. **"公里/小时" is now read as 公里每小时.** Found while checking the first model's quiet outputs for faults in
   the text rules. Without it, a model that writes the words out loses a point that a model writing the slash
   does not. One of the 100 test sentences is affected, which makes 3,588 test units. The other rules stay as committed, also where they
   are harsh: "公元 1100 年" is compared as 一一零零年, although some people say 一千一百年.
2. **Whisper now runs with the default settings of its library; the planned run is kept as a separate row.**
   The plan switched off Whisper's second try, to give every model the same search effort. In the first
   outputs Whisper wrote the same few words over and over on one quiet recording: 250 extra characters for a
   sentence of 22, which alone added 7 points to its error rate. The library normally notices such a loop and
   tries again. Switching that off was a handicap we put on Whisper, not a property of the model. So the main
   row, the chart, the page, the timing and the repeat rule use the defaults (beam of 5, second tries, fixed
   random seed), and the planned run is printed below it for all five conditions. The separate beam-of-5
   check on two conditions is no longer needed.
3. **著 written for 着, and 牠 for 它, are now treated as traditional spelling.** The ten printed pairs showed that
   OpenCC leaves these two alone. Only Whisper writes traditional characters, so only Whisper was charged for
   them: 13 characters in its 650 outputs. 著名 and similar words keep 著. 妳 for 你 was added at the same time, and
   吋 for 寸 after a later review: 2 characters in the main Whisper row and 4 in the planned one.
4. **Added after scoring, as explanation only:** the count of extra characters before the first or after the last
   correct one, and the processor time in the speed files.
5. **The rule against loudness with equal numbers of stops.** The two thresholds were chosen in the same way, but the
   loudness rule stops 46 test recordings and the confidence rule 71 to 111. Set side by side, a rule that stops more
   also catches more. So a second comparison lets loudness stop as many recordings as confidence does, and "at random"
   is now given for each rule's own number of stops. The first comparison, planned in section 8, is still reported.
6. **The silence cut** (`scripts/silence_cut.py`). The first README guessed that the Conformer's extra words in metro
   noise come from the silence around the sentence. This run tests that: the compressed Conformer hears the same
   recordings without the silence, in strong metro noise and without added noise. It cuts at the voice times found on
   the recording without added noise, plus 0.2 s on each side, which is the best case.
7. **Where the compressed files keep 32-bit numbers** is now read from the model files (`asrcheck/sound.py`). The first
   README named only the convolution weights. More than half of what it counted as such in the Zipformer is fixed
   tables of sines and cosines that mark the place in the sentence.
8. **Section 8 first said that the streaming model "suits a small device".** The results do not support that: the
   compressed Conformer is the smaller file and needs less computing. The streaming model stays the main result
   because it writes while the person talks.

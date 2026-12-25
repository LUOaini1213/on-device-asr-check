# On-device Mandarin speech recognition in street and metro noise

This project tests five versions of speech recognition models that run on the device itself. The test sound is 100 real
recordings of people reading Mandarin sentences aloud, from the public collection FLEURS, once as recorded and once
with street or metro noise mixed in by computer. The compressed streaming model got <!-- =zipformer-int8.quiet -->6.6%<!-- / --> of the characters
wrong without added noise and <!-- =zipformer-int8.street_strong -->25.7%<!-- / --> in strong street noise, and without added noise it showed its first character about
<!-- =zipformer-int8.first -->0.6<!-- / --> seconds after the voice started. Nobody spoke in a real street for this test.

- **Mild noise costs little, strong noise costs a lot.** When the voice has about three times the power of the noise,
  errors rise by a few points. When the noise has three times the power of the voice, a fifth to a third of the
  characters are wrong.
- **The streaming model is not the one with the fewest errors.** The compressed Conformer is a smaller file (<!-- =conformer-int8.mb -->143<!-- / --> against
  <!-- =zipformer-int8.mb -->199<!-- / --> MB), needed less computing (provisional timing) and made fewer errors in four of the five conditions, but it shows nothing until the
  sentence ends. The strength of the streaming model is that text shows early.
- **Compression cost next to nothing here.** Storing most weights as 8-bit numbers cuts the streaming model from <!-- =zipformer-fp32.mb -->357<!-- / --> to
  <!-- =zipformer-int8.mb -->199<!-- / --> MB; its error rate moves by <!-- =zipformer.added -->0.0<!-- / --> points (95% interval <!-- =zipformer.added_interval -->-0.4 to 0.3<!-- / -->), which is no measurable difference.
  The Conformer goes from <!-- =conformer-fp32.mb -->354<!-- / --> to <!-- =conformer-int8.mb -->143<!-- / --> MB for <!-- =conformer.added -->0.4<!-- / --> points more errors (<!-- =conformer.added_interval -->0.1 to 0.6<!-- / -->). A 95% interval is
  the range the figure would mostly stay in with other, similar sentences.
- **The model knows quite well when it has misheard.** A rule that asks the person to say it again when confidence is
  low caught <!-- =rule.stopped_bad -->64<!-- / --> of <!-- =rule.bad -->84<!-- / --> badly recognised recordings (<!-- =rule.caught -->76%<!-- / -->) and stopped <!-- =rule.stopped_good -->19<!-- / --> of <!-- =rule.good -->416<!-- / --> good ones by mistake. A rule that only
  looks at loudness catches <!-- =rule.equal_loudness -->44%<!-- / --> when it stops the same number of recordings; stopping that many at random catches <!-- =rule.chance -->17%<!-- / -->.

![Share of wrong characters without noise, with mild and with strong noise](docs/noise.svg)

A page where you can listen to the recordings and read what each model wrote is in [`docs/index.html`](docs/index.html).

## What was compared

| | Streaming Zipformer | Conformer | Whisper small |
|---|---|---|---|
| Writes | while the person talks | after the sentence ends | after the sentence ends |
| Way of writing | RNN-T: sound step by step | RNN-T: sound step by step | looks at the whole recording again for every piece of text |
| Trained on | an unnamed internal set, Chinese and English | WenetSpeech, about 10,000 hours of Chinese speech from the web | 99 languages |
| Published | early 2023 | 2022, converted in 2023 | 2022 |

RNN-T (recurrent neural network transducer) goes through the sound in small steps and at each step writes a character or
nothing. "Compressed" means that most of the big weight tables are stored as 8-bit numbers (INT8) and not as 32-bit
numbers. All five versions ran on a laptop processor, without a graphics card.

**The three models differ in training data, size and age as well as in design.** The table says which released
file made fewer mistakes on these recordings. It does not say that one design is better than another. Only
"original against compressed" changes one thing at a time.

## Errors

The score is the character error rate: wrong, missing and extra characters divided by the characters that were
read. Each cell covers the same 100 sentences (<!-- =units -->3,588<!-- / --> characters).

<!-- errors -->
| Wrong characters (95% interval) | No noise added | Street, mild | Street, strong | Metro, mild | Metro, strong |
|---|---|---|---|---|---|
| Streaming Zipformer, original | 6.6% (5.1 to 8.1) | 9.2% (7.4 to 11.1) | 25.7% (22.1 to 29.6) | 9.4% (7.7 to 11.1) | 27.4% (23.1 to 32.1) |
| Streaming Zipformer, compressed | 6.6% (5.1 to 8.1) | 9.2% (7.6 to 11.1) | 25.7% (22.2 to 29.5) | 9.2% (7.5 to 11.1) | 27.4% (23.2 to 32.0) |
| Conformer, original | 5.4% (4.1 to 6.9) | 6.8% (5.3 to 8.5) | 18.9% (16.2 to 22.1) | 9.2% (7.5 to 11.2) | 23.8% (20.4 to 27.5) |
| Conformer, compressed | 5.6% (4.3 to 7.0) | 6.9% (5.4 to 8.5) | 19.5% (16.6 to 22.8) | 9.8% (8.0 to 11.8) | 24.4% (21.0 to 28.0) |
| Whisper small, compressed | 8.2% (6.8 to 9.6) | 11.4% (9.4 to 13.6) | 31.1% (27.1 to 35.4) | 11.7% (10.0 to 13.7) | 33.6% (27.5 to 41.4) |
| Whisper small as first planned, without second tries | 15.6% (7.5 to 30.8) | 12.8% (10.8 to 14.8) | 39.4% (30.4 to 54.4) | 13.2% (11.1 to 15.5) | 54.3% (37.5 to 74.6) |
<!-- /errors -->

Decibel (dB) compares two loudness levels. "Mild" is +5 dB: the voice has about three times the power of the noise.
"Strong" is -5 dB: the noise has three times the power of the voice.

- **The strong noise is less hard than its number.** Both noises are mostly low rumble. If only the tones between 300 and
  3400 Hz are counted, where most of a word is, the voice still stands above the strong noise: by <!-- =band.street_strong -->6<!-- / --> dB in the
  street and by <!-- =band.metro_strong -->2<!-- / --> dB on the metro. In mild noise it stands <!-- =band.street_mild -->16<!-- / --> and <!-- =band.metro_mild -->12<!-- / --> dB above.
- **Extra words.** In strong metro noise the compressed Conformer wrote <!-- =extra.conformer-int8.metro_strong -->166<!-- / --> extra characters before the first or
  after the last correct one, in <!-- =extra.conformer-int8.metro_strong.recordings -->41<!-- / --> of the 100 recordings. The streaming model wrote <!-- =extra.zipformer-int8.metro_strong -->2<!-- / -->. The Conformer turns noise into words while
  the reader is silent: with the silence before and after the voice cut off, its extra characters fell from
  <!-- =cut.metro_strong.extra -->166 to 9<!-- / --> and its error rate from <!-- =cut.metro_strong.cer -->24.4% to 18.8%<!-- / --> (<!-- =cut.metro_strong.gap -->-5.6 points, -7.5 to -3.9<!-- / -->). Without added noise the cut made no
  measurable difference (<!-- =cut.quiet.gap -->0.0 points, -0.4 to 0.4<!-- / -->). This was tested after scoring, and the voice times came from the recording
  without noise, so a real device would probably gain less. Whisper wrote <!-- =extra.whisper-small-int8.metro_strong -->66<!-- / --> extra characters, but <!-- =extra.whisper-small-int8.metro_strong.most -->56<!-- / --> of them in one recording, where it made up another text.
- **Which file made fewer errors?** The compressed Conformer made fewer than the compressed streaming model without
  noise (<!-- =streaming_minus_conformer.quiet -->1.0 points, 0.1 to 1.8<!-- / -->) and in the street (strong: <!-- =streaming_minus_conformer.street_strong -->6.2 points, 4.2 to 8.4<!-- / -->). On the metro the
  difference may be chance (strong: <!-- =streaming_minus_conformer.metro_strong -->3.0 points, -0.1 to 6.1<!-- / -->). Whisper small made the most errors in every condition.
- **Do the text rules decide the order?** No. <!-- =digits -->21<!-- / --> of the 100 sentences contain digits or Latin letters. Without them all
  rates are lower, and the order of the three compressed models stays the same in all five conditions.
- **Whisper and its second tries.** Whisper sometimes gets stuck and writes the same words again and again. Its
  library notices that and tries again. The first plan switched this off, because the other models get no second try,
  and one stuck sentence then added <!-- =planned.worst_recording -->7<!-- / --> points without any added noise. The last row shows that run. The main row uses the
  library's defaults: second tries, and five candidate texts kept while writing where the other models keep one
  ([`docs/design.md`](docs/design.md), section 10).

## What compression costs and saves

<!-- compression -->
| Compressed minus original | File size | Errors, all five conditions | No noise added | Street, mild | Street, strong | Metro, mild | Metro, strong |
|---|---|---|---|---|---|---|---|
| Streaming Zipformer | 357 to 199 MB | 15.6% to 15.6%: 0.0 points (-0.4 to 0.3) | 0.0 (-0.4 to 0.4) | 0.0 (-0.4 to 0.5) | 0.0 (-1.0 to 1.0) | -0.1 (-0.7 to 0.4) | 0.0 (-1.2 to 1.1) |
| Conformer | 354 to 143 MB | 12.8% to 13.2%: +0.4 points (0.1 to 0.6) | +0.2 (-0.2 to 0.5) | 0.0 (-0.3 to 0.3) | +0.5 (0.0 to 1.1) | +0.6 (0.0 to 1.2) | +0.6 (-0.2 to 1.4) |
<!-- /compression -->

Positive points mean that the compressed version makes more errors. The intervals compare the two versions on the
same recordings.

The files shrink by <!-- =zipformer.smaller -->44%<!-- / --> and <!-- =conformer.smaller -->60%<!-- / -->, not by three quarters, because only the large multiplication tables become
8-bit. Two other parts of the encoder, the part of the model that listens, stay in 32 bits: the convolution weights
(<!-- =zipformer.convolution_mb -->55<!-- / --> MB in the Zipformer, <!-- =conformer.convolution_mb -->39<!-- / --> MB in the Conformer) and fixed tables that mark the place in the sentence (<!-- =zipformer.positions_mb -->77<!-- / --> and <!-- =conformer.positions_mb -->20<!-- / --> MB).
These tables hold plain sine and cosine values and were never trained. The small decoder, which remembers the last characters
written, is not compressed at all.
Whisper has no row here: its public file is stored in 16-bit numbers (<!-- =whisper-small-int8.mb -->484<!-- / --> MB) and is
turned into 8-bit numbers when it is loaded, and no 32-bit version was run.

## Speed and the first character

<!-- speed -->
| Model | Files | Added memory | Time for one second of audio (three passes) | Processor used by other programs | First character after the voice starts | Text complete after the voice ends |
|---|---|---|---|---|---|---|
| Streaming Zipformer, original | 357 MB | 447 MB | 0.08 s (0.08, 0.08, 0.08) * | 17 to 28% | 0.6 s * | 0.2 s * |
| Streaming Zipformer, compressed | 199 MB | 277 MB | 0.05 s (0.05, 0.05, 0.06) * | 17 to 19% | 0.6 s * | 0.2 s * |
| Conformer, original | 354 MB | 524 MB | 0.04 s (0.04, 0.04, 0.04) * | 16 to 25% | 7.5 s * | 0.5 s * |
| Conformer, compressed | 143 MB | 314 MB | 0.02 s (0.02, 0.02, 0.02) * | 16% | 7.2 s * | 0.2 s * |
| Whisper small, compressed | 484 MB | 696 MB | 0.25 s (0.24, 0.25, 0.29) * | 42 to 58% | 10.3 s * | 3.3 s * |
<!-- /speed -->

\* Provisional: other programs were using <!-- =speed.load -->16 to 58%<!-- / --> of the processor, so an idle machine would be faster. The share is
written beside every pass in [`results/speed`](results/speed), and `python -m asrcheck.speed` measures again.

These times are for recordings without added noise. "First character" is time on the speaker's clock, not file
processing time: sound is handed over in 20 ms packets at the speed of speech. The streaming model works in steps of
320 ms and sees 390 ms of sound in each. At the median it waits <!-- =zipformer.wait -->0.6<!-- / --> s for sound (<!-- =zipformer.wait_range -->0.3 to 0.9<!-- / --> s for the middle 80% of the
recordings); computing adds a few hundredths of a second. A faster machine would not shorten the wait, because the
model needs that much sound before it can write. In strong noise the median wait is <!-- =wait.street_strong -->0.6<!-- / --> s in the street and <!-- =wait.metro_strong -->0.7<!-- / --> s on
the metro, and one recording in ten waits longer than <!-- =wait.street_strong.slow -->1.2<!-- / --> s and <!-- =wait.metro_strong.slow -->1.3<!-- / --> s. In strong metro noise it wrote something before
the reader had started in <!-- =wait.metro_strong.early -->3<!-- / --> of the 100 recordings.

The other models start only when the sentence has ended: the median sentence lasts <!-- =sentence.median -->7.0<!-- / --> s. Their figure assumes that
the device notices the end at once, which is the best case. Memory is what the running model adds, at its highest.

## "Please say it again"

A device should not act on a sentence it misheard. The rule: if the average probability of the characters the model
wrote is under a threshold, ask the person to say it again. "Badly recognised" means more than 30% of the characters
wrong. The threshold was chosen on 30 other recordings, in the same five conditions, so that at most 10% of the good
ones there are stopped. Then it was used unchanged on the 500 test recordings.

<!-- rule -->
| Model | Badly recognised, of 500 | Stopped | of these really bad | Good ones stopped by mistake | Bad ones caught (95% interval) |
|---|---|---|---|---|---|
| Streaming Zipformer, original | 84 | 87 | 61 (70%) | 26 of 416 (6%) | 73% (61 to 85) |
| Streaming Zipformer, compressed | 84 | 83 | 64 (77%) | 19 of 416 (5%) | 76% (65 to 87) |
| Conformer, original | 61 | 71 | 49 (69%) | 22 of 439 (5%) | 80% (70 to 90) |
| Conformer, compressed | 62 | 80 | 52 (65%) | 28 of 438 (6%) | 84% (75 to 93) |
| Whisper small, compressed | 97 | 111 | 81 (73%) | 30 of 403 (7%) | 84% (73 to 93) |
<!-- /rule -->

For the compressed streaming model the rule stops <!-- =rule.stopped -->83<!-- / --> recordings, <!-- =rule.stopped_bad -->64<!-- / --> of them really bad. It lets <!-- =rule.missed -->20<!-- / --> bad ones
through.

Is that better than something simpler? The loudness rule stops a recording when the voice does not stand far enough
above the background. Its threshold was chosen in the same way, but it stops fewer recordings. The last column therefore
lets it stop as many as the confidence rule does. "At random" is what stopping that many recordings blindly would catch.

<!-- rule-compare -->
| Bad ones caught by | Confidence rule | At random, as many stops | Loudness rule | At random, as many stops | Loudness, as many stops as the confidence rule |
|---|---|---|---|---|---|
| Streaming Zipformer, original | 73% (87 stops) | 17% | 18% (46 stops) | 9% | 44% (87 stops) |
| Streaming Zipformer, compressed | 76% (83 stops) | 17% | 17% (46 stops) | 9% | 44% (83 stops) |
| Conformer, original | 80% (71 stops) | 14% | 18% (46 stops) | 9% | 33% (71 stops) |
| Conformer, compressed | 84% (80 stops) | 16% | 15% (46 stops) | 9% | 32% (80 stops) |
| Whisper small, compressed | 84% (111 stops) | 22% | 21% (46 stops) | 9% | 55% (111 stops) |
<!-- /rule-compare -->

Confidence caught more than loudness for every model. For the compressed streaming model the gap is <!-- =rule.gap -->60<!-- / --> points with each
rule's own threshold (95% interval <!-- =rule.gap_interval -->45 to 72<!-- / -->) and <!-- =rule.equal_gap -->32<!-- / --> points when both stop <!-- =rule.stopped -->83<!-- / --> recordings (<!-- =rule.equal_gap_interval -->19 to 45<!-- / -->). The comparison with
equal numbers was added after scoring.

A stricter or looser meaning of "bad" changes little. The threshold is chosen again for each:

<!-- rule-limits -->
| Compressed streaming model | Badly recognised, of 500 | Bad ones caught | Good ones stopped by mistake |
|---|---|---|---|
| "Bad" means over 20% wrong | 147 | 77% | 8% |
| "Bad" means over 30% wrong | 84 | 76% | 5% |
| "Bad" means over 50% wrong | 24 | 83% | 7% |
<!-- /rule-limits -->

Most of the bad recordings come from strong noise, and so do the stops:

<!-- rule-by-condition -->
| Compressed streaming model | Badly recognised, of 100 | Stopped | Really bad | Stopped by mistake |
|---|---|---|---|---|
| No noise added | 1 | 0 | 0 | 0 |
| Street, mild | 5 | 2 | 1 | 1 |
| Street, strong | 38 | 39 | 31 | 8 |
| Metro, mild | 3 | 3 | 1 | 2 |
| Metro, strong | 37 | 39 | 31 | 8 |
<!-- /rule-by-condition -->

## Limits

- People read written sentences. Free talk, accents, children, and commands to a device are not covered.
- The noise is mixed in by computer. A person in a real street speaks louder, and the microphone of a phone filters the
  sound first. None of that is here.
- The noise levels count only the parts where a voice is heard. With the pauses averaged in, the voice would stand
  about <!-- =pauses.median -->3<!-- / --> dB lower at the median and up to <!-- =pauses.most -->5<!-- / --> dB lower.
- There is one noise recording of each kind. The intervals cover the choice of sentences and readers, not other
  streets, other trains or other microphones.
- <!-- =sentences.left_out -->50<!-- / --> of the <!-- =sentences.all -->349<!-- / --> test sentences in FLEURS were left out before drawing, because they hold a foreign name in brackets and
  the text does not say whether it was read aloud.
- FLEURS does not name its readers, so the same person may be in the threshold set and in the test set.
- 100 sentences are enough to see large differences. Where intervals overlap, do not read an order into them.
- The rule was tested on whether it stops the right recordings, not on whether the second try goes better.
- The timings come from one laptop processor (Intel Core i7-11370H), not from a phone or another small device.
- Years are compared digit by digit, so "公元 1100 年" read as 一千一百年 counts as errors, for every model alike.

## Run it again

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # .venv/bin/python on Linux and macOS
.venv/Scripts/python scripts/run_all.py --score             # only the scores, from the saved outputs: a minute
.venv/Scripts/python scripts/run_all.py                     # everything: download, listen again, compare, score
.venv/Scripts/python -m asrcheck.speed                      # only the timings, best on a quiet machine
.venv/Scripts/python -m pytest -q
.venv/Scripts/python tools/mutation_check.py                # breaks the code on purpose; every break must be caught
```

What every model wrote is saved in this repository, so the scores need no speech model and no download. The full run
lets the models listen again, writes the new texts to `work/fresh` and counts how many equal the saved ones
([`results/rerun.json`](results/rerun.json)). A first check of this kind, on the same laptop, gave the same text for
<!-- =rerun.zipformer-int8 -->100 of 100<!-- / --> recordings with the compressed Zipformer and <!-- =rerun.conformer-int8 -->142 of 142<!-- / --> with the compressed Conformer. The other versions were
not repeated here. Whisper's second tries use chance, so some of its texts may differ. For a check of some minutes, run
`python -m asrcheck.recognise --out work/fresh --clips 20 zipformer-int8` and then `python -m asrcheck.compare work/fresh`.

Recognising 130 recordings in five conditions with five versions took <!-- =run.minutes -->146<!-- / --> minutes of processing on a laptop that was
busy with other work; the extra Whisper run took <!-- =run.extra -->46<!-- / --> more. The downloads are about <!-- =download.gb -->2.5<!-- / --> GB. Every file is checked against
a hash, except Whisper, which is fixed by its version number on Hugging Face. [ffmpeg](https://ffmpeg.org) is needed only to make the
sound files of the page again; without it the saved ones stay.

| Where | What |
|---|---|
| [`docs/design.md`](docs/design.md) | questions, rules and limits, committed before scoring; later changes in section 10 |
| [`results/outputs`](results/outputs) | what every model wrote for every recording |
| [`results/ten_pairs.md`](results/ten_pairs.md) | ten sentences before and after the text rules |
| [`results/summary.json`](results/summary.json) | every measured number on this page |

## Sources and licences

- Recordings and sentences: Google FLEURS, Mandarin (Conneau et al., 2022), <https://huggingface.co/datasets/google/fleurs>, CC BY 4.0.
  The reference sentences in `results/clips.json`, `results/ten_pairs.md` and `docs/data.js` come from FLEURS and stay under
  CC BY 4.0. They are unchanged; beside them, the last two files also show the form used for comparing.
- Noise: DEMAND, `STRAFFIC` and `TMETRO` (Thiemann, Ito and Vincent, 2013), <https://zenodo.org/records/1227121>, CC BY 4.0.
- The sound files in `docs/audio` are made from these two: noise mixed in by computer, stored as MP3. They are
  passed on under CC BY 4.0; see [`docs/audio/ATTRIBUTION.md`](docs/audio/ATTRIBUTION.md).
- Models, not included here: [streaming Zipformer](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20)
  and [Conformer](https://huggingface.co/csukuangfj/sherpa-onnx-conformer-zh-stateless2-2023-05-23), Apache 2.0, run with
  sherpa-onnx; [Whisper small](https://huggingface.co/Systran/faster-whisper-small), MIT, run with faster-whisper.
- The [MIT licence](LICENSE), Wenjie Luo, covers only the code and the text written for this project. Written with the help
  of an AI assistant.

## 中文摘要

这个项目在笔记本电脑的处理器上比较三种普通话语音识别模型，其中两种各跑原版和压缩版；录音是公开数据 FLEURS 里的 100 条真人朗读，再用电脑混入街道和地铁噪声，不等于在真实街上说话。
压缩后的流式模型在不加噪声时错字率 <!-- =zipformer-int8.quiet -->6.6%<!-- / -->，街道强噪声下 <!-- =zipformer-int8.street_strong -->25.7%<!-- / -->；不加噪声时，开口后约 <!-- =zipformer-int8.first -->0.6<!-- / --> 秒出第一个字。
压缩版 Conformer 文件更小、计算更少，五种条件里有四种错得更少，但要等整句说完才出字；三种模型的训练数据和年份不同，不能据此说哪种结构更好。
压缩把流式模型从 <!-- =zipformer-fp32.mb -->357<!-- / --> MB 减到 <!-- =zipformer-int8.mb -->199<!-- / --> MB，错字率测不出差别；Conformer 从 <!-- =conformer-fp32.mb -->354<!-- / --> MB 减到 <!-- =conformer-int8.mb -->143<!-- / --> MB，错字率多 <!-- =conformer.added -->0.4<!-- / --> 个百分点。
「听不准就请用户重说」的规则拦下了 <!-- =rule.bad -->84<!-- / --> 条严重听错里的 <!-- =rule.stopped_bad -->64<!-- / --> 条，误拦 <!-- =rule.good -->416<!-- / --> 条正常录音里的 <!-- =rule.stopped_good -->19<!-- / --> 条；拦同样多条时，只看响度的规则能拦下 <!-- =rule.equal_loudness -->44%<!-- / -->。

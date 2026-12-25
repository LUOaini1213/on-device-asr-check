# On-device Mandarin speech recognition in street and metro noise

This project tests five versions of speech recognition models that run on the device itself, on 100 real recordings
of people reading Mandarin sentences, alone and with street or metro noise added. The compressed streaming model got
<!-- =zipformer-int8.quiet -->6.6%<!-- / --> of the characters wrong without added noise and <!-- =zipformer-int8.street_strong -->25.7%<!-- / --> in strong street noise, and it showed its first
character about <!-- =zipformer-int8.first -->0.6<!-- / --> seconds after the voice started. The noise was added by calculation to read sentences, so this is
not a test of people talking in a real street.

- **Mild noise costs little, strong noise costs a lot.** With the voice 5 dB above the noise, errors rise by a few
  points. With the noise 5 dB above the voice, a fifth to a third of the characters are wrong.
- **Compression cost next to nothing here.** Storing most weights as 8-bit numbers cuts the streaming model from <!-- =zipformer-fp32.mb -->357<!-- / --> to
  <!-- =zipformer-int8.mb -->199<!-- / --> MB; its error rate moves by <!-- =zipformer.added -->0.0<!-- / --> points (95% interval <!-- =zipformer.added_interval -->-0.4 to 0.3<!-- / -->), which is no measurable difference.
  The Conformer goes from <!-- =conformer-fp32.mb -->354<!-- / --> to <!-- =conformer-int8.mb -->143<!-- / --> MB for <!-- =conformer.added -->0.4<!-- / --> points more errors (<!-- =conformer.added_interval -->0.1 to 0.6<!-- / -->).
- **The model knows quite well when it has misheard.** A rule that asks the person to say it again when confidence is
  low caught <!-- =rule.stopped_bad -->64<!-- / --> of <!-- =rule.bad -->84<!-- / --> badly recognised recordings (<!-- =rule.caught -->76%<!-- / -->) and stopped <!-- =rule.stopped_good -->19<!-- / --> of <!-- =rule.good -->416<!-- / --> good ones by mistake. A rule that only
  looks at loudness caught <!-- =rule.loudness_caught -->17%<!-- / -->.

![Share of wrong characters without noise, with mild and with strong noise](docs/noise.svg)

A page where you can listen to the recordings and read what each model wrote is in [`docs/index.html`](docs/index.html).

## What was compared

| | Streaming Zipformer | Conformer | Whisper small |
|---|---|---|---|
| Writes | while the person talks | after the sentence ends | after the sentence ends |
| Way of writing | RNN-T | RNN-T | attention encoder-decoder |
| Trained on | an unnamed internal set, Chinese and English | WenetSpeech, about 10,000 hours, Chinese only | 99 languages |
| Published | early 2023 | 2022, converted in 2023 | 2022 |

RNN-T (recurrent neural network transducer) is a kind of model that can write a character as soon as it has
heard enough. "Compressed" means that most of the big weight tables are stored as 8-bit numbers (INT8) and not
as 32-bit numbers. All five versions ran on a laptop processor, without a graphics card.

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
| Whisper small, compressed | 8.2% (6.8 to 9.7) | 11.4% (9.4 to 13.6) | 31.1% (27.1 to 35.4) | 11.7% (10.0 to 13.7) | 33.6% (27.6 to 41.5) |
| Whisper small as first planned, without second tries | 15.6% (7.6 to 30.9) | 12.9% (10.8 to 15.0) | 39.4% (30.4 to 54.4) | 13.2% (11.1 to 15.5) | 54.3% (37.5 to 74.6) |
<!-- /errors -->

"Mild" is speech 5 dB louder than the noise, "strong" is noise 5 dB louder than the speech, over all frequencies.
Street and metro noise are mostly low rumble. Between 300 and 3400 Hz, where most of a word is, the voice stands at
<!-- =band.street_mild -->+16<!-- / --> and <!-- =band.street_strong -->+6<!-- / --> dB in the street and <!-- =band.metro_mild -->+12<!-- / --> and <!-- =band.metro_strong -->+2<!-- / --> dB on the metro, so the test is less hard than the names say.

- **Extra words.** In strong metro noise the compressed Conformer wrote <!-- =extra.conformer-int8.metro_strong -->166<!-- / --> extra characters before the first or
  after the last correct one, Whisper <!-- =extra.whisper-small-int8.metro_strong -->66<!-- / --> and the streaming model <!-- =extra.zipformer-int8.metro_strong -->2<!-- / -->. They look like noise turned into words
  while the reader was silent. This was noticed after scoring and not tested further. Cutting the silence away first
  would probably help.
- **Which file made fewer errors?** The compressed Conformer made fewer than the compressed streaming model without
  noise (<!-- =streaming_minus_conformer.quiet -->1.0 points, 0.1 to 1.8<!-- / -->) and in the street (strong: <!-- =streaming_minus_conformer.street_strong -->6.2 points, 4.2 to 8.4<!-- / -->). On the metro the
  difference may be chance (strong: <!-- =streaming_minus_conformer.metro_strong -->3.0 points, -0.1 to 6.1<!-- / -->). Whisper small made the most errors in every condition.
- **Do the text rules decide the order?** No. <!-- =digits -->21<!-- / --> of the 100 sentences contain digits or Latin letters. Without them all
  rates are lower, and the order of the three compressed models stays the same in all five conditions.
- **Whisper and its second tries.** Whisper sometimes gets stuck and writes the same words again and again. Its
  library notices that and tries again. The first plan switched this off, to give all models the same search effort,
  and one stuck sentence then added 7 points without any added noise. The last row shows that run; the main row uses
  the library's defaults ([`docs/design.md`](docs/design.md), section 10).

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
8-bit. The convolution weights stay in 32 bits: 132 of the 182 MB in the compressed Zipformer encoder, and 60 of the
127 MB in the Conformer encoder. Whisper has no row here: its public file is stored in 16-bit numbers (<!-- =whisper-small-int8.mb -->484<!-- / --> MB) and is
turned into 8-bit numbers when it is loaded, and no 32-bit version was run.

## Speed and the first character

<!-- speed -->
| Model | Files | Added memory | Time for one second of audio (three passes) | Processor used by other programs | First character after the voice starts | Text complete after the voice ends |
|---|---|---|---|---|---|---|
| Streaming Zipformer, original | 357 MB | 447 MB | 0.08 s (0.08, 0.08, 0.08) * | 17 to 28% | 0.6 s * | 0.2 s * |
| Streaming Zipformer, compressed | 199 MB | 277 MB | 0.05 s (0.05, 0.05, 0.06) * | 17 to 19% | 0.6 s * | 0.2 s * |
| Conformer, original | 354 MB | 524 MB | 0.04 s (0.04, 0.04, 0.04) * | 16 to 25% | 7.5 s * | 0.5 s * |
| Conformer, compressed | 143 MB | 314 MB | 0.02 s (0.02, 0.02, 0.02) * | 16 to 16% | 7.2 s * | 0.2 s * |
| Whisper small, compressed | 484 MB | 696 MB | 0.25 s (0.24, 0.25, 0.29) * | 42 to 58% | 10.3 s * | 3.3 s * |
<!-- /speed -->

\* Provisional: other programs were using <!-- =speed.load -->16 to 58%<!-- / --> of the processor, so an idle machine would be faster. The share is
written beside every pass in [`results/speed`](results/speed), and `python -m asrcheck.speed` measures again.

"First character" is time on the speaker's clock, not file processing time. Sound is handed over in 20 ms packets at
the speed of speech. The streaming model works in steps of 320 ms and sees 390 ms of sound in each. At the median it
waits <!-- =zipformer.wait -->0.6<!-- / --> s for sound (<!-- =zipformer.wait_range -->0.3 to 0.9<!-- / --> s for the middle 80% of the recordings); computing adds a few hundredths of a second.
This wait comes from the model's chunk settings and does not depend on how busy the machine was. The other models start only when the sentence has ended: the
median sentence lasts <!-- =sentence.median -->7.0<!-- / --> s. Their figure assumes that the device notices the end at once, which is the best case.
Memory is what the running model adds, at its highest.

## "Please say it again"

A device should not act on a sentence it misheard. The rule: if the average probability of the characters the model
wrote is under a threshold, ask the person to say it again. "Badly recognised" means more than 30% of the characters
wrong. The threshold was chosen on 30 other recordings, in the same five conditions, so that at most 10% of the good
ones there are stopped. Then it was used unchanged on the 500 test recordings.

<!-- rule -->
| Model | Badly recognised, of 500 | Stopped | of these really bad | Good ones stopped by mistake | Bad ones caught (95% interval) | Caught by loudness alone | Caught by chance |
|---|---|---|---|---|---|---|---|
| Streaming Zipformer, original | 84 | 87 | 61 (70%) | 26 of 416 (6%) | 73% (61 to 85) | 18%, with 7% of good ones stopped | 17% |
| Streaming Zipformer, compressed | 84 | 83 | 64 (77%) | 19 of 416 (5%) | 76% (65 to 87) | 17%, with 8% of good ones stopped | 17% |
| Conformer, original | 61 | 71 | 49 (69%) | 22 of 439 (5%) | 80% (70 to 90) | 18%, with 8% of good ones stopped | 14% |
| Conformer, compressed | 62 | 80 | 52 (65%) | 28 of 438 (6%) | 84% (75 to 93) | 15%, with 8% of good ones stopped | 16% |
| Whisper small, compressed | 97 | 111 | 81 (73%) | 30 of 403 (7%) | 84% (73 to 93) | 21%, with 6% of good ones stopped | 22% |
<!-- /rule -->

For the compressed streaming model the rule stops <!-- =rule.stopped -->83<!-- / --> recordings, <!-- =rule.stopped_bad -->64<!-- / --> of them really bad. It lets <!-- =rule.missed -->20<!-- / --> bad ones
through. It catches <!-- =rule.gap -->60<!-- / --> points more than the loudness rule (95% interval <!-- =rule.gap_interval -->45 to 72<!-- / -->). "By chance" is what stopping the same
number of recordings at random would catch. Loudness is not useless: a bad recording ranks below a good one
<!-- =rule.loudness_rank -->79%<!-- / --> of the time, against <!-- =rule.rank -->95%<!-- / --> for confidence. But a threshold that spares the good ones leaves little of it.

With a stricter or looser meaning of "bad", for the same model: over 20% wrong, the rule catches <!-- =limit0.2.caught -->77%<!-- / --> of <!-- =limit0.2.bad -->147<!-- / --> and stops
<!-- =limit0.2.false -->8%<!-- / --> of the good ones; over 50% wrong, <!-- =limit0.5.caught -->83%<!-- / --> of <!-- =limit0.5.bad -->24<!-- / --> and <!-- =limit0.5.false -->7%<!-- / -->.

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
- The noise is added by calculation. A person in a real street speaks louder, and the microphone of a phone filters the
  sound first. None of that is here.
- There is one noise recording of each kind. The intervals cover the choice of sentences and readers, not other
  streets, other trains or other microphones.
- FLEURS does not name its readers, so the same person may be in the threshold set and in the test set.
- 100 sentences are enough to see large differences. Where intervals overlap, do not read an order into them.
- The rule was tested on whether it stops the right recordings, not on whether the second try goes better.
- The timings come from one laptop processor (Intel Core i7-11370H), not from a phone or another small device.
- Years are compared digit by digit, so "公元 1100 年" read as 一千一百年 counts as errors, for every model alike.

## Run it again

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # .venv/bin/python on Linux and macOS
.venv/Scripts/python scripts/run_all.py                     # everything, from download to this page
.venv/Scripts/python scripts/run_all.py --score             # only the scores, from the saved outputs
.venv/Scripts/python -m asrcheck.speed                      # only the timings, best on a quiet machine
.venv/Scripts/python -m pytest -q
.venv/Scripts/python tools/mutation_check.py                # breaks the code on purpose; every break must be caught
```

Recognising 130 recordings in five conditions with five versions took <!-- =run.minutes -->146<!-- / --> minutes of processing on a laptop that was
busy with other work; the extra Whisper run took <!-- =run.extra -->46<!-- / --> more. The downloads are about 2 GB, each checked against a hash.
No speech model is needed to score the saved outputs again.

| Where | What |
|---|---|
| [`docs/design.md`](docs/design.md) | questions, rules and limits, committed before scoring |
| [`results/outputs`](results/outputs) | what every model wrote for every recording |
| [`results/ten_pairs.md`](results/ten_pairs.md) | ten sentences before and after the text rules |
| [`results/summary.json`](results/summary.json) | every number on this page |

## Sources and licences

- Recordings: Google FLEURS, Mandarin (Conneau et al., 2022), <https://huggingface.co/datasets/google/fleurs>, CC BY 4.0.
- Noise: DEMAND, `STRAFFIC` and `TMETRO` (Thiemann, Ito and Vincent, 2013), <https://zenodo.org/records/1227121>, CC BY 4.0.
- The sound files in `docs/audio` are made from these two: noise added by calculation, stored as MP3. They are
  passed on under CC BY 4.0; see [`docs/audio/ATTRIBUTION.md`](docs/audio/ATTRIBUTION.md).
- Models, not included here: [streaming Zipformer](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20)
  and [Conformer](https://huggingface.co/csukuangfj/sherpa-onnx-conformer-zh-stateless2-2023-05-23), Apache 2.0, run with
  sherpa-onnx; [Whisper small](https://huggingface.co/Systran/faster-whisper-small), MIT, run with faster-whisper.
- Code: MIT, Wenjie Luo. Written with the help of an AI assistant.

## 中文摘要

这个项目在笔记本电脑的处理器上比较三种普通话语音识别模型，其中两种各跑原版和压缩版，录音是 100 条真人朗读，另加街道和地铁噪声。
压缩后的流式模型在不加噪声时错字率 <!-- =zipformer-int8.quiet -->6.6%<!-- / -->，街道强噪声下 <!-- =zipformer-int8.street_strong -->25.7%<!-- / -->；开口后约 <!-- =zipformer-int8.first -->0.6<!-- / --> 秒出第一个字。
压缩把流式模型从 <!-- =zipformer-fp32.mb -->357<!-- / --> MB 减到 <!-- =zipformer-int8.mb -->199<!-- / --> MB，错字率测不出差别；Conformer 从 <!-- =conformer-fp32.mb -->354<!-- / --> MB 减到 <!-- =conformer-int8.mb -->143<!-- / --> MB，错字率多 <!-- =conformer.added -->0.4<!-- / --> 个百分点。
「听不准就请用户重说」的规则拦下了 <!-- =rule.bad -->84<!-- / --> 条严重听错里的 <!-- =rule.stopped_bad -->64<!-- / --> 条，误拦 <!-- =rule.good -->416<!-- / --> 条正常录音里的 <!-- =rule.stopped_good -->19<!-- / --> 条。
噪声是用计算叠加上去的，录音是朗读，不等于在真实街上说话的效果；三种模型的训练数据和年份不同，不能据此说哪种结构更好。

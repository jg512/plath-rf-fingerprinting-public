# What didn't work

[← Back to the README](../README.md) · Previous: [Limits](limits.md) · Next: [Declarations](declarations.md)

The traps we walked into, and the ideas that looked good on the training data and failed. Most of them have the same
shape: **a feature that separates the radios perfectly inside the training session, because it measures the
receiver or the session, and each radio happened to be recorded in its own few minutes.**

Terms: *held-out run* means fitted on three of the four training runs and tested on the fourth, with both
receivers. *Across receivers* means fitted on one receiver and tested on the other, on a run that was held out as
well.

## The absolute carrier offset

**The idea.** Each radio has its own crystal error, so its carrier offset should identify it. It is the first thing
anyone sees in the data.

**What happened.** The offset a receiver measures contains the receiver's own error, which changes with the session
and drifts within it, and it scales with the carrier frequency. Our early version centred the offsets on the median
of each receiver and band. At the new site that put **every HackRF segment on the same radio**.

**How well it hides.** On the training session it helps:

| Model | Held-out run, without / with the offset | Across receivers, without / with |
|---|---|---|
| Rule engine (accuracy) | 0.962 / 0.918 | |
| Small network on hand-made features | 0.900 / 0.931 | 0.774 / 0.720 |
| CNN on raw I/Q, one fold | 0.714 / 0.794 | |

The learned models gain 3 to 8 points inside the session from a feature that is worth nothing, or less, outside
it. Only the rule engine was hurt even inside the session.

**What replaced it.** The offset relative to an anchor radio on the same receiver in the same session
([Domain knowledge](domain-knowledge.md#4-why-relative-ppm-to-an-anchor-radio-is-rigid-within-a-session)).

## The HackRF line at 68.58 kHz

**The idea.** On the HackRF at 446 MHz, D02's real line near 3976 Hz is buried in the receiver's noise. But the I/Q
spectrum of D02's recordings shows a clear line 68.58 kHz from the carrier (27 dB), and it gave D02 a marker on the
HackRF too. In training it worked on every run.

**What it really is.** A fixed line of the HackRF itself, at one fixed frequency in the raw capture. After the
channel is centred on the transmitter's carrier, the line appears at "fixed frequency minus carrier". So its position
is the radio's carrier offset in disguise: 68542 to 68579 Hz for D02, 68823 to 68872 Hz for D03, 68420 to 68445 Hz
for D05. Its strength follows the offset as well, and it only shows up when the offset falls into a certain window.

**What happened.** In the later session at the same site, the line marked **55 HackRF segments as D02**. The real
line, which the HackRF could see in that session, was present in 5 of them. The Pluto found 6 D02 segments.

**The cost of dropping it.** On the labelled data the score falls from 0.967 to 0.907, all of it D02 on the HackRF.
We dropped it anyway: a marker that follows the receiver's LO will misfire again. The code still measures it,
because the library takes each radio's marker class from its training segments, and for D02 on the HackRF that class
comes from this line. The decision rules on test data ignore it (`hk446_am68k=False` in `markers.markers_v5`).

## Wander filtered window by window

**The idea.** D01 and D04 are the same model with the same settings. Their carriers wander by different amounts.
The first version took the spread of the residual of the 0.5 s carrier tracks.

**What happened.** Inside one receiver it worked (0.83 to 1.00 per run on the HackRF). Across receivers D01 was
right **11 % of the time**.

**Why.** Each 0.5 s window was low-pass filtered on its own. A filter needs time to settle, so every window starts
and ends with a transient. Those transients repeat every half second and land in the 1 to 20 Hz band, which is
exactly where the wander lives. On the HackRF the 8 to 20 Hz band read 1.4 to 3.3 Hz this way. On a continuous
track it reads 0.12 to 0.26 Hz. The feature was mostly measuring filter edges plus receiver noise.

**What replaced it.** One continuous track over the whole 5 s, quadratic detrend, residual rms in three bands
(`carrier.track100`, `carrier.wander`). Across receivers: 0.93 and 0.97. Same physics, repaired measurement.

## Neural networks learned the receiver

We trained small networks on four views of the signal, on CPU, about 2.5 hours in total. Segment level, same
segments as the rule-based numbers.

| Model | Held-out run | Across receivers | AUROC, one radio held out |
|---|---|---|---|
| CNN on full-rate FM and envelope spectra | **0.927** | **0.277** (chance 0.20) | 0.75 to 0.79 |
| Same, with the median spectrum of each domain removed | 0.845 | 0.657 | 0.593 |
| CNN on spectra limited to below 4 kHz | 0.725 | 0.602 | 0.587 |
| 1-D CNN on raw I/Q, heavy receiver augmentation | 0.715 | 0.656 | 0.659 |
| Two-layer network on hand-made tone and drift features | 0.900 | 0.774 | 0.784 |
| Logistic regression on the same hand-made features | 0.843 | 0.72 to 0.75 | 0.78 to 0.89 |

What this shows:

* **The best-looking model is the worst one.** The spectrum CNN beats everything on a held-out run and is at chance
  on the other receiver. The wideband spectra carry the receiver's noise floor, its ADC and its front end more than
  the transmitter.
* **Taking the receiver out takes the signal out.** Limiting the input to the band both receivers carry, or
  augmenting heavily, brings the two columns together by lowering the first one.
* **Same-setting radios are confused with full confidence.** A held-out D04 is mapped onto D01 (AUROC 0.25). D05 is
  rejected easily, but only through its deviation setting.
* **Half a second holds no drift.** The window views cannot see the one hardware behaviour that takes seconds.
* **The only gain** was the small network on hand-made features: 5 points across receivers over logistic
  regression, with an unchanged open-set score.

Four independent emissions per radio are too few to learn hardware from waveforms. Published work on much larger
sets reports the same pattern when the day or the receiver changes ([References](references.md#related-work)).

## More receiver artefacts that looked like radios

| What | How good it looked | What it is |
|---|---|---|
| HackRF comb near 13.04 kHz and its multiples | held-out run 0.91; D01 vs D04 0.81 | made inside the HackRF. Across receivers 0.21. The fundamental wanders by 80 Hz within a run and moved to 10.6 to 11.8 kHz in the later session |
| Comb with 244 Hz spacing | present for three radios, absent for two | 244.14 Hz is 2 MS/s divided by 8192: receiver buffering |
| Pluto idle noise floors at 149 MHz | split D01 from D04 at 0.95 at 446 MHz | a Pluto spur near 149.107 MHz lands at 6.2 to 6.8 kHz after demodulation, 11 dB up, and its position encodes the carrier offset. Floors also vary by 7 dB within one radio |
| Phase-noise floor above 3 kHz on the HackRF | | the HackRF's own LO noise, about 20 dB above every radio. The two receivers' recordings of one emission share nothing above 3.6 kHz |
| Idle noise in the audio band ("D05 always has a noisy microphone") | | acoustic. The two receivers disagree by 10 to 18 dB |

## A line threshold in dB

**The idea.** D02's line is 25 to 44 dB above the local floor. Any segment with a peak of more than 12 dB there is
D02.

**What happened.** At 149 MHz the Pluto is quiet enough to show a faint trace near the same frequency on other
radios: 0.3 to 0.7 Hz of deviation, 15 to 27 dB above a very low floor. Thirteen to sixteen segments were called
D02 on the strength of that trace.

**What replaced it.** The line's FM deviation in Hz, with a bound on the local noise
(`lines.line_markers`). D02's line is about 4 Hz. Its weakest reading in training is 1.1 Hz.

## "No line means not D02"

**The idea.** D02 always has its line.

**What happened.** It has it for 20 s. Later segments of a long transmission have none, and they sit exactly at
D02's offset. An early reading even had the timer wrong ("off in the first 5 s") because a 5 s FFT smears the
switch-on.

**What replaced it.** Lineless segments next to a group of line segments are adopted as D02 tails, up to the number
the timer can explain, and never if they contain a key-up
([How it works](how-it-works.md#52-adopting-lineless-tails-of-d02-ruleschain_adopt)).

## Slots as tight as the training session shows them

**The idea.** D03 sits at +0.72 ppm with a spread of 0.01. Use ±0.05 ppm.

**What happened.** At the new site the candidates sat 0.33 to 0.49 ppm from their training places. Crystals move
with a new day, a power cycle and a band change.

**What replaced it.** ±0.6 ppm from physics and outside data, and the rule that only one group per session may
claim a slot. That rule gives back, inside a session, the resolution the wide tolerance gives away.

## Noise floors as identity

On the Pluto in the training session, the FM noise floor of each radio between 4 and 20 kHz is a stable signature,
and it splits D01 from D04 almost perfectly. It does not travel: floors follow the signal-to-noise ratio and the
session. In the external data, units recorded on the same day could not be told apart by their floors at all, and
units from different days separated perfectly, which means the floor marks the day. A 0.5 dB difference that we once
read as "another radio" is far inside the spread of one unit. The final rules use floors on the Pluto at 446 MHz
only, and only to withdraw a call on a gross mismatch.

## Settings as identity

Everything about the CTCSS tone was tried as a unit trait: its exact frequency, its harmonics, its phase jitter, its
phase against the envelope. D01 and D04 are identical in all of them (114.810 against 114.809 Hz). The tone comes
out of a digital synthesiser. The same holds for the key-up sequence and the tail of the transmission.

## Shorter entries

| Idea | Result | Verdict |
|---|---|---|
| Allan and Hadamard deviation of the carrier track | held-out run 0.53 to 0.60, across receivers 0.30 | the curve mostly shows the receiver; the HackRF is 10 times noisier |
| Limiter shape, clipping asymmetry, bicoherence of the audio | held-out run 0.29 | nothing |
| Phase noise minus amplitude noise, to cancel additive receiver noise | every radio lands at the same level on the HackRF | the HackRF floor is LO noise, not additive |
| Complexity measures (entropies, fractal dimension) | held-out run 0.71 to 0.81, across receivers 0.24 to 0.33 | re-encode the spectrum and the receiver floor |
| One covariance for all radios (LDA, Mahalanobis distance) | held-out run 0.84 | rejects nearly all of the test |
| D02's bump at 3.3 kHz | 24 of 24 training segments, no other radio | gone at 149 MHz |
| The sub-audio comb as a trait of D03 | | below 10 dB in every training transmission; its fundamental drifts from 70.05 to 72.93 Hz |
| Key-up shape | held-out run 0.75 to 0.80 on 20 key-ups | changes with the band, shared by D01 and D04, unusable on the Pluto |
| Drift slope alone | 0.45 to 0.92 depending on the run | follows the warm-up state, not the unit |
| A learned calibration of the old hand-set scores | | replaced by the evidence model |

## Evaluation traps

* **The same emission on both sides.** Our first cross-receiver numbers fitted on one receiver and tested on the
  other with the same transmissions. Speech, drift and offset are then identical on both sides, and the numbers were
  far too good. Every cross-receiver number on these pages holds out the run as well.
* **Holding out a radio that owns its marker.** If D05 is held out, its tone class has no owner and everything in it
  is rejected by construction. Reported as an average over five radios, that looks like strong open-set performance.
  The cases that test anything are D01 and D04.
* **Thresholds chosen on the folds they are reported on.** True of most numbers here. Said in
  [Limits](limits.md#what-the-labelled-data-cannot-validate).
* **A good score on the training session after a change that should cost something.** The final rules score lower on
  the labelled data than their predecessor and far higher on the test. With one session, the labelled score is a
  check for bugs, not a way to rank methods.

## Clustering attempts

More than thirty ways to group the unknown segments were tried after the final upload: density-based clustering,
mixture models, spectral clustering, graph methods, consensus over many clusterings. None was uploaded. The
labelled data could not tell them apart, several relied on linking consecutive test segments by carrier continuity,
which we did not want to extend beyond the one place where it is declared, and the ones that linked clusters across
the two sites did so with knowledge of the leaderboard score. The default method in this repository is the one that
was scored. See [Limits](limits.md#grouping-unseen-radios).

Next: [Declarations](declarations.md).

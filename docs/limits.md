# Known limits

[← Back to the README](../README.md) · Previous: [Results](results.md) · Next: [What didn't work](what-didnt-work.md)

What this does not do, or does not do well. Please read this before relying on the numbers.

**Not proven**

* **Five radios, one training session.** Everything known about the radios comes from about 20 minutes of labelled
  signal and about four independent emissions per radio. Nothing here says how the method behaves with fifty radios,
  other models or other chip families.
* **One scored draw.** The 0.988 is the public half of one test set. The final ranking used a hidden half that we
  have not seen scored. Five blocks of test segments carry most of the risk; see
  [Where the test result could be wrong](#where-the-test-result-could-be-wrong).
* **No labelled recording from a changed condition.** The new site, the new day and the 149 MHz band exist only in
  the unlabelled test. No rule for them could be validated before upload. The leaderboard was the only check.
* **Rules were written with the unlabelled test statistics in view.** That is allowed, and declared, but it means
  the rules fit this test set better than they would fit the next one. See [Declarations](declarations.md).
* **The packaged code was not rerun on the challenge data.** This repository holds the submission code moved into
  a package, with function bodies unchanged. Before the move, the stage that reads test segments was reproduced on
  all 419 segments, the later stages reproduced the submitted CSV from the original intermediate files, and the
  window features were checked bit for bit on a subset of 480 windows only. The whole pipeline was never run from
  raw data in one go on the full set. After the move it ran on synthetic data only, because the recordings cannot
  be shipped with the code.

**Measuring**

* **Needs about 2 s of carrier and about 15 dB.** With less, only the offset slot can be trusted. Details below.
* **No channel filter.** Demodulation runs on the full 200 kHz. A ±10 kHz filter in front would buy about 10 dB for
  everything except the line. It is not in the pipeline.
* **Fixed sample rate.** A few places assume 200 kS/s and a labelled set at 446.06875 MHz.
* **Batch only.** The anchor and the LO check need a whole batch of recordings from one receiver and band, with D02
  somewhere in it. There is no streaming mode. One 5 s segment took 2.2 s of CPU through all stages on one slow
  core.

**Deciding**

* **D03 has no private trait.** It is named by its position alone. Any unseen toneless radio that lands in D03's
  slot while D03 is silent is called D03.
* **The offset is an index, not an identity.** Close twins are normal among same-model radios (4 % of pairs within
  0.05 ppm in the external data). With thousands of radios the offset only narrows the search.
* **D02's line may be a setting.** If the 20 s timer is a display backlight that can be switched off in a menu,
  then a D02 without its line exists, and the pipeline calls it unknown.
* **The wander rule is from one session.** Whether D01 keeps wandering 2.5 times more than D04 on another day,
  temperature or battery state is untested.
* **Grouping unseen radios is weak** (adjusted Rand index 0.124).

## What the labelled data cannot validate

One session, one site, 446 MHz, five radios. These parts of the method have never been checked against a label:

* anything at 149 MHz or on a new day;
* a second toneless radio next to D02 (the labelled data has none);
* the sub-audio comb class (it does not occur in training);
* the ±0.6 ppm tolerance (a budget from outside data and firmware sources, not tuned);
* the tail cap of 0.5 (set from the line's timing: four blocks with the line, two without);
* whether D02's line is hardware;
* every hand-set part of the score on the test side (0.35 ppm retrace, count-excess weight 0.8, floors on p);
* the cluster signatures.

What could be checked was checked optimistically: thresholds were chosen on all four runs, not inside the folds, and
the score weights were picked on the cases they are reported on. Holding out D02, D03 or D05 as "unseen" is close to
trivial, because their marker class disappears with them. The case that really tests the open set is D01 or D04
held out. An early version scored 0.816 there and flagged only 23 % of the held-out radio's segments. The continuous
wander was built for exactly that case.

## Thresholds are sharp

A sweep of the thresholds on the test decisions (no labels, counting how many segments change) showed how little
room some of them have:

| Threshold | Change | Effect |
|---|---|---|
| D03 slot centre, 0.72 ppm | moved by 0.137 ppm (19 %) | 48 segments change label |
| Slot tolerance, 0.6 ppm | reduced by 17 % | D05 calls on the HackRF at 149 MHz start to flip (the furthest sits 0.502 ppm off) |
| Wander, 0.19 Hz | raised by 4 % | two segments flip: one chain pools to 0.197 Hz |

## How short and how weak a signal can be

From simulations on the labelled data ([Results](results.md#observation-time-and-signal-to-noise-ratio)):

| Evidence | Shortest recording | Lowest SNR over the full 200 kHz |
|---|---|---|
| Offset slot | 0.5 s | 0 dB |
| Drifting pair or stable three | 1 to 2 s | 10 dB |
| D01 or D04 by wander | 1 to 2 s | 15 dB |
| D02 by its line | 5 s to be sure (and only inside the timer's 20 s) | 20 dB |

Below 20 dB a missing line is not evidence against D02. The key-up window alone decides nothing. All of this is
white noise added to normalised recordings: no fading, no gain control, no interference.

## Known failure modes

From a simulation on the labelled data: one run as a pretend test, features of known radios changed to imitate an
unseen or reconfigured radio. It was run against an earlier rule set; the last column says where the final rules
stand.

| Situation | What happens | Status in the final rules |
|---|---|---|
| Unseen radio with the settings of D01 and D04, inside their offset range | was called one of the two almost always | partly fixed: rejected on the Pluto at 446 MHz by floors; the wander range rejects a held-out D01 at 14 % false alarms, within one session only. **Open** on the HackRF and at 149 MHz |
| Unseen radio with the 114.8 Hz tone and a different crystal | was called D01 or D04 on the HackRF | **fixed**: outside -4.5 to -0.9 ppm it is unknown |
| Unseen radio with the 123 Hz tone, any offset | was always called D05 | **fixed** outside D05's slot. **Open** inside the slot on the HackRF and at 149 MHz |
| A known radio reprogrammed to another known radio's tone | wrong 50 to 100 % of the time | **fixed**: unknown |
| Unseen toneless radio in D03's slot | D03 | **open**. One group per slot helps only if D03 transmits in the same session |
| Unseen toneless radio at D02's offset, no line | was called D02 at 446 MHz | reduced: the tail cap limits how many lineless segments D02 may claim, and adopted tails get a raised score |
| D02's line missing in a whole domain | no anchor; D02 and D03 all unknown | the 123 Hz class takes over as anchor. Never triggered on the test; its offsets were learned on the same runs |
| D02's demodulated audio replayed through another radio | D02: the line travels with the audio | **open**. A check of the carrier of line segments was tried and is unreliable where the receiver's LO moves |
| D02 programmed with a CTCSS tone | the tone class hides the line, the anchor is lost | **open** |
| D03 after a retrace of -0.3 ppm or more; receiver LO drifting 0.5 to 1 ppm | D03 lost, called unknown | fails safe, but costs every D03 segment |
| CTCSS switched off on a known radio | unknown | safe |

One sentence worth keeping from this: what rides on the audio (tone, D02's line, the comb) survives a replay through
another transmitter. What belongs to the carrier (offset, drift, wander) follows the hardware that transmits.

A related gap in the rules: on the Pluto training data the coherent line gate found the line in none of the four
blocks that contain a D02 key-up, although window-by-window readings show the line from 0.5 s on. The rules treat a
key-up segment without a line as "not D02". If the gate misses the line in such a segment, that segment of D02 is
called unknown.

## Where the test result could be wrong

Blocks of test segments whose label rests on an argument the labelled data cannot back, largest first:

| Block | Called | Windows | If wrong |
|---|---|---|---|
| About 100 toneless segments at 149 MHz, at D02's offset, without the line | unknown | about 1000 | they are D02 with its line off, and the new-site score drops sharply |
| The radio with the 123 Hz tone at 149 MHz | D05, on setting plus a slot 0.48 ppm off | 550 | it is a second radio with D05's setting |
| 50 toneless HackRF segments at 446 MHz near D02's offset | unknown | 500 | they are D02 with its line off |
| The radio with the sub-audio comb at 149 MHz | D03, on slot position | 430 | it is unseen. This call was partly informed by leaderboard feedback |
| A group of Pluto segments at 446 MHz, 1.03 ppm above D02 | unknown | 430 | it is D03 after a 0.3 ppm retrace |

A later check that counted key-ups per receiver suggests one more error: a group of 6 Pluto segments at 446 MHz that
the final rules call D03 is more likely an unseen radio. We could not confirm it.

## Grouping unseen radios

The default clusters are cut along one axis, the offset to the anchor. That fails in exactly the situation the test
contained: two toneless radios 0.05 to 0.06 ppm apart at each site, on a Pluto whose LO moved by 1 to 1.8 ppm in the
session. Things we learned while trying to do better:

* The labelled data cannot rank clustering methods. On simulated cases built from the five known radios, plain
  methods tie at 0.975 to 0.979, and none separates two lineless toneless radios 0.03 to 0.10 ppm apart.
* Scores on such simulations are inflated by D02's line: with the line removed, telling D02 from D03 falls to 0.21.
* Splitting one radio in two is what the adjusted Rand index punishes. Most of the zero scores in the simulations
  came from that.
* The methods that held up under a simulated LO drift were the ones that model the receiver's LO rate explicitly or
  use the key-up shape as a class. Neither is in this repository.
* Linking clusters across the two sites needs a prior on whether the same unseen radios were at both. We had none.

`--clusters` lets you plug in another method without touching the rest.

## How it would generalise with more data

The method is small because the data was. More data would change which parts are fixed by hand, not the structure
(measure the oscillator, anchor, group, decide).

| With more… | What changes |
|---|---|
| **sessions and days per radio** | The ±0.6 ppm budget becomes a measured distribution per radio: how far each crystal really moves overnight and after a power cycle. Slots turn into likelihoods. The wander threshold gets a spread across days instead of one number from one afternoon |
| **bands** | The per-band reference trim of each radio can be measured once and stored, so that a slot at 149 MHz is as tight as one at 446 MHz |
| **emissions per radio** | A small learned model on the trait vector (relative ppm, drift, wander in three bands, line frequency and deviation) becomes reasonable. A two-layer network on our hand-made features already gained 5 points across receivers over logistic regression. With 4 emissions per radio it could not go further |
| **receivers** | The receiver's share of each feature can be estimated and removed, from many receivers hearing the same emission. Floors and other level features could come back as evidence |
| **units of the same model** | The spread of each trait inside a model becomes known: how often two units share an offset within 0.05 ppm, how much wander varies between units, whether a line like D02's is a model trait or a unit trait. That is what a claim of "this unit, not its sibling" needs |
| **known radios in the library** | The offset becomes an index. Our estimate is that at 5,000 radios it narrows the search to about 100 candidates. A second and third trait (wander, private lines, key-up shape on a receiver that records it cleanly) have to finish the job, and the score has to combine them |
| **a receiver with a disciplined reference** | No anchor radio is needed. Absolute ppm becomes usable, and a recording with a single unknown radio in it can be placed |

Two parts need no change at all, because they never used labels: the anchor per receiver and band, and the grouping
of segments into emitters. A new radio can be enrolled from one 5 s recording today, with the limits shown in
[Results](results.md#enrolling-a-new-radio-from-one-recording).

What more data would **not** do is make an end-to-end network on raw I/Q safe. Recordings from the same two
receivers teach a network those two receivers. The paired recordings in this dataset showed how strong that pull is.

## Test data that was looked at

Every rule for the changed conditions was written after looking at statistics of the unlabelled test recordings, and
one label choice leaned on leaderboard feedback. [Declarations](declarations.md) lists each place.

Next: [What didn't work](what-didnt-work.md).

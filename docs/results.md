# Results

[← Back to the README](../README.md) · Previous: [Domain knowledge](domain-knowledge.md) · Next: [Limits](limits.md)

Three kinds of numbers are on this page, and they are not worth the same:

* **Leaderboard numbers** were computed by the organisers on the public half of the test set. We never saw a test
  label. These are the only numbers on changed conditions.
* **Numbers on the labelled data** come from our own hold-out protocols on the training session. They say nothing
  about a new site, and the thresholds were chosen on the same four runs.
* **Stress tests** (shorter recordings, added noise, enrolment) are simulations on the labelled data.

Every table says which kind it is. The harnesses that produced the second and third kind were written during the
challenge week and are not part of this repository yet; the pipeline itself is.

## Public leaderboard, final submission

Scored per window on the public half of the test set.

| Metric | All | Same site, later (446 MHz) | New site, day and frequency (149.1 MHz) |
|---|---|---|---|
| **Open-set macro-F1** (the ranking metric) | **0.9881** | 1.000 | 0.976 |
| Accuracy on known radios | 0.973 | | 0.966 |
| Unseen radios flagged `unknown` | 0.991 | | |
| Known radios wrongly flagged `unknown` | 0.027 | | 0.034 |
| AUROC of the unknown score | 0.990 | | |
| Unseen radios found at 5 % false alarms | 0.991 | | |
| Grouping of unseen radios (adjusted Rand index) | 0.124 | 0.08 | 0.49 |

For comparison, on the same half:

| Submission | Open-set macro-F1 |
|---|---|
| Organisers' baseline (log power spectrum, logistic regression) | 0.167 |
| Our first upload (tones, line level, floors, drift; no anchoring) | 0.605 (new site 0.439, same site 0.612, AUROC 0.628) |
| Final submission | 0.9881 |

This put the final submission near the top of the public leaderboard. **The final ranking used a hidden private half
of the test set, which we have not seen scored**, so we make no claim about a rank. The 0.988 is one draw on about half
of the 419 test segments, and several rules were shaped by what the unlabelled test recordings looked like
([Declarations](declarations.md)).

### From 0.605 to 0.988

The first upload was wrong about three whole blocks of recordings, each for a reason that looked fine on the
training data:

1. It called a known radio unknown and the real unknowns known. At the new site one known radio showed a sub-audio
   comb it never had in training, and an unseen radio sat almost exactly at D02's offset.
2. It trusted a line 68.58 kHz from the carrier as a mark of D02 on the HackRF. That line belongs to the receiver.
3. It used tolerances tuned on one session. A new day and band need wider ones, and those had to come from physics
   and outside data, because the training session cannot show them.

[What didn't work](what-didnt-work.md) goes through each.

### What the final submission decided

<p align="center"><img src="assets/fig3_decisions_per_site.png" width="820" alt="Decisions of the final submission per class, site and receiver"></p>
<p align="center"><sub>Counts of predictions, not of truths.</sub></p>

| Domain | D01 | D02 | D03 | D04 | D05 | unknown | Share unknown |
|---|---|---|---|---|---|---|---|
| HackRF, 149 MHz | 0 | 24 | 20 | 0 | 25 | 46 | 0.40 |
| Pluto, 149 MHz | 0 | 30 | 23 | 0 | 30 | 57 | 0.41 |
| HackRF, 446 MHz | 4 | 5 | 5 | 5 | 5 | 50 | 0.68 |
| Pluto, 446 MHz | 5 | 6 | 12 | 6 | 6 | 55 | 0.61 |
| All (419 segments) | 9 | 65 | 60 | 11 | 66 | 208 | 0.50 |

Scores of segments predicted unknown run from 0.522 to 0.976, those of segments predicted known from 0.018 to 0.468,
with no overlap in any domain. The unknown segments fall into 9 clusters.

## Validation on the labelled data

<p align="center"><img src="assets/validation_protocol.svg" width="100%" alt="Validation protocols: leave one run out, leave one radio out, cross-receiver, and what none of them can show"></p>

All labelled data is one session at 446 MHz: 261 segments of 5 s, 4 runs, 2 receivers, 5 radios. Both receivers of an
emission are always held out together, and nothing is ever split by window.

### The final rules, one run and one radio held out

24 folds: each of the 4 runs held out, crossed with no radio or one of the five held out and relabelled `unknown`.
Scored per window.

| Variant | Macro-F1 | HackRF | Pluto | Known accuracy | Unseen flagged | Known flagged unknown | AUROC |
|---|---|---|---|---|---|---|---|
| Final rules, as submitted | 0.907 | 0.793 | 0.985 | 0.896 | 0.910 | 0.101 | 0.942 |
| Same, with the HackRF 68.58 kHz line allowed | 0.967 | 0.948 | 0.985 | 0.973 | 0.910 | 0.024 | 0.981 |
| Previous rule set, for reference | 0.947 | 0.923 | 0.973 | 0.960 | 0.904 | 0.020 | 0.969 |

The final rules score **lower** on the labelled data than the rule set before them. The whole gap is D02 on the
HackRF at 446 MHz. In the training session the HackRF cannot see D02's real line (it is at the receiver's noise
level), and the earlier rules used the receiver's own 68.58 kHz line there instead. That line misfired on about 50
test segments, so we dropped it and accepted the lower number. On the test the HackRF does see the real line, at
about 20 dB.

### Single rules

| Rule | Check on the labelled data | Result |
|---|---|---|
| D02 line gate (deviation in Hz) | false alarms on segments of the other four radios | 0 of 209 (Pluto 0 of 114, HackRF 0 of 95) |
| | D02 segments with the line found, Pluto | 16 of 28: the four blocks after the key-up block in every transmission; none in the key-up block or after the timer ran out |
| | D02 segments with the line found, HackRF | 4 of 24: the line is at the HackRF's noise in this session |
| Tail adoption with the cap | segments of other radios adopted as D02 | 0 in every run and receiver |
| Slots at +0.72 and -0.69 ppm | own radio inside its slot, per held-out run | 0.83 to 1.00; other radios inside: 0.00 |
| One group per slot | a simulated copy of D03 shifted by -0.3, -0.2, +0.3 or +0.5 ppm | copy rejected 24 of 24 (HackRF) and 29 of 29 (Pluto); at +0.2 ppm on the HackRF the copy wins in 2 of 4 runs |
| Wander, D01 or D04, per segment | one run held out | 0.89 (cold first run), 1.00, 1.00, 0.95 |
| | trained on one receiver, tested on the other, run held out | 0.93 and 0.97 |
| | pooled per carrier chain, one run held out | 1.00 in all runs on both receivers |
| | fixed 0.19 Hz on all segments | HackRF 1.00, Pluto 0.95 |
| Wander as an open-set gate | a held-out D01 falls outside D04's range | 100 % of segments, at 14 % false alarms on D04 itself |

### The unknown score

98 simulated cases: 15 sets of held-out radios (each radio and each pair), with one run held out, with or without
the receiver held out, and with or without the held-out radio copying a known radio's settings.

| Score | AUROC | Unseen found at 5 % false alarms |
|---|---|---|
| Hand-set scores of an earlier rule set | 0.668 | 0.296 |
| Evidence model, fitted | **0.952** | **0.855** |
| Evidence model, receiver held out, own settings | 0.931 | 0.795 |
| Evidence model, receiver held out, copied settings | 0.935 | 0.818 |
| Evidence model, per training domain | 0.930 to 0.979 | |

The weights were picked on the same 98 cases, so these numbers are on the optimistic side. The same values are stored
in `plathfp/data/tuned.json`.

## Shortcut ablation

Does the method still recognise a radio when the easy features are taken away? This table was made with an earlier
rule engine (library plus slots, before the line in Hz and the continuous wander), refitted inside every fold. The
standard error over folds is 0.013 to 0.022, so differences below 0.03 mean nothing.

Protocols: **A** one run held out, all radios known (accuracy). **B** one run and one radio held out, 20 folds
(open-set macro-F1, accuracy on known radios, AUROC). **C** fitted on one receiver, tested on the other, run and
radio held out, 40 folds.

| Evidence used | A accuracy | B macro-F1 | B known acc. | B AUROC | C macro-F1 | C AUROC |
|---|---|---|---|---|---|---|
| Full: tone, line, relative ppm, floors, wander, drift | 0.962 | 0.910 | 0.956 | 0.960 | 0.706 | 0.808 |
| Plus the absolute carrier offset | 0.918 | 0.881 | 0.921 | 0.947 | 0.719 | 0.779 |
| Minus relative ppm | 0.966 | 0.911 | 0.960 | 0.937 | 0.745 | 0.816 |
| Minus CTCSS settings | 0.889 | 0.865 | 0.897 | 0.972 | 0.628 | 0.864 |
| Minus level features (Pluto idle floors) | 0.924 | 0.842 | 0.941 | 0.914 | 0.706 | 0.808 |
| Minus levels and wander | 0.900 | 0.812 | 0.923 | 0.902 | 0.706 | 0.808 |
| Hardware only: line, floors, wander, drift | 0.916 | 0.824 | 0.912 | 0.971 | 0.281 | 0.706 |
| Line and relative ppm only | 0.826 | 0.648 | 0.742 | 0.930 | 0.628 | 0.864 |
| Settings only | 0.652 | 0.477 | 0.737 | 0.697 | 0.463 | 0.712 |
| Full, without the HackRF 68.58 kHz line | 0.868 | 0.833 | 0.862 | 0.888 | 0.443 | 0.740 |

What the table supports:

* **The absolute carrier offset is never used, and adding it hurts**, even on the same receivers: accuracy
  0.962 → 0.918, false alarms on known radios 0.026 → 0.067.
* **Without any setting the radios are still recognised** (0.910 → 0.865), and the unknown score ranks better
  (AUROC 0.960 → 0.972). The hand-set scores trusted a setting more than it deserved.
* **Relative ppm adds nothing on the labelled data**, because every training radio already has a marker or is the
  only toneless one. Its value shows once the settings are gone and the receiver changes: 0.628 with it against
  0.281 without. It is the hardware trait that transfers.
* **Level features help inside one receiver and are never used across receivers.**

Which evidence decides a correct identification (full engine, 251 of 261 segments right):

| Deciding evidence | Radios | Share of correct identifications |
|---|---|---|
| Setting alone (123.0 Hz tone, 1420 Hz deviation) | D05 | 20.7 % |
| Setting narrows to two, hardware splits them | D01, D04 | 37.8 % |
| Hardware line near 3976 Hz (Pluto) | D02 | 11.2 % |
| Receiver line at 68.58 kHz (HackRF, later dropped) | D02 | 9.6 % |
| No marker, inside the ppm slot, floors agree | D03 | 20.7 % |

So 79 % of correct identifications involved hardware evidence and 41 % needed no setting at all. Without its setting,
D05 is still found by its slot (accuracy 0.942).

Per radio, protocol A, full engine: D01 0.892, D02 1.000, D03 0.981, D04 0.925, D05 1.000. Across receivers: D01
**0.108**, D04 0.672, the others at least 0.98. That D01 number is the per-window wander failing
([What didn't work](what-didnt-work.md#wander-filtered-window-by-window)); the continuous wander that replaced it
gives 0.93 to 0.97.

## Observation time and signal-to-noise ratio

How the evidence holds up when a recording gets shorter or noisier. Labelled data only, one run held out, 166 full
5 s segments. Noise was added in memory with the organisers' `augment.add_noise`.

### Shorter recordings

| Observed | D02 line found, Pluto | D02 line found, HackRF | Offset error vs 5 s, ppm, Pluto / HackRF | In the right slot, Pluto / HackRF | Drifting pair vs the rest | D01 vs D04, HackRF |
|---|---|---|---|---|---|---|
| 0.5 s | 0.64 | 0.19 | 0.003 / 0.010 | 0.985 / 0.93 | 0.88 | 0.64 |
| 1 s | 0.64 | 0.21 | 0.003 / 0.006 | 0.986 / 0.94 | 0.94 | 0.77 |
| 2 s | 0.70 | 0.27 | 0.002 / 0.005 | 0.985 / 0.94 | 0.96 | 0.78 |
| 5 s | 0.80 | 0.60 | reference | 0.990 / 0.94 | 0.98 | 0.76 |
| Key-up window only | 0.50 | 0.50 | 0.002 / 0.035 | 0.61 / 0.84 | 0.42 | 0.88 (8 segments) |

<p align="center"><img src="assets/fig_time.png" width="900" alt="Evidence against observation time"></p>

* The offset is not limited by time. Half a second places a radio to 0.003 ppm on the Pluto.
* The line is limited by being switched off, not by time: 20 % of D02's segments have no line even over 5 s.
* Drift and wander need at least 1 s, better 2 s.
* The key-up alone decides nothing.

### Added noise

SNR counted over the full 200 kHz. In the 12.5 kHz channel it is 12 dB better.

| Added noise | D02 line, Pluto | D02 line, HackRF | In the right slot, Pluto / HackRF | Drifting pair vs the rest | D01 vs D04, HackRF |
|---|---|---|---|---|---|
| none | 0.80 | 0.53 | 0.99 / 0.94 | 0.98 | 0.76 |
| 30 dB | 0.60 | 0.40 | 0.99 / 0.94 | 0.98 | 0.76 |
| 20 dB | 0.55 | 0.07 | 0.99 / 0.94 | 0.98 | 0.76 |
| 15 dB | 0.05 | 0.07 | 0.99 / 0.92 | 0.98 | 0.76 |
| 10 dB | 0.00 | 0.07 | 0.99 / 0.91 | 0.98 | 0.40 |
| 5 dB | 0.00 | 0.13 | 0.99 / 0.94 | 0.69 | 0.40 |
| 0 dB | 0.00 | 0.00 | 0.96 / 0.92 | 0.52 | 0.40 |
| -5 dB | 0.00 | 0.00 | 0.56 / 0.53 | 0.53 | 0.40 |

<p align="center"><img src="assets/fig_snr.png" width="900" alt="Evidence against added white noise"></p>

* The line goes first. It is a weak tone, and its excess falls about dB for dB with the SNR.
* The wander breaks at 10 dB: added noise inflates the residual and every segment looks like D01 (0.40 means "all
  called the same radio").
* The offset slot holds down to 0 dB. At 0 dB the absolute offset is pulled toward zero, but the anchor is pulled
  the same way, so the relative place survives.

Read with care: the noise is white, on recordings that are already normalised, with no fading and no gain control.
The fixed line thresholds were chosen on the same data. The D01/D04 column rests on 25 HackRF segments and uses the
older per-window wander. The figure and the table do not use the same line threshold everywhere (the Pluto point at
15 dB reads about 0.25 in the figure and 0.05 in the table), and the HackRF value without noise is 0.60 in one table
and 0.53 in the other.

## Enrolling a new radio from one recording

Can a radio be added to the library from a single 5 s recording? Each radio in turn was held out of everything, an
entry was built from one segment, and it was tested on the other runs and on both receivers. The matcher here is a
plain z-score library, not the tuned pipeline.

| Radio | Recognised again | Same receiver | Other receiver | Absorbed by an older entry | False matches |
|---|---|---|---|---|---|
| D01 | 0.56 | 0.64 | 0.47 | 0.19 | 0.052 (as D04) |
| D02 | 1.00 | 1.00 | 1.00 | 0 | 0 |
| D03 | 0.99 | 0.99 | 1.00 | 0 | 0 |
| D04 | 0.84 | 0.87 | 0.82 | 0.05 | 0.072 (as D01) |
| D05 | 0.52 | 0.76 | 0.28 | 0 | 0 |
| Mean | 0.78 | 0.85 | 0.71 | | 0.025 |

* More segments of the same recording add nothing (0.784 with one, two or three). Independent sightings help a
  little: recognition 0.794 → 0.809, false matches 0.029 → 0.013.
* D05 across receivers is 28 % with a tolerance of 0.10 ppm fitted on one receiver and 79 % with a fixed 0.5 ppm.
  The cause is the receiver LO drifting between recording blocks
  ([Domain knowledge](domain-knowledge.md#4-why-relative-ppm-to-an-anchor-radio-is-rigid-within-a-session)).
* Before enrolment 46 % of D01 was absorbed by D04's entry; after, 19 %.

Five radios, four runs, one site and one day. One tolerance was changed after looking at the data.

## Grouping unseen radios

The cluster column of the final submission scored an adjusted Rand index of **0.124** on the public half (0.49 at
the new site, 0.08 at the old one). That is poor. The test needs two toneless radios told apart that sit 0.05 to
0.06 ppm from each other, on a receiver whose own LO moved by more than 1 ppm in the same session. Nothing like that
exists in the labelled data, so none of the clustering methods we tried could be ranked there: on simulated cases
built from the five known radios, simple methods tie near 0.98. [Limits](limits.md) has more.

## Neural networks

Every network we trained did worse than hand-made features once the receiver changed. The full table is in
[What didn't work](what-didnt-work.md#neural-networks-learned-the-receiver). The headline: a CNN on spectra reached
0.927 on a held-out run and 0.277 on the other receiver, where chance is 0.20.

Next: [Limits](limits.md).

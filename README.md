# plath-rf-fingerprinting

**Tell five handheld FM radios apart, and from radios never seen before, by how each radio's crystal oscillator
behaves.**

`plathfp` is a Python package. You give it short I/Q recordings of analogue FM handhelds (5 s each, from a HackRF One
or an ADALM-Pluto). For every recording it says which of the five known radios is transmitting, or `unknown`, with a
score for how sure it is that the radio is new, and a group id so that recordings of the same new radio end up
together.

It was written for the PLATH RF fingerprinting challenge at EDTH Berlin 2026 by Team ATM. The training data was one
recording session at one site on one frequency. The test was the same site later, plus a new site on a new day on a
new band, with unseen radios mixed in.

**Result:** open-set macro-F1 **0.9881** on the public half of the test set (same site 1.000, new site, day and
frequency 0.976). The organisers' baseline scores 0.167 and our own first upload 0.605. That put us near the top of
the public leaderboard. The final ranking used a hidden private half, which we have not seen scored.

There is no neural network in it. The whole thing is classical signal measurements, a handful of physical tolerances
and unsupervised grouping. The reason is in [Why it is built this way](#why-it-is-built-this-way).

## Start here

| If you want to… | Read |
|---|---|
| understand the idea, with no background in radio | [Beginner's guide](docs/beginners-guide.md) |
| see the parts, the modules and the diagrams | [Architecture](docs/architecture.md) |
| know every stage: input, algorithm, output, thresholds | [How it works](docs/how-it-works.md) |
| know the physics behind each trait | [Domain knowledge](docs/domain-knowledge.md) |
| know how well it works, and how we measured that | [Results](docs/results.md) |
| know where it fails | [Limits](docs/limits.md) |
| avoid the traps we fell into | [What didn't work](docs/what-didnt-work.md) |
| know which rules we kept and what we have to declare | [Declarations](docs/declarations.md) |
| find the data | [Datasets](docs/datasets.md) |
| read the sources | [References](docs/references.md) |

## The pipeline in one picture

<p align="center"><img src="docs/assets/pipeline_overview.svg" width="900" alt="Pipeline at a glance: radio signal, measure, anchor, group, decide, answer"></p>

1. **Measure.** From the raw I/Q we read a few physical traits of the transmitter: where its carrier sits, how the
   carrier drifts while the radio is keyed, how much it wanders within a second, whether it carries a private
   spectral line, and which sub-audio tone (CTCSS) it is set to.
2. **Anchor.** A receiver adds its own frequency error to everything it hears, and that error changes from session to
   session. So we never use the absolute carrier offset. One radio (D02) transmits a narrow line near 3976 Hz that no
   other radio has. We find D02 by that line in every new batch of recordings and express every other carrier in
   parts per million (ppm) relative to it. The receiver's error cancels.
3. **Group.** In relative ppm the known radios sit in fixed places: D03 at +0.72 ppm and D05 at -0.69 ppm from D02.
   Recordings fall into groups along that axis without any labels. A group in a known place is a known radio, and only
   one group may claim each place. Groups anywhere else are new radios and get their own cluster id.
4. **Decide.** The tone setting narrows the candidates but never decides alone, because anyone can copy a setting.
   A known label needs hardware evidence that fits. Everything else is `unknown`. Two radios with identical settings
   (D01 and D04) are told apart by how much their carriers wander at 1 to 20 Hz.

The detailed version with every stage, file and threshold is on the [architecture page](docs/architecture.md) and in
[How it works](docs/how-it-works.md).

## Why it is built this way

The labelled data is tiny. Counting it honestly:

| What | How much |
|---|---|
| Sessions, sites, bands | 1, 1, 1 (one lab, 446.06875 MHz) |
| Receivers | 2, recording the same emissions at the same time |
| Known radios | 5, one chip family, two of them with identical settings |
| Independent emissions per radio | about 4 (the second receiver is a copy, not a new sample) |
| Labelled signal | 2446 windows of 0.5 s: about 20 minutes, both receivers counted |
| Labelled 5 s segments | 261 |
| Key-ups that contain the turn-on | about 20, on one receiver only |

A general learned model cannot come out of that. We tried: a small CNN on spectra reached 0.927 accuracy on a held-out
run and 0.277 on the other receiver (chance is 0.20). It had learned the receiver, not the radio. Every network we
trained lost to hand-made features as soon as the receiver or the conditions changed
([What didn't work](docs/what-didnt-work.md)).

So the method has two parts, and neither needs many labels:

<p align="center"><img src="docs/assets/core_idea.svg" width="820" alt="The idea: classical measurements of oscillator traits, then unsupervised grouping"></p>

* **(a) Classical spectral and RF measurements** that pick out physical traits tied to how each radio's crystal
  oscillator behaves: its offset, its warm-up drift, its short-term wander and its private lines. Physics tells us
  which of these survive a new receiver or a new band, so we do not have to learn that from data we do not have.
* **(b) Unsupervised methods** to group what those traits show: an anchor per receiver and band, groups of recordings
  in relative ppm that fall into known slots, and clusters of unseen emitters that become new ids. These steps run on
  unlabelled recordings, so they adapt to a new site by themselves.

**How it would generalise with more data.** The structure stays, and the hand-set parts get replaced by measured ones.
With several sessions and bands, the tolerances (0.6 ppm for a new day or band, 0.19 Hz of wander) become measured
distributions per radio. With many emissions per radio, a small learned model on the trait vector becomes reasonable;
a two-layer network on our hand-made features already gained 5 points across receivers. With more receivers, the
receiver's share of each feature can be estimated and removed. With thousands of radios the crystal offset stops
being an identity and becomes an index that narrows the search (our estimate: to about 100 candidates out of 5,000),
and a second trait has to finish the job. [Limits](docs/limits.md#how-it-would-generalise-with-more-data) has the
longer version.

## Try it in two minutes

```bash
pip install -e ".[test]"               # numpy, scipy, pandas, pytest
python -m pytest -q                    # 78 tests on synthetic signals, a few seconds
python -m pytest -q -m slow            # the whole pipeline on a small synthetic release, about a minute
python examples/synthetic_radios.py    # simulated radios through the whole pipeline; writes about 650 MB to synthetic_release/
```

None of these needs the challenge data. `plathfp/synth.py` simulates FM handhelds with the same kinds of traits
(offset in ppm, drift, wander, tones, a timed line, two receivers with their own LO error), and the example prints
which label each simulated radio got.

With the organisers' release unpacked to `release/` (folders `train/`, `val/`, `test/`):

```bash
python -m plathfp.run --data release --out submission.csv --workers 2
```

That runs five stages, about 14 minutes with two processes on a laptop (estimated from per-stage timings). Every
intermediate file goes to `work/`, with a manifest of timings, library versions and a SHA-256 per file.
`--stages decide,cluster` reruns single stages, `--limit 2` is a quick dry run, and
`--clusters path/to/module.py:function` swaps in your own method for grouping the unknown segments.

## How good is it

Scores on the public half of the test set, as shown by the organisers' leaderboard for our final submission. Full
tables, the validation on labelled data and the ablations are in [Results](docs/results.md).

| What we measured | Result |
|---|---|
| Open-set macro-F1, all conditions | **0.9881** |
| Same site, later | 1.000 |
| New site, new day, new frequency (149.1 MHz) | 0.976 |
| Unseen radios flagged `unknown` | 0.99 |
| Known radios wrongly flagged `unknown` | 0.027 |
| Ranking of the unknown score (AUROC) | 0.990 |
| Grouping of unseen radios (adjusted Rand index) | 0.124: weak |
| Organisers' baseline / our first upload | 0.167 / 0.605 |
| Same rules on the labelled data, one run and one radio held out | 0.907 (0.967 with a receiver line we chose to drop) |
| Without any CTCSS setting, labelled data | 0.865 (with settings 0.910, older rule set) |

**Not proven:** anything about a second day at the new site, more than five known radios, or other radio models. The
0.988 is one draw on one test set, and several rules were written after looking at unlabelled test statistics.
D03 has no private trait and is named by its position alone. Grouping unseen radios is the weakest part.
[Limits](docs/limits.md) has the full list. Please read it before you rely on any of this.

## What is in the box

```
plathfp/             the package
  run.py             command line: release folder in, submission CSV out, five stages
  io.py              read windows and metadata, also straight out of the release tar
  demod.py           FM demodulation, carrier offset of a window, signal gate
  carrier.py         slow carrier track, drift fit, short-term wander, carrier chains
  spectra.py         band bank per window, median spectra per 5 s segment
  specfeatures.py    CTCSS tone, sub-audio comb and other features of the median spectra
  lines.py           the D02 line: coarse reading, coherent reading in Hz, harmonic pair
  tones.py           tone census, wander of the segments with the 114.8 Hz tone
  floors.py          idle and notched FM noise floors
  features.py        stages 1 and 2: the only code that reads raw I/Q
  tables.py          stage 3: one table row per 5 s segment
  markers.py         marker class of a segment (which kind of radio it can be at all)
  library.py         what is known about the five radios, from the labelled segments
  rules.py           stage 4: anchor, slots and the decision hierarchy per domain
  score.py           stage 4: calibrated unknown score
  clusters.py        stage 5: groups of unseen radios
  submission.py      writes and validates the CSV
  metrics.py         the organisers' scoring code (their MIT licence)
  synth.py           simulated FM handhelds and a synthetic release, for tests and examples
  data/tuned.json    weights of the unknown score
examples/            synthetic_radios.py: the whole pipeline without challenge data
tests/               78 tests on synthetic signals, plus one slow end-to-end test
starter/             code files of the organisers' starter kit, unmodified (their MIT licence)
docs/                the guides linked above
docs/diagrams/       PlantUML sources of every diagram, with one shared style
docs/assets/         rendered diagrams (SVG) and measurement figures (PNG)
```

## Data

The challenge recordings are **not** in this repository and must not be. They belong to PLATH and were handed out for
the challenge under their own terms, which do not allow passing them on. That covers the recordings, the labels and
files derived from them, so this repository contains code, parameters, aggregate numbers and plots only: no
recordings, no per-segment tables, no segment ids. If you want the data, ask the organisers
([challenge site](https://rf-fingerprinting.fun), PLATH, EDTH Berlin 2026). [Datasets](docs/datasets.md) describes
what the release looks like and which external dataset we used for tolerances.

## What we declare

The method adapts to the unlabelled test recordings (anchor, groups, clusters), which the rules allow if it is said
openly. One label choice was partly informed by leaderboard feedback, and one decision pools evidence over test
segments that continue each other. Both are spelled out in [Declarations](docs/declarations.md).

## Licence

MIT, see [`LICENSE`](LICENSE). The files in `starter/`, `plathfp/metrics.py` and two functions in `plathfp/io.py`
come from the organisers' starter kit and keep its MIT notice (Copyright (c) 2026 Plath GmbH & Co. KG), see
[`NOTICE`](NOTICE) and `starter/LICENSE`. The dataset is covered by neither licence.

## Team

Team ATM, built during the European Defence Tech Hackathon (EDTH) Berlin 2026 for the PLATH RF fingerprinting
challenge. Thanks to the PLATH mentors for the data, the starter kit and the scoring code.

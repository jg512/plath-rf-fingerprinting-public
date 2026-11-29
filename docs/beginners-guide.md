# Beginner's guide

[← Back to the README](../README.md) · Next: [Architecture](architecture.md)

This page explains what `plathfp` does and why, without assuming you know anything about radio or signal processing.
If a word is new, it is explained the first time it appears, and there is a short word list at the end.

<p align="center"><img src="assets/pipeline_overview.svg" width="900" alt="Pipeline at a glance"></p>

## The problem

Someone is listening to handheld radios, the push-to-talk kind that security staff and hikers use. All of them are
the same cheap type, on the same channel. The listener wants to know two things about every transmission:

1. **Is this one of the five radios I already know, and which one?**
2. **Or is it a radio I have never heard before?**

What the people say does not help: anyone can pick up any radio. The answer has to come from the radio itself, from
small imperfections in its electronics that it cannot hide. That is called *RF fingerprinting*.

The catch in this challenge: we were given recordings of the five radios from **one room on one day on one
frequency**. Then we were tested in the same room later, and at a different place, three weeks later, on a
completely different frequency, with unknown radios mixed in. A method that only works in the room it was trained in
is worth nothing here.

## What a recording looks like

The listener's receiver does not store sound. It stores the radio wave itself, as two numbers per sample called I and
Q, 200,000 times per second. From these you can work out, at every instant, how strong the signal is and what
frequency it has. The data comes in *windows* of half a second, and ten windows in a row make one *segment* of 5 s.
Every decision is made per segment.

Two receivers recorded everything at the same time: a HackRF One and an ADALM-Pluto, both small hobby-grade
software-defined radios.

## Where the fingerprint comes from: the crystal

Every radio has a small quartz crystal inside that sets its frequency, like the crystal in a wristwatch. No two
crystals are exactly alike. One radio that should transmit on 446.06875 MHz really transmits 300 Hz too high, the
next one 100 Hz too low.

These errors are tiny, so they are counted in *parts per million* (ppm). 1 ppm at 446 MHz is 446 Hz. The handhelds
here are allowed to be off by a few ppm, and each one sits at its own spot inside that range.

A crystal has habits, and the habits are the fingerprint:

* **Offset.** How far off the radio is. Stable to about 0.01 ppm within a day for most of our radios.
* **Drift.** When you press the talk button the electronics warm up and the frequency slides, a few Hz per second on
  some radios and almost nothing on others.
* **Wander.** Even after the slow drift is removed, the frequency jitters a little, a fraction of a Hz, a few times
  per second. Some radios jitter more than others.
* **Private lines.** One of the five radios (D02) leaks a faint whistle at about 3976 Hz into everything it
  transmits. No other radio does.

## Why the obvious ways fail

**"Just use the frequency offset."** The receiver has a crystal too, and it is no better. What the receiver measures
is the radio's error *minus its own error*, and its own error changes from day to day and even from minute to
minute. On top of that, an error in ppm means three times fewer Hz at 149 MHz than at 446 MHz. When we used the raw
offset early on, every single recording from one receiver at the new site was assigned to the same radio. All wrong.

**"Just use the tone."** Many handhelds send a quiet hum below the speech, called a CTCSS tone, so that only radios
set to the same tone open their loudspeaker. Three of the five radios had one. It looks like a perfect label, but it
is a menu setting. Anyone can set another radio to the same tone, and two of our five (D01 and D04) had exactly the
same setting anyway.

**"Just train a neural network."** We did. A small network looking at spectra got 93 % of the recordings right when
it was tested on a new recording from the same receivers. When it was trained on one receiver and tested on the
other, it got 28 % right, and guessing gives 20 %. It had learned what the *receiver* looks like. With about four
independent transmissions per radio there is simply not enough data for a network to find out what is radio and what
is receiver. [What didn't work](what-didnt-work.md) has all the numbers.

## The big idea

Two things replace the missing data:

<p align="center"><img src="assets/core_idea.svg" width="820" alt="Classical measurements of oscillator traits, then unsupervised grouping"></p>

* **(a) Measure, don't learn.** We use textbook signal processing to measure the crystal's habits directly. Physics
  tells us which of them belong to the transmitter and which to the receiver, so nothing has to be learned about that.
* **(b) Group, don't label.** In a new batch of recordings we let the measurements sort themselves into groups. No
  labels are needed for that. Then we only have to recognise which group is which.

The four steps below follow the picture at the top of this page.

## Step 1: measure

**What it does.** For each 5 s segment the code works out the frequency of the signal at every instant (this is
called *FM demodulation*; it is also how a normal radio turns the wave back into sound). From that one curve it
reads:

* the middle value: the **carrier offset**;
* a slow, smoothed version: the **carrier track**, which shows drift and wander;
* a very sharp spectrum over the whole 5 s: narrow **lines** such as D02's whistle;
* the low end of the spectrum: the **CTCSS tone** and how strongly it is applied.

**Why.** All four come out of the same cheap calculation, and each one answers a different question later.

<p align="center"><img src="assets/fig1_d02_line_timer.png" width="700" alt="D02's line near 3976 Hz switches on after key-up and off after about 20 s"></p>
<p align="center"><sub>D02's line, half second by half second, in four training transmissions on the Pluto. It
switches on 0.5 s after the talk button is pressed and off again after about 21 s, every time. The grey band is every
other radio. On the HackRF the line was at the noise level in the training session.</sub></p>

## Step 2: anchor

**What it does.** In every batch of recordings from one receiver on one frequency (we call such a batch a *domain*),
the code finds the segments that carry D02's whistle. Their carrier offset becomes zero on a new ruler. Every other
segment is placed on that ruler, in ppm.

**Why.** The receiver's own error is the same for every radio it hears in the same hour. Subtracting one radio from
another removes it. What is left is the difference between two crystals, and that does not care which receiver
measured it.

<p align="center"><img src="assets/anchoring.svg" width="820" alt="Why the offset relative to an anchor radio does not depend on the receiver"></p>

**What it needs.** D02 has to be on the air somewhere in the batch. If it is not, the radio with the 123 Hz tone
serves as a second-best anchor.

## Step 3: group

**What it does.** On the new ruler, segments from the same radio land almost on top of each other, because one
crystal has one offset. The code sorts the segments along the ruler and cuts wherever there is a gap. Each group is
one radio.

In the training session D03 always sat 0.72 ppm above D02, and D05 0.69 ppm below, to within 0.01 or 0.02 ppm from
run to run. We call these places *slots*.

<p align="center"><img src="assets/constellation_ppm_drift.png" width="900" alt="Training segments by carrier offset relative to D02 and drift while keyed"></p>
<p align="center"><sub>Training segments on the ruler (horizontal) against their drift (vertical). D05, D02 and D03
are tight columns. D01 and D04 drift a lot and overlap, so the ruler alone cannot split them. The shaded bands are
those of an earlier rule set; the final rules use ±0.6 ppm around +0.72 and -0.69.</sub></p>

**Why groups and not single segments.** A crystal moves a little from one day to the next and from one band to
another, so at the new site the slots are wider (we allow 0.6 ppm). In a slot that wide a second, unknown radio may
be sitting next to the known one. But two radios make two groups, and only the group nearest the centre of the slot
gets the known name.

## Step 4: decide

Every segment goes down a short list of questions, and the default answer is **unknown**:

1. 123 Hz tone, and in D05's slot? Then it is D05.
2. 114.8 Hz tone, and in the range where D01 and D04 live? Then it is one of those two. Which one is decided by the
   wander: D01 jitters more than 0.19 Hz, D04 less.
3. D02's whistle? Then it is D02.
4. No tone, and in the group that owns D03's slot? Then it is D03.
5. Anything else is unknown.

A tone alone never gives a known name. It only says which question to ask next.

<p align="center"><img src="assets/fig2_d01_d04_wander.png" width="760" alt="Carrier wander of D01 and D04 on both receivers"></p>
<p align="center"><sub>D01 and D04 have identical settings. Their carrier wander differs by a factor of about 2.5,
and it reads the same on both receivers. The test points on the right are grouped by the pipeline's own call, so
that panel is not a validation.</sub></p>

Next to the name, each segment gets a number between 0 and 1: how likely it is to come from a radio outside the
library. It is built from how badly the segment fits its best candidate.

## New radios

Segments called unknown are grouped the same way as in step 3, and groups that match across the two receivers or
across the two sites are joined. Each joined group gets a name such as `U1`. This part worked poorly on the
challenge data: two unseen radios sat only 0.05 ppm apart, and one receiver's own frequency was moving by 1 ppm
during the session. See [Limits](limits.md).

## What a small training set means

Everything above was shaped by how little data there was. With five radios and one day, we could not *learn* how far
a crystal moves overnight. We took that number from physics and from a public dataset of other handhelds
([Domain knowledge](domain-knowledge.md)). We could not *test* the rules for the new site on our own data either,
because we had no labelled recording from a new site.

With more data the same design gets better in a boring, predictable way: measured tolerances replace guessed ones,
and small learned models can sit on top of the measurements. It would not turn into a network that eats raw signal,
because the receiver problem does not go away with more recordings from the same two receivers.

## Words used

| Word | Meaning |
|---|---|
| I/Q | the two numbers per sample that describe a radio wave's strength and phase |
| carrier | the steady wave a radio transmits; speech is put on top of it by changing its frequency a little (FM) |
| carrier offset (CFO) | how far the carrier is from where it should be, in Hz |
| ppm | parts per million; 1 ppm of 446 MHz is 446 Hz |
| LO | local oscillator: the receiver's own frequency reference, with its own error |
| CTCSS | a quiet tone below the speech band (67 to 254 Hz) that opens the squelch of matching radios; a setting |
| deviation | how far the frequency swings for a given tone or sound, in Hz |
| window, segment | 0.5 s of signal; ten windows in a row, 5 s |
| domain | all recordings of one receiver on one frequency in one session |
| open set | a test where some items belong to no known class and have to be rejected |
| macro-F1 | the main score: the average quality over the five radios and the class `unknown`, each counting the same |
| AUROC | how well a score ranks unseen radios above known ones; 1.0 is perfect, 0.5 is random |

Next: [Architecture](architecture.md) shows the parts, and [How it works](how-it-works.md) has every threshold.

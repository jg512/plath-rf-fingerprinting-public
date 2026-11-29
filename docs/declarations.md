# Declarations

[← Back to the README](../README.md) · Previous: [What didn't work](what-didnt-work.md) · Next: [Datasets](datasets.md)

Which rules of the challenge we kept, and everything a reader should know before trusting the result: where the
method touched the unlabelled test data, where the leaderboard influenced a choice, and what came from outside.

The challenge rules, in our words: only the provided data may be used, plus external RF data if it is declared. The
unlabelled test windows may be used for unsupervised adaptation, and that has to be said. Test data must not be
labelled by hand, labels must not be recovered from ids, ordering or file properties, and the leaderboard must not
be probed with artificial submissions. The organisers' own text is on the
[challenge site](https://rf-fingerprinting.fun).

## Summary

| Topic | Status |
|---|---|
| Test labels | never seen |
| Segment ids, row order, file properties | not used for any decision |
| Speech content, voice | not used for identity |
| Unsupervised adaptation on unlabelled test data | **used, in five places** (section 2) |
| Rules written after looking at unlabelled test statistics | **yes** (section 3) |
| Leaderboard feedback | **influenced one label choice and the choice between rule variants** (section 4) |
| Linking of separate test segments | **yes, in one place:** D01/D04 wander is pooled over carrier chains (section 5) |
| External data | **CommRad RF, for tolerances only**; no training on it (section 6) |
| Organisers' files | one function changed to read from a tar; nothing else (section 7) |

## 1. What the code does not do

* It never reads a test label. There are none in the release.
* `example_id` is used only to write the CSV. `idx` is used only to index the array. No decision depends on the
  order of rows or on any file property.
* `transmission_id` is used to put the ten windows of a test segment together, which the organisers allow, and
  `window_index` to put them in time order inside that segment.
* No rule refers to a single segment. Every decision is a function of measured features.
* Speech is not used to identify anything. The speech band's level is used once, to pick the quietest half of a
  segment's windows before the idle noise floor is read.
* No model is trained on test data, with or without pseudo-labels. There is no self-training.

## 2. Unsupervised adaptation on unlabelled test data

The method adapts to the test set without labels in five places. All of them are in `rules.py`, `score.py` and
`clusters.py`.

1. **Anchor per domain.** In each test domain (one receiver at one frequency) the median carrier offset of the
   segments that carry D02's line becomes the reference. All other segments are placed relative to it. Fallback
   when a domain has no line: the 123 Hz class (never triggered on the test).
2. **LO stability per domain.** The spread of the 123 Hz class and of the line class inside a test domain decides
   whether that domain's slots are trusted. Where they are not (the Pluto at 149 MHz), segments with the sub-audio
   comb take the decision the same class got on the other receiver.
3. **Groups of test segments, used for decisions.** Lineless segments next to a group of line segments are adopted
   as D02 tails, up to a cap that counts test segments. Among the toneless groups inside D03's slot, only the one
   nearest the centre is D03. The D01/D04 choice is made on a carrier chain of test segments (section 5).
4. **Unknown score.** The evidence model measures each test domain's own shift on the segments it can pin (D02 by
   its line, D05 by its tone) and widens its tolerances by it. A further term compares how often each receiver
   names a radio at the same site.
5. **Clusters.** Unknown test segments are grouped by offset inside a domain, and groups are linked across
   receivers and sites.

Everything else is computed per segment from that segment's own samples.

## 3. Rules written after looking at unlabelled test statistics

The rules for the changed conditions could not be developed on the labelled data, which has no changed condition.
We looked at the unlabelled test recordings: histograms of offsets per domain, which marker classes occur, how the
line behaves at 149 MHz. These parts of the method come from that inspection:

* **The sub-audio comb class.** No training transmission shows a comb near 70 Hz. The class exists because a block
  of test segments has one.
* **The ±0.6 ppm tolerance and "one group per slot".** The size of the tolerance is a physics budget from outside
  sources. The need for it, and for the one-group rule, was seen on the test: candidates sat 0.3 to 0.5 ppm from
  their training places, with a second group nearby.
* **The LO stability check and the link between receivers** for the comb class. Written after seeing that the Pluto
  LO moved during the test sessions.
* **The line gate in Hz** and its search window of 3965 to 3985 Hz. The line sits a few Hz lower at 149 MHz than in
  training, and the faint trace on other radios was first seen on the test.
* **The tail cap.** Its value (0.5) comes from the line's timing in training. The need for a cap was seen on the
  test, where far more lineless segments sat at D02's offset than D02 can produce.
* **Cluster signatures** (the weak line, the bump in the coarse HackRF spectrum).
* **The hand-set parts of the score** on the test side (0.35 ppm retrace, count-excess weight, floors on p).

Each of these is a rule in the code with a stated physical reason, and none refers to a segment. But the thresholds
and branches were chosen by people who had seen where the test clusters lie. They fit this test set better than they
would fit a new one.

## 4. Leaderboard feedback

**The comb radio as D03.** At 149 MHz one group of 43 segments (430 windows) carries a sub-audio comb that no
training radio has. Our first upload called this group unknown, and it was almost the only thing that upload called
unknown at that site. The leaderboard showed that upload flagging 0.00 of the unseen radios there. From that we
concluded that the comb group is a known radio. In the final rules the group is called D03 because of where it sits
(1.05 ppm above D02 on the HackRF, inside ±0.6 ppm of D03's slot at +0.72), and the comb itself is not a decision
feature. But without the leaderboard we would most likely have left this group unknown. **This label choice is
partly derived from leaderboard feedback, not from a rule validated on labelled data.**

**Choosing between rule variants.** Public scores of earlier uploads were used to decide which variant of the rules
to keep.

**The share of unseen radios per condition.** From the public rates of earlier uploads we estimated what fraction
of the windows in each condition comes from unseen radios (about 30 % at the new site, 35 to 55 % at the old one).
We used that estimate as an argument when two readings of a block of segments were both physically possible.

## 5. D01 and D04: wander pooled over carrier chains

Said plainly: **for the choice between D01 and D04, the pipeline links separate test segments end to start.**

In the test set every transmission is cut into 5 s segments with unrelated ids. For the segments that carry the
114.8 Hz tone, `carrier.carrier_chains` puts some of them back in sequence: within one receiver, a segment without a
key-up is taken to continue another if its carrier at the start is within 2.5 Hz of the other's carrier at the end.
`rules.wander_decision` then averages the wander over each chain before comparing it with 0.19 Hz.

* It uses the signal only: carrier frequency at the segment edges. It does not use ids, row order or timestamps.
* It affects the 20 test segments with the 114.8 Hz tone, and only the choice between D01 and D04. No other
  decision reads the chains.
* Without pooling, a handful of those 20 segments read weak or on the other side of the threshold on their own
  (mostly key-up segments and late segments of a transmission).
* It is a form of the "unsupervised adaptation on test segments" that the rules allow. It is also a way of
  re-joining segments that the organisers deliberately separated. We did not extend it to any other decision or to
  the clusters, and we name it here so that the reader can judge it.

The other groupings in the pipeline (tail adoption, one group per slot, clusters) go by nearness of offsets, not by
continuity from one segment's end to the next one's start.

## 6. External data and sources

* **CommRad RF** (Zahid et al., Data in Brief 2025; Zenodo `10.5281/zenodo.14192970`; CC BY 4.0): recordings of 27
  analogue FM handhelds. Used offline, for four things: how tightly same-model units bunch in ppm, how far a unit
  moves within a session and from day to day, how noise floors follow the signal-to-noise ratio, and whether units
  of one model share a spectral line. **No model was trained on it, no code in this repository reads it, and no
  challenge data was uploaded anywhere.**
* **Firmware and hardware sources** for the chip family and the receivers (per-band reference trim, frequency step,
  receiver LO behaviour). Listed in [References](references.md).

These sources set one number in the pipeline, the ±0.6 ppm tolerance, and back the decision to distrust noise
floors.

## 7. Organisers' files and data

* The files in `starter/` are the organisers' code, unmodified, under their MIT licence.
* `plathfp/metrics.py` is a copy of their scoring code. A test checks that it stays identical.
* `plathfp/io.py` contains their `load_split` and `to_complex`. **One change:** `load_split` opens the array through
  our `open_X`, which can also memory-map it out of the release tar. It reads only.
* The recordings, labels and metadata were never modified. Noise and crops for the stress tests were applied in
  memory to training data.
* The organisers' documents and data terms are not copied into this repository.

## 8. How the validation numbers should be read

* Splits are by run, with both receivers of an emission held out together. Never by window.
* Thresholds were chosen on all four runs, not inside the folds. The numbers are optimistic.
* Holding out D02, D03 or D05 as "unseen" is trivial because of their marker class. The cases that test the open
  set are D01 and D04.
* The weights of the unknown score were picked on the 98 hold-out cases they are reported on.
* Nothing at 149 MHz could be validated without the leaderboard.
* Early cross-receiver numbers that had the same emission on both sides were discarded.

## 9. What is not in this repository

* **No recordings, no labels, no metadata**, and nothing derived from them row by row: no submission files, no
  per-segment tables, no segment ids. The dataset's terms forbid passing on the data or derived files. Code,
  fitted parameters, aggregate numbers and plots are what remains.
* **No side experiments.** During the challenge week we also explored other clusterings
  and variants of the rules, some of which changed the labels of single segments through hand-written exceptions.
  They are not part of this repository, and none of the numbers on these pages comes from them.
* **One analysis that touched audio.** To check that the two receivers saw the same emissions with the 114.8 Hz
  tone, test segments of the two receivers were paired by cross-correlating their demodulated audio. The submission
  does not read those pairs, and the code is not here.

Next: [Datasets](datasets.md).

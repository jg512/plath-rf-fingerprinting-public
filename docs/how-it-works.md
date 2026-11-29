# How it works

[← Back to the README](../README.md) · Previous: [Architecture](architecture.md) · Next: [Domain knowledge](domain-knowledge.md)

This page goes through the pipeline in the order the data travels through it. Every section names its input, the
algorithm, its output and the thresholds, with the module and the constant where each one lives. The physical
reasons are on the [domain knowledge page](domain-knowledge.md); this page is about what the code does.

<p align="center"><img src="assets/pipeline.svg" width="760" alt="Detailed pipeline"></p>

Some terms first. A **window** is 0.5 s of complex baseband at about 200 kS/s (100,000 samples). A **segment** is 10
windows in a row, 5 s. In the test set a segment is given by its `transmission_id`; training transmissions are longer
and are cut into blocks of 10 windows. A **domain** is one receiver at one frequency: the test has four (HackRF and
Pluto, at 446 and at 149 MHz). The **labelled half** is train plus val, the **test half** has no labels.

## 0. Reading the release (`io.py`)

**Input.** `release/{train,val,test}/X.npy` (int16, windows × samples × 2) and `meta.csv`.

**What happens.** The array is memory-mapped, so opening it costs nothing and samples are read on access. If
`X.npy` is missing but a small file `X.npy.tarref` sits next to `meta.csv`, the array is mapped straight out of the
uncompressed release tar (`write_tarref` creates that file). I and Q are scaled by 1/32767 to complex numbers.
Test rows are shuffled inside a segment, so windows are always sorted by `window_index` before anything that needs
time order.

**Output.** Windows as complex arrays, metadata with a clean row index, and the segment key per window.

## 1. Window features (`features.run_split`, stage `features`)

**Input.** Every window of every split. This stage and the next are the only ones that read raw I/Q.

**Algorithm, per window:**

* **Signal gate** (`demod.GATE`). The coefficient of variation of the envelope, std(|z|) / mean(|z|). A steady FM
  carrier has a value near 0, complex noise 0.52. Above **0.3** the window holds no carrier and is left out of all
  segment statistics. Some Pluto transmissions start with several noise-only windows.
* **Carrier offset** (`demod.window_cfo`). The instantaneous frequency is the phase step from sample to sample,
  times fs / 2π. The offset is its median over the samples whose envelope is above a quarter of the median envelope,
  so fades do not pull it.
* **Slow carrier track** (`carrier.track`). The instantaneous frequency is low-passed at **25 Hz** (4th-order
  Butterworth, run forward and backward). Speech starts at 300 Hz and the sub-audio tones at 67 Hz, so the track
  holds only what the oscillator does. Faded samples are masked and the filter output is divided by the filtered
  mask. 50 points per window are kept (100 per second).
* **Band bank** (`spectra.window_bank`). Welch spectra of the demodulated frequency and of the envelope, and their
  coherence, each reduced to 64 log-spaced bands from 10 Hz to 90 kHz. With the envelope CV that makes 193 values.
* **Window spectra** (`spectra.window_spectra`). For signal windows: the I/Q spectrum with the carrier moved to
  zero, the FM spectrum and the envelope spectrum, at 12.2 Hz resolution.

Per segment the median over its signal windows is taken of the three spectra (`spectra.segment_spectra`).

**Output** in the work folder: `bank_{split}.npy`, `fm_{split}.npz`, `drift_{split}.npy` (per window) and
`iq_{split}.npz` (per segment).

**Cost.** About 0.19 s of CPU per window. This is the slow stage.

## 2. Test segment readings (`features.run_test_evidence`, stage `testraw`)

**Input.** Each test segment as a whole: its 10 windows, in time order, joined into one 5 s signal.

Three readings need the whole segment at once, which is why they are not in stage 1.

### The D02 line in Hz (`lines.line_segment`)

The whole 5 s is demodulated and transformed with **one FFT**, which gives **0.2 Hz** bins. Samples where the signal
has faded (power below a tenth of the median) are replaced by the median frequency first. Then:

* the strongest bin in **3965 to 3985 Hz** is the candidate;
* its amplitude, summed over ±0.6 Hz, is the **FM deviation of the line in Hz**;
* its **excess** is its level over the median of 3900 to 4050 Hz, with ±20 Hz around the peak left out;
* the same is done at the harmonic, 7930 to 7970 Hz.

### The harmonic pair (`lines.coherent_peaks`, `lines.best_pair`)

All narrow lines of at least 10 dB over a 400 Hz running median are listed in 3 to 5 kHz and 7 to 10 kHz. A line
in 3955 to 3995 Hz counts as a **pair** if another line sits within **0.3 Hz of exactly twice its frequency**. The
pair strength is the smaller of the two excesses. An oscillator leaking into the modulator has harmonics at exact
multiples; noise peaks do not come in such pairs.

### Continuous carrier wander (`tones.wander_segment`, `carrier.track100`, `carrier.wander`)

Only for 446 MHz segments that carry the 114.8 Hz tone (within 0.6 Hz, deviation 250 to 450 Hz), because only those
need the D01/D04 decision.

* The 25 Hz low-pass runs over the **whole 5 s in one piece** and is sampled at 100 Hz.
* 0.15 s is dropped at both ends. If the segment contains a key-up, the first **1.0 s** is dropped, because the
  turn-on transient inflates the upper band.
* A quadratic is fitted and removed (this takes out the warm-up drift). The residual is clipped at 6 times its
  MAD-based spread.
* The residual's rms is taken in three bands: **1-3 Hz, 3-8 Hz and 8-20 Hz**. Their geometric mean is `wander_g`.
* The carrier at the start and at the end of the segment is extrapolated from the first and last second
  (`f_start`, `f_end`).

At least 2 s of usable track are needed.

### Carrier chains (`carrier.carrier_chains`)

Inside one receiver, a segment B **without a key-up** is taken to continue segment A if B's carrier at its start is
within **2.5 Hz** of A's carrier at its end. Pairs are matched greedily, smallest gap first, and every segment has at
most one predecessor and one successor. The result is a chain name per segment.

This links separate test segments end to start by carrier continuity. The pipeline uses the chains for exactly one
thing: averaging `wander_g` before the D01/D04 choice in stage 4. [Declarations](declarations.md) says more about it.

**Output:** `lineseg_test.pkl`, `pairs_test.pkl`, `wander_test.pkl`. About 0.37 s per segment.

<p align="center"><img src="assets/spur_3976_receivers_carriers.png" width="900" alt="D02's line near 3976 Hz in coherent 0.2 Hz spectra, both receivers, 446 MHz training and 149 MHz test"></p>
<p align="center"><sub>D02's line in coherent 0.2 Hz spectra on both receivers, 446 MHz training and 149 MHz test.
The test panels are grouped by the rule's own output, not by ground truth. The shaded ±3 Hz window belongs to an
earlier rule set; the final rules search 3965 to 3985 Hz.</sub></p>

## 3. Segment evidence (`tables.run`, stage `evidence`)

**Input.** The stage 1 files. No raw I/Q.

**Algorithm.** Every segment becomes one table row:

* **Medians** of the window features over the segment's signal windows (`tables.segment_medians`).
* **Drift fit** (`carrier.drift_fit`). All track points of the signal windows are fitted with a quadratic, three
  rounds of reweighting so that outliers lose their pull. This gives the slope (ppb/s after dividing by the carrier
  frequency), the curvature and the spread of the residual. `lresid`, the log of that residual, is the per-window
  form of the wander. It is kept for the score and for a gate on the HackRF, but not for the D01/D04 decision.
* **Tone and comb** (`specfeatures.features`). From the median FM spectrum: the strongest CTCSS line and its
  deviation (`ct_f`, `ct_dev_hz`), and the strongest line below the tone band with its level (`sub_f`,
  `sub_fm_rel_db`). About 100 features come out of this module; the rules read six.
* **Coarse line levels** (`lines.welch_lines`). Level at 3976 Hz and 7953 Hz over the local background in the
  12.2 Hz spectrum, and the level of a line 68.58 kHz off the carrier in the I/Q spectrum.
* **Idle floors** (`floors.idle_segments`). Mean FM level in 4-6.5, 8-12 and 15-20 kHz over the **quietest half** of
  the signal windows, the ones with the least speech.
* **Notched floors** (`floors.notched_floors`). Median FM level in four bands up to 35 kHz, after every narrow line
  (more than 8 dB above a 400 Hz running median) is cut out with a ±50 Hz notch.

Then each segment gets a first **marker class** (`markers.markers`):

| Class | Condition | Meaning |
|---|---|---|
| `tone123` | tone within 2 Hz of 123.0 Hz, deviation > 1000 Hz | the setting of D05 |
| `tone114` | tone within 2 Hz of 114.8 Hz, deviation 200 to 600 Hz | the setting of D01 and D04 |
| `comb70` | sub-audio line below 80 Hz, more than 10 dB up | a comb near 70 Hz, never seen in training |
| `spur` | coarse line level: Pluto > 12 dB; HackRF at 446 MHz: the 68.58 kHz line > 6 dB; HackRF elsewhere > 8 dB | the D02 line |
| `plain` | none of the above | |

This first version is what the **library** sees on the labelled half. The HackRF's 68.58 kHz line is a receiver
artefact ([What didn't work](what-didnt-work.md#the-hackrf-line-at-6858-khz)), but in the training session it is
what marks D02 on the HackRF, and the library takes each radio's class from its training segments. On test data the
line is not used (section 5).

**Output:** `segments_trainval.pkl` and `segments_test.pkl`, one row per segment. About half a minute.

## 4. The library (`library.py`)

**Input.** The labelled rows.

**What it holds.** Small on purpose: medians and spreads, with fixed lower bounds on every spread so that four
emissions cannot produce a falsely tight signature.

* **Marker class per radio:** the most common class of its segments.
* **Slots** (`slots_from_train`). Per training run, the median offset of D03 and of D05 relative to D02 in ppm, then
  the median over runs. They come from the Pluto recordings and are used for both receivers: **D03 +0.72 ppm,
  D05 -0.69 ppm**. The HackRF read D05 at -0.28 ppm in training, but that was its LO drifting in the minutes between
  two recording blocks, not a different constellation.
* **Signatures per radio** (`Library.fit`): Pluto idle floors (spread at least 0.5 dB), HackRF drift slope from the
  warm runs (at least 3 ppb/s), HackRF log wander (at least 0.08).
* **Finer signatures for D01 and D04 per receiver** (`tone114_sigs`): notched floors, slope and wander for the
  acceptance gate.

## 5. Decisions per domain (`rules.decide`, stage `decide`)

<p align="center"><img src="assets/decision_hierarchy.svg" width="100%" alt="Decision per domain"></p>

**Input.** The test rows, the stage 2 readings, the library.

### 5.1 Final marker class (`markers.markers_v5`, `lines.line_markers`)

Tone and comb classes are kept from stage 3. The line test is replaced by the coherent reading:

| Quantity | Threshold | Constant |
|---|---|---|
| line deviation | 1 to 40 Hz | `LINE_DEV_MIN`, `LINE_DEV_MAX` |
| local noise, deviation / 10^(excess/20) | at most 1 Hz per bin | `LINE_NOISE_MAX` |
| excess over the local median | at least 15 dB | `LINE_EXC` |
| or, with the first two met: harmonic pair strength | at least 12 dB (Pluto), 10 dB (HackRF) | `PAIR_THR` |
| coarse reading, accepted on the Pluto at 446 MHz only | more than 12 dB | `welch_pluto446` |
| weak line (for grouping only) | excess at least 12 dB but under 1 Hz | `WEAK_EXC` |

Tone and comb segments are never given the line class. A comb near 70 Hz has a harmonic that can fall into the
search window.

### 5.2 Adopting lineless tails of D02 (`rules.chain_adopt`)

D02 switches its line off about 20 s after key-up, so its later segments have no line. A toneless segment
**without a key-up** within **0.034 ppm** (15 Hz at 446 MHz, `CHAIN_PPM`) of a group of line segments is adopted as
D02, but only if that group has at most **ceil(0.5 × number of line segments)** such candidates (`DUTY_CAP`). The
cap comes from the timer: about four segments with the line for every two without. If far more lineless segments sit
at D02's offset than the timer can explain, a second toneless radio is there, and none is adopted. A segment with a
key-up and no line is never D02: the line was on from the first half second in every training key-up.

### 5.3 Anchor and relative ppm (`rules.assign_v5`)

The **anchor** of a domain is the median carrier offset, in ppm, of its line segments. Every segment gets
`rel_ppm` = its offset minus the anchor. If a domain has no line segment at all, the median of the 123 Hz class
minus -0.69 ppm is used. If it has neither, there is no anchor and nothing toneless can be named.

### 5.4 LO stability (`LO_SPREAD`)

If the offsets of the 123 Hz class, or of the line class, spread by **0.3 ppm or more** inside the domain (5th to
95th percentile, classes with at least 10 segments), the receiver's own oscillator was moving during the session.
Then the slot for toneless segments is switched off in that domain. On the challenge data this flagged the Pluto at
149 MHz.

### 5.5 The hierarchy

Order of evidence: 123 Hz tone, 114.8 Hz tone, D02 line, D03 slot, unknown.

**123 Hz tone → D05**, unless `rel_ppm` is outside **-0.69 ± 0.6 ppm** (`RETRACE`), or, on the Pluto at 446 MHz,
the notched floors are more than 3 spread units from D05's. Then another radio is using D05's setting.

**114.8 Hz tone → D01, D04 or unknown.**

1. The library picks the nearer of the two radios (`rules.tone114_decide`). The segment must also be accepted by
   that radio: drift and wander on the HackRF, notched floors on the Pluto at 446 MHz, each within 2.5 spread units
   (`TAU_DH`, `TAU_F`). If not, it is unknown: a third radio with the same setting should not be forced onto one of
   the two.
2. Where `wander_g` exists, it replaces the choice (`rules.wander_decision`): the mean of log `wander_g` over the
   segment's carrier chain, without the segments that contain a key-up. Above **0.19 Hz** is D01, below is D04
   (`WANDER_THR`).
3. `rel_ppm` must be inside **-4.5 to -0.9 ppm** (`D14_SLOT`), the range these two warm-up-drifting radios cover.

**D02 line or adopted tail → D02.**

**Toneless (plain, comb or weak line) → D03 or unknown.** Only if the domain's LO is stable:

1. The toneless segments are sorted by `rel_ppm` and cut into groups wherever two neighbours are more than
   0.067 ppm apart at 446 MHz or 0.034 ppm at 149 MHz.
2. A group can claim the slot if it has at least **3 segments** (`MIN_CHAIN`) and its median is inside
   **+0.72 ± 0.6 ppm**.
3. Only the group **nearest the slot centre** is D03. A second group inside the slot stays unknown: one radio has
   one offset in one session.
4. On the Pluto at 446 MHz a D03 call is withdrawn if its notched floors are grossly off (more than 1.5 units, with
   the spread set to at least 1 dB).

**Where the LO is unstable**, the comb class takes the decision that the same class got on the other receiver at the
same frequency (if most of it was called D03 there). All other toneless segments stay unknown.

**Output:** `pred`, `rel_ppm`, `lo_ok`, the anchor source and the reason columns.

## 6. The unknown score (`score.score`)

<p align="center"><img src="assets/score_model.svg" width="640" alt="The unknown score of one test segment"></p>

**Input.** The decided rows, the labelled rows, `data/tuned.json`.

**Algorithm.** For each segment, every library radio whose marker class matches is a candidate. Per candidate, the
evidence is collected in spread units (z):

| Term | What | Weight |
|---|---|---|
| `z_c` | offset to the candidate's slot | 0.25 |
| `z_s` | drift slope | 0 |
| `z_r` | log carrier wander | 2 |
| `z_f` | notched floors, only on the Pluto at 446 MHz | 2 |
| `x` | collision: how much nearer the segment sits to the slot of a radio it cannot be | 2 |
| `z_l` | weakness of the D02 line on the Pluto | 1, fixed |

The slot term's spread is widened by a per-receiver tolerance (**HackRF 0.4 ppm, Pluto 0.1 ppm**), by the domain's
own slot error measured on D02 and D05, and on the test by a **0.35 ppm** retrace that the training runs do not
show. The weighted sum for the best candidate, D², goes through a logistic curve in log(1 + D²) with
a = 1.517 and b = -3.900. A segment with no candidate at all gets a very large D².

Then three adjustments:

* **Count excess.** Both receivers record the same emissions, so per frequency they should name each radio about
  equally often. If one receiver names a radio more often than the other's count supports, the surplus share raises
  p (weight 0.8).
* **A D02 segment with a confirmed line is not judged by its Pluto floors.** Floors track the signal-to-noise ratio,
  and the later session was noisier.
* **Floors on p** for calls that rest on a setting or on position alone: D03 by slot 0.25, D03 by class link 0.3,
  adopted D02 tail 0.3, D01/D04 on the HackRF 0.2, D05 outside the Pluto at 446 MHz 0.2. A D01/D04 call on the
  HackRF with a small likelihood ratio between the two gets at least 0.8.

**Output.** `unknown_score` = 0.5 + 0.5 p for a segment predicted unknown and 0.5 p for one predicted known. So every
predicted unknown ranks above every predicted known, and inside each block the evidence orders the segments.

**Where the weights come from.** They were fitted on the labelled half only, by simulated hold-out: each radio and
each pair of radios treated as unseen in turn, with one run held out, with and without the receiver held out, and
with and without the held-out radio copying a known radio's settings (98 cases). The slope weight came out as zero.
The retrace, the count-excess weight and the floors on p were set by hand, because nothing in the labelled half can
exercise them. [Results](results.md#the-unknown-score) has the numbers.

## 7. Clusters of unseen radios (`clusters.py`, stage `cluster`)

<p align="center"><img src="assets/unknown_clustering.svg" width="560" alt="Grouping the segments predicted unknown into emitters"></p>

**Input.** The segments predicted unknown.

**Algorithm.** Inside a domain, the unknown segments of one marker class are sorted by `rel_ppm` and cut where two
neighbours are further apart than a gap: 0.1 ppm on the Pluto at 149 MHz (its LO was moving), 0.034 ppm on the
HackRF at 149 MHz, 30 Hz at 446 MHz, and twice that for the drifting radios with the 114.8 Hz tone. On the HackRF, a
toneless group with a broad bump at 3976 Hz in the coarse spectrum is kept apart from flat ones.

Groups from different domains are joined when they have the same class, each is the other's best match, and their
medians differ by at most sqrt(s_a² + s_b² + 0.35²) ppm, where s is the spread of the anchor segments in each
domain. Joined groups are named `U1`, `U2`, ... from the largest down. Ties are broken by name, so the ids do not
depend on Python's hash seed.

The grouping is by nearness of the measured offsets. It does not use the order of the segments in time.

**Output.** The `cluster` column, empty for segments predicted known.

**Plug-in.** `--clusters path/to/module.py:function` replaces this method. The function gets the scored test table
and returns a cluster id per segment.

## 8. Writing the CSV (`submission.write`)

One row per test window, in metadata order: `example_id`, `pred`, `unknown_score` (6 decimals), `cluster`. The file
is read back and checked with the organisers' `validate`, and every window of a segment must carry the same
prediction.

## Numerical details that matter

* The per-window features get the sample rate as a NumPy float64, which makes NumPy promote the float32 phase to
  float64. The line and pair readings get a Python float and stay in float32. The wander gets a float64 again.
  These choices are historical. They are kept because the differences reach the last digits of the features and the
  submitted numbers were made this way.
* The wander table is rounded to three decimals before the decision, for the same reason.
* The code assumes 200 kS/s in a few places (bin width 12.207 Hz) and that all labelled data is at 446.06875 MHz.

## Runtime

Measured during the challenge week on an 8-core laptop that was busy with other jobs.

| Stage | Time on the full data (6636 windows, 680 segments) |
|---|---|
| 1 features | about 0.19 s CPU per window: roughly 21 min with one process, 11 min with two (estimate) |
| 2 testraw | 155 s with two processes (0.37 s per segment) |
| 3 evidence | 32 s |
| 4 decide, 5 cluster | under 1 s |

A measurement of one 5 s segment on one throttled core, all stages, took 2.2 s.

Next: [Domain knowledge](domain-knowledge.md) explains why these measurements mean what we say they mean.

# Architecture

[← Back to the README](../README.md) · Previous: [Beginner's guide](beginners-guide.md) · Next: [How it works](how-it-works.md)

<p align="center"><img src="assets/pipeline_overview.svg" width="900" alt="Pipeline at a glance: measure, anchor, group, decide"></p>

The system has two halves. The **measuring half** reads raw I/Q and knows nothing about the five radios: it turns
every 5 s segment into a row of numbers. The **deciding half** never touches a sample: it works on those rows, per
receiver and band, and this is where the labelled data and all thresholds live. The split keeps the expensive part
simple and repeatable, and it means every rule can be rerun in under a second.

## The detailed pipeline

<p align="center"><img src="assets/pipeline.svg" width="760" alt="Detailed pipeline: release, window features, test segment readings, segment evidence, library, decisions per domain, unknown score, clusters, submission"></p>

Teal boxes measure, amber boxes decide, white boxes with a teal border are files. The same colours are used in every
diagram on these pages.

## Every stage with its input and output

| Stage | Input | Algorithm | Output | Key settings |
|---|---|---|---|---|
| 1 Window features | every 0.5 s window of every split | FM demodulation; median instantaneous frequency over the unfaded samples; 25 Hz low-pass of the frequency, 50 points per window; Welch spectra of frequency, envelope and their coherence in 64 log bands; median spectra per segment | per window: carrier offset, slow track, band bank, envelope CV; per segment: I/Q, FM and AM spectra at 12.2 Hz | signal window if envelope CV < 0.3 |
| 2 Test segment readings | the 10 windows of each test segment, in time order | one FFT over the whole 5 s of the demodulated signal (0.2 Hz bins); peak search near 3976 Hz and 7952 Hz; list of all narrow lines with a harmonic at exactly 2f; continuous 100 Hz carrier track, quadratic detrend, residual spectrum | line deviation in Hz, its frequency and excess; harmonic pair strength; wander in three bands; carrier chain | line: 3965-3985 Hz, 1-40 Hz deviation, ≥ 15 dB |
| 3 Segment evidence | stage 1 files | median over a segment's signal windows; outlier-resistant quadratic fit of the carrier track; tone and comb from the median FM spectrum; idle floors from the quietest half of the windows; notched floors | one table row per 5 s segment, with its marker class | tone classes: 114.8 Hz with 200-600 Hz deviation, 123.0 Hz with > 1000 Hz |
| Library | labelled rows | marker class per radio (most common); slot centres of D03 and D05 relative to D02 per run; median and spread of drift, wander and floors | signatures and slots | spreads have fixed lower bounds |
| 4a Decisions | test rows, stage 2 readings, library | per domain: anchor on the D02 line, relative ppm, LO stability check, tail adoption, hierarchy by marker class, one group per slot, wander pooled per carrier chain | `pred` per segment, reason columns | slots ±0.6 ppm; wander 0.19 Hz; LO spread 0.3 ppm |
| 4b Unknown score | decided rows, library, `data/tuned.json` | weighted sum of squared z distances to the best candidate radio; logistic curve; count check across receivers; floors for weakly supported calls | `unknown_score` in 0 to 1 | weights 0.25 / 0 / 2 / 2 / 2 |
| 5 Clusters | rows predicted unknown | sort by relative ppm and cut at gaps, per domain and class; join mutual best matches across domains | `cluster` id, CSV | gaps 0.034 to 0.1 ppm |

[How it works](how-it-works.md) explains each row in full.

## The modules

<p align="center"><img src="assets/system_architecture.svg" width="860" alt="The package plathfp, grouped by what each module is for"></p>

| Part | Code | What it does | Why it is built this way |
|---|---|---|---|
| Reading | `io.py` | Memory-maps the window array, reads the metadata, builds the 5 s segment key. Can read the array straight out of the release tar | The arrays are 2.6 GB. Mapping them out of the tar saves unpacking them |
| Demodulation | `demod.py` | Instantaneous frequency in three variants, carrier offset of a window, the signal gate | The three variants differ in data type and clean-up. They are kept apart because each measurement was tuned with its own, and the last digits matter for reproducing the submitted numbers |
| Carrier over time | `carrier.py` | Slow track per window, drift fit per segment, continuous track and wander per segment, carrier chains | Drift and wander are the same curve at two time scales. The wander needs the track in one piece: filtering window by window leaves an edge transient every 0.5 s that swamps the band |
| Spectra | `spectra.py`, `specfeatures.py` | Band bank per window; median spectra per segment; about 100 features of those spectra, of which the rules read six | The wide table is left over from the search for traits. The layout is part of the pipeline, so it stays |
| D02's line | `lines.py` | Coarse level in the median spectrum; coherent reading in Hz; harmonic pair; the yes/no gate | A level in dB cannot tell a strong line from a weak trace on a quiet receiver. A deviation in Hz can |
| Tones | `tones.py` | Strongest sub-audio line and its deviation; wander of the segments with the 114.8 Hz tone | Only those segments need the D01/D04 decision |
| Floors | `floors.py` | Idle floors over the quietest windows; floors with narrow lines notched out | Floors follow the signal-to-noise ratio and the receiver, so they are trusted only where they were learned |
| Stage drivers | `features.py`, `tables.py` | Loop over segments in worker processes, write the stage files, join everything into one row per segment | The only code that knows file names. Results do not depend on the number of workers |
| Marker class | `markers.py` | Sorts a segment into one of six classes: two tone classes, comb, line, weak line, plain | The class decides which radios a segment can be at all |
| Library | `library.py` | Signatures per radio and the ppm slots, fitted on the labelled rows | Small on purpose: medians and spreads, nothing that could memorise four emissions |
| Rules | `rules.py` | Anchor, LO check, tail adoption, hierarchy, slots, wander decision | One function per rule, each with its threshold as a named constant at the top of the file |
| Score | `score.py`, `data/tuned.json` | Evidence distance to the best candidate, logistic mapping, adjustments | The only fitted model in the package: six weights, two tolerances and a two-parameter curve |
| Clusters | `clusters.py` | Groups of unknown segments, linked across domains; plug-in hook | The weakest part, so it is replaceable from the command line |
| Output | `submission.py`, `metrics.py` | Writes the CSV, reads it back and validates it with the organisers' code | A malformed upload costs a submission slot |
| Synthetic radios | `synth.py` | Simulates handhelds and two receivers, writes a release in the organisers' layout | Tests and the example run without the challenge data |

## Who imports whom

<p align="center"><img src="assets/module_dependencies.svg" width="700" alt="Imports inside plathfp"></p>

The measuring modules at the right import only each other and `io`. Nothing in them reads a label. `rules`, `score`
and `clusters` import no module that reads raw I/Q.

## Files on disk

<p align="center"><img src="assets/stage_files.svg" width="520" alt="What each stage reads and writes in the work folder"></p>

Stage 1 is the slow one (about 0.19 s of CPU per window). After it has run once, stages 3 to 5 take about half a
minute together, which is what made it practical to test a rule change against all four test domains at once.

## The data model

<p align="center"><img src="assets/data_model.svg" width="520" alt="Data model from a window in the release to a row in the submission"></p>

A segment is the unit of every decision. All ten windows of a segment get the same label and the same score.

## The decision in one diagram

<p align="center"><img src="assets/decision_hierarchy.svg" width="100%" alt="Decision per domain as an activity diagram"></p>

The upper box runs once per domain and uses only unlabelled test segments. The lower box runs per segment. Every path
that does not end in positive hardware evidence ends in `unknown`.

## Decisions we tested and kept

* **Relative ppm instead of absolute offset.** Adding the absolute offset back to the feature set lowered accuracy on
  a held-out run from 0.962 to 0.918 and raised false alarms on known radios from 0.026 to 0.067.
* **The line in Hz instead of dB.** At the new site one receiver shows a trace of 0.3 to 0.7 Hz near the same
  frequency on other radios, at 15 to 27 dB over its quiet floor. D02's real line is about 4 Hz. A gate in dB mixed
  them up; a gate in Hz does not.
* **One continuous carrier track for the wander.** The per-window version had D01 right 11 % of the time across
  receivers. The continuous one gives 0.93 and 0.97 in the two directions.
* **Unknown by default.** An earlier version fell back to the nearest known radio when nothing fitted, and called an
  unseen radio with copied settings a known one almost every time.
* **Per-domain decisions.** Which receiver has the steadier LO flipped between the training session and the test.
  Deciding each receiver and band on its own, with its own anchor and its own stability check, covers both cases.

## Decisions we tested and did not ship

* **A receiver line as a marker for D02.** It carried the HackRF results in training and was dropped anyway. See
  [What didn't work](what-didnt-work.md#the-hackrf-line-at-6858-khz).
* **A channel filter before demodulation.** A ±10 kHz filter moves the working range of offset, drift and wander
  down by about 10 dB of signal-to-noise ratio. It needs new raw features and came too late.
* **Any neural network.** See [What didn't work](what-didnt-work.md#neural-networks-learned-the-receiver).

## Diagram sources

Every diagram is PlantUML, in `docs/diagrams/`, with one shared style file.

| Diagram | Source | Shows |
|---|---|---|
| `assets/pipeline_overview.svg` (and `.png`) | `pipeline_overview.puml` | the four steps, for slides |
| `assets/pipeline.svg` | `pipeline.puml` | the five stages with files and thresholds |
| `assets/core_idea.svg` | `core_idea.puml` | measurements, then unsupervised grouping |
| `assets/system_architecture.svg` | `system_architecture.puml` | modules by purpose |
| `assets/module_dependencies.svg` | `module_dependencies.puml` | imports inside the package |
| `assets/stage_files.svg` | `stage_files.puml` | files per stage |
| `assets/data_model.svg` | `data_model.puml` | window, segment, decision, submission row |
| `assets/decision_hierarchy.svg` | `decision_hierarchy.puml` | the decision per domain |
| `assets/score_model.svg` | `score_model.puml` | the unknown score |
| `assets/unknown_clustering.svg` | `unknown_clustering.puml` | grouping of unseen radios |
| `assets/anchoring.svg` | `anchoring.puml` | why relative ppm cancels the receiver |
| `assets/physics_traits.svg` | `physics_traits.puml` | trait, cause, what it survives |
| `assets/domains.svg` | `domains.puml` | labelled and test domains |
| `assets/validation_protocol.svg` | `validation_protocol.puml` | how the method was checked |

Render them again from the repository root (needs Java, PlantUML and Graphviz):

```bash
java -jar plantuml.jar -tsvg -o ../assets docs/diagrams/*.puml
java -jar plantuml.jar -tpng -Sdpi=220 -o ../assets docs/diagrams/pipeline_overview.puml
```

`docs/diagrams/style.iuml` holds the palette: navy `#0B1F3A` for text and borders, teal `#0E7C86` for data and
processing, amber `#E8A317` for decisions and thresholds, slate `#5B6770` for notes, light grey `#EEF1F4` for fills.

Next: [How it works](how-it-works.md) has every detail.

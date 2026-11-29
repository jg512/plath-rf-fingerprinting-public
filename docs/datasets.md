# Datasets

[← Back to the README](../README.md) · Previous: [Declarations](declarations.md) · Next: [References](references.md)

| Dataset | Used for | In this repository? | Terms |
|---|---|---|---|
| PLATH RF fingerprinting challenge release | everything: the library, the rules, the test | **no** | challenge use only, no passing on |
| CommRad RF | tolerances only (how far crystals of same-model radios spread and move) | no | CC BY 4.0 |
| Synthetic radios (`plathfp/synth.py`) | tests and the example | generated on demand | ours, MIT |

## The challenge release

<p align="center"><img src="assets/domains.svg" width="640" alt="Labelled domains and test domains"></p>

**Who made it.** PLATH (Plath GmbH & Co. KG) recorded it for the RF fingerprinting challenge at EDTH Berlin 2026 and
handed it to the teams with a starter kit.

**Why it is not here.** The dataset has its own terms of use. In short: it may be used to take part in the
challenge, and neither the dataset nor any part of it, converted or derived, may be given to anyone outside the
team. Results such as figures, metrics, code and models may be shown. We read "derived files" strictly, so this
repository holds no recordings, no labels, no metadata, no per-segment tables, no submission files and no segment
ids. Please do not ask us for a copy. For the data, the starter kit and the exact terms, go to the organisers:
[rf-fingerprinting.fun](https://rf-fingerprinting.fun).

**What is in it** (described in our words; the organisers' dataset document is the reference):

| | |
|---|---|
| Transmitters | handheld analogue FM radios, 12.5 kHz channel, low power; the same physical radios in both sessions |
| Content | live speech |
| Receivers | HackRF One (8 bit, manual gain) and ADALM-Pluto (12 bit), recording at the same time |
| Signal | complex baseband centred on the channel, about 200 kS/s, cut into windows of 0.5 s |
| Normalisation | each transmission is scaled to its peak, so the absolute received level is gone |
| Key-up | 50 ms before each transmission is kept, so the turn-on is inside the first window, and flagged |

| Session | When and where | Channel | Used for |
|---|---|---|---|
| 1 | one day, indoor lab | 446.06875 MHz (PMR446) | train, val, and the test condition "same site, later" |
| 2 | about three weeks later, another site | 149.100 MHz | the test condition "new site, frequency and day" |

| Split | Windows | Segments of 5 s | Labels |
|---|---|---|---|
| train (runs 1 to 3) | 1855 | 261 together with val | D01 to D05 |
| val (run 4) | 591 | | D01 to D05 |
| test | 4190 | 419: 164 at 446 MHz, 255 at 149 MHz | none; contains unseen radios |

In the labelled part there are 38 transmissions (20 on the HackRF, 18 on the Pluto), about 30 s each, which is about
four independent emissions per radio. Not every radio appears in every session or condition.

**Layout the pipeline expects:**

```
release/
  train/  X.npy  meta.csv
  val/    X.npy  meta.csv
  test/   X.npy  meta.csv
```

`X.npy` is int16 with shape (windows, samples, 2) for I and Q. `meta.csv` has one row per window: the id to submit
under, the row in `X.npy`, the segment id, the position of the window in its segment, the key-up flag, the receiver,
the channel frequency and the sample rate. Train and val also have the label and the run.

```bash
python -m plathfp.run --data release --out submission.csv --workers 2
```

**Saving disk space.** The release tar is not compressed, so the arrays can be read where they are. Write a small
reference file next to each `meta.csv` and skip unpacking the 2.6 GB of arrays:

```python
from plathfp.io import write_tarref
for split in ("train", "val", "test"):
    write_tarref("rf-challenge-release.tar", f"release/{split}/X.npy", f"release/{split}/X.npy.tarref")
```

Check the tar against the organisers' checksum file first.

**Pitfalls the organisers warn about, and where each one bit us:**

| Their warning | Our experience |
|---|---|
| The carrier offset is the obvious feature and a trap | [The absolute carrier offset](what-didnt-work.md#the-absolute-carrier-offset) |
| The two receivers differ | [Neural networks learned the receiver](what-didnt-work.md#neural-networks-learned-the-receiver) |
| Settings such as CTCSS are not hardware | [CTCSS is a firmware setting](domain-knowledge.md#7-ctcss-is-a-firmware-setting-not-hardware) |
| Signal level depends on placement | level features are used on one receiver, as a gross check only |
| Some windows hold no signal | the envelope gate in stage 1 |
| Few radios: easy to overfit | [Limits](limits.md) |

## CommRad RF

Zahid et al., *Data in Brief* 59 (2025) 111387. Zenodo record
[`10.5281/zenodo.14192970`](https://doi.org/10.5281/zenodo.14192970), CC BY 4.0.

Short recordings of 27 analogue FM handhelds (Cobra, ICOM, Retevis, Samcom, Uniden) on one receiver, mostly speech,
over several weeks. It is the only public set of analogue FM handhelds we found.

**What we used it for:** four things that one training session cannot give
([Domain knowledge](domain-knowledge.md#12-what-the-external-dataset-contributed)): the spread of the crystal offset
among same-model units, the movement of one unit within a session and across days, how noise floors follow the
signal-to-noise ratio, and whether units of one model share a spectral line. The first three set the ±0.6 ppm
tolerance and the decision to distrust floors.

**What we did not do:** train on it, tune thresholds on it by search, or read it from any code in this repository.

**Things to know if you use it:**

* Each file is stored as a stereo WAV whose two channels are identical; the single stream is interleaved I and Q at
  50 kS/s.
* About a third of the files are exact duplicates. Remove them by content hash before any statistics.
* The samples are coarsely quantised (about 5 bits). Noise floors above a few kHz are limited by that.
* The centre frequency per file is not in the file names. We assumed 155 MHz, which puts an error of up to 12 % on
  every ppm value.
* A few folders are unusable (a header with 0 Hz, a unit recorded on another channel).

## Synthetic radios

`plathfp/synth.py` simulates narrow-band FM handhelds so that tests and examples run with no challenge data. Nothing
in it comes from the recordings. Each simulated radio has the traits the pipeline measures, set by hand: a crystal
offset in ppm, a drift while keyed, slow carrier wander, an optional CTCSS tone, an optional narrow line with its
harmonic and a timer, an optional sub-audio comb. Two simulated receivers see every emission with their own LO error
and noise level. The simulated HackRF also has a spur that looks like a D02 trait in the training session, so that
the trap of the real data is in the test data too.

```python
from plathfp.synth import Radio, fm_signal, make_release
z = fm_signal(Radio("demo", ctcss=(114.8, 357.0)), seconds=5.0, carrier_hz=-250.0)
make_release("synthetic_release/release", seed=1, with_unstable_lo=True)   # train/ val/ test/ like the real release
```

`make_release` writes a training session at 446 MHz with five radios, a later session at 446 MHz and one at 149 MHz
with unseen radios, a radio with a copied tone setting, and a receiver whose LO moves. About 650 MB.

The synthetic data shows that the code paths work. It is far cleaner than real recordings and proves nothing about
accuracy.

Next: [References](references.md).

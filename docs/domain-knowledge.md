# Domain knowledge

[← Back to the README](../README.md) · Previous: [How it works](how-it-works.md) · Next: [Results](results.md)

The what, why and how of the physics behind every trait the pipeline uses or refuses to use. Numbers marked
*measured* come from the challenge recordings. Numbers marked *external* come from data sheets, firmware sources or
the CommRad RF dataset ([References](references.md)). Where something is a guess, it says so.

<p align="center"><img src="assets/physics_traits.svg" width="800" alt="Trait, its cause, and whether it survives a new receiver or a new band"></p>

## 1. The radios

Five handheld analogue FM radios, labelled D01 to D05: 12.5 kHz channels, at most 0.5 W, the licence-free PMR446
class. All five are built around a single-chip transceiver of the RDA1846 / AT1846S family, a chip found in many
low-cost handhelds. The same radios were used at 446.06875 MHz and at 149.100 MHz.

Two of them (D01 and D04) had bit-identical settings. We do not know the model names, and we do not need them.

## 2. What the chip does, and why it matters

**What.** The RDA1846 is a complete FM transceiver on one chip. A digital signal processor makes the audio, adds the
sub-audio tone and limits the deviation. Its output then **modulates the voltage-controlled oscillator (VCO)
directly**, and the VCO signal goes straight to the power amplifier. One crystal (26 MHz in common designs) is the
reference for the synthesiser and for the DSP clock.

**Why it matters.** Three consequences, each of which removes a whole family of fingerprinting features:

* **There is no I/Q modulator in the transmitter.** Fingerprinting papers on WiFi or LTE devices lean on I/Q
  imbalance, DC offset and carrier leakage. A radio that modulates its VCO directly has none of these. If a recording
  of such a radio shows I/Q imbalance or a DC term, **it belongs to the receiver**. Any feature built on them
  fingerprints the HackRF or the Pluto.
* **One synthesiser serves all bands.** The chip covers 400-520, 200-260 and 134-174 MHz from one VCO core, by
  dividing by 1, 2 or 3 (the division is our reading of the band table; the data sheet does not state it). At
  149.1 MHz the VCO runs near 447.3 MHz, almost the training frequency. So the crystal error in ppm carries over
  from one band to the other, but frequency noise in Hz at the output is three times smaller on the low band.
* **Everything periodic the DSP makes is derived from the same crystal.** The carrier and the CTCSS tone share one
  reference. The frequency register has a step of 62.5 Hz, and both channels used here are exact multiples of it, so
  the register adds no rounding offset.

Dual-band firmware for this chip family stores a separate reference trim per band (seen in the open-source OpenRTX
firmware). So the same radio may sit at a slightly different ppm on VHF than on UHF. One published measurement of a
radio of this class reads +0.28 ppm at 145 MHz and -0.16 ppm at 432 MHz. That is why slots must be wider across
bands than inside one session.

## 3. Crystal tolerance in ppm

**What.** A quartz crystal is cut to oscillate at a nominal frequency and misses it by a few parts per million. The
miss is set at manufacture (cut, load capacitance, a factory trim) and then moves slowly with temperature, supply
voltage and age. Every frequency the radio produces is off by the same fraction. A 1 ppm error is 446 Hz at
446 MHz and 149 Hz at 149 MHz, which is why offsets must be compared in ppm and never in Hz.

**How large.** Manuals for this class of radio quote about ±2.5 ppm. Radios of one model do not spread evenly over that range,
because the factory trims them:

| Same-model group (*external*, CommRad RF) | Spread of unit medians |
|---|---|
| 5 professional ICOM units | 0.086 ppm |
| 8 Samcom units | 0.46 ppm |
| 8 Uniden units | 0.37 ppm |

Out of 68 same-brand pairs, 3 (4 %) sat within 0.05 ppm of each other, 7 (10 %) within 0.1 ppm and 20 (29 %) within
0.2 ppm. So the offset is a good trait but not a unique one: **close twins are normal**.

**Measured here**, relative to D02 on the Pluto in the training session:

| Radio | Offset relative to D02 | Run-to-run spread |
|---|---|---|
| D03 | +0.72 ppm | 0.01 ppm |
| D05 | -0.69 ppm | 0.02 ppm |
| D04 | -2.90 ppm | 0.10 ppm |
| D01 | -2.46 ppm | 0.65 ppm |

## 4. Why relative ppm to an anchor radio is rigid within a session

<p align="center"><img src="assets/anchoring.svg" width="820" alt="Why the offset relative to an anchor radio does not depend on the receiver"></p>

**What a receiver reads.** The receiver mixes the signal down with its own local oscillator (LO), which has its own
crystal and its own error. The measured carrier offset of radio *k* is, in ppm,

    measured_k  =  crystal error of radio k  -  LO error of the receiver

The second term is the same for every radio heard by that receiver around the same time. Take one radio as the
**anchor** and subtract:

    measured_k - measured_anchor  =  crystal error of radio k  -  crystal error of the anchor

The receiver is gone. What is left depends on two crystals in two handhelds lying in the same room, at the same
temperature, minutes apart. Neither moves much in that time, so the difference is **rigid**: D03 and D05 held their
places to 0.01 and 0.02 ppm over four runs. The same value comes out on the HackRF and on the Pluto, although the
two receivers disagree by several kHz in absolute terms.

**What breaks the rigidity.**

* **The receiver's LO drifting between recordings.** The anchor and the other radio are never on the air at the same
  instant. In the training session the difference between the two receivers' LOs moved by 25 to 30 Hz per minute
  (about 0.06 ppm per minute) at times. D05 was recorded six minutes after D02, and the HackRF therefore read it
  0.41 ppm closer to D02 than the Pluto did. For a long time we took that for a different constellation per
  receiver. It was drift.
* **Warm-up of the radio itself** (next section). D01 and D04 have no fixed place.
* **A new day, a new band, a power cycle** (section 6). The crystals themselves move.

**Which radio can be the anchor.** One that can be recognised without knowing its offset. D02 has a private line
(section 8), which makes it an anchor that can be found blind in any batch of recordings.

## 5. Warm-up drift

**What.** When the talk button is pressed, the power amplifier draws current and heats the board. The crystal's
frequency follows its temperature, so the carrier slides while the radio transmits.

**Measured.** D01 and D04 slide downward by 1.5 to 11 Hz per second. D02, D03 and D05 stay below 1 Hz per second.
In ppb per second on the HackRF, warm runs: D04 -15 ± 6, D01 -6 ± 6, the others -1 ± 3.

**Why it is only half a fingerprint.** The slope depends on how warm the radio already is. A cold D01 (first run of
the day) drifts like D04. Slope alone was right for 45 to 92 % of segments, depending on the run. So the
pipeline uses the slope to tell "the drifting pair" from "the stable three" and as a plausibility check, and never to
name a single radio.

## 6. Budgets: temperature, battery, day and band

The training data is one session. It cannot say how far a crystal moves overnight or between bands. Those numbers
had to come from outside:

| Effect | Size | Source |
|---|---|---|
| Stability within one session | 0.005 to 0.09 ppm per unit | *external*, CommRad RF |
| Day-to-day shift of a unit | median 0.07 ppm; 2 of 8 units ≥ 0.16 ppm; largest 0.64 ppm in a month | *external*, CommRad RF |
| Temperature and battery on one low-cost handheld | 0.1 to 0.4 ppm | *external*, test report |
| Retrace after power cycling (hysteresis) | 0.1 to 1 ppm | *external*, crystal oscillator tutorial |
| Per-band reference trim | a few tenths of a ppm (one unit: 0.44 ppm between 145 and 432 MHz) | *external*, firmware and one measurement |
| Relative offsets of two cheap units across days | one pair went from -0.23 to +0.44 ppm in a month | *external*, CommRad RF |

From these we set one tolerance: **±0.6 ppm** around a slot for a new day or band. Below about 0.4 ppm a shift says
nothing; above about 1 ppm it is another radio. *Measured* on the test under our own labelling: the radio with D05's
tone sat 0.48 ppm from D05's slot at 149 MHz, and the candidate for D03 sat 0.31 to 0.33 ppm from D03's slot at both
sites.

Two things follow. First, **the offset is an index, not an identity**: across sessions, 0.05 ppm of closeness proves
nothing, in either direction. Second, **inside one session** it resolves very finely (two units 0.048 ppm apart were
separated 93 % of the time in the external data). That is why the pipeline groups segments within a session and
lets only one group claim a slot.

## 7. CTCSS is a firmware setting, not hardware

**What.** CTCSS (continuous tone-coded squelch) is a tone between 67 and 254 Hz sent underneath the speech. A
receiving radio opens its loudspeaker only if it hears the tone it is set to. The user picks the tone from a menu or
with a programming cable.

**Measured.**

| Radio | Tone | Deviation of the tone |
|---|---|---|
| D01, D04 | 114.82 Hz | 358 Hz |
| D05 | 123.00 Hz | 1426 Hz |
| D02, D03 | none | |

**Why it cannot identify a unit.** The chip synthesises the tone digitally from the carrier crystal, in steps of
0.01 Hz. Two radios with the same setting produce the same tone: D01 read 114.810 Hz and D04 114.809 Hz, with the
same jitter. The only unit-specific part is the crystal error, and 1 ppm of 114.8 Hz is 0.1 mHz, far below what 5 s
can resolve. The deviation is a setting as well, and it reads the same on both receivers to 0.05 %. Even the end of
a transmission is firmware: both D01 and D04 replace the tone by a 55 Hz tone for the last quarter second.

**How the pipeline uses it.** As a way to narrow the candidates, never as proof. A segment with D05's tone must also
sit in D05's slot. A segment with the 114.8 Hz tone must sit where D01 and D04 can be, and must fit one of them in
drift, wander or floors. The challenge organisers warn about exactly this, and they were right: at the new site
nothing guarantees that a radio still has the setting it had in training.

**Does the method survive without settings?** On the labelled data, yes: with tone and deviation removed, the
macro-F1 with one radio held out goes from 0.910 to 0.865 ([Results](results.md#shortcut-ablation)).

## 8. D02's private line near 3976 Hz

**What.** In the demodulated signal of D02 there is a narrow line near 3976 Hz, with a second one at exactly twice
that frequency. Its FM deviation is about 4 Hz (1.4 to 4.3 Hz while on), which is 25 to 44 dB over the local floor
on the Pluto. No other radio in the training data shows it: 0 false alarms in 209 segments of the other four.

**It is on a timer.** The line switches on 0.5 s after key-up and off about 21 s later, in 4 of 4 long training
transmissions. An early, wrong reading ("off in the first 5 s") came from a 10-window FFT smearing the switch-on.

<p align="center"><img src="assets/fig1_d02_line_timer.png" width="700" alt="D02's line per 0.5 s window after key-up"></p>

**It is free-running.** Its frequency moved from 3976.1 to 3978.6 Hz between the first and the fourth run, at up to
6 Hz per minute, while D02's crystal held its place to 0.013 ppm. A shift of 1 to 3 Hz at 3976 Hz is 250 to 750 ppm.
Nothing derived from a crystal moves that much. At 149 MHz the line sat at 3963 to 3975 Hz. So the source is some
separate oscillator on the board, probably an RC-timed one, leaking into the modulator. Our best guess for the
timer is a display backlight that switches off after 20 s. That is a guess, and it matters: if the backlight is a
menu setting, then "no line" is a setting too ([Limits](limits.md)).

**Why it must be measured in Hz, not dB.** At 149 MHz the Pluto is quiet enough to show a trace of 0.3 to 0.7 Hz
near the same frequency on radios that are not D02, 15 to 27 dB above its floor. A threshold in dB took those for
D02. A threshold in Hz does not: D02's weakest on-state reading in training is 1.1 Hz.

**What each receiver sees.** In the training session the HackRF could not see the line at all (7.7 dB against 6.6 dB
for other radios). Its own LO noise sits about 20 dB above the transmitters in that part of the spectrum. At
149 MHz, and in the later 446 MHz session, the line was clear on both receivers.

**Other D02 traits that did not travel.** A broad bump at 3.3 kHz, present in 24 of 24 training segments of D02 and
in no other radio, was gone at 149 MHz. Of three D02 traits, only the line made it to the new band.

## 9. Short-term carrier wander, 1 to 20 Hz

**What.** After the warm-up drift is removed, the carrier still moves by a fraction of a Hz on a time scale of
tenths of a second. This is low-frequency noise of the transmitter's reference and VCO path.

**Measured.** As the geometric mean of the residual rms in 1-3, 3-8 and 8-20 Hz:

| Radio | Range | Median, HackRF / Pluto |
|---|---|---|
| D01 | 0.19 to 0.41 Hz | 0.32 / 0.28 Hz |
| D04 | 0.08 to 0.18 Hz | 0.12 / 0.12 Hz |
| D02, D03 | at the receiver's own floor: 0.05 to 0.08 Hz (HackRF), 0.03 to 0.06 Hz (Pluto) | |

**Why we believe it is the transmitter.** The same emission gives the same rms on both receivers, and the residuals
of the two receivers are partly coherent with each other (0.57 to 0.84 for D04). It does not follow the speech level (rank correlation between
-0.33 and +0.17) and it does not follow the signal-to-noise ratio (two transmissions at the same SNR read 0.10 to
0.19 Hz and 0.20 to 0.33 Hz).

**Why it splits D01 from D04.** They are the same model with the same settings. Tone, deviation, key-up shape and
tail are firmware and identical. Their offsets overlap because both drift. What is left is the noise of two
individual oscillators, and D01's is about 2.5 times larger.

<p align="center"><img src="assets/fig2_d01_d04_wander.png" width="760" alt="Continuous carrier wander of D01 and D04 on both receivers"></p>

**How it must be measured.** On one continuous track of the whole 5 s. Our first version filtered each 0.5 s window
on its own. The filter's edge transients then land every half second, right inside the 1 to 20 Hz band, and read
1.4 to 3.3 Hz where the true value is 0.12 to 0.26 Hz. Same physics, broken measurement
([What didn't work](what-didnt-work.md#wander-filtered-window-by-window)).

**What we do not know.** All of this is one session. Whether the ratio between two units holds across days,
temperatures and battery states is untested, and so is the spread of this trait across more units of the model.

## 10. The receivers: HackRF One and ADALM-Pluto

Both are hobby-grade software-defined radios with free-running crystal references. Each brings its own behaviour,
and all of it is nuisance.

| | HackRF One | ADALM-Pluto |
|---|---|---|
| ADC | 8 bit | 12 bit |
| Reference | crystal, drifts ppm over minutes when free-running | crystal, ±25 ppm initial, about 0.2 ppm per hour when warm (*external*) |
| LO in the training session | moved between recordings, up to about 1 ppm within a run | steady enough to resolve 0.01 ppm |
| LO in the test sessions | steady: the pinned radios read within 0.08 ppm of training | moved by 1 to 2 ppm inside each session |
| Phase noise | about 20 dB above the handhelds at 5 to 10 kHz: nothing of the transmitter is visible above 3 kHz | low enough to see the transmitters' own FM noise at 446 MHz |
| Own lines | a comb near 13 kHz that wanders; a line 68.58 kHz from the carrier | fixed lines at multiples of 1 kHz; at 149 MHz a spur that lands at 6.2 to 6.8 kHz |
| Gain control | manual | slow AGC in the training session: key-ups are distorted |

**Which receiver to trust flips from session to session.** In training the Pluto was the steady one. In the test it
was the HackRF. There is no way to know in advance, so the pipeline checks every domain by itself: if the radios
that can be recognised without their offset (the line class and the 123 Hz class) spread by 0.3 ppm or more, that
receiver's LO was moving and its slots are not trusted.

**Why I/Q imbalance, DC and floors are receiver traits.** The transmitter has no I/Q modulator (section 2), so
imbalance and DC come from the receiver's mixer and ADC. The noise floor above 3 kHz on the HackRF is its own LO
phase noise: the two receivers' recordings of the same emission are coherent in the speech band and not at all
above 3.6 kHz. A feature built on any of these separates recordings by receiver and by session. In the training
session each radio was recorded in its own block of a few minutes, so "session state of the receiver" and "radio"
are confounded, and such features look excellent until the conditions change.

**Receiver spurs can copy a radio's offset.** A fixed spur of the receiver sits at a fixed radio frequency. After
the signal is centred on the carrier and demodulated, the spur appears at "spur minus carrier". So its position in
the demodulated spectrum **encodes the carrier offset** of whichever radio is transmitting. In the training session
that makes it look like a per-radio line. Both of our worst traps are of this kind.

## 11. Key-up transients

**What.** In the first milliseconds after the talk button is pressed, the synthesiser settles and the carrier makes
a short excursion. Classic transmitter fingerprinting is built on this.

**Measured.** D02 ramps from -340 to +320 Hz over 8 ms at 446 MHz; D03 dips by 15 to 30 Hz. D05 shows a warm-up
chirp of +221 to +243 ppb at 100 ms where all other key-ups stay within -29 to +37 ppb.

**Why the pipeline does not use the shape.**

* There are about 20 usable key-ups, all on the HackRF. On the Pluto the slow AGC and noise lead-ins spoil them.
* The shape changes with the band: D02's ramp becomes a hump at 149 MHz.
* D01 and D04 share the same pattern, because the start-up sequence is firmware.
* The key-down is not in the data: 2 of 38 transmissions contain the carrier drop.

**What the pipeline does use** is the flag that a segment contains a key-up. A segment with a key-up and no D02 line
is not D02. The first second after a key-up is left out of the wander. A key-up segment is never adopted as a D02
tail and never continues a carrier chain.

## 12. What the external dataset contributed

CommRad RF (Zahid et al., 2025; CC BY 4.0) holds short recordings of 27 analogue FM handhelds of five brands on one
receiver. We read 3843 files, 2603 unique after removing exact duplicates, 2477 usable. We used it for four numbers
and nothing else:

1. how tightly same-model units bunch in ppm (section 3);
2. how stable a unit is within a session and how far it moves from day to day (section 6);
3. that idle noise floors follow the signal-to-noise ratio (correlation -0.77 to -0.89) and mark the session, not the
   unit: units recorded on the same day could not be told apart by their floors (median balanced accuracy about
   0.54), units recorded on different days separated perfectly;
4. that a model family can share a line whose exact frequency is unit-specific but wanders (every Uniden unit has
   one between 1.7 and 2.1 kHz). Presence of a line marks the model first and the unit second.

No model was trained on it, and no code in this repository reads it. The recordings are heavily quantised (about
5 bits) and their exact centre frequencies are not given, so the ppm values carry an error of up to 12 %.

Next: [Results](results.md).

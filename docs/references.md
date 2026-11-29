# References

[← Back to the README](../README.md) · Previous: [Datasets](datasets.md)

What the method builds on and where the outside numbers come from. Titles are given where we are sure of them;
otherwise authors, venue and year. Entries under "Related work" are from our reading notes of the challenge week:
check the original before quoting a number from them.

## The challenge

* **PLATH RF fingerprinting challenge**, EDTH Berlin 2026. Task, data, starter kit, scoring code and rules:
  [rf-fingerprinting.fun](https://rf-fingerprinting.fun). The scoring code is in `starter/evaluate.py` under the
  organisers' MIT licence.

## Data

* **CommRad RF.** Zahid et al., *Data in Brief* 59 (2025) 111387, doi:10.1016/j.dib.2025.111387. Data on Zenodo,
  [doi:10.5281/zenodo.14192970](https://doi.org/10.5281/zenodo.14192970), CC BY 4.0. Recordings of 27 analogue FM
  handhelds. Source of our tolerance budget for crystal offsets and of the finding that noise floors follow the
  session. See [Datasets](datasets.md#commrad-rf).

## The radios

* **RDA1846 data sheet** (RDA Microelectronics) and **AT1846S data sheet and programming guide** (Auctus). Single-chip
  FM transceiver: DSP modem, VCO modulated directly, one synthesiser for 134-174, 200-260 and 400-520 MHz, CTCSS
  made digitally. Source for "I/Q imbalance and DC are receiver traits" and for the band arithmetic.
* **OpenRTX**, open-source firmware for radios with this chip, [github.com/OpenRTX/OpenRTX](https://github.com/OpenRTX/OpenRTX),
  folder `platform/drivers/baseband`. Shows the 62.5 Hz frequency step, the 26 MHz reference mode and a reference
  trim stored per band.
* **PA3FYM**, measurement of a Baofeng UV-5R against a rubidium-referenced counter: +40 Hz at 145 MHz, -70 Hz at
  432 MHz. [qsl.net/pa2efr/manuals/Baofeng/RX-BaofengUV-5R.pdf](https://www.qsl.net/pa2efr/manuals/Baofeng/RX-BaofengUV-5R.pdf).
  One unit; the time between the two readings is not given.
* **J. R. Vig**, *Quartz Crystal Resonators and Oscillators for Frequency Control and Timing Applications: A
  Tutorial*. Retrace after power cycling, ageing, temperature behaviour of crystal oscillators.
* **Oona Räisänen (windytan)**, "CTCSS fingerprinting: a method for transmitter identification", 2016,
  [windytan.com](https://www.windytan.com/2016/10/ctcss-fingerprinting-method-for.html). Mean tone frequency and
  tone level separate handhelds where the tone has its own, less accurate clock. On the DSP radios here the tone
  comes from the carrier crystal, which is why it did not separate our units.

## The receivers

* **HackRF One**: discussion of its phase noise and clock generator in the project's issue tracker,
  [github.com/greatscottgadgets/hackrf/issues/889](https://github.com/greatscottgadgets/hackrf/issues/889), and of
  USB-related spurs in issue 1547.
* **ADALM-Pluto**: Analog Devices wiki, phase noise and frequency accuracy,
  [wiki.analog.com/university/tools/pluto/users/phase_noise](https://wiki.analog.com/university/tools/pluto/users/phase_noise).
  ±25 ppm initial accuracy, about 100 Hz of drift per hour near 500 MHz once warm.

## Methods used in the code

* **Spectral estimates.** P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra: a
  method based on time averaging over short, modified periodograms", *IEEE Trans. Audio and Electroacoustics*, 1967.
  Used for the band bank and the segment spectra (`scipy.signal.welch`).
* **FM demodulation** by the phase difference of successive samples (the polar discriminator), and zero-phase
  Butterworth filtering (`scipy.signal.sosfiltfilt`): standard practice, any DSP textbook.
* **Fits that ignore outliers.** Iteratively reweighted least squares, and the median absolute deviation (times
  1.4826) as a spread estimate: standard practice in statistics.
* **Score calibration.** J. Platt, "Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods", 1999. The logistic mapping of the evidence distance.
* **Cluster score.** L. Hubert and P. Arabie, "Comparing partitions", *Journal of Classification*, 1985. The
  adjusted Rand index used by the organisers for the grouping of unseen radios.
* **Cross-spectrum of two receivers.** E. Rubiola and F. Vernotte, "The cross-spectrum experimental method",
  arXiv:1003.0113. The idea behind checking the wander on two receivers at once: what both see is the transmitter.

## Related work

Transmitter fingerprinting of FM and other narrow-band radios:

* K. J. Ellis and N. Serinken, "Characteristics of radio transmitter fingerprints", *Radio Science*, 2001. Turn-on
  transients of VHF FM radios; phase profiles are more stable than amplitude profiles.
* J. Hall, M. Barbeau and E. Kranakis, "Detection of transient in radio frequency fingerprinting using signal
  phase", 2003.
* Ge et al., *Bulletin of the Polish Academy of Sciences: Technical Sciences* 71(4), 2023. Ten same-model handhelds,
  one session.
* Zhao et al., *Bulletin of the Polish Academy of Sciences: Technical Sciences* 66(1), 2018. Geometry of the
  oscillator warm-up curve as a fingerprint.
* V. Brik, S. Banerjee, M. Gruteser and S. Oh, "Wireless device identification with radiometric signatures",
  MobiCom 2008. Modulation-domain errors of digital transmitters; most of them do not exist in a direct-FM radio.

Why learned fingerprints break when conditions change:

* K. Sankhe et al., "ORACLE: Optimized Radio clAssification through Convolutional neuraL nEtworks", INFOCOM 2019.
  Bit-similar radios need impairment-level features.
* S. Alhazbi, S. Sciancalepore and G. Oligeri, "The Day-After-Tomorrow: On the Performance of Radio Fingerprinting
  over Time", ACSAC 2023. Power cycling, not the channel, breaks results across days.
* G. Shen et al., "Towards Receiver-Agnostic and Collaborative Radio Frequency Fingerprint Identification", 2022.
  Training on several receiver types generalises far better than on one.
* Gutierrez del Arroyo et al., *Sensors*, 2022. Across channels, hand-made features with a simple classifier
  generalised better than a CNN; the carrier offset was removed as receiver-dependent.
* Agadakos et al., EuroS&P 2020. In a large evaluation, a CNN on raw I/Q fell from 72 % to 10 % across days.

## Software

* NumPy, SciPy, pandas (the pipeline). pytest (tests).
* [PlantUML](https://plantuml.com) and Graphviz (all diagrams in `docs/diagrams`).

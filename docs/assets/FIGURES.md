# Figures

All figures are plots of measurements; none contains recordings or segment ids.

| File | Shows | Read with care |
|---|---|---|
| `constellation_ppm_drift.png` | Training segments by carrier offset relative to D02 (ppm) and drift while keyed; zoom on D05, D02, D03 | The shaded slot bands are those of an earlier rule set. The final rules use +-0.6 ppm around +0.72 (D03) and -0.69 (D05), and -4.5 to -0.9 ppm for D01/D04. The footer names a script that no longer exists |
| `spur_3976_receivers_carriers.png` | D02's line near 3976 Hz in coherent 0.2 Hz spectra, both receivers, 446 MHz training and 149 MHz test | The test panels are grouped by the rule's own output, not by ground truth. The shaded +-3 Hz window is that of an earlier rule set; the final rules search 3965-3985 Hz. The footer names a script that no longer exists |
| `fig1_d02_line_timer.png` | The line per 0.5 s window after key-up: on from 0.5 s to about 21 s in 4 of 4 Pluto transmissions of D02, training session | Pluto only; on the HackRF the line is at the noise level in the training session |
| `fig2_d01_d04_wander.png` | Continuous carrier wander of D01 and D04 on both receivers, training data, and the 20 test segments with the 114.8 Hz tone | The test points are grouped by the pipeline's own call, so the right panel is not a validation |
| `fig3_decisions_per_site.png` | Decisions of the final submission per class, site and receiver | Counts of predictions, not of truths |
| `fig_time.png` | Evidence against observation time (0.5 to 5 s), training data, leave one run out | Time and SNR harness of the challenge week (not included here); thresholds were picked on the same data |
| `fig_snr.png` | Evidence against added white noise, 5 s segments, training data | Same harness; noise from the organisers' `augment.add_noise` on normalised recordings, no fading |

`fig2` and `fig3` were drawn again from the numbers of the original plots to remove
internal file names from their titles; the plotted values are unchanged. `fig1`, `fig2`
and `fig3` need per-window readings of the training data that the pipeline does not
produce, so there is no generator script for them here yet.

## Diagrams

The SVG files in this folder are diagrams, not measurements. They are rendered from the PlantUML sources in
`docs/diagrams/` with the shared style `style.iuml`; the table of all diagrams and the render command are at the end
of [`docs/architecture.md`](../architecture.md#diagram-sources). `pipeline_overview.png` is the same picture as
`pipeline_overview.svg` at high resolution, for slides.

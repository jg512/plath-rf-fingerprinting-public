"""Features of the median spectra of one 5 s segment (work/iq_{split}.npz).

Everything here is computed from the three median spectra only:
    S   IQ PSD in dB, 16384 bins, fftshifted, carrier at bin 8192
    FM  Welch PSD in dB of the instantaneous frequency (Hz), 8193 one-sided bins
    AM  Welch PSD in dB of the normalised envelope, same bins
Bin width is fs/16384, about 12.2 Hz (the code assumes 200 kS/s).

    from plathfp.specfeatures import features
    df = features('train', work)    # index = segment key, one column per feature

About 100 features come out. The decision rules read only a few of them: the CTCSS
tone and its deviation (ct_f, ct_dev_hz), the sub-audio comb (sub_f, sub_fm_rel_db), the
audio high-pass corner (hp_f50) and the occupied bandwidth (iq_bw20). The rest was used
while looking for traits and is kept because the table layout is part of the pipeline.

Feature groups (prefix):
    hp_   audio high-pass corner of the FM spectrum (where speech starts above the
          sub-audio floor), frequency and steepness
    lp_   splatter / audio low-pass corner above 3 kHz: Butterworth fit
          P(f) = A / (1 + (f/fc)^(2n)) + B over 2.4-7 kHz, plus empirical crossings
    fl_   FM floor above the corner (4.5-6 kHz, 8-12 kHz, 15-20 kHz) and its slope.
          On the HackRF these are receiver dominated, on the Pluto they carry the
          transmitter.
    sp_   speech band shape (400-2500 Hz): slope in dB per octave, curvature, and the
          pre-emphasis bump near 2.5-2.9 kHz
    hum_  FM and AM prominence at 50 Hz
    ct_   CTCSS tone (frequency, level, 2nd harmonic). A setting, not hardware.
    sub_  sub-audio comb near 70 Hz
    spur_ prominence at a few fixed line frequencies
    iq_   IQ spectrum shape: bandwidths at -20/-40/-60 dB and 99/99.9 percent power,
          left/right asymmetry per band, shoulder level
    am_   envelope spectrum shape: low-frequency rise and slope, incidental AM at the
          CTCSS frequency
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, optimize

NP = 16384
FS = 200000.0
DF = FS / NP
F1 = np.arange(NP // 2 + 1) * DF            # one-sided FM/AM bins
FS2 = (np.arange(NP) - NP // 2) * DF        # shifted IQ bins


def _band(f, lo, hi):
    return (f >= lo) & (f < hi)


def _bmean(X, f, lo, hi):
    return X[:, _band(f, lo, hi)].mean(1)


def _cross_up(x, f, level, lo, hi):
    """Lowest frequency in [lo, hi) where x rises through `level` (linear interpolation)."""
    m = _band(f, lo, hi)
    idx = np.where(m)[0]
    above = x[idx] >= level
    if not above.any():
        return np.nan
    if above[0]:
        return f[idx[0]]
    j = idx[np.argmax(above)]
    x0, x1 = x[j - 1], x[j]
    return f[j - 1] + (level - x0) / (x1 - x0 + 1e-9) * DF


def _cross_down(x, f, level, lo, hi):
    """Lowest frequency in [lo, hi) where x falls through `level`."""
    m = _band(f, lo, hi)
    idx = np.where(m)[0]
    below = x[idx] <= level
    if not below.any():
        return np.nan
    if below[0]:
        return f[idx[0]]
    j = idx[np.argmax(below)]
    x0, x1 = x[j - 1], x[j]
    return f[j - 1] + (x0 - level) / (x0 - x1 + 1e-9) * DF


def _parabolic_peak(x, f, lo, hi):
    m = np.where(_band(f, lo, hi))[0]
    j = m[np.argmax(x[m])]
    if j == 0 or j == len(x) - 1:
        return f[j], x[j]
    a, b, c = x[j - 1], x[j], x[j + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    d = float(np.clip(d, -1, 1))
    return f[j] + d * DF, b - 0.25 * (a - c) * d


def _lp_fit(fm_db):
    """Butterworth-plus-floor fit of the FM spectrum between 2.4 and 7 kHz, in linear power."""
    m = _band(F1, 2400, 7000)
    f = F1[m]
    p = 10 ** (fm_db[m] / 10)
    a0 = np.median(p[f < 3000])
    b0 = np.median(p[f > 5500])

    def model(f, la, fc, n, lb):
        return 10 ** la / (1 + (f / fc) ** (2 * n)) + 10 ** lb

    def resid(q):
        return np.log10(model(f, *q) + 1e-30) - np.log10(p + 1e-30)

    la0 = np.log10(a0 + 1e-30)
    lb0 = np.log10(b0 + 1e-30)
    q0 = [la0, 3400.0, 4.0, lb0]
    try:
        r = optimize.least_squares(resid, q0, bounds=([la0 - 0.6, 2600, 1.0, lb0 - 1.0],
                                                      [la0 + 0.6, 5000, 30, lb0 + 0.3]),
                                   max_nfev=400)
        la, fc, n, lb = r.x
        rms = np.sqrt(np.mean(r.fun ** 2)) * 10
    except Exception:
        la, fc, n, lb, rms = np.nan, np.nan, np.nan, np.nan, np.nan
    # model based -10 and -20 dB points (relative to the pass level, floor ignored)
    f10 = fc * (10 ** 1.0 - 1) ** (1 / (2 * n)) if np.isfinite(fc) else np.nan
    f20 = fc * (10 ** 2.0 - 1) ** (1 / (2 * n)) if np.isfinite(fc) else np.nan
    return dict(lp_fc=fc, lp_order=n, lp_pass_db=10 * la, lp_floor_db=10 * lb,
                lp_dyn_db=10 * (la - lb), lp_f10=f10, lp_f20=f20, lp_fit_rms=rms)


def _one(s, fm, am):
    o = {}
    # ---------- FM: audio high-pass corner ----------
    plateau = np.median(fm[_band(F1, 350, 700)])
    o['hp_plateau_db'] = plateau
    sub = np.median(fm[_band(F1, 40, 100)])
    o['hp_subaudio_rel_db'] = sub - plateau
    # start the scan at the minimum between the CTCSS skirt and the speech band
    jmin = np.where(_band(F1, 170, 330))[0]
    jmin = jmin[np.argmin(fm[jmin])]
    fmin, vmin = F1[jmin], fm[jmin]
    o['hp_notch_f'] = fmin
    o['hp_depth_db'] = plateau - vmin
    for q in (25, 50, 75):
        o[f'hp_f{q}'] = _cross_up(fm, F1, vmin + (plateau - vmin) * q / 100, fmin, 450)
    o['hp_f6'] = _cross_up(fm, F1, plateau - 6, fmin, 450)
    o['hp_width_25_75'] = o['hp_f75'] - o['hp_f25']
    # ---------- FM: splatter low-pass ----------
    top = np.median(fm[_band(F1, 2300, 3000)])
    fl5 = fm[_band(F1, 4500, 6000)].mean()
    o['lp_x6'] = _cross_down(fm, F1, top - 6, 2800, 6000)
    for q in (25, 50, 75):
        o[f'lp_x{q}'] = _cross_down(fm, F1, top - (top - fl5) * q / 100, 2800, 6000)
    o['lp_xwidth_25_75'] = o['lp_x75'] - o['lp_x25']
    o.update(_lp_fit(fm))
    # ---------- FM floor ----------
    fl10 = fm[_band(F1, 8000, 12000)].mean()
    fl17 = fm[_band(F1, 15000, 20000)].mean()
    fl40 = fm[_band(F1, 35000, 45000)].mean()
    o['fl_5k_db'] = fl5
    o['fl_10k_db'] = fl10
    o['fl_17k_db'] = fl17
    o['fl_5k_rel_top'] = fl5 - top
    o['fl_5k_minus_17k'] = fl5 - fl17
    o['fl_17k_minus_40k'] = fl17 - fl40
    # floor slope dB per decade between 5 and 20 kHz
    m = _band(F1, 4500, 20000)
    o['fl_slope_dbdec'] = np.polyfit(np.log10(F1[m]), fm[m], 1)[0]
    # ---------- FM speech band shape ----------
    m = _band(F1, 400, 2500)
    lf = np.log2(F1[m])
    c = np.polyfit(lf - lf.mean(), fm[m], 2)
    o['sp_slope_dboct'] = c[1]
    o['sp_curv'] = c[0]
    o['sp_level_db'] = fm[m].mean()
    fpk, lpk = _parabolic_peak(ndimage.uniform_filter1d(fm, 9), F1, 2000, 3200)
    o['sp_bump_f'] = fpk
    o['sp_bump_rel_1k'] = lpk - np.median(fm[_band(F1, 900, 1100)])
    o['sp_r_2k5_1k'] = np.median(fm[_band(F1, 2400, 2700)]) - np.median(fm[_band(F1, 900, 1100)])
    o['sp_r_500_1k'] = np.median(fm[_band(F1, 450, 550)]) - np.median(fm[_band(F1, 900, 1100)])
    # ---------- hum ----------
    # 50/100/150 Hz lines: nothing above the local floor on the no-CTCSS devices (D02, D03),
    # and on the others the CTCSS skirt sits on top of these bins at 12.2 Hz resolution.
    # Only the 50 Hz bin is kept, measured against the 25-75 Hz neighbourhood.
    base = ndimage.median_filter(fm, 15)
    abase = ndimage.median_filter(am, 15)
    j = int(round(50 / DF))
    o['hum_fm50'] = fm[j - 1:j + 2].max() - np.median(np.r_[fm[2:j - 1], fm[j + 2:j + 4]])
    o['hum_am50'] = am[j - 1:j + 2].max() - np.median(np.r_[am[2:j - 1], am[j + 2:j + 4]])
    # ---------- CTCSS ----------
    fct, lct = _parabolic_peak(fm, F1, 60, 260)
    o['ct_f'] = fct
    o['ct_level_rel_db'] = lct - plateau
    j2 = int(round(2 * fct / DF))
    o['ct_h2_rel_db'] = fm[j2 - 1:j2 + 2].max() - base[j2] if 0 < j2 < len(fm) - 1 else np.nan
    subfloor = np.median(fm[_band(F1, 30, 260)])      # robust to a few lines
    o['ct_present'] = float(lct - subfloor > 15)
    jc = int(round(fct / DF))
    tone = (10 ** (fm[jc - 2:jc + 3] / 10)).sum() * DF
    o['ct_dev_hz'] = np.sqrt(2 * tone)          # rms*sqrt2 = peak deviation of a pure tone
    # ---------- sub-audio comb (first seen in the unlabelled 149 MHz test recordings: a line near 70 Hz with harmonics
    # in FM and AM; not a CTCSS tone, reported separately so it can flag such segments) ----------
    fsub, lsub = _parabolic_peak(fm, F1, 55, 95)
    o['sub_f'] = fsub
    o['sub_fm_rel_db'] = lsub - subfloor
    j2 = int(round(2 * fsub / DF))
    o['sub_fm_h2_rel_db'] = fm[j2 - 1:j2 + 2].max() - subfloor
    fsa, lsa = _parabolic_peak(am, F1, 55, 95)
    o['sub_am_rel_db'] = lsa - np.median(am[_band(F1, 30, 260)])
    o['sub_am_comb_db'] = (am - ndimage.median_filter(am, 15))[_band(F1, 100, 1200)].max()
    # ---------- spur lines ----------
    pfm = fm - ndimage.median_filter(fm, 81)
    pam = am - ndimage.median_filter(am, 81)
    for hz in (3976, 7953, 68579):
        j = int(round(hz / DF))
        o[f'spur_fm{hz}'] = pfm[j - 2:j + 3].max()
        o[f'spur_am{hz}'] = pam[j - 2:j + 3].max()
    # ---------- IQ shape ----------
    p = 10 ** (s / 10)
    p = p / p.sum()
    o['iq_floor_db'] = 10 * np.log10(p[_band(np.abs(FS2), 50000, 80000)].mean() + 1e-30)
    # take the receiver noise floor out before measuring widths (hackrf floors are high)
    nf = np.median(p[_band(np.abs(FS2), 50000, 80000)])
    pc = np.clip(p - nf, 0, None)
    pc = pc / pc.sum()
    sm = ndimage.uniform_filter1d(10 * np.log10(pc + 1e-30), 17)
    pk = sm[_band(FS2, -1500, 1500)].max()
    for d in (20, 40, 60):
        lvl = pk - d
        pos = np.where((FS2 > 0) & (FS2 < 30000) & (sm <= lvl))[0]
        neg = np.where((FS2 < 0) & (FS2 > -30000) & (sm <= lvl))[0]
        fr = FS2[pos[0]] if len(pos) else 30000.0
        fl = -FS2[neg[-1]] if len(neg) else 30000.0
        o[f'iq_bw{d}'] = fr + fl
        o[f'iq_asym{d}'] = fr - fl
    cs = np.cumsum(pc)
    for q, nm in ((0.99, '99'), (0.999, '999')):
        tail = (1 - q) / 2
        lo = FS2[min(np.searchsorted(cs, tail), NP - 1)]
        hi = FS2[min(np.searchsorted(cs, 1 - tail), NP - 1)]
        o[f'iq_obw{nm}'] = hi - lo
        o[f'iq_obw{nm}_asym'] = hi + lo
    sdb = 10 * np.log10(p + 1e-30)
    for lo, hi, nm in ((1000, 3000, '1_3k'), (3000, 6000, '3_6k'), (6000, 12000, '6_12k'), (12000, 40000, '12_40k')):
        r = 10 * np.log10(p[_band(FS2, lo, hi)].sum() + 1e-30)
        l = 10 * np.log10(p[_band(FS2, -hi, -lo)].sum() + 1e-30)
        o[f'iq_band_{nm}'] = r + l
        o[f'iq_asym_{nm}'] = r - l
    o['iq_shoulder_db'] = 0.5 * (np.median(sdb[_band(FS2, 2300, 2800)]) + np.median(sdb[_band(FS2, -2800, -2300)])) - \
        np.median(sdb[_band(FS2, 800, 1500)]) * 0.5 - np.median(sdb[_band(FS2, -1500, -800)]) * 0.5
    # ---------- AM shape ----------
    afl = am[_band(F1, 1000, 3000)].mean()
    o['am_floor_db'] = afl
    o['am_lf_rel_db'] = am[_band(F1, 15, 40)].mean() - afl
    o['am_mf_rel_db'] = am[_band(F1, 100, 300)].mean() - afl
    m = _band(F1, 15, 300)
    o['am_slope_dbdec'] = np.polyfit(np.log10(F1[m]), am[m], 1)[0]
    o['am_hf_rel_db'] = am[_band(F1, 20000, 40000)].mean() - afl
    jc = int(round(fct / DF))
    o['am_ctcss_rel_db'] = am[jc - 1:jc + 2].max() - abase[jc]
    return o


def features(split, cache):
    """Feature table of one split; ``cache`` is the folder holding iq_{split}.npz."""
    d = np.load(Path(cache) / f'iq_{split}.npz')
    rows = [_one(s, fm, am) for s, fm, am in zip(d['S'].astype(float), d['FM'].astype(float), d['AM'].astype(float))]
    return pd.DataFrame(rows, index=pd.Index(d['key'], name='key'))

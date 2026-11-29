"""Marker classes and the decision rules on hand-built evidence tables."""
import numpy as np
import pandas as pd
import pytest

from conftest import F_149, F_446, segment_row, segment_table
from plathfp import rules
from plathfp.floors import floor_sig
from plathfp.library import Library, slots_from_train, tone114_sigs
from plathfp.markers import markers, markers_v5


def decide(T: pd.DataFrame, G: pd.DataFrame, drop: str | None = None) -> pd.DataFrame:
    """assign_v5 with everything fitted on the labelled table (optionally without one device)."""
    G = G[G.label != drop] if drop else G
    lib = Library(rules.TAU, v2=True).fit(G)
    return rules.assign_v5(T, lib, floor_sig(G), tone114_sigs(G), slots_from_train(G))


# ----------------------------------------------------------------------------- marker classes
def test_markers_by_tone_comb_and_line():
    base = dict(sub_fm_rel_db=0.0, sub_f=70.0, sp3976=0.0, am68k=0.0, ct_f=250.0, ct_dev_hz=50.0)
    rows = [
        {**base, "receiver": "pluto", "domain": "pluto_446068750", "ct_f": 114.8, "ct_dev_hz": 357.0},     # tone114
        {**base, "receiver": "pluto", "domain": "pluto_446068750", "ct_f": 123.0, "ct_dev_hz": 1420.0},    # tone123
        {**base, "receiver": "pluto", "domain": "pluto_446068750", "ct_f": 114.8, "ct_dev_hz": 1420.0},    # wrong deviation
        {**base, "receiver": "pluto", "domain": "pluto_149100000", "sub_fm_rel_db": 14.0},                 # comb
        {**base, "receiver": "pluto", "domain": "pluto_446068750", "sp3976": 13.0},                        # line, Pluto
        {**base, "receiver": "hackrf", "domain": "hackrf_446068750", "sp3976": 13.0},                      # HackRF 446: line ignored
        {**base, "receiver": "hackrf", "domain": "hackrf_446068750", "am68k": 7.0},                        # HackRF 446: AM line
        {**base, "receiver": "hackrf", "domain": "hackrf_149100000", "sp3976": 9.0},                       # HackRF 149: > 8 dB
    ]
    got = markers(pd.DataFrame(rows)).tolist()
    assert got == ["tone114", "tone123", "plain", "comb70", "spur", "plain", "spur", "spur"]


def test_markers_v5_takes_the_line_from_the_coherent_reading_only():
    rows = [
        segment_row("hackrf", F_446, 0.0, "spur", am68k=20.0),                                  # receiver line only
        segment_row("hackrf", F_446, 0.0, "plain", line_dev_hz=4.0, line_excess_db=30.0),        # real line
        segment_row("pluto", F_446, 0.0, "plain", sp3976=13.0),                                  # coarse reading, Pluto 446
        segment_row("pluto", F_149, 0.0, "plain", sp3976=13.0),                                  # coarse reading elsewhere
        segment_row("pluto", F_149, 0.0, "plain", line_dev_hz=0.5, line_excess_db=20.0),         # sub-Hz trace
        segment_row("pluto", F_446, 0.0, "tone123", line_dev_hz=4.0, line_excess_db=30.0),       # a tone wins
        segment_row("pluto", F_149, 1.0, "comb70", line_dev_hz=4.0, line_excess_db=30.0),        # the comb wins
    ]
    X = pd.DataFrame(rows)
    assert markers_v5(X, X.pair_s).tolist() == ["plain", "spur", "spur", "plain", "weakline", "tone123", "comb70"]
    assert markers_v5(X, X.pair_s, hk446_am68k=True).iloc[0] == "spur"


# ----------------------------------------------------------------------------- tail adoption
def chain_table(n_plain_near: int, onset_candidate: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    rows = [segment_row("pluto", F_446, 0.002 * k, "spur") for k in range(4)]          # 4 line segments, 1 Hz apart
    rows += [segment_row("pluto", F_446, 0.01 + 0.002 * k, "plain", onset=onset_candidate) for k in range(n_plain_near)]
    rows += [segment_row("pluto", F_446, 0.9, "plain")]                                # 400 Hz away
    X = pd.DataFrame(rows)
    return X, X.mk


def test_chain_adopt_takes_lineless_tails_near_the_line_segments():
    X, mk = chain_table(2)
    assert rules.chain_adopt(X, mk).tolist() == ["spur"] * 4 + ["spur_chain"] * 2 + ["plain"]


def test_chain_adopt_respects_the_duty_cycle_cap():
    X, mk = chain_table(3)                         # cap is ceil(0.5 x 4) = 2
    assert (rules.chain_adopt(X, mk) == "spur_chain").sum() == 0


def test_chain_adopt_skips_key_ups():
    X, mk = chain_table(2, onset_candidate=True)   # a key-up always shows the line if it is D02
    assert (rules.chain_adopt(X, mk) == "spur_chain").sum() == 0


# ----------------------------------------------------------------------------- D01 or D04
def test_wander_decision_pools_over_the_chain_and_ignores_key_ups():
    Xt = pd.DataFrame({"wander_g": [0.30, 0.28, 0.12, 0.25, 0.20, np.nan],
                       "onset": [False, False, False, True, False, False],
                       "w_chain": ["H1", "H1", "H2", "H2", np.nan, "H3"]}, index=list("abcdef"))
    out = rules.wander_decision(Xt)
    assert out[["a", "b"]].tolist() == ["D01", "D01"]
    assert out[["c", "d"]].tolist() == ["D04", "D04"]      # the key-up member (0.25) is not pooled
    assert out["e"] == "D01"                               # no chain: judged on its own, 0.20 > 0.19
    assert pd.isna(out["f"])                               # no wander reading: no decision


def test_wander_decision_uses_a_key_up_when_the_chain_has_nothing_else():
    Xt = pd.DataFrame({"wander_g": [0.25], "onset": [True], "w_chain": ["P1"]}, index=["a"])
    assert rules.wander_decision(Xt)["a"] == "D01"


# ----------------------------------------------------------------------------- anchor and slots
def session(receiver: str, freq: int, extra: list | None = None) -> list:
    """D02 (line), D03, D05 and the two tone114 radios at their learned offsets, three segments each."""
    rows = []
    for k in range(3):
        j = 0.003 * k
        rows += [segment_row(receiver, freq, 0.0 + j, "spur"),
                 segment_row(receiver, freq, 0.72 + j, "plain"),
                 segment_row(receiver, freq, -0.69 + j, "tone123"),
                 segment_row(receiver, freq, -2.5 + j, "tone114", slope=-6.0, lresid=0.4, wander_g=0.3, w_chain="A"),
                 segment_row(receiver, freq, -2.9 + j, "tone114", slope=-12.0, lresid=0.0, wander_g=0.12, w_chain="B",
                             h4k=-28.5, b4k=-28.5)]
    return rows + (extra or [])


def test_known_radios_are_named_on_both_receivers_and_bands(labelled_table):
    T = segment_table(session("pluto", F_446) + session("hackrf", F_446) + session("hackrf", F_149))
    R = decide(T, labelled_table)
    expected = ["D02", "D03", "D05", "D01", "D04"] * 9
    assert R.pred.tolist() == expected
    assert (R.anchor == "D02 line").all() and R.lo_ok.all()


def test_offsets_are_relative_to_the_anchor_so_the_receiver_error_cancels(labelled_table):
    """The two receivers are 450 Hz apart in absolute offset; rel_ppm must not see that."""
    T = segment_table(session("pluto", F_446) + session("hackrf", F_446))
    R = decide(T, labelled_table)
    for mk, ppm in (("plain", 0.72), ("tone123", -0.69)):
        for rx in ("pluto", "hackrf"):
            rel = R.rel_ppm[(T.mk == mk) & (T.receiver == rx)]
            assert np.allclose(rel, ppm, atol=0.01)
    assert abs(T.cfo_hz[T.receiver == "pluto"].iloc[0] - T.cfo_hz[T.receiver == "hackrf"].iloc[0]) == pytest.approx(450.0)


def test_toneless_radio_outside_every_slot_is_unknown(labelled_table):
    T = segment_table(session("pluto", F_446, [segment_row("pluto", F_446, 2.3 + 0.003 * k, "plain") for k in range(3)]))
    R = decide(T, labelled_table)
    assert R.pred[-3:].tolist() == ["unknown"] * 3
    assert (R.base_score[-3:] > R.base_score[R.pred == "D03"].max()).all()


def test_only_the_chain_nearest_the_centre_gets_the_d03_slot(labelled_table):
    second = [segment_row("hackrf", F_149, 1.05 + 0.003 * k, "plain") for k in range(3)]     # in the slot, 0.33 ppm off
    T = segment_table(session("hackrf", F_149, second))
    R = decide(T, labelled_table)
    assert (R.pred[T.mk.eq("plain") & (R.rel_ppm < 0.9)] == "D03").all()
    assert R.pred[-3:].tolist() == ["unknown"] * 3 and (R.d03_by[-3:] == "slot taken").all()


def test_a_chain_needs_three_segments_to_claim_the_slot(labelled_table):
    rows = [r for r in session("hackrf", F_149) if r["mk"] != "plain"]
    rows += [segment_row("hackrf", F_149, 0.72 + 0.003 * k, "plain") for k in range(2)]
    R = decide(segment_table(rows), labelled_table)
    assert R.pred[-2:].tolist() == ["unknown"] * 2


def test_tone_outside_its_slot_is_another_radio_with_the_same_setting(labelled_table):
    extra = [segment_row("hackrf", F_446, 1.4, "tone114", slope=-6.0, lresid=0.4, wander_g=0.3),
             segment_row("hackrf", F_446, -3.4, "tone123")]
    R = decide(segment_table(session("hackrf", F_446, extra)), labelled_table)
    assert R.pred[-2:].tolist() == ["unknown", "unknown"]


def test_d05_anchors_a_domain_without_any_line(labelled_table):
    rows = [r for r in session("hackrf", F_446) if r["mk"] != "spur"]
    R = decide(segment_table(rows), labelled_table)
    assert (R.anchor == "D05 tone").all()
    assert (R.pred[R.mk_final == "plain"] == "D03").all()
    assert np.allclose(R.rel_ppm[R.mk_final == "plain"], 0.72, atol=0.03)


def test_no_anchor_means_no_slot(labelled_table):
    rows = [segment_row("hackrf", F_149, 0.72 + 0.003 * k, "plain") for k in range(4)]
    R = decide(segment_table(rows), labelled_table)
    assert (R.pred == "unknown").all() and (R.anchor == "none").all() and not R.lo_ok.any()
    assert R.rel_ppm.isna().all()


def test_unstable_lo_switches_the_slot_off_and_the_comb_follows_the_other_receiver(labelled_table):
    stable = [segment_row("hackrf", F_149, 0.003 * k, "spur") for k in range(3)]
    stable += [segment_row("hackrf", F_149, 1.03 + 0.003 * k, "comb70") for k in range(3)]
    # Pluto: its LO moves by 0.6 ppm while it records 12 segments of the 123 Hz radio
    moving = [segment_row("pluto", F_149, -0.69 + 0.05 * k, "tone123") for k in range(12)]
    moving += [segment_row("pluto", F_149, 0.2 * k, "spur") for k in range(3)]
    moving += [segment_row("pluto", F_149, 1.4 + 0.1 * k, "comb70") for k in range(3)]
    moving += [segment_row("pluto", F_149, 0.8 + 0.003 * k, "plain") for k in range(3)]
    T = segment_table(stable + moving)
    R = decide(T, labelled_table)
    pl = (T.receiver == "pluto").to_numpy()
    assert R.lo_ok[~pl].all() and not R.lo_ok[pl].any()
    assert (R.pred[~pl & (T.mk == "comb70")] == "D03").all()
    assert (R.pred[pl & (T.mk == "comb70")] == "D03").all() and (R.d03_by[pl & (T.mk == "comb70")] == "class link").all()
    assert (R.pred[pl & (T.mk == "plain")] == "unknown").all()         # in the slot, but the slot is off


def test_a_device_missing_from_the_library_cannot_be_named(labelled_table):
    T = segment_table(session("pluto", F_446))
    for held_out in ("D02", "D03", "D05"):
        R = decide(T, labelled_table, drop=held_out)
        assert held_out not in set(R.pred)
        assert (R.pred[np.array(["D02", "D03", "D05", "D01", "D04"] * 3) == held_out] == "unknown").all()


def test_wander_overrides_the_library_choice_between_d01_and_d04(labelled_table):
    # drift and drift-fit wander say D04, the continuous wander says D01
    rows = session("hackrf", F_446, [segment_row("hackrf", F_446, -2.9, "tone114", slope=-12.0, lresid=0.0,
                                                 wander_g=0.35, w_chain="C")])
    R = decide(segment_table(rows), labelled_table)
    assert R.pred.iloc[-1] == "D01" and R.base_score.iloc[-1] >= 0.45

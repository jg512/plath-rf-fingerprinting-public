"""The unknown score and the cluster column on hand-built evidence tables."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from conftest import F_149, F_446, segment_row, segment_table
from plathfp import clusters, rules, score
from plathfp.floors import floor_sig
from plathfp.library import Library, slots_from_train, tone114_sigs
from test_markers_rules import session


def scored(rows: list, G: pd.DataFrame) -> pd.DataFrame:
    T = segment_table(rows)
    lib = Library(rules.TAU, v2=True).fit(G)
    T = T.join(rules.assign_v5(T, lib, floor_sig(G), tone114_sigs(G), slots_from_train(G)))
    return score.score(G, T)


def mixed_session(G: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rx in ("pluto", "hackrf"):
        rows += session(rx, F_446, [segment_row(rx, F_446, 2.3 + 0.003 * k, "plain") for k in range(3)])
        rows += session(rx, F_149, [segment_row(rx, F_149, 0.06 + 0.003 * k, "plain") for k in range(3)])
    return scored(rows, G)


def test_tuned_weights_are_the_submitted_ones():
    cfg = json.loads(score.TUNED.read_text())
    assert cfg["w"] == {"c": 0.25, "s": 0.0, "r": 2.0, "f": 2.0, "x": 2.0, "k_dev": 1.0}
    assert cfg["tol"] == {"hackrf": 0.4, "pluto": 0.1}
    assert abs(cfg["platt"]["a"] - 1.517056563204939) < 1e-15 and abs(cfg["platt"]["b"] + 3.9003020326006683) < 1e-15


def test_every_predicted_unknown_scores_above_every_predicted_known(labelled_table):
    T = mixed_session(labelled_table)
    unk = T.pred == "unknown"
    assert unk.any() and (~unk).any()
    assert T.unknown_score[unk].min() > 0.5 > T.unknown_score[~unk].max()
    assert T.unknown_score.between(0, 1).all()


def test_a_radio_far_from_every_slot_scores_higher_than_one_in_a_slot(labelled_table):
    T = mixed_session(labelled_table)
    far = T.unknown_score[(T.pred == "unknown") & (T.rel_ppm > 2)]
    in_slot = T.unknown_score[T.pred == "D03"]
    assert far.min() > in_slot.max()


def test_combine_weights_and_conflict():
    E = pd.DataFrame({"c_num": [0.04, np.nan], "c_var": [0.01, np.nan], "c_dev2": [0.0, np.nan],
                      "n_num": [np.nan, np.nan], "n_var": [np.nan, np.nan],
                      "z_s2": [9.0, np.nan], "z_r2": [1.0, np.nan], "z_f2": [4.0, np.nan], "z_l2": [0.0, np.nan],
                      "conflict": [0, 1]})
    w = {"c": 0.25, "s": 0.0, "r": 2.0, "f": 2.0, "x": 2.0, "k_dev": 1.0}
    d2 = score.combine(E, w, {"pluto": 0.1}, np.array(["pluto", "pluto"]))
    zc2 = 0.04 / (0.01 + 0.1 ** 2)
    assert np.isclose(d2[0], 0.25 * zc2 + 2.0 * 1.0 + 2.0 * 4.0)      # slope weight is 0, no collision
    assert d2[1] == 200.0                                             # no candidate device at all


def test_count_excess_flags_the_receiver_that_assigns_a_device_too_often():
    T = pd.DataFrame({"freq": 446.0, "receiver": ["hackrf"] * 6 + ["pluto"] * 6,
                      "pred": ["D02"] * 6 + ["D02"] * 3 + ["unknown"] * 3})
    e = score.count_excess(T)
    assert np.allclose(e[:6], 0.5) and np.allclose(e[6:], 0.0)        # HackRF: 6 calls where 3 are backed


def test_default_clusters_only_for_unknowns_and_by_offset(labelled_table):
    T = mixed_session(labelled_table)
    col = clusters.cluster_column(T, labelled_table)
    assert (col[T.pred != "unknown"] == "").all() and (col[T.pred == "unknown"] != "").all()
    for dom in T.domain.unique():
        assert col[(T.domain == dom) & (T.pred == "unknown")].nunique() == 1     # one unseen radio per domain
    # the same radio on the two receivers of one session is linked across them
    assert col[(T.freq == F_446) & (T.pred == "unknown")].nunique() == 1
    assert col[(T.freq == F_149) & (T.pred == "unknown")].nunique() == 1


def test_cluster_names_do_not_depend_on_the_hash_seed(labelled_table, tmp_path):
    """Equal-sized clusters are ordered by name, not by set order."""
    T = mixed_session(labelled_table)
    T.to_pickle(tmp_path / "T.pkl")
    code = ("import pandas as pd; from plathfp import clusters; "
            f"T = pd.read_pickle(r'{tmp_path / 'T.pkl'}'); "
            "print(','.join(clusters.default_clusters(T).sort_index()))")
    out = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
                          capture_output=True, text=True, check=True).stdout for seed in ("1", "4", "7")}
    assert len(out) == 1


def test_plugged_in_cluster_function(labelled_table, tmp_path):
    mod = tmp_path / "mine.py"
    mod.write_text("import pandas as pd\n"
                   "def clusters(T):\n"
                   "    return pd.Series('all', index=T.index)\n")
    T = mixed_session(labelled_table)
    col = clusters.cluster_column(T, labelled_table, clusters.load_cluster_fn(str(mod)))
    assert set(col[T.pred == "unknown"]) == {"all"} and set(col[T.pred != "unknown"]) == {""}

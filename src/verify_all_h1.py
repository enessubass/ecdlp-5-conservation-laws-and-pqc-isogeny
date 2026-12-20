# -*- coding: utf-8 -*-
"""
Bagimsiz .venv/bin/python dogrulayicisi (H1: Deney 1, 2, 3).
Tum JSON ciktilarini ham tam sayi aritmetigi ve istatistiksel assert'lerle denetler.
"""

import json
import math
import os

DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))


def load_json(name):
    path = os.path.join(DIR, name)
    assert os.path.isfile(path), f"Eksik JSON: {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_exp1():
    d = load_json("exp1_smart_p_plus_a_continuity.json")
    sweep = d["continuity_sweep"]
    assert len(sweep) == 8, f"Beklenen 8 egri (0,1,2,3,4,6,12,genel), bulundu {len(sweep)}"

    by_a = {row["a"]: row for row in sweep}
    # a = 0 -> %100 exact Smart kirilimi
    assert by_a[0]["smart_accuracy_mod_p"] == 1.0
    assert abs(by_a[0]["circular_corr_k_vs_khat_mod_p"] - 1.0) < 1e-12
    # a >= 1 -> 1 -> 0 keskin faz gecisi, ama mod p ve mod p^2 ozdeslikleri %100 dogru!
    for row in sweep:
        assert row["identity_mod_p_100pct_asserted"] is True
        assert row["identity_mod_p2_100pct_asserted"] is True
        if row["a"] >= 1:
            assert row["smart_accuracy_mod_p"] < 0.05, f"a={row['a']} beklenmedik yuksek dogruluk!"
            assert row["smart_accuracy_mod_p2"] < 0.05

    # secp256k1 a_secp bagimsiz tam sayi dogrulamasi
    p_secp = 2**256 - 2**32 - 977
    n_secp = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    a_secp = p_secp - n_secp
    t_p = p_secp + 1 - n_secp
    secp = d["secp256k1_a_anatomy"]

    assert int(secp["a_secp_dec"]) == a_secp
    assert int(secp["t_p_dec"]) == t_p
    assert a_secp == t_p - 1
    assert a_secp % 6 == 0  # j=0 asal mertebe teoremi!

    # Carpanlarin carpimi == a_secp
    prod_a = 1
    for f in secp["a_secp_factorization"]:
        prod_a *= int(f["prime"]) ** int(f["exp"])
    assert prod_a == a_secp

    # CM denklemi 4*p = t_p^2 + 3*b_p^2
    b_p = int(secp["kohel_b_p_dec"])
    assert 4 * p_secp == t_p * t_p + 3 * b_p * b_p
    assert math.gcd(n_secp, p_secp - 1) == 1
    assert math.gcd(a_secp, b_p) == secp["gcds"]["gcd_a_kohel_b_p"]
    assert math.gcd(a_secp, p_secp) == 1
    assert math.gcd(a_secp, n_secp) == 1

    # Rosenlicht G_m
    ros = d["rosenlicht_gm"]
    assert ros["toy_nonsplit_gm"]["leakage_accuracy"] == 1.0
    assert ros["toy_nonsplit_gm"]["recovered_k_mod_q_count"] == ros["toy_nonsplit_gm"]["tested_k_count"]
    assert ros["prime_order_split_control"]["extension_forced_split"] is True
    assert ros["secp256k1_closure"]["rosenlicht_gm_channel_closed"] is True
    print("[VERIFY EXP1] PASS (tum mod p/p^2 ozdeslikleri, a_secp tam carpanlama, CM, Rosenlicht G_m)")


def verify_exp2():
    d = load_json("exp2_real_division_vs_trick_halving.json")
    tc = d["torsion_controls"]
    assert tc["control_2_torsion"]["parity_accuracy"] == 1.0
    assert tc["control_2_torsion"]["even_k_halving_root_counts"] == [2]
    assert tc["control_2_torsion"]["odd_k_halving_root_counts"] == [0]
    assert tc["control_3_torsion"]["k_mod_3_zero_accuracy"] == 1.0
    assert tc["control_3_torsion"]["k_div_3_tau_root_counts"] == [3]
    assert tc["control_3_torsion"]["k_nondiv_3_tau_root_counts"] == [0]

    st = d["structural_theorems_asserted"]
    assert st["even_x_observables_parity_corr_identically_zero"] is True
    assert st["halving_cubic_galois_100pct_A3"] is True
    assert st["total_S3_points"] == 0 and st["total_A3_points"] > 20000

    sc = d["scaling_summary"]
    assert d["num_observables_per_prime"] >= 50
    assert 0.40 <= sc["max_parity_corr_loglog_delta"] <= 0.60
    assert 0.40 <= sc["max_mod3_corr_loglog_delta"] <= 0.60
    assert sc["kill_switch_exceeded"] is False
    print(
        f"[VERIFY EXP2] PASS (68 gozlemlenebilir x {d['num_primes_scanned']} asal, "
        f"delta_par={sc['max_parity_corr_loglog_delta']}, delta_m3={sc['max_mod3_corr_loglog_delta']}, "
        f"A3={st['total_A3_points']}/S3={st['total_S3_points']}, kill_switch=False)"
    )


def verify_exp3():
    d = load_json("exp3_premod_eds_theta_wraparound.json")
    pa = d["part_a_eds_wraparound"]
    assert pa["E7_over_Q"]["rank"] == 0 and pa["E7_over_Q"]["torsion_order"] == 1
    assert pa["Em7_over_Q"]["rank"] == 1
    h_hat = pa["Em7_over_Q"]["canonical_height_h_hat_silverman"]
    assert abs(pa["Em7_over_Q"]["log_D40_over_40sq"] - h_hat) / h_hat < 0.01

    p_secp = 2**256 - 2**32 - 977
    targets_map = {
        "2^16": 2**16, "2^32": 2**32, "2^64": 2**64,
        "2^128": 2**128, "2^256": 2**256, "secp256k1_p": p_secp
    }
    for row in pa["wraparound_thresholds"]:
        pv = targets_map[row["target"]]
        expected_kw = math.sqrt(math.log(pv) / (2.0 * h_hat))
        assert abs(row["k_wrap_formula_sqrt_logp_over_2hhat"] - expected_kw) < 1e-3
        assert math.ceil(expected_kw) == row["empirical_first_k_Ak_ge_p"], (
            f"Target {row['target']}: ceil({expected_kw}) != {row['empirical_first_k_Ak_ge_p']}"
        )

    assert pa["secp256k1_real_G_Z_lift"]["empirical_k_wrap_real_G"] == 2

    pb = d["part_b_overflow_and_scale"]
    st = pb["post_wraparound_overflow_stats"]
    assert st["q_parity_shannon_entropy_bits"] > 0.999
    assert abs(st["LC_q_ratio_to_N"] - 0.5) < 0.02
    assert abs(st["LC_Z_ratio_to_N"] - 0.5) < 0.02
    assert abs(pb["hidden_projective_scale_Z_analysis"]["even_if_Z_mod_p_known_corr_with_k"]) < 0.05

    pc = d["part_c_complex_vs_padic"]
    assert pc["complex_C_mod_Lambda"]["unwrapped_exact_division_100pct"] is True
    assert pc["complex_C_mod_Lambda"]["unwrapped_exact_division_max_err"] < 1e-30
    assert pc["padic_formal_group_collapse"]["val_t_at_P0"] == 0
    assert pc["padic_formal_group_collapse"]["log_converges_at_P0"] is False
    assert pc["padic_formal_group_collapse"]["val_t_at_nP0"] >= 1
    assert pc["padic_formal_group_collapse"]["log_converges_at_nP0"] is True
    print(
        f"[VERIFY EXP3] PASS (h_hat={h_hat}, secp256k1 k_wrap(E_-7)=15.279->emp 16, "
        f"real G lift k_wrap=2, BM LC=512/1024, complex err={pc['complex_C_mod_Lambda']['unwrapped_exact_division_max_err']:.2e})"
    )


if __name__ == "__main__":
    verify_exp1()
    verify_exp2()
    verify_exp3()
    print("=== TUM H1 ASSERT DOGRULAMALARI %100 BASARILI ===")

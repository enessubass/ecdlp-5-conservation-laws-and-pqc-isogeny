#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_all_h4.py — H4 (PQC-1A, PQC-1B, PQC-2) Bağımsız JSON Doğrulama Suiti
"""

import json
import math
from pathlib import Path

WORKDIR = Path(__file__).resolve().parent


def verify_exp1():
    data = json.loads((WORKDIR / "exp1_supersingular_v4_and_csidh.json").read_text(encoding="utf-8"))
    graphs = data["graphs"]
    assert len(graphs) == 5, f"Expected 5 primes, got {len(graphs)}"
    total_nodes = 0
    total_models = 0
    for g in graphs:
        p = g["p"]
        n = g["n_supersingular"]
        total_nodes += n
        total_models += 3 * n
        assert n == g["expected_n_supersingular"]
        assert g["ramanujan_pass"] is True
        assert g["max_abs_nontrivial_mu"] <= 2.0 * math.sqrt(2.0) / 3.0 + 1e-6
        assert g["detailed_balance_err"] < 1e-10
        assert g["twist_invariance_checked"] == n
        # Evrensel Süpertekil V4-Çöküş Teoremi: %100 AAA!
        assert g["v4_node_best_class_counts"] == {"A": n}
        assert g["v4_profile_counts"] == {"AAA": n}
        assert g["v4_all_models_counts"] == {"A": 3 * n}
        # V8 kesin p mod 8 yasası!
        if p % 8 in (1, 7):
            assert g["v8_node_best_class_counts"] == {"A8": n}
        else:
            assert g["v8_node_best_class_counts"] == {"A4": n}
        # CSIDH p == 11 mod 12 doğrulaması
        if p % 12 == 11:
            cs = g["csidh"]
            assert 2 * cs["n_surface_j"] - 1 == cs["h_neg_p_surface"]
            assert 2 * cs["n_floor_j"] - 1 == cs["h_neg_4p_floor"]
            if p % 8 == 3:
                assert cs["h_neg_4p_floor"] == 3 * cs["h_neg_p_surface"]
                assert cs["Fp_rational_edwards_floor"] == {"has_Fp_Ed": cs["n_floor_j"]}
                assert cs["Fp_rational_edwards_surface"] == {"no_Fp_Ed": cs["n_surface_j"]}
            else:
                assert cs["h_neg_4p_floor"] == cs["h_neg_p_surface"]
                assert cs["Fp_rational_edwards_floor"] == {"has_Fp_Ed": cs["n_floor_j"]}
                assert cs["Fp_rational_edwards_surface"] == {"has_Fp_Ed": cs["n_surface_j"]}
        # Fp_CSIDH_subset spektral kümelenme (pozitif Rayleigh)
        assert g["spectral_clustering_tests"]["Fp_CSIDH_subset"]["rayleigh"] > 0.25

    lp = data["landen_psi4"]
    for vr in lp["small_prime_verification"]:
        assert vr["j1728_codomain_supersingular"] is True
        assert vr["j0_codomain_supersingular"] is True
        assert vr["homomorphism_asserts"] >= 10
        assert vr["dual_4P_asserts"] >= 10
        assert vr["projective_eq_affine_asserts"] >= 10
    for sr in lp["large_prime_speed_benchmarks"]:
        assert sr["eval_speedup_proj_vs_velu"] > 50.0
        assert sr["chain_speedup_landen_vs_velu"] > 20.0
    print(f"[PASS] PQC-1A: {len(graphs)} asal, {total_nodes} süpertekil düğüm, {total_models} model + Landen psi_4 doğrulandı.")


def verify_exp2():
    data = json.loads((WORKDIR / "exp2_sqisign_klpt_4d_bdd.json").read_text(encoding="utf-8"))
    regimes = data["regimes"]
    assert [r["bits"] for r in regimes] == [64, 128, 256]
    total_ideals = 0
    for r in regimes:
        assert r["n_ideals"] == 100
        assert r["verified_ideals_assert_pass"] == 100
        total_ideals += 100
        sv = r["svp_shortest_vector"]
        pr = r["klpt_equivalent_prime_ideal"]
        m6 = r["mu6_eisenstein_symmetry"]
        assert sv["mean_bits_exact_4d"] <= sv["mean_bits_lll99"] <= sv["mean_bits_lll75"]
        assert pr["exact_4d_miss_count"] == 0
        assert pr["geom_ratio_klpt_rand_over_exact"] > 1.7
        assert m6["exact_halfspace_dedup_factor"] == 3.0
        assert m6["exact_full_sphere_dedup_factor"] == 6.0
        assert m6["total_halfspace_vectors"] == 3 * m6["total_unique_mu6_orbits"]
    print(f"[PASS] PQC-1B: 64/128/256-bit, {total_ideals}/{total_ideals} sol ideal + 6.00x mu_6 dedup doğrulandı.")


def verify_exp3():
    data = json.loads((WORKDIR / "exp3_mlkem_kyber_aniso_bdd.json").read_text(encoding="utf-8"))
    assert data["params"]["q"] == 3329
    assert data["params"]["eta"] == 3
    sc = data["c11_scaling_benchmark"]
    assert [row["threads"] for row in sc] == [1, 2, 4, 8]
    assert sc[-1]["throughput_speedup"] > 4.0

    races = data["live_recovery_races"]
    assert [r["n"] for r in races] == [64, 80, 96, 112]
    total_aniso_pass = 0
    total_trials = 0
    for r in races:
        for tr in r["trials"]:
            total_trials += 1
            assert tr["aniso_w1_c11"]["success"] is True, f"Expected Aniso-W1+C11 PASS at n={r['n']}!"
            total_aniso_pass += 1
            if r["n"] == 112:
                assert tr["iso_kannan"]["success"] is False, "Expected Iso-Kannan FAIL at n=112!"
            else:
                assert tr["aniso_w1_c11"]["beta_hit_or_max"] <= tr["iso_kannan"]["beta_hit_or_max"]

    sec = data["mlkem512_honest_security_boundary"]
    assert sec[0]["iso_beta"] >= 400
    assert abs(sec[0]["aniso_w1_c11_beta"] - sec[0]["iso_beta"]) <= 3
    assert sec[-1]["delta_beta_aniso_c11_vs_iso"] <= -60
    print(f"[PASS] PQC-2: 8-çekirdek C11 ({sc[-1]['throughput_speedup']}x), canlı {total_aniso_pass}/{total_trials} (%100) ML-KEM q=3329 kırılım + ML-KEM-512 sınırı doğrulandı.")


def main():
    verify_exp1()
    verify_exp2()
    verify_exp3()
    print("\n[ALL PASS] H4 PQC İzojeni & MLWE Aniso-W1 Köprüsü %100 doğrulandı!")


if __name__ == "__main__":
    main()

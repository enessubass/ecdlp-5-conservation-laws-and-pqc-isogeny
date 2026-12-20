#!/usr/bin/env python3
"""Break 4 — Tüm Sage sonuç JSON'larını bağımsız olarak %100 assert ile denetler."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    d1 = json.loads((BASE / "exp1_coppersmith_results.json").read_text())
    d2 = json.loads((BASE / "exp2_subgroup_fft_results.json").read_text())
    d3 = json.loads((BASE / "exp3_crack_anatomy_results.json").read_text())

    # 1) Exp 1: Kesin Coppersmith boşluk oranları (gamma) & Simetri Değişmezliği & m -> inf yasası
    reps = d1["representations"]
    expected_gammas = {
        "1a_S3_classic": Fraction(1, 3),
        "1b_SymS3": Fraction(1, 3),
        "2_S4_classic": Fraction(1, 8),
        "3_SymS4_weierstrass": Fraction(1, 8),
        "4a_NormSemaev_T1T2": Fraction(1, 9),
        "4b_SymNormSemaev_s1s2": Fraction(1, 9),
        "5a_orig2_T3_yonly": Fraction(2, 9),
        "5a_orig2_SymT3_yonly": Fraction(2, 9),
        "5b_orig2_T4_yonly": Fraction(1, 18),
        "5c_orig2_SymT4_parabola_yonly": Fraction(1, 18),
        "5d_TwistedEdwards_SymS4": Fraction(1, 8),
    }
    for k, exp_g in expected_gammas.items():
        g_bas = Fraction(reps[k]["gamma_basic_exact"])
        g_opt = Fraction(reps[k]["gamma_opt_exact"])
        assert g_bas == exp_g and g_opt == exp_g, f"{k}: {g_bas}, {g_opt} != {exp_g}"
    assert reps["5d_TwistedEdwards_SymS4"]["num_terms"] == 25

    for row in d1["asymptotic_m_law"]:
        m = row["m"]
        assert Fraction(row["gamma_basic_exact"]) == Fraction(1, m * (2 ** (m - 3)))

    lll_tests = d1["live_lll_experiments"]["tests"]
    assert len(lll_tests) == 10
    assert sum(1 for t in lll_tests if t["recovered_true_root"] and t["expected_success"]) == 5
    assert sum(1 for t in lll_tests if (not t["recovered_true_root"]) and (not t["expected_success"])) == 5

    # 2) Exp 2: Gerçek secp256k1 p±1, n±1 tam çarpanlamaları & Alt-grup FFT
    p = (1 << 256) - (1 << 32) - 977
    n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    facs = d2["secp256k1_factorizations"]
    for name, val in [("p-1", p - 1), ("p+1", p + 1), ("n-1", n - 1), ("n+1", n + 1)]:
        prod = 1
        for item in facs[name]["factors"]:
            prod *= int(item["prime"]) ** int(item["exp"])
        assert prod == val, f"{name} çarpım uyuşmazlığı!"
    assert facs["p-1"]["divisors_in_20_to_128_bits_count"] == 0
    assert facs["p-1"]["largest_prime_bits"] == 237
    assert facs["n-1"]["closest_to_one_third"]["abs_bit_gap"] < 0.05
    assert d2["symbolic_s3_s4_proof"]["S4_degrees_x1_x2_x3_xR"] == [4, 4, 4, 4]
    for c in d2["live_subgroup_fft_prototype"]:
        assert c["scan_matches_mitm"] is True
        if c["dft_2d_sum_product_flatness"] is not None:
            assert c["dft_2d_sum_product_flatness"]["normalized_spectral_entropy"] > 0.94

    # 3) Exp 3: 8-mekanizma matrisi & Exact MOV gömme derecesi
    inv = d3["secp256k1_certified_invariants"]
    assert inv["E7_Q_conductor_N_E"] == 21168
    assert inv["E7_Q_modular_degree_known"] == 1296
    assert inv["E7_Q_rank"] == 0 and inv["E7_Q_torsion"] == 1 and inv["E7_Q_sha_order"] == 1
    assert len(inv["b_p_factors_5primes"]) == 5
    assert int(inv["exact_MOV_embedding_deg_secp256k1"]["index_in_n_minus_1"]) == 6
    assert int(inv["exact_MOV_embedding_deg_secq256k1"]["index_in_p_minus_1"]) == 6
    assert len(d3["crack_anatomy_matrix_8"]) == 8
    assert abs(inv["generic_mu6_pollard_log2_ops"] - 0.5 * math.log2(math.pi * n / 12.0)) < 1e-3

    print("[OK] Break 4 tüm 3 deney (exp1, exp2, exp3) %100 bağımsız assert ile doğrulandı!")


if __name__ == "__main__":
    main()

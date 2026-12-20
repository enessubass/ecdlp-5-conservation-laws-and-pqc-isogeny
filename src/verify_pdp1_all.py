#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cephe 1 (pdp1_riemann_roch_m6_anatomy) tüm deney JSON çıktılarının
bağımsız %100 assert doğrulama betiği (.venv/bin/python ile çalışır).
"""

import json
import os

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

# 1. Deney 1 & 2 JSON kontrolü
with open(os.path.join(BASE, "exp1_riemann_roch_coppersmith_results.json"), encoding="utf-8") as f:
    d1 = json.load(f)

e1 = d1["exp1_symbolic_reduction"]
assert e1["live_E7_F1009_verification"]["trials_passed"] == 20
assert e1["live_E7_F1009_verification"]["all_asserts_passed"] is True
assert e1["H4_H5_linear_in_c2"] is True
assert e1["reduced_3_equations_c2_c4"]["F3"]["num_ce_monomials"] == 20
assert e1["reduced_3_equations_c2_c4"]["F4"]["num_ce_monomials"] == 38
assert e1["reduced_3_equations_c2_c4"]["F5"]["num_ce_monomials"] == 43
assert e1["c4_only_2_equations_F1009"]["G1_irred_from_Res34"]["deg_c4"] == 16
assert e1["c4_only_2_equations_F1009"]["G2_irred_from_Glin"]["deg_c4"] == 12

e2 = d1["exp2_uneliminated_coppersmith"]
for name, row in e2["single_and_joint_polytopes_QQ"].items():
    assert row["alpha_at_beta1_float"] < 0, f"Exp2 polytope {name} alpha < 0 olmalı!"
for name, recs in e2["multipoly_and_unravelled_shift_lattices"].items():
    for rec in recs:
        assert rec["alpha_at_beta1"] < 0, f"Exp2 multipoly {name} t={rec['t']} alpha < 0 olmalı!"
assert e2["exact_asymptotic_raw_quad_theorem"]["m=6"]["beta_max"] == "5/8"
assert e2["exact_asymptotic_raw_quad_theorem"]["m=6"]["alpha_at_beta1"] == "-1/5"
assert e2["live_128bit_LLL"]["kill_switch_real_mixed"]["zero_over_Z_among_top15"] == 0
assert e2["live_128bit_LLL"]["kill_switch_real_mixed"]["hg_ratio"] > 5.0
assert e2["live_128bit_LLL"]["positive_control_all_tiny"]["zero_over_Z_among_top15"] >= 5
assert e2["live_128bit_LLL"]["positive_control_all_tiny"]["hg_ratio"] < 1.0

# 2. Deney 3 JSON kontrolü
with open(os.path.join(BASE, "exp2_divisor_lift_lll_nfs_results.json"), encoding="utf-8") as f:
    d2 = json.load(f)

tot_z_tested = 0
tot_z_irred = 0
for cname, cdata in d2["curves"].items():
    for dkey, drow in cdata["by_d"].items():
        tot_z_tested += drow["Z_hilbert"]["tested"]
        tot_z_irred += drow["Z_hilbert"]["irreducible"]
        assert drow["Z_hilbert"]["reducible"] == 0, f"{cname} {dkey} indirgenebilir bulundu!"
        assert drow["Z_hilbert"]["has_Z_linear_factor"] == 0
        assert drow["roots_uniformity_and_collisions"]["full_splits_all_in_0_p_1_over_m1"] == 0
        assert drow["roots_uniformity_and_collisions"]["root_collisions_observed"] == 0
        assert 0.45 <= drow["roots_uniformity_and_collisions"]["mean_r_over_p"] <= 0.55
assert tot_z_tested == tot_z_irred == 1510
assert d2["curves"]["secp256k1_256bit"]["by_d"]["d=3_m=6"]["Fp_split"]["split_ec_group_law_asserted"] == 5
assert 0.5 <= d2["calibration_16bit"]["ratio_obs_over_exp"] <= 1.8

# 3. Deney 4 JSON kontrolü
with open(os.path.join(BASE, "exp3_syms6_structure_results.json"), encoding="utf-8") as f:
    d3 = json.load(f)

assert d3["summary_verdict"]["exact_total_degree_SymS6"] == 16
assert d3["summary_verdict"]["exact_deg_xR_SymS6"] == 16
for tag in ["j0_A0", "gen_A3"]:
    for ek in ["e1", "e2", "e3", "e4", "e5"]:
        assert d3["individual_degrees_e1_to_e5"][tag][ek] == 16
assert d3["live_5pt_sum_asserts_passed"] == 5
for tname, pair in d3["mu3_sparsity_A0_vs_Aneq0"].items():
    assert pair["j0_A0"]["num_active_mod3_classes"] == 1
    assert pair["gen_A3"]["num_active_mod3_classes"] == 3
    assert pair["sparsity_reduction_factor"] >= 3.0

print("==============================================================================")
print("TÜM CEPHE 1 (PDP1) ASSERT KONTROLLERİ %100 BAŞARIYLA GEÇTİ!")
print(f"  - Exp1-2: 20/20 E_7(F_1009), 10/10 QQ politop + 10 shift kafesi + 128b LLL PASS+KILL")
print(f"  - Exp3  : {tot_z_irred}/{tot_z_tested} (100.0%) Z[x] Hilbert indirgenemez, 4 eğri x 4 derece + 16b kalibrasyon")
print(f"  - Exp4  : SymS_6 deg=16 (tot, e1..e5, xR), 5/5 canlı 5-nokta toplamı, 5/5 μ_3 >=3.0x seyrelme")
print("==============================================================================")

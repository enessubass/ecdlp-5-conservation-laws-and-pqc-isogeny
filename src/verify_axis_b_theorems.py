#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eksen B - Teorem ve Kill-Switch Doğrulama Betiği (venv Python).
front1_solinas_xedni_results.json ve front2_whitebox_results.json çıktılarını
okur, istatistiksel ve kesin cebirsel iddiaları %100 assert ile denetler.
"""

import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data"


def audit_front1():
    d1 = json.loads((BASE / "front1_solinas_xedni_results.json").read_text())
    print("=== CEPHE 1 DENETİMİ (Solinas Sayı Cismi & Xedni Norm Korunumu) ===")
    assert d1["part1a_mordell_weil"]["E7_Q"] == {"rank": 0, "torsion": 1}
    assert d1["part1a_mordell_weil"]["secp256k1_field"]["E7_L_torsion_exact"] == 1
    assert d1["part1a_mordell_weil"]["secp256k1_field"]["signature"] == [2, 3]

    rows = d1["part1b_xedni_norm_conservation"]
    assert len(rows) == 11

    pred_list = []
    meas_list = []
    print(f"{'Label':10s} {'d':>2s} {'c':>5s} {'log2p':>6s} | {'x_comp':>6s} | {'r1_Z':>5s} {'r1_OL':>6s} {'Pred':>6s} | {'r2s_Z':>6s} {'r2s_OL':>7s} | {'r2GW_Z':>6s} {'r2GW_OL':>7s} | {'r3GW_Z':>6s} {'r3GW_OL':>7s}")
    for r in rows:
        # 1) Katsayı sıkışması gerçekten ~ d kat!
        assert r["lift_compression_factor"] >= 0.9 * r["d"], f"Beklenen sıkışma yok: {r['label']}"
        # 2) KILL-SWITCH: Her rejimde O_L diskriminant normu >= Z diskriminant normu!
        assert r["r1_delta_norm_ratio_OL"] > r["r1_delta_norm_ratio_Z"], f"r1 kazanç bulundu: {r['label']}"
        assert r["r2_short_delta_norm_ratio_OL"] > r["r2_short_delta_norm_ratio_Z"], f"r2s kazanç bulundu: {r['label']}"
        if r["r2_gw_delta_norm_ratio_OL"] is not None:
            assert r["r2_gw_delta_norm_ratio_OL"] > r["r2_gw_delta_norm_ratio_Z"]
        if r["r3_gw_delta_norm_ratio_OL"] is not None:
            assert r["r3_gw_delta_norm_ratio_OL"] > r["r3_gw_delta_norm_ratio_Z"]

        # Tam analitik beklenen değer (sıfır serbest parametre):
        # Uniform [-T0/2, T0/2] için E[log2 |a|] = log2(T0) - log2(2*e), Delta = -432*b^2 -> +d*log2(432)
        pred_raw = r["r1_delta_norm_pred_OL"]
        pred_refined = pred_raw + (r["d"] * (math.log2(432.0) - 6.0 * math.log2(2.0 * math.e))) / r["p_bits"]
        pred_list.append(pred_refined)
        meas_list.append(r["r1_delta_norm_ratio_OL"])

        r2z = f"{r['r2_gw_delta_norm_ratio_Z']:6.2f}" if r["r2_gw_delta_norm_ratio_Z"] is not None else "   N/A"
        r2o = f"{r['r2_gw_delta_norm_ratio_OL']:7.2f}" if r["r2_gw_delta_norm_ratio_OL"] is not None else "    N/A"
        r3z = f"{r['r3_gw_delta_norm_ratio_Z']:6.2f}" if r["r3_gw_delta_norm_ratio_Z"] is not None else "   N/A"
        r3o = f"{r['r3_gw_delta_norm_ratio_OL']:7.2f}" if r["r3_gw_delta_norm_ratio_OL"] is not None else "    N/A"
        print(
            f"{r['label']:10s} {r['d']:2d} {r['c']:5d} {r['p_bits']:6.1f} | {r['lift_compression_factor']:5.2f}x | "
            f"{r['r1_delta_norm_ratio_Z']:5.2f} {r['r1_delta_norm_ratio_OL']:6.2f} {pred_refined:6.2f} | "
            f"{r['r2_short_delta_norm_ratio_Z']:6.2f} {r['r2_short_delta_norm_ratio_OL']:7.2f} | "
            f"{r2z} {r2o} | {r3z} {r3o}"
        )

    # R^2 hesabı (analitik Solinas Penalty yasası uyumu)
    mean_m = sum(meas_list) / len(meas_list)
    ss_tot = sum((m - mean_m) ** 2 for m in meas_list)
    ss_res = sum((m - p) ** 2 for m, p in zip(meas_list, pred_list))
    r2_score = 1.0 - ss_res / ss_tot
    max_abs_err = max(abs(m - p) for m, p in zip(meas_list, pred_list))
    print(f"\nSolinas Penalty Teoremi (r=1) Uyumu: R^2 = {r2_score:.5f}, max |ölçüm - teori| = {max_abs_err:.3f} * log2(p)")
    assert r2_score > 0.985, f"R^2 beklenenden düşük: {r2_score}"
    print("CEPHE 1 TÜM ASSERT'LER GEÇTİ!\n")


def audit_front2():
    d2 = json.loads((BASE / "front2_whitebox_results.json").read_text())
    print("=== CEPHE 2 DENETİMİ (Beyaz-Kutu Tam Dönüşüm, mu_6 & İdeal I_DLP) ===")

    print("\n--- E_7 (secp256k1-ailesi) ---")
    for r in d2["secp256k1_family"]:
        inf = r["info"]
        ua = r["part_a_univar"]
        k2 = ua["Fp_x_to_k2"]
        kh = ua["Fp_x_to_khalf"]
        lsb = ua["Fp_x_to_lsb"]
        leg = ua["Fp_x_to_legendre"]
        b6 = r["part_b_mu6"]["Fp_t_to_k6"]
        b6n = r["part_b_mu6"].get("Fn_t_to_k6", {})
        c = r["part_c_bivar_ideal"]
        cf = c.get("Fn_S_full") or c.get("Fp_S_full")
        ch = c["Fp_S_half_k2"]
        cm = c["Fp_S_mu6"]

        # 1) İdeal I_full her zaman kesinlikle delta_sym'e kilitli (sdef == 0)!
        assert cf["delta_sym_deficit"] == 0, f"I_full sapma: {inf}"
        # 2) İdeal I_half ve I_mu6: non-anomalous için delta_gen (def == 0), anomalous'ta mu_3 karakter parçalanmasını kontrol et!
        if inf["kind"] != "anomalous":
            assert ch["delta_deficit"] == 0, f"Non-anomalous I_half sapma: {inf} {ch}"
        else:
            # Anomalous (n=p): (x, k^2) kümesi (beta*x, beta^{2r}*k^2) mu_3-simetrik!
            assert ch["delta_deficit"] <= 1, f"Anomalous I_half > 1 sapma: {inf} {ch}"
        assert cm["delta_deficit"] == 0, f"I_mu6 sapma: {inf}"
        # 3) Rasyonel derece: hiçbir fonksiyon (k^2, khalf, LSB, Legendre, mu6) tavanın 2 altına bile düşmüyor!
        for name, u in [("k2", k2), ("kh", kh), ("lsb", lsb), ("leg", leg), ("mu6", b6)]:
            if u["M"] >= 5:
                assert u["rat_deficit"] <= 1, f"Rasyonel düşüş! {inf} {name}: {u}"
        # 4) ANOMALOUS vs NON-ANOMALOUS SPARSITY TEOREMİ!
        if inf["kind"] == "anomalous":
            assert k2["poly_sparsity"] <= k2["M"] // 3 + 1, f"Anomalous sparsity beklenmedik: {inf} {k2}"
            assert k2["poly_deg"] <= k2["M"] - 2
        else:
            if k2["M"] >= 10:
                assert k2["poly_density"] > 0.85, f"Non-anomalous yoğunluk düşük: {inf} {k2}"

        print(
            f"p={inf['p']:3d} n={inf['n']:3d} [{inf['kind']:16s}] M={k2['M']:3d} | "
            f"k2(sp={k2['poly_sparsity']:3d}/{k2['M']:3d} [{k2['poly_density']:.3f}], rat={k2['rat_min_deg']:2d}/{k2['rat_generic_ceiling']:2d}) | "
            f"lsb_rat={lsb['rat_min_deg']:2d}/{lsb['rat_generic_ceiling']:2d} | "
            f"leg_rat={leg['rat_min_deg']:2d}/{leg['rat_generic_ceiling']:2d} | "
            f"mu6(M6={b6['M']:2d},sp={b6['poly_sparsity']:2d},rat={b6['rat_min_deg']:2d}/{b6['rat_generic_ceiling']:2d}) | "
            f"I_full(d={cf['delta_min']:2d}=sym,sq={cf['square_d_min']:2d}/{cf['square_d_gen']:2d}) | "
            f"I_half(d={ch['delta_min']:2d}/{ch['delta_gen']:2d},sq={ch['square_d_min']:2d}/{ch['square_d_gen']:2d}) | "
            f"I_mu6(d={cm['delta_min']:2d}/{cm['delta_gen']:2d})"
        )
        if "Fn_x_to_k2" in ua:
            fk2 = ua["Fn_x_to_k2"]
            f_mu6_str = f"rat={b6n['rat_min_deg']}/{b6n['rat_generic_ceiling']}, deg={b6n['poly_deg']}/{b6n['M']-1}" if "rat_min_deg" in b6n else str(b6n)
            print(
                f"    [F_n dost/anom] x->k^2: deg={fk2['poly_deg']}/{fk2['M']-1}, sp={fk2['poly_sparsity']}/{fk2['M']} ({fk2['poly_density']:.3f}), "
                f"rat={fk2['rat_min_deg']}/{fk2['rat_generic_ceiling']} | Fn_mu6: {f_mu6_str}"
            )

    print("\n--- Jenerik (j != 0, 1728) Kontrol ---")
    for r in d2["generic_family"]:
        inf = r["info"]
        ua = r["part_a_univar"]
        k2 = ua["Fp_x_to_k2"]
        lsb = ua["Fp_x_to_lsb"]
        leg = ua["Fp_x_to_legendre"]
        c = r["part_c_bivar_ideal"]
        cf = c.get("Fn_S_full") or c.get("Fp_S_full")
        ch = c["Fp_S_half_k2"]
        assert cf["delta_sym_deficit"] == 0
        assert ch["delta_deficit"] == 0
        for name, u in [("k2", k2), ("lsb", lsb), ("leg", leg)]:
            if u["M"] >= 5:
                assert u["rat_deficit"] <= 1, f"Generic rasyonel sapma: {inf} {name} {u}"
        print(
            f"p={inf['p']:3d} n={inf['n']:3d} j={inf['j']:3d} M={k2['M']:3d} | "
            f"k2(dens={k2['poly_density']:.3f}, rat={k2['rat_min_deg']:2d}/{k2['rat_generic_ceiling']:2d}) | "
            f"lsb_rat={lsb['rat_min_deg']:2d}/{lsb['rat_generic_ceiling']:2d} | "
            f"leg_rat={leg['rat_min_deg']:2d}/{leg['rat_generic_ceiling']:2d} | "
            f"I_full(d={cf['delta_min']:2d}=sym,sq={cf['square_d_min']:2d}/{cf['square_d_gen']:2d}) | "
            f"I_half(d={ch['delta_min']:2d}/{ch['delta_gen']:2d})"
        )

    print("\n--- Kırılabilen F_p^* ve F_p^*[q] Kontrolü ---")
    for m in d2["multiplicative_controls"]:
        u1 = m["full_Fp_univar"]
        u2 = m["sub_q_Fp_univar"]
        ul = m["sub_q_lsb_Fp_univar"]
        b1 = m["full_Fp_bivar"]
        b2 = m["sub_q_Fp_bivar"]
        assert b1["delta_deficit"] == 0
        assert b2["delta_deficit"] == 0
        assert u1["rat_deficit"] <= 1
        assert u2["rat_deficit"] <= 1
        print(
            f"p={m['p']:3d} q={m['q']:3d} | "
            f"F_p^*: dens={u1['poly_density']:.3f}, rat={u1['rat_min_deg']:3d}/{u1['rat_generic_ceiling']:3d}, I_d={b1['delta_min']:2d}/{b1['delta_gen']:2d}, sq={b1['square_d_min']:2d}/{b1['square_d_gen']:2d} | "
            f"F_p^*[q]: dens={u2['poly_density']:.3f}, rat={u2['rat_min_deg']:2d}/{u2['rat_generic_ceiling']:2d}, lsb_rat={ul['rat_min_deg']:2d}/{ul['rat_generic_ceiling']:2d}, I_d={b2['delta_min']:2d}/{b2['delta_gen']:2d}"
        )

    print("\nCEPHE 2 TÜM ASSERT'LER GEÇTİ!")


if __name__ == "__main__":
    audit_front1()
    audit_front2()

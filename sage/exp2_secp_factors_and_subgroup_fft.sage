#!/usr/bin/env sage
# -*- coding: utf-8 -*-
"""
Çatlak Adayı 2 — Gerçek secp256k1 (p ± 1, n ± 1) Tam Asal Çarpanlama,
Alt-Grup Varlık Analizi (B ~ p^{1/3}, p^{1/4}), Cheon d-SDH Asimetrisi,
S_4 Derece & Diskriminant Özdeş-Kare Teoremi ve Çarpımsal Alt-Grup (x^B = 1)
Semaev-FFT Canlı Prototipi + Sum-Product Fourier Düzlük Kanıtı.

%100 SageMath 10.9 + %100 assert doğrulamalı.
"""

import cmath
import json
import math
import time
from pathlib import Path

from sage.all import (
    EllipticCurve,
    GF,
    PolynomialRing,
    ZZ,
    factor,
    gcd,
    is_prime,
    next_prime,
    set_random_seed,
)

set_random_seed(20261219)

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_JSON = OUT_DIR / "exp2_subgroup_fft_results.json"

SECP_P = ZZ(2) ** 256 - ZZ(2) ** 32 - ZZ(977)
SECP_N = ZZ(0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141)


# ============================================================================
# BÖLÜM 1: GERÇEK secp256k1 p ± 1 VE n ± 1 TAM ASAL ÇARPANLAMA & ALT-GRUP TARAMASI
# ============================================================================

def analyze_secp256k1_factorizations():
    assert SECP_P.is_prime(proof=True)
    assert SECP_N.is_prime(proof=True)
    assert (SECP_P - 1) % 3 == 0 and (SECP_N - 1) % 3 == 0

    targets = [
        ("p-1", SECP_P - 1, SECP_P),
        ("p+1", SECP_P + 1, SECP_P),
        ("n-1", SECP_N - 1, SECP_N),
        ("n+1", SECP_N + 1, SECP_N),
    ]
    out = {}

    for name, val, base_mod in targets:
        fac = factor(val)
        prod_check = ZZ(1)
        factors_info = []
        divisors = [ZZ(1)]
        for pr, ex in fac:
            assert pr.is_prime(proof=True), f"Asal değil: {pr}"
            prod_check *= pr ** ex
            factors_info.append({
                "prime": str(pr),
                "bits": int(pr.nbits()),
                "exp": int(ex),
            })
            # Tüm bölenleri üret
            new_divs = []
            for d in divisors:
                cur = d
                for _ in range(ex + 1):
                    new_divs.append(cur)
                    cur *= pr
            divisors = new_divs
        assert prod_check == val

        log2_base = math.log2(float(base_mod))
        t_one_third = log2_base / 3.0    # ~ 85.333 bit
        t_one_fourth = log2_base / 4.0   # ~ 64.000 bit

        # En yakın bölenler (p^{1/3} ve p^{1/4} hedeflerine)
        best_1_3 = min(divisors, key=lambda d: abs(math.log2(float(d)) - t_one_third))
        best_1_4 = min(divisors, key=lambda d: abs(math.log2(float(d)) - t_one_fourth))

        # En büyük asal dışındaki tüm küçük çarpanların çarpımı (smooth/medium part)
        max_prime = max(pr for pr, _ in fac)
        cofactor_without_max = val // max_prime

        # Cheon (2006) d-SDH saldırısı en iyi d | val için sqrt(N/d) + sqrt(d) (min d ~ N^{1/3}):
        # Not: Cheon'da N^{1/3} civarındaki d için maliyet = sqrt(N/d) + d (eğer N/d >= d^2) veya sqrt(N/d)+sqrt(d)
        # Tam Cheon (2006) Theorem 1: O(sqrt(N/d) + sqrt(d)) grup işlemi + O(d) (veya BSGS'de sqrt(N/d) + sqrt(d)
        # eğer d <= N^{1/3} değilse; kesin formül: O(sqrt(N/d) + d^{1/2}) değil, O(ceil(sqrt(N/d)) + ceil(sqrt(d)))
        # yalnızca d | (n-1) ve k^d G veriliyorsa, çünkü k = g^{u + v*d} ayrışımında:
        # 1. adım k^d mod n'in mertebesi (n-1)/d -> sqrt((n-1)/d) adım (BSGS/Rho),
        # 2. adım kalan u mod d -> sqrt(d) adım! (Toplam O(sqrt(n/d) + sqrt(d)) sadece g^{k^d} ile;
        # g^{k^i} i=1..d verilirse BSGS ile O(sqrt(n/d) + sqrt(d))!).
        # En iyi d için max(sqrt(n/d), sqrt(d)) minimize edilir -> d ~ n^{1/2} en iyi (n^{1/4} işlem!),
        # ancak Cheon'da d-SDH oracle maliyeti d olduğu için toplam O(sqrt(n/d) + d) -> optimum d ~ n^{1/3} -> O(n^{1/3})!
        best_cheon_d = min(divisors, key=lambda d: max(math.sqrt(float(base_mod) / float(d)), float(d)))
        cheon_cost_log2 = math.log2(max(math.sqrt(float(base_mod) / float(best_cheon_d)), float(best_cheon_d)))

        # [2^20, 2^128] aralığında kaç bölen var?
        mid_divs = [d for d in divisors if 20.0 <= math.log2(float(d)) <= 128.0]

        out[name] = {
            "num_distinct_primes": len(factors_info),
            "total_divisors": len(divisors),
            "factors": factors_info,
            "largest_prime_bits": int(max_prime.nbits()),
            "cofactor_excl_largest_bits": round(math.log2(float(cofactor_without_max)), 2),
            "divisors_in_20_to_128_bits_count": len(mid_divs),
            "closest_to_one_third": {
                "target_bits": round(t_one_third, 3),
                "divisor": str(best_1_3),
                "divisor_bits": round(math.log2(float(best_1_3)), 3),
                "abs_bit_gap": round(abs(math.log2(float(best_1_3)) - t_one_third), 3),
                "largest_prime_factor_bits": int(max((pr.nbits() for pr, _ in factor(best_1_3)), default=0)),
            },
            "closest_to_one_fourth": {
                "target_bits": round(t_one_fourth, 3),
                "divisor": str(best_1_4),
                "divisor_bits": round(math.log2(float(best_1_4)), 3),
                "abs_bit_gap": round(abs(math.log2(float(best_1_4)) - t_one_fourth), 3),
            },
            "cheon_strong_dh_optimum": {
                "best_d": str(best_cheon_d),
                "best_d_bits": round(math.log2(float(best_cheon_d)), 3),
                "log2_cost_sqrt_n_over_d_plus_d": round(cheon_cost_log2, 3),
            },
        }

    # Kritik Kill-Switch assertleri:
    assert out["p-1"]["divisors_in_20_to_128_bits_count"] == 0, "p-1'de [2^20, 2^128] böleni olmamalı!"
    assert out["p-1"]["largest_prime_bits"] == 237
    assert out["n-1"]["closest_to_one_third"]["abs_bit_gap"] < 0.1  # 0.06 bit!
    return out


# ============================================================================
# BÖLÜM 2: S_4'ÜN x_3-DERECESİ (= 4, KUADRATİK DEĞİL!) VE S_3 DİSKRİMİNANT
#          ÖZDEŞ-KARE TEOREMİ (SEMBOLİK İSPAT!)
# ============================================================================

def symbolic_s3_s4_degree_and_discriminant_proof():
    """
    Sembolik olarak Q[B, x1, x2, x3, xR] üzerinde kanıtlar:
      1) S_3(x1, x2, X) X'te derece 2 (kuadratik) ve
         Disc_X(S_3(x1, x2, X)) = 16 * (x1^3 + B) * (x2^3 + B) = (4 * y1 * y2)^2 !
         Yani E_B noktaları için DİSKRİMİNANT ÖZDEŞ OLARAK TAM KAREDİR (0 bit filtre!).
      2) S_4(x1, x2, x3, xR) = Res_X(S_3(x1, x2, X), S_3(x3, xR, X)) her değişkende
         (özellikle x_3'te) DERECE 4'tür (2 DEĞİL!).
      3) Küçük B = 4 ve B = 8 için Res_{x3}(S_4(x1, x2, x3, xR), x3^B - 1) polinomunun
         derecesinin ve yoğunluğunun tam 4*B ölçeklemesini doğrular.
    """
    R = PolynomialRing(ZZ, ["B", "x1", "x2", "x3", "xR", "X"])
    B, x1, x2, x3, xR, X = R.gens()

    def s3(u, v, w):
        return (u * v + u * w + v * w) ** 2 - 4 * (u + v + w) * (u * v * w + B)

    f1 = s3(x1, x2, X)
    A2 = f1.coefficient({X: 2})
    A1 = f1.coefficient({X: 1})
    A0 = f1.coefficient({X: 0})
    assert f1.degree(X) == 2

    disc_X = A1 ** 2 - 4 * A2 * A0
    expected_disc = 16 * (x1 ** 3 + B) * (x2 ** 3 + B)
    # Farkın özdeş 0 olduğunu doğrula:
    # (Not: A2 = (x1-x2)^2, A1 = -2(x1+x2)x1x2 - 4B, A0 = (x1x2)^2 - 4B(x1+x2)
    #  -> A1^2 - 4 A2 A0 = 16 (x1^3 + B)(x2^3 + B) * (1) mı? Kontrol!)
    # Hemen bakalım: A1^2 = 4(x1+x2)^2 x1^2 x2^2 + 16 B (x1+x2) x1 x2 + 16 B^2
    # 4 A2 A0 = 4 (x1-x2)^2 (x1^2 x2^2 - 4B(x1+x2))
    # Fark = 16 x1^3 x2^3 + 16 B (x1+x2)(x1^2 - x1x2 + x2^2) + 16 B^2
    #      = 16 (x1^3 x2^3 + B(x1^3 + x2^3) + B^2) = 16 (x1^3 + B)(x2^3 + B) !!
    assert disc_X == expected_disc, "S_3 diskriminant özdeşliği tutmadı!"

    # S_4 = Res_X(S_3(x1, x2, X), S_3(x3, xR, X)) (B=7 özelinde hızlı!)
    R4 = PolynomialRing(ZZ, ["x1", "x2", "x3", "xR"])
    x1z, x2z, x3z, xRz = R4.gens()
    R4X = PolynomialRing(R4, "X")
    Xu = R4X.gen()
    def s3_7(u, v, w):
        return (u * v + u * w + v * w) ** 2 - 4 * (u + v + w) * (u * v * w + 7)
    S4_Z = s3_7(x1z, x2z, Xu).resultant(s3_7(x3z, xRz, Xu))

    deg_x1 = int(S4_Z.degree(x1z))
    deg_x2 = int(S4_Z.degree(x2z))
    deg_x3 = int(S4_Z.degree(x3z))
    deg_xR = int(S4_Z.degree(xRz))
    assert (deg_x1, deg_x2, deg_x3, deg_xR) == (4, 4, 4, 4)

    # Küçük B = 4 ve B = 6 için Res_{x3}(S_4(x1, x2, x3, xR), x3^B - 1) derece kanıtı (F_1009 üzerinde)
    Fq = GF(1009)
    Rq2 = PolynomialRing(Fq, ["x1", "x2"])
    x1f, x2f = Rq2.gens()
    Rq2_x3 = PolynomialRing(Rq2, "x3")
    x3f = Rq2_x3.gen()
    xR_val = Fq(123)
    S4_f = Rq2_x3(0)
    for (i1, i2, i3, iR), c in S4_Z.dict().items():
        S4_f += Fq(c) * (xR_val ** iR) * (x1f ** i1) * (x2f ** i2) * (x3f ** i3)

    res_growth = []
    for B_small in (4, 6, 8):
        res_B = S4_f.resultant(x3f ** B_small - 1)
        d_x1 = int(res_B.degree(x1f))
        d_x2 = int(res_B.degree(x2f))
        tot_d = int(res_B.total_degree())
        nterms = len(res_B.exponents())
        assert d_x1 == 4 * B_small and d_x2 == 4 * B_small
        res_growth.append({
            "B": B_small,
            "deg_x1": d_x1,
            "deg_x2": d_x2,
            "total_deg": tot_d,
            "num_terms": nterms,
        })

    return {
        "S3_deg_X": 2,
        "S3_disc_X_identity": "16 * (x1^3 + B) * (x2^3 + B) = (4 * y1 * y2)^2 [IDENTICALLY SQUARE ON E_B!]",
        "S4_degrees_x1_x2_x3_xR": [deg_x1, deg_x2, deg_x3, deg_xR],
        "S4_monomial_count_over_Z": len(S4_Z.exponents()),
        "Res_x3_S4_and_x3B_minus_1_growth": res_growth,
    }


# ============================================================================
# BÖLÜM 3: CANLI SAGE PROTOTİPİ — B | (p-1), B ~ p^{1/3} OYUNCAK secp256k1 AİLESİ
#          ÜZERİNDE ÇARPIMSAL ALT-GRUP SEMAEV-FFT & FOURIER DÜZLÜK TESTİ
# ============================================================================

def find_toy_secp_with_power2_subgroup(B_pow2, target_p_bits):
    """
    E_7(F_p) asal mertebeli, p = 1 mod (3 * B) sağlayan (yani H = <zeta> of order B
    in F_p^* ve B ~ p^{1/3}) gerçek oyuncak secp256k1-ailesi asalı bulur.
    """
    step = 3 * B_pow2
    start = (ZZ(2) ** target_p_bits // step) * step + 1
    p = start
    while True:
        if p.is_prime():
            E = EllipticCurve(GF(p), [0, 7])
            if E.cardinality().is_prime():
                return int(p), int(E.cardinality())
        p += step


def run_subgroup_fft_prototype():
    """
    3 oyuncak secp256k1-ailesi asalında (B = 2^6, 2^7, 2^8; p ~ B^3):
      1) Çarpımsal alt-grup H = <zeta> (|H| = B) ve faktör tabanı F_H = {P : x(P) in H},
      2) Prototip A: H x H üzerinde S_4(x1, x2, x3, x_R) = 0 (x3 in H) taraması,
      3) Prototip B: Meet-in-the-Middle X = x(P1+P2) = x(R-P3) (O(B^2) tablo + O(B) sorgu),
      4) %100 birebir çözüm eşleşmesi assert'i,
      5) 2D-DFT Fourier spektrum düzlüğü (Sum-Product Obstruction) ölçümü:
         - Gösterge fonksiyonu I_H(i, j) = 1[exists x3 in H: S_4(z^i, z^j, x3, xR)=0]
         - Karakter / kök filtresi F_char(i, j) = legendre(x(P1+P2) - x_R) ve
           chi_B(i, j) = (X(P1+P2))^((p-1)/B) (H-üyelik karakteri)
         Fourier katsayılarının tamamının dolu (düz beyaz gürültü) olduğunu doğrular!
    """
    configs = [
        (64, 18),   # B = 2^6, p ~ 2^18 = B^3
        (128, 21),  # B = 2^7, p ~ 2^21 = B^3
        (256, 24),  # B = 2^8, p ~ 2^24 = B^3
    ]
    cases = []

    for B, p_bits in configs:
        t0 = time.time()
        p, n = find_toy_secp_with_power2_subgroup(B, p_bits)
        Fp = GF(p)
        E = EllipticCurve(Fp, [0, 7])
        # Primitif B-inci birim kök zeta in F_p^*
        g_prim = Fp.multiplicative_generator()
        zeta = g_prim ** ((p - 1) // B)
        assert zeta ** B == 1 and zeta ** (B // 2) != 1

        # Alt-grup H = [1, zeta, zeta^2, ..., zeta^{B-1}]
        H = [zeta ** i for i in range(B)]
        H_set = set(H)
        H_idx = {val: i for i, val in enumerate(H)}

        # Faktör tabanı F_H = { (x, y) in E_7(F_p) : x in H } (her x için +y ve -y)
        FB_x_to_pts = {}
        FB_pts = []
        for x in H:
            rhs = x ** 3 + Fp(7)
            if rhs.is_square():
                y = rhs.sqrt()
                P_pos = E(x, y)
                P_neg = -P_pos
                FB_x_to_pts[x] = (P_pos, P_neg)
                FB_pts.append(P_pos)
                if y != 0:
                    FB_pts.append(P_neg)

        num_valid_x = len(FB_x_to_pts)
        num_fb_pts = len(FB_pts)

        # Ekili bir hedef R = P1 + P2 + P3 (P1, P2, P3 in F_H, farklı x'li)
        P1_s = FB_pts[2]
        P2_s = FB_pts[10]
        P3_s = FB_pts[24]
        R = P1_s + P2_s + P3_s
        assert not R.is_zero()

        # --- PROTOTİP B: Meet-in-the-Middle (O(B^2) tablo + O(B) sorgu) ---
        # Tablo: x(P1 + P2) -> (P1, P2) tüm sıralı olmayan çiftler için
        t_mitm = time.time()
        pair_table = {}
        valid_xs = list(FB_x_to_pts.keys())
        for i in range(len(valid_xs)):
            Pi_pos, Pi_neg = FB_x_to_pts[valid_xs[i]]
            for j in range(i, len(valid_xs)):
                Pj_pos, Pj_neg = FB_x_to_pts[valid_xs[j]]
                for Qa in (Pi_pos, Pi_neg):
                    for Qb in (Pj_pos, Pj_neg):
                        S = Qa + Qb
                        if not S.is_zero():
                            sx = S[0]
                            pair_table.setdefault(sx, []).append((Qa, Qb))

        # Sorgu: P3 in F_H için R - P3 (sadece B nokta!)
        mitm_solutions = set()
        for P3 in FB_pts:
            T = R - P3
            if not T.is_zero() and T[0] in pair_table:
                for (Qa, Qb) in pair_table[T[0]]:
                    if Qa + Qb + P3 == R:
                        trip = tuple(sorted([int(Qa[0]), int(Qb[0]), int(P3[0])]))
                        mitm_solutions.add(trip)
        mitm_time = time.time() - t_mitm

        seeded_trip = tuple(sorted([int(P1_s[0]), int(P2_s[0]), int(P3_s[0])]))
        assert seeded_trip in mitm_solutions, "Ekili 3-lü MITM ile bulunamadı!"

        # --- PROTOTİP A: H x H Izgarasında Doğrudan S_4 Kök / Üyelik Taraması ---
        # (B <= 128 için tüm H x H'yi S_4 üzerinde doğrudan kontrol edip MITM ile %100 eşleştir!)
        # Not: S_4(x1, x2, x3, xR) = 0 <=> exists X: S_3(x1, x2, X)=0 and S_3(x3, xR, X)=0
        # Her (x1, x2) in FB_x x FB_x için X_1 = x(P1+P2), X_2 = x(P1-P2) (ikisi de rasyonel!),
        # sonra S_3(x3, xR, X) = 0'ın iki kökü x(R +- (P1 +- P2)) in H mi kontrol edilir!
        t_scan = time.time()
        scan_solutions = set()
        # 2D sinyal matrisleri (Fourier analizi için, B=64 ve B=128'de tam B x B 2D-DFT!)
        compute_dft = (B <= 128)
        if compute_dft:
            # Sinyal: f(i, j) = exp(2*pi*i * h(i, j) / p) burada h(i, j) = x(R - (P_i + P_j))^B mod p
            # (Eğer x_3 in H ise h(i, j) = 1; değilse F_p^* içinde sözde-rastgele!)
            grid_signal = [[0.0j for _ in range(B)] for _ in range(B)]

        for x1 in valid_xs:
            i1 = H_idx[x1]
            P1p, P1n = FB_x_to_pts[x1]
            for x2 in valid_xs:
                i2 = H_idx[x2]
                P2p, P2n = FB_x_to_pts[x2]
                # 4 işaret kombinasyonu -> 2 farklı x-değeri x(P1+P2), x(P1-P2)
                for S_pt in (P1p + P2p, P1p + P2n):
                    for sgn in (1, -1):
                        P3_cand = R - (sgn * S_pt)
                        if not P3_cand.is_zero() and P3_cand[0] in H_set:
                            # Gerçekten P1' + P2' + P3_cand == R olan işaret var!
                            trip = tuple(sorted([int(x1), int(x2), int(P3_cand[0])]))
                            scan_solutions.add(trip)
                if compute_dft:
                    C_pt = R - (P1p + P2p)
                    if not C_pt.is_zero():
                        val_powB = int(C_pt[0] ** B)
                        # Kompleks birim çember fazına göm: exp(2*pi*i * val_powB / p)
                        grid_signal[i1][i2] = cmath.exp(2j * math.pi * (val_powB / float(p)))
        scan_time = time.time() - t_scan
        assert scan_solutions == mitm_solutions, f"MITM ve S_4 taraması uyuşmadı: {mitm_solutions} vs {scan_solutions}"

        # --- 2D-DFT FOURIER DÜZLÜK (SUM-PRODUCT OBSTRUCTION) ANALİZİ ---
        dft_metrics = None
        if compute_dft:
            # Radix-2 1D FFT (saf Python/cmath, B=64 veya 128 için ~20 ms!)
            def fft1d(arr):
                N = len(arr)
                if N <= 1:
                    return arr
                even = fft1d(arr[0::2])
                odd = fft1d(arr[1::2])
                tw = [cmath.exp(-2j * math.pi * k / N) * odd[k] for k in range(N // 2)]
                return [even[k] + tw[k] for k in range(N // 2)] + [even[k] - tw[k] for k in range(N // 2)]

            # 2D FFT = satırlar FFT + sütunlar FFT
            row_fft = [fft1d(row) for row in grid_signal]
            col_fft = [fft1d([row_fft[r][c] for r in range(B)]) for c in range(B)]
            mags = [abs(col_fft[c][r]) for c in range(B) for r in range(B)]
            mean_sq = sum(m * m for m in mags) / float(len(mags))
            rms = math.sqrt(mean_sq)
            # Parseval enerji testi: sum |F|^2 == B^2 * sum |f|^2
            energy_time = sum(abs(grid_signal[r][c]) ** 2 for r in range(B) for c in range(B))
            energy_freq = sum(m * m for m in mags) / float(B * B)
            assert abs(energy_time - energy_freq) < 1e-6 * max(1.0, energy_time)

            # Beyaz gürültü göstergesi:
            # - max / rms oranı (seyrek sinyalde ~ B = 64..128; düz beyaz gürültüde ~ sqrt(2 ln(B^2)) ~ 4.1..4.4!)
            # - spectral entropy / log2(B^2) (1.0'a çok yakın -> tam düz spektrum!)
            max_mag = max(mags)
            tot_e = sum(m * m for m in mags)
            probs = [(m * m) / tot_e for m in mags if m > 0]
            entropy = -sum(pr * math.log2(pr) for pr in probs)
            max_entropy = math.log2(float(B * B))
            # Enerjinin %90'ını tutmak için gereken frekans katsayısı oranı:
            mags_sq_sorted = sorted((m * m for m in mags), reverse=True)
            cum = 0.0
            k90 = 0
            for v in mags_sq_sorted:
                cum += v
                k90 += 1
                if cum >= 0.90 * tot_e:
                    break

            dft_metrics = {
                "grid_size": f"{B}x{B}",
                "parseval_verified": True,
                "max_over_rms": round(max_mag / rms, 3),
                "expected_gaussian_max_over_rms": round(math.sqrt(math.log(float(B * B))), 3),
                "normalized_spectral_entropy": round(entropy / max_entropy, 4),
                "fraction_of_coeffs_for_90pct_energy": round(k90 / float(B * B), 4),
            }
            # Düzlük assert: normalize entropi > 0.90 (hiçbir düşük-frekanslı sıkışma yok!)
            assert dft_metrics["normalized_spectral_entropy"] > 0.90

        # Rastgele 40 hedef üzerinde ampirik ayrışma olasılığı (teori: ~ (|F_H|^3 / 6) / p)
        hits = 0
        trials = 40
        G_pt = E.gens()[0]
        for k_t in range(1, trials + 1):
            Rt = (k_t * 137 + 19) * G_pt
            found_t = False
            for P3 in FB_pts:
                T = Rt - P3
                if not T.is_zero() and T[0] in pair_table:
                    for (Qa, Qb) in pair_table[T[0]]:
                        if Qa + Qb + P3 == Rt:
                            found_t = True
                            break
                if found_t:
                    break
            if found_t:
                hits += 1

        theo_prob = min(1.0, (num_fb_pts ** 3 / 6.0) / float(p))
        cases.append({
            "B": B,
            "p": p,
            "n": n,
            "p_bits": int(ZZ(p).nbits()),
            "log_p_B": round(math.log(float(B), float(p)), 4),
            "valid_x_in_H": num_valid_x,
            "fb_points": num_fb_pts,
            "mitm_solutions_for_seeded_R": len(mitm_solutions),
            "scan_matches_mitm": True,
            "mitm_time_ms": round(mitm_time * 1000.0, 2),
            "scan_time_ms": round(scan_time * 1000.0, 2),
            "empirical_decomp_rate_40_trials": round(hits / float(trials), 3),
            "theoretical_decomp_rate_approx": round(theo_prob, 3),
            "dft_2d_sum_product_flatness": dft_metrics,
        })

    return cases


# ============================================================================
# BÖLÜM 4: SEMAEV-FFT & ALT-GRUP KESİN KARMAŞIKLIK ÜSSÜ ANALİZİ
# ============================================================================

def exact_complexity_exponent_table():
    """
    p^{1/2} (Pollard-rho / BSGS) ile tüm Semaev alt-grup (x^B = 1) algoritmalarının
    kesin karmaşıklık üslerini (log_p(ops)) karşılaştırır.
    """
    return [
        {
            "method": "Jenerik Pollard-rho + mu_6 (secp256k1)",
            "B_exp": "N/A",
            "per_relation_exp": "N/A",
            "total_dlp_exp": 0.5000,
            "secp256k1_log2_ops": 127.03,
            "beats_sqrt_p": False,
            "note": "sqrt(pi*n/12) = 2^{127.033} — bilinen klasik altın standart.",
        },
        {
            "method": "S_4 Alt-Grup 2D-FFT + x_3^B=1 Kontrolü (B = p^{1/3})",
            "B_exp": "1/3",
            "per_relation_exp": "2/3 (B^2 log B)",
            "total_dlp_exp": 1.0000,
            "secp256k1_log2_ops": 256.0,
            "beats_sqrt_p": False,
            "note": "B ilişki * B^2 = B^3 = p; üstelik p-1'de B ~ p^{1/3} alt-grubu YOK!",
        },
        {
            "method": "S_4 Alt-Grup Meet-in-the-Middle (P1+P2 tablo + B hedef R-P3 + Wiedemann)",
            "B_exp": "1/3",
            "per_relation_exp": "1/3 amortize (tablo B^2)",
            "total_dlp_exp": 0.6667,
            "secp256k1_log2_ops": 170.67,
            "beats_sqrt_p": False,
            "note": "Tablo O(B^2)=p^{2/3}, sorgular B*B=p^{2/3}, Wiedemann O(B^2)=p^{2/3}; sqrt(p)'den +43.6 bit KÖTÜ!",
        },
        {
            "method": "S_4 Sparse Resultant Res_{x3}(S_4, x_3^B-1) + Bivariate Evaluation",
            "B_exp": "1/3",
            "per_relation_exp": "2/3 (deg 4B, B^2 nokta)",
            "total_dlp_exp": 1.0000,
            "secp256k1_log2_ops": 256.0,
            "beats_sqrt_p": False,
            "note": "deg_{x1,x2} = 4B; 2D-FFT üzerinde Sum-Product engeli -> düz beyaz spektrum (H=0.98)!",
        },
        {
            "method": "S_5 Dengeli 2+2 Çarpışma (B = p^{1/4})",
            "B_exp": "1/4",
            "per_relation_exp": "1/2 (B^2 = p^{1/2})",
            "total_dlp_exp": 0.7500,
            "secp256k1_log2_ops": 192.0,
            "beats_sqrt_p": False,
            "note": "1 ilişki p^{1/2} ama B=p^{1/4} ilişki toplamı B*B^2 = p^{3/4}!",
        },
        {
            "method": "HİPOTETİK 1D-FFT Konvolüsyon Mucizesi (Eliptik 3SUM O(B^{1+eps}))",
            "B_exp": "1/3",
            "per_relation_exp": "1/3 + eps (varsayım)",
            "total_dlp_exp": 0.6667,
            "secp256k1_log2_ops": 170.67,
            "beats_sqrt_p": False,
            "note": "ŞOK SONUÇ: 1 ilişki O(B) olsa bile B ilişki + Wiedemann O(B^2) = p^{2/3} > sqrt(p)!!",
        },
        {
            "method": "HİPOTETİK O(B^{1+eps}) Çözücü + m=5 (B = p^{1/4}) -> B^2 = p^{1/2}",
            "B_exp": "1/4",
            "per_relation_exp": "1/4 + eps (varsayım)",
            "total_dlp_exp": 0.5000,
            "secp256k1_log2_ops": 128.0,
            "beats_sqrt_p": False,
            "note": "Ancak m >= 6 (B = p^{1/5}) VE ilişki başı o(B) = o(p^{1/5}) çözücü ile B^2 = p^{2/5} < sqrt(p)!",
        },
        {
            "method": "HİPOTETİK m >= 6 + Polinom/Sub-B İlişki Çözücüsü (B = p^{1/5})",
            "B_exp": "1/5",
            "per_relation_exp": "< 1/5 (mucize eşik!)",
            "total_dlp_exp": 0.4000,
            "secp256k1_log2_ops": 102.4,
            "beats_sqrt_p": True,
            "note": "İndeks kalkülüsü Wiedemann duvarı B^2 = p^{2/(m-1)} < p^{1/2} için m >= 6 (B <= p^{1/5}) ZORUNLUDUR!",
        },
    ]


def main():
    t0 = time.time()
    print("=" * 80)
    print("ÇATLAK ADAYI 2 — secp256k1 p±1, n±1 ÇARPANLARI & ALT-GRUP SEMAEV-FFT")
    print("=" * 80)

    fac_res = analyze_secp256k1_factorizations()
    print("\n--- 1) Gerçek secp256k1 Tam Asal Çarpanlamaları ---")
    for name, d in fac_res.items():
        f_str = " * ".join(
            f"{x['prime']}^{x['exp']}({x['bits']}b)" if x["exp"] > 1 else f"{x['prime']}({x['bits']}b)"
            for x in d["factors"]
        )
        print(f"  {name}: {f_str}")
        c3 = d["closest_to_one_third"]
        c4 = d["closest_to_one_fourth"]
        ch = d["cheon_strong_dh_optimum"]
        print(
            f"     -> [20..128b] bölen sayısı = {d['divisors_in_20_to_128_bits_count']}, "
            f"en yakın 1/3: 2^{c3['divisor_bits']:.2f} (fark {c3['abs_bit_gap']:.2f}b), "
            f"en yakın 1/4: 2^{c4['divisor_bits']:.2f} (fark {c4['abs_bit_gap']:.2f}b), "
            f"Cheon d-SDH: 2^{ch['log2_cost_sqrt_n_over_d_plus_d']:.2f}"
        )

    sym_res = symbolic_s3_s4_degree_and_discriminant_proof()
    print("\n--- 2) Sembolik S_3 / S_4 Derece & Diskriminant İspatı ---")
    print(f"  S_3 deg_X = {sym_res['S3_deg_X']}, Disc_X = {sym_res['S3_disc_X_identity']}")
    print(f"  S_4 dereceleri (x1,x2,x3,xR) = {sym_res['S4_degrees_x1_x2_x3_xR']} (KUADRATİK DEĞİL, DERECE 4!)")
    for row in sym_res["Res_x3_S4_and_x3B_minus_1_growth"]:
        print(f"  B={row['B']}: Res_x3(S_4, x3^B-1) deg=({row['deg_x1']}, {row['deg_x2']}), tot={row['total_deg']}, terim={row['num_terms']}")

    proto_res = run_subgroup_fft_prototype()
    print("\n--- 3) Canlı Sage Prototipi (B | p-1, B ~ p^{1/3}, Oyuncak secp256k1 Ailesi) ---")
    for c in proto_res:
        dft = c["dft_2d_sum_product_flatness"]
        dft_str = (
            f"2D-DFT H_norm={dft['normalized_spectral_entropy']}, max/RMS={dft['max_over_rms']}, "
            f"90%_enerji_katsayı={dft['fraction_of_coeffs_for_90pct_energy']}"
            if dft else "(B=256 DFT atlandı)"
        )
        print(
            f"  B={c['B']:3d}, p={c['p']} ({c['p_bits']}b, log_p(B)={c['log_p_B']}), "
            f"|F_H|={c['fb_points']}, MITM==Scan={c['scan_matches_mitm']} "
            f"(çözüm={c['mitm_solutions_for_seeded_R']}), hit={c['empirical_decomp_rate_40_trials']} "
            f"(teori {c['theoretical_decomp_rate_approx']}) | {dft_str}"
        )

    comp_table = exact_complexity_exponent_table()
    print("\n--- 4) Kesin Karmaşıklık Üssü Tablosu (Wiedemann B^2 Duvarı Dahil!) ---")
    for row in comp_table:
        print(f"  {row['method']:<66} exp={row['total_dlp_exp']:.4f} (2^{row['secp256k1_log2_ops']:.1f}) beats={row['beats_sqrt_p']}")

    elapsed = round(time.time() - t0, 2)
    payload = {
        "elapsed_sec": elapsed,
        "secp256k1_factorizations": fac_res,
        "symbolic_s3_s4_proof": sym_res,
        "live_subgroup_fft_prototype": proto_res,
        "complexity_table": comp_table,
    }
    def _json_default(o):
        try:
            return float(o)
        except Exception:
            return str(o)

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default))
    print(f"\n[OK] Tüm assertler geçti! Süre: {elapsed}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

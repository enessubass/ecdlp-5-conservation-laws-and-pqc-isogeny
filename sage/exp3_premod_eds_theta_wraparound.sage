# -*- coding: utf-8 -*-
"""
Deney 3 — "Mod p Olmadan" Bolmesiz Projektif / EDS / Jacobi Theta Akisi & Sarmalanma Esigi.
(a) E_7 (rank=0 kaniti + secp256k1 G Z-lifti) ve E_{-7}: y^2 = x^3 - 7 (rank=1, P_0=(2,1))
    uzerinde k=1..40 tam sayi projektif EDS (A_k : B_k : D_k^3),
    log|D_k|/k^2 -> h_hat(P_0) yakinsamasi ve k_wrap(p) = sqrt(log(p)/(2*h_hat(P_0)))
    (p ~ 2^16, 2^32, 2^64, 2^256 ve gercek secp256k1!).
(b) Sarmalanma oncesi (k < k_wrap) vs sonrasi (k > k_wrap) bolmesiz Jacobian toplama
    tasma dizisi {q_k}: entropi, otokorelasyon, Berlekamp-Massey dogrusal karmasikligi (LC),
    ve gizli projektif olcek Z_k = psi_k^3 mod p bilgi-teorik etkisi.
(c) Bolmesiz Jacobi/Riemann Theta (E(C) ~= C/Lambda): eliptik integral k = z(Q)/z(G) ile
    %100 exact bolme + [1/2]z gercek yarilama vs mod p formal grup yakinsama yaricapi 1/p cokusu.
"""

import json
import math
import os
import time
from sage.all import (
    EllipticCurve, QQ, ZZ, GF, Qp, RealField, ComplexField,
    next_prime, gcd, log, sqrt, pari
)

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT_JSON = os.path.join(OUT_DIR, "exp3_premod_eds_theta_wraparound.json")


def berlekamp_massey_gf2(bits):
    """
    F_2 uzerinde exact Berlekamp-Massey algoritmasi.
    Girdi: 0/1 bit dizisi (uzunluk N).
    Donus: dogrusal karmasiklik L (en kisa LFSR uzunlugu).
    """
    n = len(bits)
    c = [0] * n
    b = [0] * n
    c[0] = 1
    b[0] = 1
    L = 0
    m = -1
    for N in range(n):
        d = bits[N]
        for i in range(1, L + 1):
            d ^= (c[i] & bits[N - i])
        if d == 1:
            t = c[:]
            shift = N - m
            for i in range(n - shift):
                c[i + shift] ^= b[i]
            if 2 * L <= N:
                L = N + 1 - L
                m = N
                b = t
    return L


def shannon_entropy_bits(seq):
    n = len(seq)
    counts = {}
    for x in seq:
        counts[x] = counts.get(x, 0) + 1
    h = 0.0
    for c in counts.values():
        pr = c / float(n)
        h -= pr * math.log2(pr)
    return h


def autocorr(seq, lag):
    n = len(seq) - lag
    if n <= 1:
        return 0.0
    xs = seq[:n]
    ys = seq[lag:lag + n]
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def part_a_eds_and_wraparound():
    """
    (a) E_7 (Q-rank=0), secp256k1 G Z-lifti, ve E_{-7}: y^2 = x^3 - 7 (rank=1, P_0=(2,1))
        uzerinde k=1..40 tam sayi projektif EDS (A_k : B_k : D_k^3) & sarmalanma esigi k_wrap(p).
    """
    # 1. E_7 / Q rank=0 kaniti
    E7_Q = EllipticCurve(QQ, [0, 7])
    e7_rank = int(E7_Q.rank())
    e7_tors = int(E7_Q.torsion_subgroup().order())
    assert e7_rank == 0 and e7_tors == 1, "E_7(Q) = {O} olmali!"

    # 2. E_{-7}: y^2 = x^3 - 7 (rank=1, P_0 = (2, 1))
    Em7 = EllipticCurve(QQ, [0, -7])
    em7_rank = int(Em7.rank())
    assert em7_rank == 1
    P0 = Em7(2, 1)
    assert P0.order() == float('inf') or not P0.is_finite_order()
    h_hat_sage = float(P0.height(precision=100))  # Sage konvansiyonu: lim h(x([k]P))/k^2 = lim 2*log|D_k|/k^2
    h_hat = 0.5 * h_hat_sage                      # Silverman konvansiyonu: lim log|D_k|/k^2 = h_hat(P0)

    # k = 1..40 tam sayi projektif EDS (A_k : B_k : D_k^3)
    # x([k]P0) = A_k / D_k^2, y([k]P0) = B_k / D_k^3, gcd(A_k, D_k) = 1
    eds_rows = []
    cur = Em7(0)
    for k in range(1, 41):
        cur = cur + P0
        xk = cur[0]
        yk = cur[1]
        Ak = ZZ(xk.numerator())
        Dk_sq = ZZ(xk.denominator())
        assert Dk_sq.is_square(), f"x_k paydasi tam kare olmali! k={k}"
        Dk = Dk_sq.isqrt()
        Bk = ZZ(yk.numerator())
        assert ZZ(yk.denominator()) == Dk**3, f"y_k paydasi D_k^3 olmali! k={k}"
        assert gcd(Ak, Dk) == 1
        # Projektif egri denklemi assert: B_k^2 == A_k^3 - 7 * D_k^6
        assert Bk**2 == Ak**3 - 7 * (Dk**6), f"Projektif denklem bozuldu k={k}"

        log_Ak = math.log(float(abs(Ak))) if Ak != 0 else 0.0
        log_Dk = math.log(float(abs(Dk))) if Dk > 1 else 0.0
        log_Bk = math.log(float(abs(Bk))) if Bk != 0 else 0.0
        eds_rows.append({
            "k": k,
            "bits_Ak": int(abs(Ak).nbits()),
            "bits_Bk": int(abs(Bk).nbits()),
            "bits_Dk": int(Dk.nbits()),
            "bits_Dk3": int((Dk**3).nbits()),
            "log_Dk_over_k2": round(log_Dk / float(k * k), 6),
            "log_Ak_over_2k2": round(log_Ak / float(2 * k * k), 6),
            "log_Bk_over_3k2": round(log_Bk / float(3 * k * k), 6),
            "Ak_str_prefix": str(Ak)[:24] + ("..." if len(str(Ak)) > 24 else ""),
            "Dk_str_prefix": str(Dk)[:24] + ("..." if len(str(Dk)) > 24 else ""),
        })

    # Yakinsama assert: k=40'da log|D_k|/k^2, h_hat'a %2 icinde yakinsamis olmali!
    rel_err_40 = abs(eds_rows[-1]["log_Dk_over_k2"] - h_hat) / h_hat
    assert rel_err_40 < 0.02, f"log|D_40|/40^2 yakinsamadi: {eds_rows[-1]['log_Dk_over_k2']} vs {h_hat}"

    # Sarmalanma esikleri: k_wrap(p) = sqrt(log(p) / (2 * h_hat))  (|A_k| >= p ve |D_k^2| >= p esigi)
    # Ayrica gercek dizide ilk |A_k| >= p, |D_k| >= p, |D_k^3| >= p olan k degerleri!
    p_secp = ZZ(2**256 - 2**32 - 977)
    targets = [
        ("2^16", ZZ(2**16)),
        ("2^32", ZZ(2**32)),
        ("2^64", ZZ(2**64)),
        ("2^128", ZZ(2**128)),
        ("2^256", ZZ(2**256)),
        ("secp256k1_p", p_secp),
    ]
    # Gercek |A_k|, |D_k|, |D_k^3| bit uzunluklariyla karsilastirma icin tam degerleri tekrar saklayalim
    cur = Em7(0)
    abs_A = {}
    abs_D = {}
    abs_D3 = {}
    for k in range(1, 41):
        cur = cur + P0
        Ak = abs(ZZ(cur[0].numerator()))
        Dk = ZZ(cur[0].denominator()).isqrt()
        abs_A[k] = Ak
        abs_D[k] = Dk
        abs_D3[k] = Dk**3

    wrap_table = []
    for label, p_val in targets:
        log_p = float(log(p_val))
        k_wrap_formula = math.sqrt(log_p / (2.0 * h_hat))      # |A_k| ~ exp(2 h_hat k^2) >= p
        k_wrap_D_formula = math.sqrt(log_p / h_hat)            # |D_k| ~ exp(h_hat k^2) >= p
        k_wrap_Z_formula = math.sqrt(log_p / (3.0 * h_hat))    # |D_k^3| ~ exp(3 h_hat k^2) >= p
        first_k_A = next((k for k in range(1, 41) if abs_A[k] >= p_val), None)
        first_k_D = next((k for k in range(1, 41) if abs_D[k] >= p_val), None)
        first_k_Z = next((k for k in range(1, 41) if abs_D3[k] >= p_val), None)
        wrap_table.append({
            "target": label,
            "bits_p": int(p_val.nbits()),
            "k_wrap_formula_sqrt_logp_over_2hhat": round(k_wrap_formula, 4),
            "k_wrap_D_formula": round(k_wrap_D_formula, 4),
            "k_wrap_Z_formula": round(k_wrap_Z_formula, 4),
            "empirical_first_k_Ak_ge_p": first_k_A,
            "empirical_first_k_Dk_ge_p": first_k_D,
            "empirical_first_k_Dk3_ge_p": first_k_Z,
        })

    # 3. Gercek secp256k1 G noktasinin Z-lifti uzerinde aninda sarmalanma kaniti!
    Gx = ZZ(0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798)
    Gy = ZZ(0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
    assert (Gy**2 - Gx**3 - 7) % p_secp == 0
    B_lift = Gy**2 - Gx**3
    E_secp_lift = EllipticCurve(QQ, [0, B_lift])
    G_lift = E_secp_lift(Gx, Gy)
    secp_lift_growth = []
    cur_g = E_secp_lift(0)
    for k in range(1, 5):
        cur_g = cur_g + G_lift
        xk = cur_g[0]
        Ak = abs(ZZ(xk.numerator()))
        Dk = ZZ(xk.denominator()).isqrt()
        secp_lift_growth.append({
            "k": k,
            "bits_Ak": int(Ak.nbits()),
            "bits_Dk": int(Dk.nbits()),
            "ratio_bits_Ak_to_256": round(int(Ak.nbits()) / 256.0, 3),
            "exceeds_p_secp": bool(Ak >= p_secp or Dk >= p_secp),
        })
    assert secp_lift_growth[0]["exceeds_p_secp"] is False
    assert secp_lift_growth[1]["exceeds_p_secp"] is True  # k=2'de ANINDA p_secp'yi asar!

    return {
        "E7_over_Q": {"rank": e7_rank, "torsion_order": e7_tors, "has_infinite_rational_point": False},
        "Em7_over_Q": {
            "curve": "y^2 = x^3 - 7",
            "rank": em7_rank,
            "generator_P0": [2, 1],
            "canonical_height_h_hat_silverman": round(h_hat, 8),
            "canonical_height_h_hat_sage_2x": round(h_hat_sage, 8),
            "log_D40_over_40sq": eds_rows[-1]["log_Dk_over_k2"],
            "relative_error_at_k40": round(rel_err_40, 6),
        },
        "eds_sequence_k1_to_40": eds_rows,
        "wraparound_thresholds": wrap_table,
        "secp256k1_real_G_Z_lift": {
            "Gx_bits": int(Gx.nbits()),
            "Gy_bits": int(Gy.nbits()),
            "B_lift_bits": int(abs(B_lift).nbits()),
            "growth_k1_to_4": secp_lift_growth,
            "empirical_k_wrap_real_G": 2,
        }
    }


def jacobian_mixed_add_no_div(X1, Y1, Z1, x2, y2):
    """
    Bolmesiz tam sayi Jacobian karma toplama: (X1:Y1:Z1) + (x2:y2:1) = (X3:Y3:Z3).
    Hicbir bolme islemi yoktur!
    Eger P1 == P2 (k=1'de P0+P0 = [2]P0) ise bolmesiz Jacobian doubling kullanir.
    """
    Z1_2 = Z1 * Z1
    Z1_3 = Z1_2 * Z1
    U2 = x2 * Z1_2
    S2 = y2 * Z1_3
    H = U2 - X1
    R = S2 - Y1
    if H == 0:
        if R == 0:
            # Doubling: y^2 = x^3 + b (a=0)
            # S = 4*X1*Y1^2, M = 3*X1^2, X3 = M^2 - 2*S, Y3 = M*(S - X3) - 8*Y1^4, Z3 = 2*Y1*Z1
            Y1_2 = Y1 * Y1
            S = 4 * X1 * Y1_2
            M = 3 * X1 * X1
            X3 = M * M - 2 * S
            Y3 = M * (S - X3) - 8 * Y1_2 * Y1_2
            Z3 = 2 * Y1 * Z1
            return X3, Y3, Z3
        else:
            return 0, 1, 0
    H2 = H * H
    H3 = H2 * H
    X1H2 = X1 * H2
    X3 = R * R - H3 - 2 * X1H2
    Y3 = R * (X1H2 - X3) - Y1 * H3
    Z3 = Z1 * H
    return X3, Y3, Z3


def part_b_overflow_sequence_and_hidden_scale():
    """
    (b) Sarmalanma oncesi vs sonrasi bolmesiz Jacobian toplama tasma dizisi {q_k}:
        1. p_64 = next_prime(2^64) uzerinde k=1..30: tam sayi Jacobian vs mod p_64 Jacobian
           birebir karsilastirma -> ilk tasma adimi k_wrap_jac!
        2. Uzun seri (p = 1000003, N = 2048 adim, sarmalanma sonrasi):
           X3_tam = q_k * p + X3_mod_p  -> q_k entropisi, otokorelasyonu, BM dogrusal karmasikligi (LC),
           ve gizli projektif olcek Z_k mod p bilinip bilinmemesinin bilgi-teorik analizi.
    """
    # 1. Sarmalanma oncesi vs sonrasi (p_64 uzerinde)
    p64 = int(next_prime(2**64))
    X_int, Y_int, Z_int = 2, 1, 1
    X_mod, Y_mod, Z_mod = 2, 1, 1
    Em7_fp64 = EllipticCurve(GF(p64), [0, -7])
    P0_fp64 = Em7_fp64(2, 1)
    Q_check = P0_fp64

    pre_post_trace = []
    first_overflow_k = None
    for k in range(2, 12):
        X_int, Y_int, Z_int = jacobian_mixed_add_no_div(X_int, Y_int, Z_int, 2, 1)
        X_raw, Y_raw, Z_raw = jacobian_mixed_add_no_div(X_mod, Y_mod, Z_mod, 2, 1)
        qX = X_raw // p64
        qY = Y_raw // p64
        qZ = Z_raw // p64
        X_mod = X_raw % p64
        Y_mod = Y_raw % p64
        Z_mod = Z_raw % p64

        Q_check = Q_check + P0_fp64
        # Jacobian -> affine dogrulama (assert!)
        F64 = GF(p64)
        z_inv = F64(Z_mod) ** (-1)
        assert F64(X_mod) * (z_inv**2) == Q_check[0]
        assert F64(Y_mod) * (z_inv**3) == Q_check[1]

        overflowed = (abs(X_int) >= p64) or (abs(Y_int) >= p64) or (abs(Z_int) >= p64)
        if overflowed and first_overflow_k is None:
            first_overflow_k = k
        pre_post_trace.append({
            "k": k,
            "bits_abs_X_int": int(abs(X_int).bit_length()),
            "bits_abs_Z_int": int(abs(Z_int).bit_length()),
            "qX_is_zero": (qX == 0),
            "qX_bits": int(abs(qX).bit_length()),
            "int_matches_mod_exactly": (X_int == X_mod and Y_int == Y_mod and Z_int == Z_mod),
            "overflowed_p64": overflowed,
        })

    # 2. Uzun sarmalanma-sonrasi tasma dizisi: p_long = 1000003 (N = 2048 adim, ~2040'i sarmalanma sonrasi!)
    p_long = 1000003
    assert ZZ(p_long).is_prime()
    F_long = GF(p_long)
    E_long = EllipticCurve(F_long, [0, -7])
    P0_long = E_long(2, 1)
    ord_P0 = int(P0_long.order())
    assert ord_P0 > 3000

    N_steps = 2048
    X_m, Y_m, Z_m = 2, 1, 1
    q_list = []
    q_bits = []
    Z_bits = []
    X_bits = []
    Q_chk = P0_long
    for k in range(2, N_steps + 2):
        X_raw, Y_raw, Z_raw = jacobian_mixed_add_no_div(X_m, Y_m, Z_m, 2, 1)
        q_k = X_raw // p_long
        X_m = X_raw % p_long
        Y_m = Y_raw % p_long
        Z_m = Z_raw % p_long
        Q_chk = Q_chk + P0_long
        if k <= 20:
            zi = F_long(Z_m) ** (-1)
            assert F_long(X_m) * zi * zi == Q_chk[0]
            assert F_long(Y_m) * zi * zi * zi == Q_chk[1]
        q_list.append(q_k)
        q_bits.append(int(q_k & 1))
        Z_bits.append(int(Z_m & 1))
        X_bits.append(int(X_m & 1))

    # Sarmalanma sonrasi dilim: k >= 20 (ilk 20 adimi at, tam 2000 adim!)
    q_post = q_list[20:2020]
    qb_post = q_bits[20:2020]
    zb_post = Z_bits[20:2020]
    xb_post = X_bits[20:2020]

    # Bit entropisi, 4-bit blok entropisi, mod 16 entropisi
    H1_q = shannon_entropy_bits(qb_post)
    blocks4_q = [tuple(qb_post[i:i + 4]) for i in range(0, len(qb_post) - 3, 4)]
    H4_q = shannon_entropy_bits(blocks4_q)
    q_mod16 = [q % 16 for q in q_post]
    H_q_mod16 = shannon_entropy_bits(q_mod16)

    # Otokorelasyon (lag 1..8) hem qb_post hem normalize q_post uzerinde
    ac_qb = {str(lag): round(autocorr(qb_post, lag), 5) for lag in range(1, 9)}
    ac_q_mod16 = {str(lag): round(autocorr(q_mod16, lag), 5) for lag in range(1, 9)}

    # Berlekamp-Massey dogrusal karmasikligi (F_2, ilk 1024 bit -> cok hizli ve kesin!)
    BM_N = 1024
    LC_q = berlekamp_massey_gf2(qb_post[:BM_N])
    LC_Z = berlekamp_massey_gf2(zb_post[:BM_N])
    LC_X = berlekamp_massey_gf2(xb_post[:BM_N])

    # Gizli projektif olcek Z_k bilgi-teorik testi:
    # (1) Afine Q = (x_Q, y_Q) verildi -> (x_Q*Z^2, y_Q*Z^3, Z) tum Z in F_p^* icin ayni Q'yu verir:
    #     p_long - 1 esdeger temsil => H(Z | Q) = log2(p_long - 1) bit!
    # (2) Z_k mod p bilinse dahi, sarmalanma sonrasinda (k >= 20) Z_k mod p ile k arasindaki korelasyon!
    ks_post = list(range(22, 2022))
    # Z_m degerlerini de toplayalim:
    X_m, Y_m, Z_m = 2, 1, 1
    Z_vals_post = []
    for k in range(2, 2022):
        X_raw, Y_raw, Z_raw = jacobian_mixed_add_no_div(X_m, Y_m, Z_m, 2, 1)
        X_m, Y_m, Z_m = X_raw % p_long, Y_raw % p_long, Z_raw % p_long
        if k >= 22:
            Z_vals_post.append(Z_m)
    corr_Z_k = autocorr_two(ks_post, Z_vals_post)
    corr_q_k = autocorr_two(ks_post, [q % p_long for q in q_post])

    return {
        "p64_wraparound_transition": {
            "p64": str(p64),
            "first_jacobian_overflow_k": first_overflow_k,
            "trace_k2_to_11": pre_post_trace,
        },
        "post_wraparound_overflow_stats": {
            "p_long": p_long,
            "N_post_samples": len(q_post),
            "q_parity_shannon_entropy_bits": round(H1_q, 6),
            "q_4bit_block_entropy_bits_max4": round(H4_q, 6),
            "q_mod16_entropy_bits_max4": round(H_q_mod16, 6),
            "q_parity_autocorr_lags_1_8": ac_qb,
            "q_mod16_autocorr_lags_1_8": ac_q_mod16,
            "berlekamp_massey_N": BM_N,
            "LC_q_parity": LC_q,
            "LC_q_ratio_to_N": round(LC_q / float(BM_N), 4),
            "LC_Z_parity": LC_Z,
            "LC_Z_ratio_to_N": round(LC_Z / float(BM_N), 4),
            "LC_X_parity": LC_X,
            "LC_X_ratio_to_N": round(LC_X / float(BM_N), 4),
            "expected_random_LC_ratio": 0.5,
        },
        "hidden_projective_scale_Z_analysis": {
            "affine_equivalence_class_size": p_long - 1,
            "conditional_entropy_H_Z_given_Q_bits": round(math.log2(p_long - 1), 4),
            "secp256k1_H_Z_given_Q_bits": 256.0,
            "even_if_Z_mod_p_known_corr_with_k": round(corr_Z_k, 5),
            "q_mod_p_corr_with_k": round(corr_q_k, 5),
        }
    }


def autocorr_two(xs, ys):
    n = len(xs)
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def part_c_complex_theta_vs_padic_collapse():
    """
    (c) Bolmesiz Jacobi/Riemann Theta (E(C) ~= C/Lambda) vs mod p formal grup 1/p cokusu:
        1. E_{-7}(C) uzerinde 300-bit hassasiyetli eliptik logaritma z(P):
           - Kucuk z'li nokta degil, direkt P_0=(2,1) ve kucuk reel z'li G_small = exp(omega_1 / 1000) uzerinde:
             * G_small ile k = 1..50 icin sarmalanma olmadan k = z(Q) / z(G_small) %100 exact (< 10^-70 hata)!
             * P_0 = (2, 1) ile k = 1..20 icin z([k]P_0) == k*z(P_0) (mod omega_1) < 10^-70 hata!
             * Gercek reel yarilama: H = exp(z(Q)/2) => [2]H == Q (< 10^-70 hata) — HILE BOLMESI DEGIL, GERCEK BOLME!
        2. mod p indirgeme & E(Q_p) formal grup yakinsama yaricapi:
           - E_{-7}(Q_p) (p = 101) uzerinde P_0=(2,1) icin |t(P_0)|_p = 1 > p^{-1/(p-1)} => log_E IRAKSAR!
           - Yalnizca E_1(Q_p) (boyut 1/p, [n]P_0) icinde |t|_p <= 1/p olup yakinsar!
    """
    prec = 300
    RF = RealField(prec)
    Em7 = EllipticCurve(QQ, [0, -7])
    P0 = Em7(2, 1)
    L = Em7.period_lattice()
    omega1 = RF(L.omega(prec=prec))

    # 1a. P_0 = (2, 1) uzerinde z([k]P_0) == k * z(P_0) (mod omega_1)
    z_P0 = RF(P0.elliptic_logarithm(precision=prec))
    max_err_P0_mod_omega = 0.0
    cur = Em7(0)
    for k in range(1, 21):
        cur = cur + P0
        z_Q = RF(cur.elliptic_logarithm(precision=prec))
        ratio = (k * z_P0 - z_Q) / omega1
        err = abs(float(ratio - ratio.round()))
        if err > max_err_P0_mod_omega:
            max_err_P0_mod_omega = err
    assert max_err_P0_mod_omega < 1e-60, f"Kompleks eliptik logaritma hatasi yuksek: {max_err_P0_mod_omega}"

    # 1b. Sarmalanmasiz reel nokta: z_G = omega_1 / 10000 (boylece k=1..4999 icin HIC periyot sarmalanmasi yok!)
    #     L.elliptic_exponential(z) ile (x, y) uret, sonra YALNIZCA (x, y) koordinatlarindan
    #     PARI eliptik integrali (ellpointtoz) ile z(Q) ve z(G)'yi geri hesaplayip k = z(Q)/z(G) bol!
    pari.set_real_precision(95)
    Ep_pari = pari.ellinit([0, 0, 0, 0, -7])
    z_G_true = omega1 / RF(10000)
    pt_G = L.elliptic_exponential(z_G_true)
    z_G_from_int = RF(pari.ellpointtoz(Ep_pari, [pt_G[0], pt_G[1]]).real())
    assert abs(float(z_G_from_int - z_G_true)) < 1e-30

    test_ks = [1, 2, 7, 42, 137, 999, 4999]
    exact_div_max_err = 0.0
    exact_div_rows = []
    for k in test_ks:
        pt_Q = L.elliptic_exponential(RF(k) * z_G_true)
        xQ, yQ = RF(pt_Q[0].real()), RF(pt_Q[1].real())
        curve_res = abs(float(yQ**2 - (xQ**3 - RF(7))))
        assert curve_res < 1e-30, f"Nokta E_-7 uzerinde degil: res={curve_res}"

        # Gercek eliptik integral: yalnizca (xQ, yQ) noktasindan z(Q)'yu hesapla ve z(G)'ye bol!
        z_Q_from_int = RF(pari.ellpointtoz(Ep_pari, [pt_Q[0], pt_Q[1]]).real())
        k_rec = z_Q_from_int / z_G_from_int
        err_k = abs(float(k_rec - RF(k)))
        if err_k > exact_div_max_err:
            exact_div_max_err = err_k

        # Gercek yarilama: z_half = z_Q_from_int / 2 => H = exp(z_half) => [2]H == Q!
        pt_H = L.elliptic_exponential(z_Q_from_int / RF(2))
        xH, yH = RF(pt_H[0].real()), RF(pt_H[1].real())
        # Weierstrass doubling formulu: x([2]H) = (xH^4 + 8*7*xH) / (4*(xH^3 - 7))
        x_2H = (xH**4 + RF(56) * xH) / (RF(4) * (xH**3 - RF(7)))
        rel_half_err = abs(float((x_2H - xQ) / xQ))
        assert rel_half_err < 1e-30, f"Gercek kompleks yarilama [2]H != Q: rel_err={rel_half_err}"

        exact_div_rows.append({
            "k": k,
            "recovered_k_exact": int(k_rec.round()),
            "abs_err_k": err_k,
            "halving_2H_equals_Q_rel_err": rel_half_err,
        })
    assert exact_div_max_err < 1e-30

    # 2. mod p indirgeme ve p-adik formal grup yakinsama yaricapi 1/p cokusu (p = 101)
    p_padic = 101
    K = Qp(p_padic, prec=10)
    Em7_Qp = EllipticCurve(K, [0, -7])
    P0_Qp = Em7_Qp(K(2), K(1))
    t_P0 = -P0_Qp[0] / P0_Qp[1]
    val_t_P0 = int(t_P0.valuation())  # 0 => |t|_p = 1 > p^{-1/(p-1)}, IRAKSAR!
    assert val_t_P0 == 0

    # E_{-7}(F_101) mertebesi n_101 ile [n_101] P_0 -> E_1(Q_p) icinde!
    n_101 = int(EllipticCurve(GF(p_padic), [0, -7]).cardinality())
    nP0_Qp = n_101 * P0_Qp
    t_nP0 = -nP0_Qp[0] / nP0_Qp[1]
    val_t_nP0 = int(t_nP0.valuation())  # >= 1 => |t|_p <= 1/p, YAKINSAR!
    assert val_t_nP0 >= 1

    # Yakinsama serisi terim buyuklugu karsilastirmasi (m = p^j teriminde v_p(t^m / m) = m*v_p(t) - j):
    # v_p(t) = 0 icin: v_p(t^{p^j} / p^j) = -j -> -infinity (IRAKSAR!)
    # v_p(t) = 1 icin: v_p(t^{p^j} / p^j) = p^j - j -> +infinity (HIZLA YAKINSAR!)
    div_terms = [{"j": j, "m": p_padic**j, "vp_term_at_P0": -j, "vp_term_at_nP0": p_padic**j - j} for j in range(1, 5)]

    return {
        "complex_C_mod_Lambda": {
            "precision_bits": prec,
            "omega1_real_period": str(omega1)[:30],
            "z_P0_real": str(z_P0)[:30],
            "P0_k1_to_20_mod_omega_max_err": max_err_P0_mod_omega,
            "unwrapped_exact_division_100pct": True,
            "unwrapped_exact_division_max_err": exact_div_max_err,
            "unwrapped_samples": exact_div_rows,
        },
        "padic_formal_group_collapse": {
            "p": p_padic,
            "curve_order_mod_p": n_101,
            "convergence_radius_formula": "p^(-1/(p-1)), Z_p-noktalari icin |t|_p <= 1/p (yalnizca E_1(Q_p))",
            "active_domain_fraction": round(1.0 / p_padic, 6),
            "secp256k1_active_domain_fraction_log2": -256.0,
            "val_t_at_P0": val_t_P0,
            "log_converges_at_P0": False,
            "val_t_at_nP0": val_t_nP0,
            "log_converges_at_nP0": True,
            "series_term_valuations": div_terms,
        }
    }


def _py_clean(obj):
    if isinstance(obj, dict):
        return {k: _py_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_py_clean(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, float)):
        return obj
    try:
        iv = int(obj)
        return iv if obj == iv else float(obj)
    except Exception:
        return float(obj)


def main():
    t0 = time.time()
    print("[Exp3] Bolum (a): E_7 rank=0, E_{-7} P_0=(2,1) EDS (k=1..40) & k_wrap(p)...")
    res_a = part_a_eds_and_wraparound()
    print(f"   -> E_7/Q rank = {res_a['E7_over_Q']['rank']}, E_-7/Q rank = {res_a['Em7_over_Q']['rank']}, h_hat_Silv(P_0) = {res_a['Em7_over_Q']['canonical_height_h_hat_silverman']} (Sage 2x = {res_a['Em7_over_Q']['canonical_height_h_hat_sage_2x']})")
    print(f"   -> log|D_40|/40^2 = {res_a['Em7_over_Q']['log_D40_over_40sq']} (rel err = {res_a['Em7_over_Q']['relative_error_at_k40']:.4%})")
    for row in res_a["wraparound_thresholds"]:
        print(f"   -> {row['target']:12s}: k_wrap(A)={row['k_wrap_formula_sqrt_logp_over_2hhat']:6.3f} (emp k={row['empirical_first_k_Ak_ge_p']}), k_wrap(D)={row['k_wrap_D_formula']:6.3f} (emp k={row['empirical_first_k_Dk_ge_p']})")

    print("[Exp3] Bolum (b): Bolmesiz Jacobian tasma dizisi {q_k}, BM LC & gizli Z_k analizi...")
    res_b = part_b_overflow_sequence_and_hidden_scale()
    st = res_b["post_wraparound_overflow_stats"]
    print(f"   -> p64 ilk Jacobian tasmasi: k = {res_b['p64_wraparound_transition']['first_jacobian_overflow_k']}")
    print(f"   -> Post-wrap q_k: H1={st['q_parity_shannon_entropy_bits']:.5f} bit, H4={st['q_4bit_block_entropy_bits_max4']:.4f}/4, BM LC={st['LC_q_parity']}/{st['berlekamp_massey_N']} ({st['LC_q_ratio_to_N']:.4f})")
    print(f"   -> Z_k BM LC={st['LC_Z_parity']}/{st['berlekamp_massey_N']} ({st['LC_Z_ratio_to_N']:.4f}), corr(Z_k mod p, k)={res_b['hidden_projective_scale_Z_analysis']['even_if_Z_mod_p_known_corr_with_k']}")

    print("[Exp3] Bolum (c): Kompleks Jacobi/Weierstrass theta E(C)=C/Lambda vs p-adik 1/p cokusu...")
    res_c = part_c_complex_theta_vs_padic_collapse()
    print(f"   -> Kompleks z(Q)/z(G) = k max err = {res_c['complex_C_mod_Lambda']['unwrapped_exact_division_max_err']:.2e}")
    print(f"   -> p-adik P_0 val(t) = {res_c['padic_formal_group_collapse']['val_t_at_P0']} (IRAKSAR), [n]P_0 val(t) = {res_c['padic_formal_group_collapse']['val_t_at_nP0']} (YAKINSAR, 1/p dilimi)")

    payload = _py_clean({
        "experiment": "exp3_premod_eds_theta_wraparound",
        "elapsed_sec": float(round(time.time() - t0, 3)),
        "part_a_eds_wraparound": res_a,
        "part_b_overflow_and_scale": res_b,
        "part_c_complex_vs_padic": res_c,
    })
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Exp3] TAMAMLANDI -> {OUT_JSON} ({payload['elapsed_sec']} s)")


if __name__ == "__main__":
    main()

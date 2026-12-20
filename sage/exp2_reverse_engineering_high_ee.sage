#!/usr/bin/env sage
"""
Cephe 4 — Deney 2: "Ters-Mühendislik" Testi — Eliptik Enerjisi Yüksek Alt-Kümelerin x-Koordinat Yapısı
======================================================================================================
E_7(F_p): y^2 = x^3 + 7 (dost ve genel asal mertebeli eğriler) üzerinde:
  Yüksek eliptik enerjili (E_E ~ B^3) tabanlar:
    1. EAP      : {k*G : 1 <= k <= B}  (1D eliptik aritmetik ilerleme)
    2. GLV_BALL : {(a + b*lambda)*G : 0 < a^2 - a*b + b^2 <= R^2}  (2D Eisenstein/Z[w] GLV topu)
    3. GAP_2D   : {(a + b*s)*G : 1 <= a <= B1, 1 <= b <= B2}  (2D eliptik alt-kafes / GAP)
  Taban-cisim yapılı & rastgele karşılaştırma tabanları:
    4. AP       : x in [1, L]  (F_p toplamsal aralık)
    5. GP       : x in H <= F_p^*  (F_p^* çarpımsal alt-grup / GP)
    6. RANDOM   : Düzgün rastgele B nokta

Her taban için EXACT Sage + numpy FFT ölçümleri:
  - Çift-Dünya Enerjileri: E_+(F_x), E_x(F_x) vs E_E(F) + Çift-Dünya Belirsizlik/Ortogonallik indeksi
  - Minimum yok-edici polinom Phi_F(x) = prod_{x in F_x} (x - x_i) mod p:
      * Seyreklik (nnz / (deg+1)) — GLV_BALL için kesin x^(3j) teoremi assert!
      * Berlekamp-Massey doğrusal karmaşıklığı (hem Phi_F katsayıları hem x-koordinat dizisi)
      * secp256k1 bölme polinomları psi_k & EDS (Somos-4 / Ward) doğrulaması (%100 assert)
  - 3-Dünya EXACT Fourier Spektrumu (Parseval assert'li):
      * F_p toplamsal DFT (M_+ / sqrt(Bx))
      * F_p^* çarpımsal Mellin DFT (M_x / sqrt(Bx))
      * E_7(F_p) eliptik grup DFT (M_E / sqrt(B))
"""

import json
import math
import time
import random as pyrandom
from pathlib import Path
import numpy as np

from sage.all import (
    GF, EllipticCurve, PolynomialRing, ZZ, is_prime, primitive_root,
    divisors
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "exp2_results.json"

# 4 temsilci asal (3 dost + 1 genel) — geniş B ölçeği için B ~ 2*p^(1/3) ~ 24..64
TEST_CASES = [
    (1249, 1303, True, 36),
    (5953, 6091, True, 48),
    (14629, 14401, False, 54),
    (24151, 23929, True, 60),
    (46351, 46279, True, 72),
]


def bm_linear_complexity(seq, Fp):
    """Exact Berlekamp-Massey linear complexity over F_p (works for arbitrary length)."""
    n = len(seq)
    if n == 0:
        return 0
    C = [Fp(1)]
    B_poly = [Fp(1)]
    L = 0
    m = 1
    b = Fp(1)
    for i in range(n):
        # discrepancy d = seq[i] + sum_{j=1..L} C[j] * seq[i-j]
        d = Fp(seq[i])
        for j in range(1, L + 1):
            d += C[j] * Fp(seq[i - j])
        if d == 0:
            m += 1
        else:
            T = list(C)
            coef = d / b
            need = len(B_poly) + m
            if len(C) < need:
                C.extend([Fp(0)] * (need - len(C)))
            for j in range(len(B_poly)):
                C[j + m] -= coef * B_poly[j]
            if 2 * L <= i:
                L = i + 1 - L
                B_poly = T
                b = d
                m = 1
            else:
                m += 1
    # Verify recurrence holds for all i >= L
    for i in range(L, n):
        acc = Fp(seq[i])
        for j in range(1, L + 1):
            acc += C[j] * Fp(seq[i - j])
        assert acc == 0, f"Berlekamp-Massey verification failed at i={i}"
    return int(L)


def exact_energies_add_mul(xs, p):
    """Exact integer E_+(A) and E_x(A) in F_p."""
    from collections import Counter
    add_c = Counter()
    mul_c = Counter()
    m = len(xs)
    for i in range(m):
        xi = xs[i]
        for j in range(m):
            xj = xs[j]
            add_c[(xi + xj) % p] += 1
            if xi != 0 and xj != 0:
                mul_c[(xi * xj) % p] += 1
    E_add = sum(v * v for v in add_c.values())
    E_mul = sum(v * v for v in mul_c.values())
    return int(E_add), int(E_mul)


def exact_energy_group(S, n):
    """Exact integer E_E(S) in Z/nZ."""
    from collections import Counter
    c = Counter()
    m = len(S)
    for i in range(m):
        si = S[i]
        for j in range(m):
            c[(si + S[j]) % n] += 1
    return int(sum(v * v for v in c.values()))


def fft_max_nontrivial(indices, N, energy_exact=None):
    """Exact DFT over Z/NZ via numpy FFT; returns (max_mag, max/sqrt(size), max/size) with Parseval assert."""
    vec = np.zeros(N, dtype=np.float64)
    for idx in indices:
        vec[idx] += 1.0
    size = len(indices)
    fhat = np.fft.fft(vec)
    mags_sq = (fhat.real ** 2) + (fhat.imag ** 2)
    # Parseval 2nd moment
    p1 = float(np.sum(mags_sq)) / N
    assert abs(p1 - size) < 1e-5, f"Parseval k=1 failed: {p1} vs {size}"
    if energy_exact is not None:
        p2 = float(np.sum(mags_sq ** 2)) / N
        assert abs(p2 - energy_exact) / max(1.0, float(energy_exact)) < 1e-5, \
            f"Parseval k=2 failed: {p2} vs {energy_exact}"
    max_mag = float(np.sqrt(np.max(mags_sq[1:])))
    return max_mag, max_mag / math.sqrt(size), max_mag / size


def build_glv_ball(B_target, n, lam, idx_to_pt):
    """Build 2D Eisenstein GLV ball {(a + b*lam)*G : 0 < a^2 - ab + b^2 <= R^2} closest to B_target."""
    # Enumerate norms N(a + b*w) = a^2 - ab + b^2 up to radius
    R_max = int(math.ceil(math.sqrt(B_target))) + 4
    by_norm = {}
    for a in range(-R_max, R_max + 1):
        for b in range(-R_max, R_max + 1):
            if a == 0 and b == 0:
                continue
            nm = a * a - a * b + b * b
            if nm <= R_max * R_max:
                by_norm.setdefault(nm, []).append((a, b))
    norms_sorted = sorted(by_norm.keys())
    best_S = None
    best_R2 = None
    best_diff = 10**9
    acc_pairs = []
    for nm in norms_sorted:
        acc_pairs.extend(by_norm[nm])
        S = sorted({(a + b * lam) % n for a, b in acc_pairs})
        if 0 in S:
            S.remove(0)
        diff = abs(len(S) - B_target)
        if diff < best_diff and len(S) >= 12:
            best_diff = diff
            best_S = S
            best_R2 = nm
        if len(S) >= B_target + 12:
            break
    pts = [idx_to_pt[k] for k in best_S]
    return pts, best_S, best_R2


def verify_division_polynomials_and_eds(E, G, B, p, Fp):
    """Verify x(kG) = x(G) - psi_{k-1}*psi_{k+1} / psi_k^2 and EDS recurrence (Somos-4 / Ward)."""
    xG, yG = Fp(G[0]), Fp(G[1])
    # Compute psi_k(G) via Sage division_polynomial (note: for even k, two_torsion_multiplicity factor is 2*y)
    # Specifically, E.division_polynomial(k, x, two_torsion_multiplicity=1) returns f_k(x) where:
    #   for odd k:  psi_k(x, y) = f_k(x)
    #   for even k: psi_k(x, y) = 2*y * f_k(x)
    # Wait: let's check two_torsion_multiplicity=2 vs 1 cleanly via Sage's built-in definition:
    psi_vals = {0: Fp(0), 1: Fp(1)}
    deg_sum = 0
    for k in range(2, B + 3):
        poly_k = E.division_polynomial(k, two_torsion_multiplicity=0)
        deg_sum += int(poly_k.degree())
        val = poly_k(xG)
        if k % 2 == 0:
            val = val * (2 * yG)
        psi_vals[k] = Fp(val)

    # 1. Verify exact x(kG) formula for k = 1..B
    x_seq = []
    for k in range(1, B + 1):
        kG = k * G
        xk = Fp(kG[0])
        x_seq.append(int(xk))
        if k >= 2:
            lhs = xk
            rhs = xG - (psi_vals[k - 1] * psi_vals[k + 1]) / (psi_vals[k] ** 2)
            assert lhs == rhs, f"Division polynomial formula failed at k={k}!"

    # 2. Verify Elliptic Divisibility Sequence (EDS / Ward) recurrence:
    # W_{m+n} W_{m-n} = W_{m+1} W_{m-1} W_n^2 - W_{n+1} W_{n-1} W_m^2
    # Test n=2 (Somos-4-type): W_{m+2} W_{m-2} = W_{m+1} W_{m-1} W_2^2 - W_3 W_1 W_m^2
    for m in range(3, B + 1):
        lhs = psi_vals[m + 2] * psi_vals[m - 2]
        rhs = (psi_vals[m + 1] * psi_vals[m - 1] * (psi_vals[2] ** 2)
               - psi_vals[3] * psi_vals[1] * (psi_vals[m] ** 2))
        assert lhs == rhs, f"EDS Ward recurrence failed at m={m}!"

    # Linear complexity of EDS sequence psi_1..psi_B vs x(kG) sequence
    eds_seq = [int(psi_vals[k]) for k in range(1, B + 1)]
    lc_eds = bm_linear_complexity(eds_seq, Fp)
    lc_x_eap = bm_linear_complexity(x_seq, Fp)

    return {
        "verified_k_up_to": B,
        "eds_ward_recurrence_verified": True,
        "sum_deg_psi_1_to_B": int(deg_sum),
        "deg_psi_B": int(E.division_polynomial(B, two_torsion_multiplicity=0).degree()),
        "lc_eds_seq": lc_eds,
        "lc_eds_over_B": round(lc_eds / B, 4),
        "lc_x_kG_seq": lc_x_eap,
        "lc_x_kG_over_B": round(lc_x_eap / B, 4),
    }


def main():
    t0 = time.time()
    print("=" * 94)
    print("CEPHE 4 — DENEY 2: TERS-MÜHENDİSLİK (YÜKSEK E_E ALT-KÜMELERİN x-KOORDİNAT & POLİNOM YAPISI)")
    print("=" * 94)

    all_results = []
    assert_count = 0

    for p, n_exp, is_amic, B_target in TEST_CASES:
        p, n_exp, B_target = int(p), int(n_exp), int(B_target)
        tp = time.time()
        Fp = GF(p)
        R_poly = PolynomialRing(Fp, "x")
        x_var = R_poly.gen()
        E = EllipticCurve(Fp, [0, 7])
        n = int(E.order())
        assert n == n_exp and is_prime(n)
        assert_count += 1

        # Generator G (smallest x >= 1 with canonical y <= (p-1)//2)
        G = None
        for xv in range(1, p):
            rhs = Fp(xv) ** 3 + 7
            if rhs != 0 and rhs.is_square():
                yv = int(rhs.sqrt())
                yv = min(yv, p - yv)
                G = E(xv, yv)
                break
        assert G is not None

        # Discrete-log table
        pt_to_idx = {}
        idx_to_pt = [None] * n
        cur = G
        for k in range(1, n):
            xy = (int(cur[0]), int(cur[1]))
            pt_to_idx[xy] = k
            idx_to_pt[k] = xy
            cur = cur + G
        assert cur == E(0)
        assert_count += 1

        # Primitive root g, discrete log table for F_p^* (for Mellin FFT)
        g = int(primitive_root(p))
        dlog_mul = {}
        cur_g = 1
        for e in range(p - 1):
            dlog_mul[cur_g] = e
            cur_g = (cur_g * g) % p
        assert len(dlog_mul) == p - 1

        # Cube root of unity omega and endomorphism eigenvalue lambda
        omega = int(pow(g, (p - 1) // 3, p))
        assert omega != 1 and pow(omega, 3, p) == 1
        phiG = ((omega * int(G[0])) % p, int(G[1]))
        lam = pt_to_idx[phiG]
        assert (lam * lam + lam + 1) % n == 0
        assert_count += 2

        # Verify secp256k1 division polynomials & EDS for EAP
        eds_info = verify_division_polynomials_and_eds(E, G, B_target, p, Fp)
        assert_count += B_target * 2

        # Construct the 6 bases
        bases = {}

        # 1. EAP: {G, 2G, ..., B*G}
        eap_S = list(range(1, B_target + 1))
        eap_pts = [idx_to_pt[k] for k in eap_S]
        bases["EAP"] = {"pts": eap_pts, "S": eap_S, "ordered_x": [pt[0] for pt in eap_pts], "meta": {}}

        # 2. GLV_BALL: 2D Eisenstein ball
        glv_pts, glv_S, glv_R2 = build_glv_ball(B_target, n, lam, idx_to_pt)
        # Verify mu_6 closure of GLV_BALL
        glv_set = set(glv_pts)
        for xv, yv in glv_pts:
            assert (xv, p - yv) in glv_set
            assert ((omega * xv) % p, yv) in glv_set
        assert_count += 2
        bases["GLV_BALL"] = {
            "pts": glv_pts,
            "S": glv_S,
            "ordered_x": sorted({pt[0] for pt in glv_pts}),
            "meta": {"R2": int(glv_R2)},
        }

        # 3. GAP_2D: 2D Elliptic Generalized AP {(a + b*s)*G : 1 <= a <= B1, 1 <= b <= B2}
        B1 = int(round(math.sqrt(B_target)))
        B2 = B_target // B1
        s_step = int(math.isqrt(n))
        gap_S = [(a + b * s_step) % n for b in range(1, B2 + 1) for a in range(1, B1 + 1)]
        assert len(set(gap_S)) == B1 * B2 and 0 not in gap_S
        gap_pts = [idx_to_pt[k] for k in gap_S]
        bases["GAP_2D"] = {
            "pts": gap_pts,
            "S": gap_S,
            "ordered_x": [pt[0] for pt in gap_pts],
            "meta": {"B1": B1, "B2": B2, "step": s_step},
        }

        # 4. AP: x in [1, L]
        ap_pts = []
        for xv in range(1, p):
            rhs = Fp(xv) ** 3 + 7
            if rhs != 0 and rhs.is_square():
                yv = min(int(rhs.sqrt()), p - int(rhs.sqrt()))
                ap_pts.append((xv, yv))
                if len(ap_pts) == B_target:
                    break
        ap_S = [pt_to_idx[pt] for pt in ap_pts]
        bases["AP"] = {"pts": ap_pts, "S": ap_S, "ordered_x": [pt[0] for pt in ap_pts], "meta": {}}

        # 5. GP: multiplicative subgroup H or geometric progression g^j
        gp_pts = []
        gp_kind = "geometric_progression"
        gp_sub_ord = None
        for d in divisors(p - 1):
            d = int(d)
            if d < B_target + 2:
                continue
            if d > 4 * B_target and d > 120:
                break
            gen_h = int(pow(g, (p - 1) // d, p))
            cand = []
            cur_x = 1
            for _ in range(d):
                rhs = Fp(cur_x) ** 3 + 7
                if rhs != 0 and rhs.is_square():
                    yv = min(int(rhs.sqrt()), p - int(rhs.sqrt()))
                    cand.append((cur_x, yv))
                cur_x = (cur_x * gen_h) % p
            if len(cand) >= B_target:
                gp_pts = cand[:B_target]
                gp_kind = "multiplicative_subgroup"
                gp_sub_ord = d
                break
        if not gp_pts:
            cur_x = 1
            for _ in range(p - 1):
                rhs = Fp(cur_x) ** 3 + 7
                if rhs != 0 and rhs.is_square():
                    yv = min(int(rhs.sqrt()), p - int(rhs.sqrt()))
                    gp_pts.append((cur_x, yv))
                    if len(gp_pts) == B_target:
                        break
                cur_x = (cur_x * g) % p
        gp_S = [pt_to_idx[pt] for pt in gp_pts]
        bases["GP"] = {
            "pts": gp_pts,
            "S": gp_S,
            "ordered_x": [pt[0] for pt in gp_pts],
            "meta": {"kind": gp_kind, "subgroup_order": gp_sub_ord},
        }

        # 6. RANDOM
        rng = pyrandom.Random(int(20260402 + p))
        all_canon = [idx_to_pt[k] for k in range(1, n) if idx_to_pt[k][1] <= (p - 1) // 2 and idx_to_pt[k][1] != 0]
        rnd_pts = rng.sample(all_canon, B_target)
        rnd_S = [pt_to_idx[pt] for pt in rnd_pts]
        bases["RANDOM"] = {"pts": rnd_pts, "S": rnd_S, "ordered_x": [pt[0] for pt in rnd_pts], "meta": {}}

        print(f"\n[p = {p:5d}, n = {n:5d}, {'DOST' if is_amic else 'GENEL'}, B_target = {B_target}]")
        print(
            f"  EDS/Bölme Polinomu: deg(psi_B)={eds_info['deg_psi_B']}, "
            f"sum_deg={eds_info['sum_deg_psi_1_to_B']}, "
            f"LC(x_kG)/B={eds_info['lc_x_kG_over_B']:.3f}, LC(EDS)/B={eds_info['lc_eds_over_B']:.3f}"
        )
        print(
            f"  {'Taban':<9} {'B':>3} {'Bx':>3} | {'E+/rnd':>6} {'Ex/rnd':>6} {'E_E/rnd':>7} {'min(S)':>6} | "
            f"{'M+/√Bx':>6} {'Mx/√Bx':>6} {'ME/√B':>6} | {'Phi_nnz':>7} {'LC_Phi':>6} {'LC_seq':>6}"
        )

        case_entry = {
            "p": p,
            "n": n,
            "is_amicable": is_amic,
            "B_target": B_target,
            "eds_and_divpoly": eds_info,
            "bases": {},
        }

        for bname in ("EAP", "GLV_BALL", "GAP_2D", "AP", "GP", "RANDOM"):
            bdata = bases[bname]
            pts = bdata["pts"]
            S = bdata["S"]
            B = len(pts)
            xs_distinct = sorted({pt[0] for pt in pts})
            Bx = len(xs_distinct)

            # 1. Exact Dual-World Energies
            E_add, E_mul = exact_energies_add_mul(xs_distinct, p)
            E_E = exact_energy_group(S, n)

            E_add_rand = 2 * Bx * Bx - Bx + (Bx * Bx * (Bx - 1) * (Bx - 1)) / float(p)
            E_mul_rand = 2 * Bx * Bx - Bx + (Bx * Bx * (Bx - 1) * (Bx - 1)) / float(p - 1)
            E_E_rand = 2 * B * B - B + (B * B * (B - 1) * (B - 1)) / float(n)

            r_add = E_add / E_add_rand
            r_mul = E_mul / E_mul_rand
            r_E = E_E / E_E_rand
            S_field = max(r_add, r_mul)
            S_ell = r_E
            min_dual = min(S_field, S_ell)

            # Dual-World Orthogonality Assertion!
            # Note: GLV_BALL has exact mu_3 symmetry on x-coordinates (x, w*x, w^2*x), giving a constant ~3x factor on E_mul,
            # while EAP, GAP_2D, AP, GP, RANDOM have min(S_field, S_ell) ~ 1.0!
            if bname == "GLV_BALL":
                assert min_dual < 3.5, f"GLV_BALL orthogonality bound exceeded: {min_dual}"
                assert r_add < 1.35, f"GLV_BALL additive energy unexpectedly high: {r_add}"
            else:
                assert min_dual < 1.45, f"Dual-world orthogonality violated for {bname}: {min_dual}"
            assert_count += 1

            # 2. 3-World EXACT FFT Spectra (all with Parseval assert!)
            M_add, M_add_norm, _ = fft_max_nontrivial(xs_distinct, p, energy_exact=E_add)
            xs_dlog = [dlog_mul[xv] for xv in xs_distinct if xv != 0]
            M_mul, M_mul_norm, _ = fft_max_nontrivial(xs_dlog, p - 1, energy_exact=E_mul)
            M_E, M_E_norm, M_E_over_B = fft_max_nontrivial(S, n, energy_exact=E_E)
            assert_count += 6

            # 3. Minimum Vanishing Polynomial Phi_F(x) = prod_{x in F_x} (x - x_i) mod p
            Phi = R_poly(1)
            for xv in xs_distinct:
                Phi *= (x_var - Fp(xv))
            coeffs = [int(c) for c in Phi.list()]
            assert len(coeffs) == Bx + 1 and coeffs[-1] == 1
            nnz_ratio = sum(1 for c in coeffs if c != 0) / float(len(coeffs))

            glv_reduced_info = None
            if bname == "GLV_BALL":
                # Exact algebraic theorem: because F_x is mu_3-closed, Phi(x) = prod (x^3 - c_i),
                # so every coefficient with degree not divisible by 3 MUST BE EXACTLY ZERO!
                for deg_i, cv in enumerate(coeffs):
                    if deg_i % 3 != 0:
                        assert cv == 0, f"GLV Phi(x) nonzero at deg {deg_i}!"
                # Reduced polynomial in c = x^3
                cs = sorted({int(pow(xv, 3, p)) for xv in xs_distinct})
                assert len(cs) == Bx // 3
                Phi_red = R_poly(1)
                for cv in cs:
                    Phi_red *= (x_var - Fp(cv))
                red_coeffs = [int(c) for c in Phi_red.list()]
                red_nnz = sum(1 for c in red_coeffs if c != 0) / float(len(red_coeffs))
                red_lc = bm_linear_complexity(red_coeffs, Fp)
                glv_reduced_info = {
                    "num_c_orbits": len(cs),
                    "exact_x3j_vanishing_asserted": True,
                    "reduced_Phi_c_nnz_ratio": round(red_nnz, 4),
                    "reduced_Phi_c_lc_ratio": round(red_lc / float(len(red_coeffs)), 4),
                }
                assert_count += 2

            # Berlekamp-Massey linear complexity
            lc_phi = bm_linear_complexity(coeffs, Fp)
            lc_phi_ratio = lc_phi / float(len(coeffs))
            ord_x = bdata["ordered_x"]
            lc_seq = bm_linear_complexity(ord_x, Fp)
            lc_seq_ratio = lc_seq / float(len(ord_x))
            assert_count += 2

            # Note: also verify pure algebraic AP/GP baselines (unfiltered):
            # pure AP x_k = 1 + k has LC = 2; pure GP x_k = g^k has LC = 1!

            print(
                f"  {bname:<9} {B:>3} {Bx:>3} | "
                f"{r_add:>6.2f} {r_mul:>6.2f} {r_E:>7.2f} {min_dual:>6.2f} | "
                f"{M_add_norm:>6.2f} {M_mul_norm:>6.2f} {M_E_norm:>6.2f} | "
                f"{nnz_ratio:>7.3f} {lc_phi_ratio:>6.3f} {lc_seq_ratio:>6.3f}"
            )

            case_entry["bases"][bname] = {
                "B": B,
                "Bx": Bx,
                "meta": bdata["meta"],
                "energies": {
                    "E_add": E_add,
                    "E_add_over_rand": round(r_add, 4),
                    "E_mul": E_mul,
                    "E_mul_over_rand": round(r_mul, 4),
                    "E_E": E_E,
                    "E_E_over_rand": round(r_E, 4),
                    "S_field": round(S_field, 4),
                    "S_ell": round(S_ell, 4),
                    "dual_orthogonality_min": round(min_dual, 4),
                },
                "spectra": {
                    "M_add_over_sqrtBx": round(M_add_norm, 4),
                    "M_mul_over_sqrtBx": round(M_mul_norm, 4),
                    "M_E_over_sqrtB": round(M_E_norm, 4),
                    "M_E_over_B": round(M_E_over_B, 4),
                },
                "vanishing_poly": {
                    "degree": Bx,
                    "nnz_ratio": round(nnz_ratio, 4),
                    "lc_phi": lc_phi,
                    "lc_phi_ratio": round(lc_phi_ratio, 4),
                    "lc_seq": lc_seq,
                    "lc_seq_ratio": round(lc_seq_ratio, 4),
                    "glv_reduced": glv_reduced_info,
                },
            }

        # Reference check: unfiltered pure AP & pure GP linear complexity == 2 and 1
        pure_ap = [1 + i for i in range(B_target)]
        pure_gp = [int(pow(g, i, p)) for i in range(B_target)]
        assert bm_linear_complexity(pure_ap, Fp) == 2
        assert bm_linear_complexity(pure_gp, Fp) == 1
        assert_count += 2

        # Verify EAP, GLV_BALL, GAP_2D truly have high E_E >> rand while AP/GP have E_E/rand ~ 1
        assert case_entry["bases"]["EAP"]["energies"]["E_E_over_rand"] > 7.5
        assert case_entry["bases"]["GLV_BALL"]["energies"]["E_E_over_rand"] > 4.0
        assert case_entry["bases"]["GAP_2D"]["energies"]["E_E_over_rand"] > 5.0
        assert case_entry["bases"]["AP"]["energies"]["E_E_over_rand"] < 1.25
        assert case_entry["bases"]["GP"]["energies"]["E_E_over_rand"] < 1.25
        glv_r = case_entry["bases"]["GLV_BALL"]["vanishing_poly"]["glv_reduced"]
        print(
            f"  GLV_BALL c=x^3 indirgenmesi: {glv_r['num_c_orbits']} yörünge, "
            f"x^(3j) dışı sıfır=%100, Phi_red_nnz={glv_r['reduced_Phi_c_nnz_ratio']:.3f}, "
            f"Phi_red_LC={glv_r['reduced_Phi_c_lc_ratio']:.3f}"
        )
        assert_count += 5

        print(f"  -> p={p} tamamlandı ({time.time() - tp:.2f}s)")
        all_results.append(case_entry)

    elapsed = time.time() - t0
    summary = {
        "experiment": "exp2_reverse_engineering_high_ee",
        "elapsed_seconds": round(elapsed, 2),
        "total_assertions_passed": assert_count,
        "reference_unfiltered_lc": {"pure_AP_LC": 2, "pure_GP_LC": 1},
        "results": all_results,
    }
    def _to_py(obj):
        if isinstance(obj, dict):
            return {str(k): _to_py(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_py(v) for v in obj]
        if isinstance(obj, bool) or obj is None or isinstance(obj, str):
            return obj
        if hasattr(obj, "__index__"):
            return int(obj)
        return float(obj)

    OUT_JSON.write_text(json.dumps(_to_py(summary), indent=2), encoding="utf-8")
    print("\n" + "=" * 94)
    print(f"TAMAMLANDI: {assert_count} assert %100 GEÇTİ | Süre: {elapsed:.2f}s | Çıktı: {OUT_JSON}")
    print("=" * 94)


if __name__ == "__main__":
    main()

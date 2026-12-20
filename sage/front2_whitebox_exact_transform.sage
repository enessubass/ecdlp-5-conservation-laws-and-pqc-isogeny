#!/usr/bin/env sage
# -*- coding: utf-8 -*-
"""
Eksen B - Cephe 2: Beyaz-Kutu Tam Dönüşüm (Exact Transformation) &
Rasyonel/Padé/Cauchy + mu_6 Bölüm + İki-Değişkenli İdeal I_DLP Karmaşıklık Anatomisi.

Test Aileleri (p in [13, 300]):
  - A1: secp256k1-ailesi E_7(F_p): y^2 = x^3 + 7, p == 1 (mod 3), n = #E_7(F_p) asal
        (n > p dost çiftler, n < p secp256k1-tipi, ve n == p anomalous kontrolü!)
  - A2: Jenerik (j != 0, 1728) asal mertebeli kontrol eğrileri (aynı p'lerde)
  - A3: Kırılabilen F_p^* ve asal altgrup F_p^*[q] (p = 2q + 1) kontrolü
  - A4: Rastgele bijeksiyon/fonksiyon kontrolü

Ölçülen ve %100 assert doğrulamalı metrikler:
  (a) Tek-değişkenli Polinom + Kesin Minimal Rasyonel Derece (EEA / Cauchy-Padé)
      + Sparsity: x(kG) -> k^2, min(k, n-k), LSB(min(k, n-k)), Legendre(k/n)
  (b) mu_6-Bölüm Haritası t = x^3 -> k^6 mod n (ve mod p):
      tam bijeksiyon assert, polinom/rasyonel derece, sparsity, çapraz-cisim dost haritası
  (c) İki-değişkenli İlişki İdeali I_DLP in F_q[x, K]:
      S_full = {(x(kG), k)}, S_half = {(x(kG), k^2)}, S_mu6 = {(x(kG)^3, k^6)},
      ve F_p^* kontrolü için kesin delta_min, Hilbert fonksiyon defisiti,
      dikdörtgen (d, d) eşiği ve sqrt(2M) kilidi testi!
"""

import json
import math
import random
import time
from pathlib import Path

from sage.all import (
    ZZ, GF, PolynomialRing, EllipticCurve, Matrix, vector,
    is_prime, prime_range, legendre_symbol, primitive_root, gcd
)

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
RNG = random.Random(int(20261219))


# ---------------------------------------------------------------------------
# 1. KESİN TEK-DEĞİŞKENLİ POLİNOM & RASYONEL (CAUCHY/EEA) INTERPOLASYON
# ---------------------------------------------------------------------------
def exact_poly_and_rational_complexity(pts, F):
    """
    pts: list of (u, v) in F x F with distinct u's, M = len(pts).
    Döndürür:
      - poly_deg: Lagrange polinom derecesi
      - poly_sparsity: sıfır olmayan terim sayısı
      - rat_min_deg: kesin minimal mu = max(deg A, deg B) öyle ki
        A, B in F[x], gcd(A, B) = 1, B(u_i) != 0, A(u_i)/B(u_i) = v_i (tüm i için).
      - rat_deg_A, rat_deg_B: bulunan minimal rasyonel fonksiyonun dereceleri
    """
    M = len(pts)
    assert M >= 1
    if M == 1:
        v0 = F(pts[0][1])
        return {
            "M": 1,
            "poly_deg": 0 if v0 != 0 else -1,
            "poly_sparsity": 1 if v0 != 0 else 0,
            "poly_density": 1.0 if v0 != 0 else 0.0,
            "rat_min_deg": 0,
            "rat_deg_A": 0,
            "rat_deg_B": 0,
            "rat_generic_ceiling": 0,
            "rat_deficit": 0,
        }
    us = [F(u) for u, _ in pts]
    vs = [F(v) for _, v in pts]
    assert len(set(us)) == M, "Tekrarlı x noktası!"

    R = PolynomialRing(F, "x")
    x = R.gen()

    # Lagrange interpolasyonu
    P = R.lagrange_polynomial(list(zip(us, vs)))
    assert all(P(u) == v for u, v in zip(us, vs))
    poly_deg = int(P.degree()) if P != 0 else -1
    poly_sparsity = int(sum(1 for c in P.list() if c != 0))

    # Sabit / sıfır fonksiyon kontrolü
    if poly_deg <= 0:
        return {
            "M": M,
            "poly_deg": poly_deg,
            "poly_sparsity": poly_sparsity,
            "rat_min_deg": 0,
            "rat_deg_A": max(poly_deg, 0),
            "rat_deg_B": 0,
            "rat_generic_ceiling": M // 2,
            "rat_deficit": (M // 2) - 0,
        }

    # Pi(x) = prod (x - u_i)
    Pi = R(1)
    for u in us:
        Pi *= (x - u)

    # Genişletilmiş Öklid Algoritması (EEA) üzerinde (Pi, P):
    # r_k = s_k * Pi + t_k * P  =>  r_k == t_k * P (mod Pi)
    # Teorem (von zur Gathen & Gerhard Thm 5.16):
    # Herhangi bir (dA, dB) with dA + dB < M için,
    # A(u_i)/B(u_i) = v_i (B(u_i)!=0, deg A <= dA, deg B <= dB) çözümü VARDIR
    # <=> deg r_k <= dA < deg r_{k-1} olan benzersiz k adımında deg t_k <= dB ve gcd(t_k, Pi) == 1.
    r_prev, r_curr = Pi, P
    t_prev, t_curr = R(0), R(1)
    eea_pairs = [(r_curr, t_curr)]
    while r_curr != 0:
        q, r_next = r_prev.quo_rem(r_curr)
        t_next = t_prev - q * t_curr
        r_prev, r_curr = r_curr, r_next
        t_prev, t_curr = t_curr, t_next
        if r_curr != 0:
            eea_pairs.append((r_curr, t_curr))

    best_mu = None
    best_AB = None
    # mu < M/2 için EEA tüm geçerli minimal çözümleri eksiksiz kapsar!
    max_unique_mu = (M - 1) // 2
    for rk, tk in eea_pairs:
        dA = int(rk.degree())
        dB = int(tk.degree())
        mu = max(dA, dB)
        if mu <= max_unique_mu:
            if gcd(tk, Pi) == 1:
                g = gcd(rk, tk)
                A = rk // g
                B = tk // g
                # Kesin doğrulama!
                assert all(B(u) != 0 and A(u) == v * B(u) for u, v in zip(us, vs))
                cur_mu = max(int(A.degree()), int(B.degree()))
                if best_mu is None or cur_mu < best_mu:
                    best_mu = cur_mu
                    best_AB = (A, B)

    # Eğer mu <= (M-1)//2 içinde çözüm yoksa, mu = M//2 veya (M//2)+1 üzerinde
    # lineer sistem (A(u_i) - v_i B(u_i) = 0) çekirdeğinde B(u_i) != 0 olan kombinasyonu bul!
    if best_mu is None:
        q_mod = int(F.order())
        for mu in range(max_unique_mu + 1, M):
            rows_int = []
            for u, v in zip(us, vs):
                ui = int(u)
                vi = int(v)
                pows = [1]
                for _ in range(mu):
                    pows.append((pows[-1] * ui) % q_mod)
                row = pows + [(-vi * pw) % q_mod for pw in pows]
                rows_int.append(row)
            _, ker_int = modp_rref_and_kernel(rows_int, q_mod)
            ker = [[F(c) for c in kv] for kv in ker_int]
            found_valid = False
            candidates = list(ker)
            if len(ker) >= 2:
                for _ in range(25):
                    coeffs = [F(RNG.randrange(q_mod)) for _ in ker]
                    comb = [sum(coeffs[j] * ker[j][idx] for j in range(len(ker)))
                            for idx in range(2 * mu + 2)]
                    if any(x != 0 for x in comb):
                        candidates.append(comb)
            for vec in candidates:
                A = R(vec[:mu + 1])
                B = R(vec[mu + 1:])
                if B == 0:
                    continue
                g = gcd(A, B)
                if gcd(g, Pi) != 1:
                    continue
                A = A // g
                B = B // g
                if gcd(B, Pi) == 1:
                    assert all(B(u) != 0 and A(u) == v * B(u) for u, v in zip(us, vs))
                    best_mu = max(int(A.degree()), int(B.degree()))
                    best_AB = (A, B)
                    found_valid = True
                    break
            if found_valid:
                break

    assert best_mu is not None and best_AB is not None
    A, B = best_AB
    assert gcd(A, B) == 1
    assert all(B(u) != 0 and A(u) == v * B(u) for u, v in zip(us, vs))

    return {
        "M": M,
        "poly_deg": poly_deg,
        "poly_sparsity": poly_sparsity,
        "poly_density": round(poly_sparsity / float(M), 4),
        "rat_min_deg": int(best_mu),
        "rat_deg_A": int(A.degree()),
        "rat_deg_B": int(B.degree()),
        "rat_generic_ceiling": M // 2,
        "rat_deficit": (M // 2) - int(best_mu),
    }


# ---------------------------------------------------------------------------
# 2. İKİ-DEĞİŞKENLİ İLİŞKİ İDEALİ I_DLP in F_q[x, K]
# ---------------------------------------------------------------------------
def generic_bivar_delta(M):
    """min { d : (d+1)(d+2)/2 > M }"""
    d = 0
    while (d + 1) * (d + 2) // 2 <= M:
        d += 1
    return d


def modp_rref_and_kernel(rows_int, q):
    """Saf Python mod-q Gauss eliminasyonu (FFLAS/OpenBLAS SIGILL'den tamamen bağımsız!).
    rows_int: m x n tamsayı matrisi (her eleman 0..q-1).
    Döndürür: (rank, kernel_basis_list) öyle ki M * v == 0 (mod q) her v için."""
    m = len(rows_int)
    n = len(rows_int[0]) if m > 0 else 0
    A = [[int(x) % q for x in row] for row in rows_int]
    piv_cols = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], -1, q)
        row_r = A[r]
        for j in range(c, n):
            row_r[j] = (row_r[j] * inv) % q
        for i in range(m):
            if i != r and A[i][c] != 0:
                factor = A[i][c]
                row_i = A[i]
                for j in range(c, n):
                    row_i[j] = (row_i[j] - factor * row_r[j]) % q
        piv_cols.append(c)
        r += 1
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    ker = []
    for fc in free_cols:
        vec = [0] * n
        vec[fc] = 1
        for row_idx, pc in enumerate(piv_cols):
            vec[pc] = (-A[row_idx][fc]) % q
        ker.append(vec)
    return r, ker


def generic_sym_delta(M):
    """K -> -K (involution) simetrisine sahip M = 2*M_half noktalı S_full = {(x,k),(x,-k)}
    kümesi için kesin teorik tavan:
    delta_sym(M) = min { d : (floor(d/2)+1)*(ceil(d/2)+1) > M/2 }."""
    assert M % 2 == 0
    M_half = M // 2
    d = 0
    while ((d // 2) + 1) * (((d + 1) // 2) + 1) <= M_half:
        d += 1
    return d


def generic_square_deg(M):
    """min { d : (d+1)^2 > M }"""
    d = 0
    while (d + 1) * (d + 1) <= M:
        d += 1
    return d


def bivariate_ideal_anatomy(pts_2d, F, is_involution_symmetric=False):
    """
    pts_2d: [(u_i, v_i)] in F^2 (benzersiz 2D noktalar), M = len(pts_2d).
    Saf mod-q Gauss eliminasyonu ile (SIGILL'siz, hızlı, %100 kesin):
      - delta_min, delta_gen, delta_sym (involution simetrisi varsa!)
      - square_d_min, square_d_gen
    """
    q_mod = int(F.order())
    pts = [(int(F(u)), int(F(v))) for u, v in pts_2d]
    M = len(pts)
    assert len(set(pts)) == M, "Tekrarlı 2D nokta var!"
    delta_gen = generic_bivar_delta(M)
    delta_sym = generic_sym_delta(M) if (is_involution_symmetric and M % 2 == 0) else delta_gen
    sq_gen = generic_square_deg(M)

    # Kuvvet tabloları (mod q)
    max_d = max(delta_gen, sq_gen) + 1
    u_pows = []
    v_pows = []
    for u, v in pts:
        up = [1]
        vp = [1]
        for _ in range(max_d):
            up.append((up[-1] * u) % q_mod)
            vp.append((vp[-1] * v) % q_mod)
        u_pows.append(up)
        v_pows.append(vp)

    # 1) Toplam derece taraması (delta = 1 .. delta_gen)
    # Artımlı tablo ile M x num_m matrisi: önce delta_sym-1, delta_sym, delta_gen kontrol et,
    # eğer delta_sym-1'de bile rank < num_m ise aşağı doğru tara!
    def eval_tot_at(d):
        monoms = []
        for tot in range(d + 1):
            for a in range(tot + 1):
                monoms.append((a, tot - a))
        rows = [[(u_pows[i][a] * v_pows[i][b]) % q_mod for (a, b) in monoms] for i in range(M)]
        rk, ker = modp_rref_and_kernel(rows, q_mod)
        return monoms, rk, ker

    # Hızlı ama %100 kesin tarama:
    # Monotonluk: rank(d) < C(d+2,2) ise d' > d için de < C(d'+2,2)!
    # Önce lo=1..hi=delta_gen arasında ikili arama ile kesin ilk d = delta_min'i bul!
    lo, hi = 1, delta_gen
    while lo < hi:
        mid = (lo + hi) // 2
        monoms_m, rk_m, _ = eval_tot_at(mid)
        if rk_m < len(monoms_m):
            hi = mid
        else:
            lo = mid + 1
    delta_min = lo
    monoms_min, rk_min, ker_min = eval_tot_at(delta_min)
    assert rk_min < len(monoms_min) and len(ker_min) >= 1
    nullity_at_delta_min = len(monoms_min) - rk_min

    # Çekirdekten bir polinom çek ve %100 ASSERT ile sıfırlandığını doğrula!
    ker_vec = ker_min[0]
    deg_actual = max(a + b for idx, (a, b) in enumerate(monoms_min) if ker_vec[idx] != 0)
    assert deg_actual == delta_min
    for i in range(M):
        val = sum(ker_vec[idx] * u_pows[i][a] * v_pows[i][b]
                  for idx, (a, b) in enumerate(monoms_min)) % q_mod
        assert val == 0, "İdeal polinomu tüm noktalarda sıfırlanmadı!"

    # Önceki derecede gerçekten çekirdek olmadığını da ASSERT et!
    if delta_min > 1:
        monoms_prev, rk_prev, _ = eval_tot_at(delta_min - 1)
        assert rk_prev == len(monoms_prev), "delta_min en küçük değil!"
    else:
        rk_prev = 1

    # 2) Kare bidegree (d, d) taraması (ikili arama, %100 kesin)
    def eval_sq_at(d):
        monoms = [(a, b) for a in range(d + 1) for b in range(d + 1)]
        rows = [[(u_pows[i][a] * v_pows[i][b]) % q_mod for (a, b) in monoms] for i in range(M)]
        rk, ker = modp_rref_and_kernel(rows, q_mod)
        return monoms, rk, ker

    lo_s, hi_s = 1, sq_gen
    while lo_s < hi_s:
        mid = (lo_s + hi_s) // 2
        ms, rks, _ = eval_sq_at(mid)
        if rks < len(ms):
            hi_s = mid
        else:
            lo_s = mid + 1
    sq_min = lo_s
    ms_min, rks_min, kers_min = eval_sq_at(sq_min)
    assert rks_min < len(ms_min) and len(kers_min) >= 1
    kv_sq = kers_min[0]
    for i in range(M):
        val = sum(kv_sq[idx] * u_pows[i][a] * v_pows[i][b]
                  for idx, (a, b) in enumerate(ms_min)) % q_mod
        assert val == 0
    if sq_min > 1:
        ms_prev, rks_prev, _ = eval_sq_at(sq_min - 1)
        assert rks_prev == len(ms_prev)

    return {
        "M": M,
        "delta_min": int(delta_min),
        "delta_gen": int(delta_gen),
        "delta_sym": int(delta_sym),
        "delta_deficit": int(delta_gen - delta_min),
        "delta_sym_deficit": int(delta_sym - delta_min),
        "ratio_delta_over_sqrt2M": float(round(delta_min / math.sqrt(2.0 * M), 4)),
        "nullity_at_delta_min": int(nullity_at_delta_min),
        "square_d_min": int(sq_min),
        "square_d_gen": int(sq_gen),
        "square_deficit": int(sq_gen - sq_min),
    }


# ---------------------------------------------------------------------------
# 3. EĞRİ AİLELERİNİ TOPLA & DENEYLERİ KOŞTUR
# ---------------------------------------------------------------------------
def collect_curves():
    """p in [13, 300] için E_7(F_p) asal mertebeli eğrileri (p == 1 mod 3) ve
    eşleştirilmiş jenerik (j != 0, 1728) asal mertebeli eğrileri topla."""
    secp_family = []
    generic_family = []

    for p in prime_range(13, 350):
        if p % 3 != 1:
            continue
        E7 = EllipticCurve(GF(p), [0, 7])
        n = ZZ(E7.cardinality())
        if not is_prime(n):
            continue
        if n == p:
            kind = "anomalous"
        elif n > p:
            kind = "friendly_n_gt_p"
        else:
            kind = "secp_like_n_lt_p"
        secp_family.append({
            "p": int(p), "n": int(n), "a": 0, "b": 7, "j": 0, "kind": kind
        })

        # Aynı p üzerinde j != 0, 1728 asal mertebeli jenerik kontrol eğrisi bul
        # Tercihen n'ye yakın ve aynı n vs p ilişkisine sahip
        found_gen = None
        for a_try in range(1, min(p, 40)):
            for b_try in range(1, min(p, 40)):
                if (4 * a_try**3 + 27 * b_try**2) % p == 0:
                    continue
                Eg = EllipticCurve(GF(p), [a_try, b_try])
                jg = int(Eg.j_invariant())
                if jg == 0 or jg == (1728 % p):
                    continue
                ng = ZZ(Eg.cardinality())
                if is_prime(ng) and ng != p:
                    # Mümkünse n > p olanlara ng > p, n < p olanlara ng < p eşle
                    if (kind == "friendly_n_gt_p" and ng > p) or (kind != "friendly_n_gt_p"):
                        found_gen = {
                            "p": int(p), "n": int(ng), "a": int(a_try), "b": int(b_try),
                            "j": jg, "kind": "generic_j_ne_0"
                        }
                        break
            if found_gen is not None:
                break
        if found_gen is not None:
            generic_family.append(found_gen)

    return secp_family, generic_family


def analyze_curve(info, is_j0=False):
    p = info["p"]
    n = info["n"]
    Fp = GF(p)
    Fn = GF(n)
    E = EllipticCurve(Fp, [info["a"], info["b"]])
    assert int(E.cardinality()) == n
    # Deterministik üreteç: en küçük x'li nokta
    G = None
    for x0 in range(p):
        rhs = (Fp(x0)**3 + Fp(info["a"]) * Fp(x0) + Fp(info["b"]))
        if rhs.is_square():
            y0 = rhs.sqrt()
            P = E(x0, y0)
            if P != E(0):
                G = P
                break
    assert G is not None and n * G == E(0)

    # Tüm k*G noktalarını üret (k = 1 .. n-1)
    pts_k = []
    cur = G
    for k in range(1, n):
        pts_k.append((k, int(cur[0]), int(cur[1])))
        cur = cur + G
    assert cur == E(0)

    # Benzersiz x -> yarım grup temsilcisi (M_half = (n-1)/2)
    x_map = {}
    for k, xv, yv in pts_k:
        k_half = min(k, n - k)
        if xv in x_map:
            assert x_map[xv] == k_half
        else:
            x_map[xv] = k_half
    M_half = (n - 1) // 2
    assert len(x_map) == M_half

    # ---- (a) Tek-değişkenli Polinom & Rasyonel Karmaşıklık ----
    # Çalışma cismi:
    # 1) F_p üzerinde: x -> k^2 mod p, x -> min(k,n-k) mod p, x -> LSB(min), x -> Legendre(k/n)
    # 2) F_n üzerinde (n >= p ise x mod n %100 enjektif! n < p ise çakışmasız maksimum altküme veya bilgi):
    pts_x_k2_Fp = [(xv, (kh * kh) % p) for xv, kh in x_map.items()]
    pts_x_kh_Fp = [(xv, kh % p) for xv, kh in x_map.items()]
    pts_x_lsb_Fp = [(xv, kh & 1) for xv, kh in x_map.items()]
    # Legendre sembolü: n == 1 mod 4 ise (-k/n) == (k/n) tam doğal; her durumda (k_half / n) in {-1, +1}
    pts_x_leg_Fp = [(xv, (1 if legendre_symbol(kh, n) == 1 else 0)) for xv, kh in x_map.items()]

    res_a = {
        "Fp_x_to_k2": exact_poly_and_rational_complexity(pts_x_k2_Fp, Fp),
        "Fp_x_to_khalf": exact_poly_and_rational_complexity(pts_x_kh_Fp, Fp),
        "Fp_x_to_lsb": exact_poly_and_rational_complexity(pts_x_lsb_Fp, Fp),
        "Fp_x_to_legendre": exact_poly_and_rational_complexity(pts_x_leg_Fp, Fp),
    }

    # F_n üzerinde (n >= p ise tüm M_half noktada enjektif!)
    if n >= p:
        pts_x_k2_Fn = [(xv % n, (kh * kh) % n) for xv, kh in x_map.items()]
        pts_x_kh_Fn = [(xv % n, kh) for xv, kh in x_map.items()]
        pts_x_lsb_Fn = [(xv % n, kh & 1) for xv, kh in x_map.items()]
        res_a["Fn_x_to_k2"] = exact_poly_and_rational_complexity(pts_x_k2_Fn, Fn)
        res_a["Fn_x_to_khalf"] = exact_poly_and_rational_complexity(pts_x_kh_Fn, Fn)
        res_a["Fn_x_to_lsb"] = exact_poly_and_rational_complexity(pts_x_lsb_Fn, Fn)

    # ---- (b) mu_6-Bölüm Haritası (yalnızca j=0, E_7 için!) ----
    res_b = None
    if is_j0:
        assert (n - 1) % 6 == 0, f"Asal n={n} için 6 | (n-1) olmalı!"
        M6 = (n - 1) // 6
        # x == 0 noktası olmamalı (3-torsiyon yok)
        assert 0 not in x_map
        # t = x^3 mod p -> k^6 mod n tek-değerli ve tam bijeksiyon!
        t_to_k6 = {}
        t_counts = {}
        for k, xv, yv in pts_k:
            t_val = int(Fp(xv)**3)
            k6_val = int(Fn(k)**6)
            t_counts[t_val] = t_counts.get(t_val, 0) + 1
            if t_val in t_to_k6:
                assert t_to_k6[t_val] == k6_val, "mu_6 değişmezi tutarsız!"
            else:
                t_to_k6[t_val] = k6_val
        assert len(t_to_k6) == M6
        assert all(cnt == 6 for cnt in t_counts.values()), "Her t yörüngesi tam 6 nokta olmalı!"
        # Bijeksiyon assert: görüntü boyutu == M6!
        assert len(set(t_to_k6.values())) == M6, "t -> k^6 tam bijeksiyon olmalı!"

        # 1) F_p üzerinde: t -> k^6 mod p
        pts_mu6_Fp = [(tv, k6 % p) for tv, k6 in t_to_k6.items()]
        res_b = {
            "M6": M6,
            "is_exact_bijection": True,
            "Fp_t_to_k6": exact_poly_and_rational_complexity(pts_mu6_Fp, Fp),
        }
        # 2) F_n üzerinde (n >= p veya t mod n çakışmasızsa):
        t_mod_n = [tv % n for tv in t_to_k6.keys()]
        if len(set(t_mod_n)) == M6:
            pts_mu6_Fn = [(tv % n, k6) for tv, k6 in t_to_k6.items()]
            res_b["Fn_t_to_k6"] = exact_poly_and_rational_complexity(pts_mu6_Fn, Fn)
        else:
            res_b["Fn_t_to_k6"] = {"collision_count": M6 - len(set(t_mod_n))}

    # ---- (c) İki-Değişkenli İlişki İdeali I_DLP in F_q[x, K] ----
    # Hesaplama hızı için M <= 280 tamamen çok hızlı (<0.2s per curve!)
    res_c = {}
    # 1) S_half in F_p^2: (x(kG), k^2 mod p) ve (x(kG), k_half mod p)
    res_c["Fp_S_half_k2"] = bivariate_ideal_anatomy(pts_x_k2_Fp, Fp)
    res_c["Fp_S_half_khalf"] = bivariate_ideal_anatomy(pts_x_kh_Fp, Fp)
    # 2) S_full in F_n^2 (n >= p ise (x mod n, k) tüm n-1 nokta benzersiz!)
    if n >= p:
        pts_full_Fn = [(xv % n, k) for k, xv, _ in pts_k]
        res_c["Fn_S_full"] = bivariate_ideal_anatomy(pts_full_Fn, Fn, is_involution_symmetric=True)
        pts_half_k2_Fn = [(xv % n, (kh * kh) % n) for xv, kh in x_map.items()]
        res_c["Fn_S_half_k2"] = bivariate_ideal_anatomy(pts_half_k2_Fn, Fn)
    else:
        # n < p iken F_p^2 içinde (x(kG), k mod p) tüm n-1 nokta benzersizdir!
        pts_full_Fp = [(xv, k) for k, xv, _ in pts_k]
        res_c["Fp_S_full"] = bivariate_ideal_anatomy(pts_full_Fp, Fp, is_involution_symmetric=True)

    # 3) S_mu6 (j=0 için)
    if is_j0:
        pts_mu6_2d_Fp = [(tv, k6 % p) for tv, k6 in t_to_k6.items()]
        res_c["Fp_S_mu6"] = bivariate_ideal_anatomy(pts_mu6_2d_Fp, Fp)
        if len(set(tv % n for tv in t_to_k6.keys())) == (n - 1) // 6:
            pts_mu6_2d_Fn = [(tv % n, k6) for tv, k6 in t_to_k6.items()]
            res_c["Fn_S_mu6"] = bivariate_ideal_anatomy(pts_mu6_2d_Fn, Fn)

    return {
        "info": info,
        "M_half": M_half,
        "part_a_univar": res_a,
        "part_b_mu6": res_b,
        "part_c_bivar_ideal": res_c,
    }


def analyze_multiplicative_controls():
    """Kırılabilen F_p^* ve asal mertebeli F_p^*[q] (p = 2q + 1) kontrolleri."""
    controls = []
    # Safe primes p = 2q + 1 in [23, 263]
    safe_primes = [p for p in prime_range(23, 280) if is_prime((p - 1) // 2)]
    for p in safe_primes:
        q = (p - 1) // 2
        Fp = GF(p)
        Fq = GF(q)
        g = Fp(primitive_root(p))
        # 1) Tam grup F_p^*: h = g^k -> k in F_p (k = 0..p-2)
        pts_full = [(int(g**k), k) for k in range(p - 1)]
        # 2) Asal altgrup F_p^*[q] (üreteç g0 = g^2): h = g0^k -> k (k = 0..q-1)
        g0 = g**2
        assert g0**q == 1 and g0 != 1
        pts_sub_Fp = [(int(g0**k), k) for k in range(q)]
        # F_q üzerinde (h mod q çakışabilir, o yüzden F_p üzerinde tam enjektif!)
        # Ayrıca y = k^2 mod q, LSB(k)
        pts_sub_lsb = [(int(g0**k), k & 1) for k in range(q)]

        rec = {
            "p": int(p),
            "q": int(q),
            "full_Fp_univar": exact_poly_and_rational_complexity(pts_full, Fp),
            "sub_q_Fp_univar": exact_poly_and_rational_complexity(pts_sub_Fp, Fp),
            "sub_q_lsb_Fp_univar": exact_poly_and_rational_complexity(pts_sub_lsb, Fp),
            "full_Fp_bivar": bivariate_ideal_anatomy(pts_full, Fp),
            "sub_q_Fp_bivar": bivariate_ideal_anatomy(pts_sub_Fp, Fp),
        }
        controls.append(rec)
    return controls


def analyze_random_controls():
    """Rastgele fonksiyon / bijeksiyon kontrolü (aynı boyutlarda referans tabanı)."""
    rand_rows = []
    for p in [31, 61, 103, 151, 211, 271]:
        Fp = GF(p)
        M_half = (p - 1) // 2
        xs = RNG.sample(range(1, p), M_half)
        ys = RNG.sample(range(1, p), M_half)
        pts_rand = list(zip(xs, ys))
        pts_rand_lsb = [(u, RNG.randint(0, 1)) for u in xs]
        rand_rows.append({
            "p": p,
            "M": M_half,
            "rand_bij_univar": exact_poly_and_rational_complexity(pts_rand, Fp),
            "rand_lsb_univar": exact_poly_and_rational_complexity(pts_rand_lsb, Fp),
            "rand_bij_bivar": bivariate_ideal_anatomy(pts_rand, Fp),
        })
    return rand_rows


def main():
    t0 = time.time()
    secp_family, generic_family = collect_curves()
    print(f"Toplanan E_7 asal-mertebeli eğri sayısı (p in [13,300]): {len(secp_family)}")
    for c in secp_family:
        print(f"  E_7: p={c['p']:3d}, n={c['n']:3d}, kind={c['kind']}")

    print("\n=== E_7 (secp256k1-ailesi) Analizi ===")
    secp_results = []
    for info in secp_family:
        r = analyze_curve(info, is_j0=True)
        secp_results.append(r)
        a_k2 = r["part_a_univar"]["Fp_x_to_k2"]
        b_m6 = r["part_b_mu6"]["Fp_t_to_k6"]
        c_full = r["part_c_bivar_ideal"].get("Fn_S_full") or r["part_c_bivar_ideal"].get("Fp_S_full")
        c_m6 = r["part_c_bivar_ideal"]["Fp_S_mu6"]
        print(
            f"  p={info['p']:3d} n={info['n']:3d} [{info['kind']:16s}] | "
            f"x->k^2: deg={a_k2['poly_deg']:3d}/{a_k2['M']-1:3d}, rat={a_k2['rat_min_deg']:2d}/{a_k2['rat_generic_ceiling']:2d} | "
            f"mu6(M={b_m6['M']:2d}): deg={b_m6['poly_deg']:2d}, rat={b_m6['rat_min_deg']:2d}/{b_m6['rat_generic_ceiling']:2d} | "
            f"I_full: d={c_full['delta_min']:2d}/sym={c_full['delta_sym']:2d}/gen={c_full['delta_gen']:2d} (sdef={c_full['delta_sym_deficit']}) | "
            f"I_mu6: d={c_m6['delta_min']:2d}/{c_m6['delta_gen']:2d} (def={c_m6['delta_deficit']})"
        )

    print("\n=== Jenerik (j != 0, 1728) Kontrol Eğrileri Analizi ===")
    gen_results = []
    for info in generic_family:
        r = analyze_curve(info, is_j0=False)
        gen_results.append(r)
        a_k2 = r["part_a_univar"]["Fp_x_to_k2"]
        c_full = r["part_c_bivar_ideal"].get("Fn_S_full") or r["part_c_bivar_ideal"].get("Fp_S_full")
        print(
            f"  p={info['p']:3d} n={info['n']:3d} j={info['j']:3d} | "
            f"x->k^2: deg={a_k2['poly_deg']:3d}/{a_k2['M']-1:3d}, rat={a_k2['rat_min_deg']:2d}/{a_k2['rat_generic_ceiling']:2d} | "
            f"I_full: d={c_full['delta_min']:2d}/sym={c_full['delta_sym']:2d}/gen={c_full['delta_gen']:2d} (sdef={c_full['delta_sym_deficit']})"
        )

    print("\n=== Kırılabilen F_p^* ve F_p^*[q] Kontrolü ===")
    mul_results = analyze_multiplicative_controls()
    for m in mul_results:
        u1 = m["full_Fp_univar"]
        u2 = m["sub_q_Fp_univar"]
        b1 = m["full_Fp_bivar"]
        b2 = m["sub_q_Fp_bivar"]
        print(
            f"  p={m['p']:3d} q={m['q']:3d} | "
            f"F_p^*: deg={u1['poly_deg']:3d}/{u1['M']-1:3d}, rat={u1['rat_min_deg']:3d}/{u1['rat_generic_ceiling']:3d}, I: d={b1['delta_min']:2d}/{b1['delta_gen']:2d} (def={b1['delta_deficit']}) | "
            f"F_p^*[q]: rat={u2['rat_min_deg']:2d}/{u2['rat_generic_ceiling']:2d}, I: d={b2['delta_min']:2d}/{b2['delta_gen']:2d} (def={b2['delta_deficit']})"
        )

    print("\n=== Rastgele Bijeksiyon Kontrolü ===")
    rand_results = analyze_random_controls()
    for rr in rand_results:
        u = rr["rand_bij_univar"]
        b = rr["rand_bij_bivar"]
        print(
            f"  p={rr['p']:3d} M={rr['M']:3d} | "
            f"deg={u['poly_deg']:3d}/{u['M']-1:3d}, rat={u['rat_min_deg']:2d}/{u['rat_generic_ceiling']:2d} | "
            f"I: d={b['delta_min']:2d}/{b['delta_gen']:2d} (def={b['delta_deficit']})"
        )

    elapsed = round(time.time() - t0, 2)
    out = {
        "elapsed_sec": elapsed,
        "secp256k1_family": secp_results,
        "generic_family": gen_results,
        "multiplicative_controls": mul_results,
        "random_controls": rand_results,
    }
    out_path = OUT_DIR / "front2_whitebox_results.json"
    out_path.write_text(json.dumps(out, indent=2, default=lambda o: int(o) if hasattr(o, "__index__") else float(o)))
    print(f"\nTamamlandı ({elapsed}s). Kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

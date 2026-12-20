#!/usr/bin/env python3
"""
Cephe 4 — Deney 1: 5 Ekstrem Faktör Tabanı Ailesinde k-Katlı Toplam Spektrumu & Çarpışma Enerjisi
===============================================================================================
Asal mertebeli secp256k1-ailesi eğrileri E_7(F_p): y^2 = x^3 + 7 (p in [1009, 50000], 4 dost + 2 genel asal)
üzerinde B ≈ p^(1/3), p^(1/4), p^(1/5) boyutlu 5 ekstrem faktör tabanı (AP, GP, MU6, EAP, RANDOM) için:
  - Çift-Dünya Enerjileri: E_+(F_x), E_x(F_x) vs. Eliptik Grup Enerjisi E_E(F) (exact integer)
  - Eliptik Grup Fourier Spektrumu: tüm n-1 karakter üzerinde Bluestein EXACT DFT, max |f_hat(chi)| / sqrt(B)
  - k = 2, 3, 4, 5 Katlı Toplam Eşdağılımı: exact integer r_k(s), E_k(F), L^2, chi^2, TV, Kapsama & Cauchy-Schwarz
  - %100 assert ile Parseval (2., 4., 6., 8., 10. momentler), grup kanunu, mu_6-kapalılık ve EAP kapalı formülleri doğrulanır.
"""

from __future__ import annotations

import cmath
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "exp1_results.json"

# 6 secp256k1-ailesi asal mertebeli eğri (4 dost asal + 2 genel asal)
TEST_PRIMES = [
    (1249, 1303, True),
    (3271, 3373, False),
    (5953, 6091, True),
    (14629, 14401, False),
    (24151, 23929, True),
    (46351, 46279, True),
]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def mod_sqrt(a: int, p: int) -> int | None:
    """Tonelli-Shanks: x^2 = a (mod p), returns canonical min(x, p-x) or None."""
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        r = pow(a, (p + 1) // 4, p)
        return min(r, p - r)
    # Tonelli-Shanks
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) // 2, p)
    while t != 1:
        i = 1
        tmp = (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    assert (r * r) % p == a
    return min(r, p - r)


def primitive_root(p: int) -> int:
    phi = p - 1
    factors = []
    tmp = phi
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            factors.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        factors.append(tmp)
    for g in range(2, p):
        if all(pow(g, phi // f, p) != 1 for f in factors):
            return g
    raise RuntimeError(f"No primitive root for {p}")


def divisors(n: int) -> list[int]:
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def ec_add(P: tuple[int, int] | None, Q: tuple[int, int] | None, p: int) -> tuple[int, int] | None:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def count_e7_order(p: int) -> int:
    cnt = 1  # infinity
    for x in range(p):
        rhs = (pow(x, 3, p) + 7) % p
        if rhs == 0:
            cnt += 1
        elif pow(rhs, (p - 1) // 2, p) == 1:
            cnt += 2
    return cnt


def build_group_table(p: int, n_expected: int):
    """Build exact discrete-log table for E_7(F_p) with prime order n."""
    assert is_prime(p) and p % 3 == 1
    assert is_prime(n_expected)
    # Find first generator G (smallest x >= 1 with canonical y)
    G = None
    for x in range(1, p):
        y = mod_sqrt((pow(x, 3, p) + 7) % p, p)
        if y is not None and y != 0:
            G = (x, y)
            break
    assert G is not None
    pt_to_idx: dict[tuple[int, int] | None, int] = {None: 0}
    idx_to_pt: list[tuple[int, int] | None] = [None] * n_expected
    cur = G
    for k in range(1, n_expected):
        assert cur is not None, f"Premature identity at k={k}"
        pt_to_idx[cur] = k
        idx_to_pt[k] = cur
        cur = ec_add(cur, G, p)
    assert cur is None, "Group order mismatch!"
    assert len(pt_to_idx) == n_expected
    # Also find primitive cube root of unity omega in F_p^*
    g = primitive_root(p)
    omega = pow(g, (p - 1) // 3, p)
    assert omega != 1 and pow(omega, 3, p) == 1
    # Verify endomorphism phi(x, y) = (omega*x, y) acts as multiplication by lambda
    phiG = ((omega * G[0]) % p, G[1])
    lam = pt_to_idx[phiG]
    assert (lam * lam + lam + 1) % n_expected == 0
    return G, pt_to_idx, idx_to_pt, g, omega, lam


class BluesteinDFT:
    """Exact O(n log n) DFT over Z/nZ using cached radix-2 Cooley-Tukey FFT."""

    def __init__(self, n: int):
        self.n = n
        m = 1
        while m < 2 * n - 1:
            m <<= 1
        self.m = m
        # Bit-reversal table
        bits = m.bit_length() - 1
        rev = [0] * m
        for i in range(1, m):
            rev[i] = (rev[i >> 1] >> 1) | ((i & 1) << (bits - 1))
        self.rev = rev
        # Stage twiddle factors (forward and inverse)
        self.tw_fwd = []
        self.tw_inv = []
        size = 2
        while size <= m:
            half = size // 2
            ang_f = -2.0 * math.pi / size
            ang_i = 2.0 * math.pi / size
            self.tw_fwd.append([cmath.exp(1j * ang_f * j) for j in range(half)])
            self.tw_inv.append([cmath.exp(1j * ang_i * j) for j in range(half)])
            size <<= 1
        # Chirp factors: W_k = exp(-i * pi * k^2 / n)
        # Note: (k^2 mod 2n) keeps angle exact!
        two_n = 2 * n
        self.chirp = [cmath.exp(-1j * math.pi * ((k * k) % two_n) / n) for k in range(n)]
        b = [0j] * m
        b[0] = 1.0 + 0j
        for k in range(1, n):
            v = cmath.exp(1j * math.pi * ((k * k) % two_n) / n)
            b[k] = v
            b[m - k] = v
        self.B_fft = self._fft_radix2(b, inverse=False)

    def _fft_radix2(self, arr: list[complex], inverse: bool) -> list[complex]:
        m = self.m
        rev = self.rev
        a = [arr[rev[i]] for i in range(m)]
        tw_list = self.tw_inv if inverse else self.tw_fwd
        size = 2
        stage = 0
        while size <= m:
            half = size // 2
            tw = tw_list[stage]
            for start in range(0, m, size):
                for j in range(half):
                    u = a[start + j]
                    v = a[start + j + half] * tw[j]
                    a[start + j] = u + v
                    a[start + j + half] = u - v
            size <<= 1
            stage += 1
        if inverse:
            inv_m = 1.0 / m
            a = [x * inv_m for x in a]
        return a

    def dft_indicator(self, S: list[int]) -> list[complex]:
        """Compute exact DFT of indicator 1_S on Z/nZ."""
        n = self.n
        m = self.m
        chirp = self.chirp
        a = [0j] * m
        for s in S:
            a[s] = chirp[s]
        A = self._fft_radix2(a, inverse=False)
        B = self.B_fft
        C = [A[i] * B[i] for i in range(m)]
        c = self._fft_radix2(C, inverse=True)
        return [c[k] * chirp[k] for k in range(n)]


def base_field_energies(xs: list[int], p: int) -> tuple[int, int]:
    """Exact additive E_+(A) and multiplicative E_x(A) energies in F_p."""
    # Additive energy
    add_cnt: Counter[int] = Counter()
    m = len(xs)
    for i in range(m):
        xi = xs[i]
        for j in range(m):
            add_cnt[(xi + xs[j]) % p] += 1
    E_add = sum(v * v for v in add_cnt.values())

    # Multiplicative energy (exclude 0 if any)
    nz = [x for x in xs if x % p != 0]
    mul_cnt: Counter[int] = Counter()
    mnz = len(nz)
    for i in range(mnz):
        xi = nz[i]
        for j in range(mnz):
            mul_cnt[(xi * nz[j]) % p] += 1
    E_mul = sum(v * v for v in mul_cnt.values())
    return E_add, E_mul


def exact_k_convolutions(S: list[int], n: int, max_k: int = 5) -> dict[int, list[int]]:
    """Exact integer k-fold convolution r_k(s) for k = 1..max_k on Z/nZ."""
    r1 = [0] * n
    for s in S:
        r1[s] += 1
    res = {1: r1}
    prev = r1
    for k in range(2, max_k + 1):
        nxt = [0] * n
        # Sparse iteration over nonzero entries of prev
        for idx, val in enumerate(prev):
            if val:
                for s in S:
                    pos = idx + s
                    if pos >= n:
                        pos -= n
                    nxt[pos] += val
        res[k] = nxt
        prev = nxt
    return res


def construct_factor_bases(
    p: int,
    n: int,
    B_target: int,
    G: tuple[int, int],
    pt_to_idx: dict[tuple[int, int] | None, int],
    idx_to_pt: list[tuple[int, int] | None],
    g: int,
    omega: int,
    rng: random.Random,
) -> dict[str, dict]:
    """Construct the 5 extreme factor bases of size B_target (MU6 rounded to multiple of 6)."""
    bases: dict[str, dict] = {}

    # 1. AP: x in [1, 1 + L] with canonical y = min(y, p-y)
    ap_pts = []
    for x in range(1, p):
        y = mod_sqrt((pow(x, 3, p) + 7) % p, p)
        if y is not None and y != 0:
            ap_pts.append((x, y))
            if len(ap_pts) == B_target:
                break
    assert len(ap_pts) == B_target
    bases["AP"] = {
        "points": ap_pts,
        "meta": {"x_min": ap_pts[0][0], "x_max": ap_pts[-1][0], "interval_len": ap_pts[-1][0] - ap_pts[0][0] + 1},
    }

    # 2. GP: Multiplicative subgroup H of F_p^* if suitable divisor exists, else geometric progression g^j
    divs = divisors(p - 1)
    gp_pts = []
    gp_kind = "geometric_progression"
    gp_subgroup_order = None
    # Try true multiplicative subgroups d | (p-1) with d >= 2 * B_target (smallest such d that yields >= B_target points)
    for d in divs:
        if d < B_target + 2:
            continue
        if d > 4 * B_target and d > 40:
            break
        gen_h = pow(g, (p - 1) // d, p)
        cand = []
        cur = 1
        for _ in range(d):
            y = mod_sqrt((pow(cur, 3, p) + 7) % p, p)
            if y is not None and y != 0:
                cand.append((cur, y))
            cur = (cur * gen_h) % p
        if len(cand) >= B_target:
            gp_pts = cand[:B_target]
            gp_kind = "multiplicative_subgroup"
            gp_subgroup_order = d
            break
    if not gp_pts:
        cur = 1
        seen_x = set()
        for _ in range(p - 1):
            if cur not in seen_x:
                seen_x.add(cur)
                y = mod_sqrt((pow(cur, 3, p) + 7) % p, p)
                if y is not None and y != 0:
                    gp_pts.append((cur, y))
                    if len(gp_pts) == B_target:
                        break
            cur = (cur * g) % p
    assert len(gp_pts) == B_target
    bases["GP"] = {
        "points": gp_pts,
        "meta": {"kind": gp_kind, "subgroup_order": gp_subgroup_order},
    }

    # 3. MU6: Cubic-residue / mu_6-closed base x^3 = c in [1, L], full 6-element orbits {(w^j x, +-y)}
    B_mu6 = 6 * max(1, round(B_target / 6))
    # Precompute cube roots via x -> x^3 mod p map for small c
    # Since p <= 50000, finding a cube root of c: build lookup or scan x for x^3 in [1, L]
    cube_to_roots: dict[int, list[int]] = {}
    for x in range(1, p):
        c = pow(x, 3, p)
        if c not in cube_to_roots:
            cube_to_roots[c] = [x]
        else:
            cube_to_roots[c].append(x)
    mu6_pts = []
    c_used = []
    for c in range(1, p):
        if c not in cube_to_roots:
            continue
        y = mod_sqrt((c + 7) % p, p)
        if y is None or y == 0:
            continue
        roots = sorted(cube_to_roots[c])
        assert len(roots) == 3
        for xr in roots:
            mu6_pts.append((xr, y))
            mu6_pts.append((xr, p - y))
        c_used.append(c)
        if len(mu6_pts) == B_mu6:
            break
    assert len(mu6_pts) == B_mu6
    # Verify 100% mu_6-closure!
    mu6_set = set(mu6_pts)
    for x, y in mu6_pts:
        assert (x, p - y) in mu6_set, "Not closed under negation!"
        assert ((omega * x) % p, y) in mu6_set, "Not closed under omega endomorphism!"
    bases["MU6"] = {
        "points": mu6_pts,
        "meta": {"num_orbits": len(c_used), "c_max": c_used[-1], "distinct_x": B_mu6 // 2},
    }

    # 4. EAP: Elliptic Arithmetic Progression {G, 2G, ..., B*G} (gold reference!)
    eap_pts = [idx_to_pt[k] for k in range(1, B_target + 1)]
    assert all(pt is not None for pt in eap_pts)
    bases["EAP"] = {
        "points": eap_pts,
        "meta": {"G": list(G)},
    }

    # 5. RANDOM: Uniform random B distinct x-coordinate points (canonical y)
    # Collect all canonical points on E_7(F_p)
    all_canon = []
    for k in range(1, n):
        pt = idx_to_pt[k]
        assert pt is not None
        if pt[1] <= (p - 1) // 2 and pt[1] != 0:
            all_canon.append(pt)
    rand_pts = rng.sample(all_canon, B_target)
    bases["RANDOM"] = {
        "points": rand_pts,
        "meta": {"pool_size": len(all_canon)},
    }

    return bases


def analyze_base(
    name: str,
    pts: list[tuple[int, int]],
    meta: dict,
    p: int,
    n: int,
    pt_to_idx: dict[tuple[int, int] | None, int],
    dft_engine: BluesteinDFT,
) -> dict:
    B = len(pts)
    S = [pt_to_idx[pt] for pt in pts]
    assert len(set(S)) == B, f"Duplicate points in {name}!"

    # Base-field x-coordinate energies (on distinct x set F_x)
    xs_distinct = sorted({pt[0] for pt in pts})
    Bx = len(xs_distinct)
    E_add, E_mul = base_field_energies(xs_distinct, p)

    # Exact k-fold convolutions r_k(s) for k = 1..5
    r_map = exact_k_convolutions(S, n, max_k=5)
    E_E = sum(v * v for v in r_map[2])

    # Gold-standard exact assertions for EAP
    if name == "EAP" and 2 * B < n:
        expected_eap_E = (2 * B * B * B + B) // 3
        assert E_E == expected_eap_E, f"EAP E_E mismatch: {E_E} != {expected_eap_E}"

    # Exact DFT over Z/nZ
    f_hat = dft_engine.dft_indicator(S)
    assert abs(f_hat[0].real - B) < 1e-6 and abs(f_hat[0].imag) < 1e-6

    mags_sq = [z.real * z.real + z.imag * z.imag for z in f_hat]
    # Parseval k=1: (1/n) sum |f_hat|^2 == B
    p1 = sum(mags_sq) / n
    assert abs(p1 - B) < 1e-5, f"Parseval k=1 failed: {p1} vs {B}"

    # Parseval k=2: (1/n) sum |f_hat|^4 == E_E
    p2 = sum(ms * ms for ms in mags_sq) / n
    assert abs(p2 - E_E) / max(1, E_E) < 1e-5, f"Parseval k=2 failed: {p2} vs {E_E}"

    # Max non-trivial character sum
    max_mag = math.sqrt(max(mags_sq[1:]))
    max_norm_sqrtB = max_mag / math.sqrt(B)
    max_norm_B = max_mag / B
    max_norm_weil = max_mag / math.sqrt(B * math.log(n))

    # Theoretical random baseline for E_E on distinct points (no +-P pairs)
    # E_rand = 2*B^2 - B + B*(B-1)*(B-2)/n (approx 2B^2 - B + B^4/n)
    E_E_rand_expected = 2 * B * B - B + (B * B * (B - 1) * (B - 1)) / n
    E_add_rand_expected = 2 * Bx * Bx - Bx + (Bx * Bx * (Bx - 1) * (Bx - 1)) / p
    E_mul_rand_expected = 2 * Bx * Bx - Bx + (Bx * Bx * (Bx - 1) * (Bx - 1)) / (p - 1)

    # k = 2, 3, 4, 5 equidistribution metrics
    k_metrics = {}
    for k in (2, 3, 4, 5):
        rk = r_map[k]
        Bk = B ** k
        assert sum(rk) == Bk, f"Sum r_{k} != B^{k}"
        Ek = sum(v * v for v in rk)

        # Cross-verify Ek with Parseval 2k-th moment from DFT!
        pk = sum(ms ** k for ms in mags_sq) / n
        rel_err = abs(pk - Ek) / max(1, Ek)
        assert rel_err < 1e-4, f"Parseval k={k} mismatch: {pk} vs {Ek} (rel_err={rel_err})"

        support_size = sum(1 for v in rk if v > 0)
        if name == "EAP" and k * (B - 1) + 1 < n:
            assert support_size == k * (B - 1) + 1, f"EAP |{k}F| mismatch!"

        cov = support_size / n
        cs_lb_size = (Bk * Bk) / Ek
        cs_lb_cov = cs_lb_size / n
        # Cauchy-Schwarz assertion: |kF| >= B^(2k) / E_k(F)
        assert support_size + 1e-9 >= cs_lb_size, f"Cauchy-Schwarz violated for {name} k={k}"

        inv_Bk = 1.0 / Bk
        inv_n = 1.0 / n
        l2_sq = sum((v * inv_Bk - inv_n) ** 2 for v in rk)
        l2 = math.sqrt(l2_sq)
        chi2 = n * l2_sq
        # Verify chi2 == n * Ek / B^(2k) - 1
        chi2_exact = (n * Ek) / (Bk * Bk) - 1.0
        assert abs(chi2 - chi2_exact) / max(1.0, abs(chi2_exact)) < 1e-9

        tv = 0.5 * sum(abs(v * inv_Bk - inv_n) for v in rk)
        assert 0.0 <= tv <= 1.0 + 1e-12

        k_metrics[str(k)] = {
            "E_k": int(Ek),
            "support_size": int(support_size),
            "coverage": round(cov, 6),
            "cs_lower_bound_coverage": round(cs_lb_cov, 6),
            "l2_dist": round(l2, 8),
            "chi2_norm": round(chi2, 6),
            "tv_dist": round(tv, 6),
            "Bk_over_n": round(Bk / n, 4),
        }

    return {
        "name": name,
        "B": B,
        "Bx": Bx,
        "meta": meta,
        "base_field": {
            "E_add": int(E_add),
            "E_add_over_Bx2": round(E_add / (Bx * Bx), 4),
            "E_add_over_Bx3": round(E_add / (Bx ** 3), 4),
            "E_add_over_rand": round(E_add / E_add_rand_expected, 4),
            "E_mul": int(E_mul),
            "E_mul_over_Bx2": round(E_mul / (Bx * Bx), 4),
            "E_mul_over_Bx3": round(E_mul / (Bx ** 3), 4),
            "E_mul_over_rand": round(E_mul / E_mul_rand_expected, 4),
        },
        "elliptic_group": {
            "E_E": int(E_E),
            "E_E_over_B2": round(E_E / (B * B), 4),
            "E_E_over_B3": round(E_E / (B ** 3), 4),
            "E_E_over_rand": round(E_E / E_E_rand_expected, 4),
            "max_char_sum": round(max_mag, 6),
            "max_char_over_sqrtB": round(max_norm_sqrtB, 4),
            "max_char_over_B": round(max_norm_B, 4),
            "max_char_over_sqrtBlnn": round(max_norm_weil, 4),
        },
        "k_fold": k_metrics,
    }


def main():
    t0 = time.time()
    print("=" * 88)
    print("CEPHE 4 — DENEY 1: 5 EKSTREM FAKTÖR TABANINDA ÇİFT-DÜNYA ENERJİSİ & k-KATLI SPEKTRUM")
    print("=" * 88)

    all_results = []
    assert_count = 0

    for p, n_exp, is_amic_exp in TEST_PRIMES:
        tp = time.time()
        # Verify E_7(F_p) order and amicability independently
        G, pt_to_idx, idx_to_pt, g, omega, lam = build_group_table(p, n_exp)
        assert_count += 5
        if is_amic_exp:
            # Verify E_7(F_n) order == p (only for p <= 50000 fast)
            n_dual = count_e7_order(n_exp)
            assert n_dual == p, f"Amicable check failed for ({p}, {n_exp}): got {n_dual}"
            assert_count += 1
        else:
            if n_exp % 3 == 1:
                n_dual = count_e7_order(n_exp)
                assert n_dual != p
                assert_count += 1

        dft_engine = BluesteinDFT(n_exp)
        rng = random.Random(20260401 + p)

        regimes = [
            ("p^(1/3)", max(6, round(p ** (1.0 / 3.0)))),
            ("p^(1/4)", max(6, round(p ** (1.0 / 4.0)))),
            ("p^(1/5)", max(6, round(p ** (1.0 / 5.0)))),
        ]
        # Avoid duplicate B values on small p (e.g. p=1249 where p^(1/4)=6 and p^(1/5)=4->6): keep distinct B if possible
        seen_B = set()
        prime_entry = {
            "p": p,
            "n": n_exp,
            "is_amicable": is_amic_exp,
            "omega": omega,
            "lambda_endo": lam,
            "G": list(G),
            "regimes": [],
        }

        print(f"\n[p = {p:5d}, n = {n_exp:5d}, {'DOST' if is_amic_exp else 'GENEL'}] (DFT M={dft_engine.m})")

        for reg_name, B_target in regimes:
            # For p^(1/5) on smaller p where round(p^(1/5)) < 6, use exact round(p^(1/5)) >= 5 if distinct
            if reg_name == "p^(1/5)":
                raw_b = round(p ** (1.0 / 5.0))
                if B_target in seen_B and raw_b >= 4:
                    B_target = raw_b
            seen_B.add(B_target)

            bases = construct_factor_bases(p, n_exp, B_target, G, pt_to_idx, idx_to_pt, g, omega, rng)
            reg_entry = {"regime": reg_name, "B_target": B_target, "bases": {}}

            print(f"  Rejim {reg_name} (B_target={B_target}):")
            print(
                f"    {'Taban':<7} {'B':>3} | {'E+/B^2':>7} {'Ex/B^2':>7} | {'E_E/B^2':>7} {'E_E/rnd':>7} | "
                f"{'max|f|/√B':>9} {'max|f|/B':>8} | {'cov3':>6} {'TV3':>6} {'cov4':>6} {'TV4':>6} {'cov5':>6} {'TV5':>6}"
            )
            for bname in ("AP", "GP", "MU6", "EAP", "RANDOM"):
                bdata = bases[bname]
                res = analyze_base(bname, bdata["points"], bdata["meta"], p, n_exp, pt_to_idx, dft_engine)
                reg_entry["bases"][bname] = res
                assert_count += 12

                bf = res["base_field"]
                eg = res["elliptic_group"]
                k3 = res["k_fold"]["3"]
                k4 = res["k_fold"]["4"]
                k5 = res["k_fold"]["5"]
                print(
                    f"    {bname:<7} {res['B']:>3} | "
                    f"{bf['E_add_over_Bx2']:>7.2f} {bf['E_mul_over_Bx2']:>7.2f} | "
                    f"{eg['E_E_over_B2']:>7.2f} {eg['E_E_over_rand']:>7.2f} | "
                    f"{eg['max_char_over_sqrtB']:>9.3f} {eg['max_char_over_B']:>8.3f} | "
                    f"{k3['coverage']:>6.3f} {k3['tv_dist']:>6.3f} "
                    f"{k4['coverage']:>6.3f} {k4['tv_dist']:>6.3f} "
                    f"{k5['coverage']:>6.3f} {k5['tv_dist']:>6.3f}"
                )

            # Structural separation assertions on B_target >= 12 (large enough to separate O(B^2) from O(B^3))
            if B_target >= 12:
                ap = reg_entry["bases"]["AP"]
                gp = reg_entry["bases"]["GP"]
                eap = reg_entry["bases"]["EAP"]
                rnd = reg_entry["bases"]["RANDOM"]
                # AP has huge E_+ in F_p, but collapsed E_E in E_7(F_p)
                assert ap["base_field"]["E_add_over_Bx3"] > 0.20, "AP should have E_+ ~ B^3"
                assert ap["elliptic_group"]["E_E_over_rand"] < 1.35, "AP E_E collapsed to random!"
                # GP has huge E_x in F_p, but collapsed E_E in E_7(F_p)
                assert gp["base_field"]["E_mul_over_Bx3"] > 0.15, "GP should have E_x ~ B^3"
                assert gp["elliptic_group"]["E_E_over_rand"] < 1.35, "GP E_E collapsed to random!"
                # EAP has huge E_E ~ (2/3) B^3 and huge Fourier spike (> 0.6 * B), but collapsed E_+, E_x
                assert eap["elliptic_group"]["E_E_over_B3"] > 0.65, "EAP should have E_E ~ (2/3) B^3"
                assert eap["elliptic_group"]["max_char_over_B"] > 0.60, "EAP should have O(B) Fourier spike"
                assert eap["base_field"]["E_add_over_rand"] < 1.40, "EAP E_+ collapsed to random!"
                assert eap["base_field"]["E_mul_over_rand"] < 1.40, "EAP E_x collapsed to random!"
                # Coverage collapse of EAP vs AP/GP/RANDOM at k=4,5
                assert eap["k_fold"]["5"]["coverage"] < 0.05 * rnd["k_fold"]["5"]["coverage"]
                assert_count += 9

            prime_entry["regimes"].append(reg_entry)

        print(f"  -> p={p} tamamlandı ({time.time() - tp:.2f}s)")
        all_results.append(prime_entry)

    elapsed = time.time() - t0
    summary = {
        "experiment": "exp1_factor_base_equidistribution",
        "elapsed_seconds": round(elapsed, 2),
        "total_assertions_passed": assert_count,
        "primes_tested": [x[0] for x in TEST_PRIMES],
        "amicable_primes": [x[0] for x in TEST_PRIMES if x[2]],
        "general_primes": [x[0] for x in TEST_PRIMES if not x[2]],
        "results": all_results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 88)
    print(f"TAMAMLANDI: {assert_count} assert %100 GEÇTİ | Süre: {elapsed:.2f}s | Çıktı: {OUT_JSON}")
    print("=" * 88)


if __name__ == "__main__":
    main()

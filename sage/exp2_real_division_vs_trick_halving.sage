# -*- coding: utf-8 -*-
"""
Deney 2 — "Gercek Bolme" (floor(k/2)*G, parity(k), k mod 3) vs "Hile Bolmesi" ([2^{-1} mod n]G).
(a) Point Halving ([2]X = Q, derece-4 H_Q(x) = 0) & tau-Bolme ([tau]X = Q, derece-3 3-izojeni)
    - 2 | #E kontrol (Tate 2-eslesmesi -> parity(k) %100.0)
    - 3 | #E kontrol (3-izojeni tau -> k mod 3 == 0 %100.0)
    - Asal mertebeli E_7(F_p): tam 1 kok + kalan kubik C_Q(x) diskriminanti / Galois grubu (S_3 vs A_3)
(b) 60+ Cebirsel / Legendre / Kubik / Halving / 3-izojeni Gozlemlenebilir Taramasi
    - parity(k) ve k mod 3 korelasyonlari vs Weil siniri O(1/sqrt(p))
    - Log-log olcekleme egimi delta ve Kill-Switch (%55 parite esigi) kontrolu.
"""

import json
import math
import os
import time
from sage.all import (
    EllipticCurve, GF, ZZ, PolynomialRing,
    is_prime, next_prime, legendre_symbol, Mod
)

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT_JSON = os.path.join(OUT_DIR, "exp2_real_division_vs_trick_halving.json")


def halving_solutions_on_E(E, Q, p, b):
    """
    [2]X = Q denkleminin E(F_p) uzerindeki gercek nokta cozumlerini ve
    H_Q(x) = x^4 - 4*x_Q*x^3 - 8*b*x - 4*b*x_Q polinomunun F_p koklerini dondurur.
    """
    F = GF(p)
    R = PolynomialRing(F, 'x')
    x = R.gen()
    xQ = Q[0]
    HQ = x**4 - F(4) * xQ * x**3 - F(8 * b) * x - F(4 * b) * xQ
    roots = [r for r, _ in HQ.roots()]
    point_sols = []
    for r in roots:
        rhs = r**3 + F(b)
        if rhs.is_square():
            y = rhs.sqrt()
            cands = [E(r, y)] if y == 0 else [E(r, y), E(r, -y)]
            for P in cands:
                if 2 * P == Q:
                    point_sols.append(P)
    return HQ, roots, point_sols


def tau_endomorphism_setup(E, p, b):
    """
    E: y^2 = x^3 + b (p == 1 mod 3) uzerinde derece-3 endomorfizma tau = 2*phi + 1 (tau^2 = -3).
    x(tau(x, y)) = (x^3 + 4*b) / (-3 * x^2)  <=>  T_Q(x) = x^3 + 3*x_Q*x^2 + 4*b = 0.
    Dogrulamasini canli olarak rastgele noktalarda assert eder!
    """
    F = GF(p)
    assert p % 3 == 1
    # Ilkel 3. birlik koku omega in F_p
    g = F.multiplicative_generator()
    omega = g ** ((p - 1) // 3)
    assert omega != F(1) and omega**3 == F(1)

    def apply_phi(P):
        if P.is_zero():
            return P
        return E(omega * P[0], P[1])

    def apply_tau(P):
        if P.is_zero():
            return P
        return 2 * apply_phi(P) + P

    # Verify formula x(tau(P)) == (x^3 + 4b) / (-3 x^2) on a non-kernel point
    for P in E.points():
        if not P.is_zero() and P[0] != F(0):
            tP = apply_tau(P)
            if not tP.is_zero():
                x_formula = (P[0]**3 + F(4 * b)) / (F(-3) * P[0]**2)
                assert tP[0] == x_formula, f"tau x-formulu tutmadi: {tP[0]} != {x_formula}"
                break

    return omega, apply_phi, apply_tau


def tau_division_solutions(E, Q, p, b, apply_tau):
    """
    [tau]X = Q denkleminin E(F_p) uzerindeki cozumlerini T_Q(x) = x^3 + 3*x_Q*x^2 + 4*b = 0 ile bulur.
    """
    F = GF(p)
    R = PolynomialRing(F, 'x')
    x = R.gen()
    xQ = Q[0]
    TQ = x**3 + F(3) * xQ * x**2 + F(4 * b)
    roots = [r for r, _ in TQ.roots()]
    point_sols = []
    for r in roots:
        rhs = r**3 + F(b)
        if rhs.is_square():
            y = rhs.sqrt()
            cands = [E(r, y)] if y == 0 else [E(r, y), E(r, -y)]
            for P in cands:
                if apply_tau(P) == Q:
                    point_sols.append(P)
    return TQ, roots, point_sols


def run_torsion_controls():
    """
    Kontrol 1: 2 | #E(F_p) (siklik cift mertebeli E_7(F_p), p == 2 mod 3 => #E = p+1 cift!)
      -> [2]X = Q nokta cozum sayisi: k cift => 2, k tek => 0 => parity(k) %100.0!
    Kontrol 2: 3 | #E(F_p) ve ker(tau) subset E(F_p) (E_7(F_p), p == 1 mod 3, 3 | #E, (7/p)=1)
      -> [tau]X = Q nokta cozum sayisi: k == 0 mod 3 => 3, k != 0 mod 3 => 0 => (k mod 3 == 0) %100.0!
    """
    # Kontrol 1: 2 | #E, siklik E_7(F_p) (p == 2 mod 3, #E = p + 1, E[2](F_p) = Z/2Z)
    p2 = None
    p = next_prime(200)
    while p < 1000:
        if p % 3 == 2:
            E = EllipticCurve(GF(p), [0, 7])
            if len(E.gens()) == 1 and int(E.cardinality()) % 2 == 0:
                p2, E2 = int(p), E
                break
        p = next_prime(p)
    assert p2 is not None
    n2 = int(E2.cardinality())
    G2 = E2.gens()[0]
    assert int(G2.order()) == n2

    even_sol_counts = set()
    odd_sol_counts = set()
    parity_correct = 0
    total_2 = 0
    Q = E2(0)
    for k in range(1, n2):
        Q = Q + G2
        _, _, sols = halving_solutions_on_E(E2, Q, p2, 7)
        c = len(sols)
        if k % 2 == 0:
            even_sol_counts.add(c)
            assert c == 2, f"2|#E kontrolde cift k={k} icin 2 cozum olmali, c={c}"
            pred_parity = 0
        else:
            odd_sol_counts.add(c)
            assert c == 0, f"2|#E kontrolde tek k={k} icin 0 cozum olmali, c={c}"
            pred_parity = 1
        if pred_parity == (k % 2):
            parity_correct += 1
        total_2 += 1

    assert parity_correct == total_2

    # Kontrol 2: 3 | #E ve (7/p) = 1 (boylece ker(tau) = {O, (0, +-sqrt(7))} subset E_7(F_p)!)
    # Siklik grup sec ki Q in tau(E) <=> 3 | k (cunku [tau]^2 = [-3], siklik grupta im(tau) = 3*E!)
    p3 = None
    p = next_prime(100)
    while p < 2000:
        if p % 3 == 1 and legendre_symbol(7, p) == 1:
            E = EllipticCurve(GF(p), [0, 7])
            n = int(E.cardinality())
            if n % 3 == 0 and len(E.gens()) == 1:
                p3, E3, n3 = int(p), E, n
                break
        p = next_prime(p)
    assert p3 is not None
    G3 = E3.gens()[0]
    assert int(G3.order()) == n3
    _, _, apply_tau3 = tau_endomorphism_setup(E3, p3, 7)

    div3_sol_counts = set()
    nondiv3_sol_counts = set()
    mod3_correct = 0
    total_3 = 0
    Q = E3(0)
    for k in range(1, n3):
        Q = Q + G3
        _, _, sols = tau_division_solutions(E3, Q, p3, 7, apply_tau3)
        c = len(sols)
        if k % 3 == 0:
            div3_sol_counts.add(c)
            assert c == 3, f"3|#E kontrolde 3|k (k={k}) icin 3 cozum olmali, c={c}"
            pred_div3 = True
        else:
            nondiv3_sol_counts.add(c)
            assert c == 0, f"3|#E kontrolde 3!|k (k={k}) icin 0 cozum olmali, c={c}"
            pred_div3 = False
        if pred_div3 == (k % 3 == 0):
            mod3_correct += 1
        total_3 += 1

    assert mod3_correct == total_3

    return {
        "control_2_torsion": {
            "p": p2, "curve": "E_7", "n": n2, "cyclic": True,
            "tested_k": total_2,
            "even_k_halving_root_counts": sorted(list(even_sol_counts)),
            "odd_k_halving_root_counts": sorted(list(odd_sol_counts)),
            "parity_accuracy": parity_correct / float(total_2),
            "tate_2_pairing_leak_100pct": True,
        },
        "control_3_torsion": {
            "p": p3, "curve": "E_7", "n": n3, "cyclic": True,
            "tested_k": total_3,
            "k_div_3_tau_root_counts": sorted(list(div3_sol_counts)),
            "k_nondiv_3_tau_root_counts": sorted(list(nondiv3_sol_counts)),
            "k_mod_3_zero_accuracy": mod3_correct / float(total_3),
            "tau_3_isogeny_leak_100pct": True,
        }
    }


def select_prime_order_e7_primes(p_min=67, p_max=4000):
    """
    p in [67, 4000] araliginda #E_7(F_p) asal olan tum asallari listeler,
    dost asallar (p == 1 mod 3 ve a = p - n pozitif/kucuk olanlar dahil) +
    logaritmik yayilimla 22 asal secer.
    """
    all_valid = []
    p = next_prime(p_min - 1)
    while p <= p_max:
        E = EllipticCurve(GF(p), [0, 7])
        n = int(E.cardinality())
        if is_prime(n) and p % 3 == 1:
            # p == 1 mod 3 => CM + tau endomorfizmasi mevcut!
            # Ayrica n = p + 1 - t_p asal => 2 !| n ve 3 !| n (p >= 67)
            all_valid.append((int(p), n, int(p) - n))
        p = next_prime(p)

    # Hedef araliklardaki temsili 22 asali sec (67'den ~4000'e kadar + dost asallar)
    selected = []
    # Ilk 4 kucuk asal (67 dahil!)
    for item in all_valid[:4]:
        selected.append(item)
    # Kalanlari logaritmik olarak ~18 nokta + en buyuk asal
    rest = all_valid[4:]
    if len(rest) <= 18:
        selected.extend(rest)
    else:
        idxs = sorted(set(int(round(i * (len(rest) - 1) / 17.0)) for i in range(18)))
        for idx in idxs:
            selected.append(rest[idx])

    return all_valid, selected


def build_observables_for_curve(p, n):
    """
    E_7(F_p) (asal mertebeli n, p == 1 mod 3) uzerinde:
    1. Tum k = 1..n-1 icin:
       - Halving [2]X = Q: tam 1 F_p koku (assert!), kalan kubik C_Q(x) diskriminanti & Galois (S_3 vs A_3)
       - tau-bolme [tau]X = Q: tam 1 F_p koku (assert!), kalan kuadratik diskriminanti
       - 62 adet cebirsel / Legendre / kubik / halving / 3-izojeni / komsu nokta gozlemlenebiliri
    2. Her gozlemlenebilir icin EXACT (tum n-1 nokta uzerinden!) parity(k) ve k mod 3 korelasyonunu hesaplar.
    """
    F = GF(p)
    E = EllipticCurve(F, [0, 7])
    assert int(E.cardinality()) == n and is_prime(n)
    G = E.gens()[0]
    assert int(G.order()) == n

    omega, apply_phi, apply_tau = tau_endomorphism_setup(E, p, 7)

    # Precompute Legendre table for speed: leg[v] in {-1, 0, +1}
    leg = [0] * p
    for v in range(1, p):
        leg[v] = int(legendre_symbol(v, p))

    # Precompute cubic character class in {0, 1, 2} for nonzero elements (p == 1 mod 3)
    exp3 = (p - 1) // 3
    om_int = int(omega)
    om2_int = (om_int * om_int) % p
    cub_char = [0] * p
    for v in range(1, p):
        val = pow(v, exp3, p)
        if val == 1:
            cub_char[v] = 1
        elif val == om_int:
            cub_char[v] = -1
        else:
            cub_char[v] = 0  # om2

    # Tum Q_k = [k]G noktalarini hizlica dizide tut (indeks 1..n-1)
    pts = [None] * n
    cur = E(0)
    for k in range(1, n):
        cur = cur + G
        pts[k] = (int(cur[0]), int(cur[1]))

    # Grup carpani indeksleri: [2^{-1}]Q_k = Q_{(k * inv2) % n}, vb.
    inv2 = pow(2, -1, n)
    inv4 = (inv2 * inv2) % n
    inv8 = (inv4 * inv2) % n
    inv3 = pow(3, -1, n)

    # tau'nun G uzerindeki ozdegeri lambda_tau: tau(G) = [lambda_tau] G
    tau_G = apply_tau(G)
    tG_xy = (int(tau_G[0]), int(tau_G[1]))
    lam_tau = None
    for k in range(1, n):
        if pts[k] == tG_xy:
            lam_tau = k
            break
    assert lam_tau is not None
    assert (lam_tau * lam_tau) % n == (n - 3) % n, "tau^2 == -3 (mod n) olmali!"
    inv_tau = pow(lam_tau, -1, n)
    inv_tau2 = (inv_tau * inv_tau) % n

    # Halving H_Q(x) = (x - x0) * (x^3 + c2*x^2 + c1*x + c0)
    # Burada x0 = x([2^{-1}]Q), HQ(x) = x^4 - 4*xQ*x^3 - 56*x - 28*xQ (b = 7).
    # Polinom bolmesi (exact F_p cebri, cok hizli!):
    # c2 = x0 - 4*xQ
    # c1 = x0 * c2
    # c0 = x0 * c1 - 56
    # Kalan: x0 * c0 - 28*xQ == 0 (mod p) -> her k icin ASSERT!
    # Kubik diskriminant: Delta(x^3 + c2 x^2 + c1 x + c0) =
    #   c2^2*c1^2 - 4*c1^3 - 4*c2^3*c0 - 27*c0^2 + 18*c2*c1*c0 (mod p)
    # Ayrica HQ'nun tam 1 F_p koku oldugunu ilk 50 nokta icin (veya kucuk p'de hepsi icin) dogrudan roots() ile assert et!
    R_poly = PolynomialRing(F, 'x')
    x_var = R_poly.gen()
    verify_limit = n if p <= 400 else min(n, 60)

    # Gozlemlenebilir isimleri ve deger listeleri (64 gozlemlenebilir!)
    obs_names = [
        # 1-14: Temel koordinat & bit/parite/mod3
        "x_mod2", "y_mod2", "x_lt_half", "y_lt_half",
        "x_plus_y_mod2", "x_minus_y_mod2", "x_times_y_mod2",
        "x_sq_mod2", "x_cube_mod2", "y_sq_mod2",
        "x_mod3_is0", "y_mod3_is0", "x_div_y_mod2", "x_div_y_lt_half",
        # 15-34: Legendre karakterleri (20 adet)
        "leg_x", "leg_x_p1", "leg_x_p2", "leg_x_p3", "leg_x_p4",
        "leg_x_p5", "leg_x_p6", "leg_x_p7", "leg_x_m1", "leg_x_m2",
        "leg_x_m3", "leg_x_m7", "leg_y", "leg_y_p1", "leg_y_m1",
        "leg_x_plus_y", "leg_x_minus_y", "leg_x2_p_x_p1", "leg_x3_p1", "leg_x3_p6",
        # 35-38: Kubik karakterler (4 adet)
        "cub_x", "cub_x_p1", "cub_x_p7", "cub_y",
        # 39-48: Halving [2^{-1}], [4^{-1}], [8^{-1}] koordinat & Legendre (10 adet)
        "halv1_x_mod2", "halv1_y_mod2", "halv1_x_lt_half", "halv1_y_lt_half",
        "leg_halv1_x", "leg_halv1_y", "leg_halv1_x_p7",
        "halv2_x_mod2", "leg_halv2_x", "halv3_x_mod2",
        # 49-56: Halving kubigi C_Q(x) katsayilari, izi ve diskriminanti (Galois S_3 vs A_3!) (8 adet)
        "cubic_galois_A3_vs_S3", "cubic_disc_mod2", "cubic_trace_mod2", "leg_cubic_trace",
        "cubic_c1_mod2", "leg_cubic_c1", "cubic_c0_mod2", "leg_cubic_c0",
        # 57-64: tau-bolme (3-izojeni) & [3^{-1}] & komsu noktalar (8 adet)
        "tau1_x_mod2", "tau1_y_mod2", "leg_tau1_x", "leg_tau_quad_disc",
        "tau2_x_mod2", "div3_x_mod2", "leg_div3_x", "leg_x_2Q",
        # 65-68: Ekstra komsu & endomorfizma gozlemlenebilirleri (4 adet -> toplam 68!)
        "x_2Q_mod2", "x_3Q_mod2", "x_QplusG_mod2", "leg_x_QplusG",
    ]
    M = len(obs_names)
    obs_vals = [[] for _ in range(M)]

    a3_count = 0
    s3_count = 0
    tau_quad_split_count = 0
    tau_quad_irred_count = 0
    half_p = p // 2

    for k in range(1, n):
        xQ, yQ = pts[k]
        # Halving noktalari
        k_h1 = (k * inv2) % n
        k_h2 = (k * inv4) % n
        k_h3 = (k * inv8) % n
        xh1, yh1 = pts[k_h1]
        xh2, yh2 = pts[k_h2]
        xh3, _ = pts[k_h3]

        # Kalan kubik C_Q(x) = H_Q(x) / (x - xh1)
        c2 = (xh1 - 4 * xQ) % p
        c1 = (xh1 * c2) % p
        c0 = (xh1 * c1 - 56) % p
        rem_h = (xh1 * c0 - 28 * xQ) % p
        assert rem_h == 0, f"H_Q(xh1) != 0! p={p}, k={k}"

        if k < verify_limit:
            HQ_poly = x_var**4 - F(4 * xQ) * x_var**3 - F(56) * x_var - F(28 * xQ)
            r_list = HQ_poly.roots()
            assert len(r_list) == 1 and int(r_list[0][0]) == xh1, (
                f"Asal mertebeli E_7'de H_Q(x) tam 1 kok vermeli! p={p}, k={k}, roots={r_list}"
            )

        # Kubik diskriminant & iz (Tr = -c2 mod p)
        disc_c = (c2*c2*c1*c1 - 4*c1*c1*c1 - 4*c2*c2*c2*c0 - 27*c0*c0 + 18*c2*c1*c0) % p
        leg_disc_c = leg[disc_c]  # +1 => A_3, -1 => S_3
        if leg_disc_c == 1:
            a3_count += 1
        elif leg_disc_c == -1:
            s3_count += 1
        tr_c = (-c2) % p

        # tau-bolme: T_Q(x) = x^3 + 3*xQ*x^2 + 28 = (x - xt1) * (x^2 + b1*x + b0)
        k_t1 = (k * inv_tau) % n
        k_t2 = (k * inv_tau2) % n
        xt1, yt1 = pts[k_t1]
        xt2, _ = pts[k_t2]
        b1 = (xt1 + 3 * xQ) % p
        b0 = (xt1 * b1) % p
        rem_t = (xt1 * b0 + 28) % p
        assert rem_t == 0, f"T_Q(xt1) != 0! p={p}, k={k}"
        disc_tau_q = (b1 * b1 - 4 * b0) % p
        leg_disc_tau = leg[disc_tau_q]
        if leg_disc_tau == 1:
            tau_quad_split_count += 1
        elif leg_disc_tau == -1:
            tau_quad_irred_count += 1

        # [3^{-1}]Q, [2]Q, [3]Q, Q+G
        xd3, _ = pts[(k * inv3) % n]
        x2Q, _ = pts[(2 * k) % n]
        x3Q, _ = pts[(3 * k) % n]
        xQpG = pts[(k + 1) % n][0] if (k + 1) % n != 0 else 0

        yQ_inv = pow(yQ, -1, p)
        x_div_y = (xQ * yQ_inv) % p

        row = [
            # 1-14
            1 if (xQ & 1) else -1,
            1 if (yQ & 1) else -1,
            1 if xQ < half_p else -1,
            1 if yQ < half_p else -1,
            1 if ((xQ + yQ) % p) & 1 else -1,
            1 if ((xQ - yQ) % p) & 1 else -1,
            1 if ((xQ * yQ) % p) & 1 else -1,
            1 if ((xQ * xQ) % p) & 1 else -1,
            1 if (pow(xQ, 3, p) & 1) else -1,
            1 if ((yQ * yQ) % p) & 1 else -1,
            1 if (xQ % 3 == 0) else -1,
            1 if (yQ % 3 == 0) else -1,
            1 if (x_div_y & 1) else -1,
            1 if x_div_y < half_p else -1,
            # 15-34
            leg[xQ],
            leg[(xQ + 1) % p],
            leg[(xQ + 2) % p],
            leg[(xQ + 3) % p],
            leg[(xQ + 4) % p],
            leg[(xQ + 5) % p],
            leg[(xQ + 6) % p],
            leg[(xQ + 7) % p],
            leg[(xQ - 1) % p],
            leg[(xQ - 2) % p],
            leg[(xQ - 3) % p],
            leg[(xQ - 7) % p],
            leg[yQ],
            leg[(yQ + 1) % p],
            leg[(yQ - 1) % p],
            leg[(xQ + yQ) % p],
            leg[(xQ - yQ) % p],
            leg[(xQ * xQ + xQ + 1) % p],
            leg[(pow(xQ, 3, p) + 1) % p],
            leg[(pow(xQ, 3, p) + 6) % p],
            # 35-38
            cub_char[xQ],
            cub_char[(xQ + 1) % p],
            cub_char[(xQ + 7) % p],
            cub_char[yQ],
            # 39-48
            1 if (xh1 & 1) else -1,
            1 if (yh1 & 1) else -1,
            1 if xh1 < half_p else -1,
            1 if yh1 < half_p else -1,
            leg[xh1],
            leg[yh1],
            leg[(xh1 + 7) % p],
            1 if (xh2 & 1) else -1,
            leg[xh2],
            1 if (xh3 & 1) else -1,
            # 49-56
            leg_disc_c,
            1 if (disc_c & 1) else -1,
            1 if (tr_c & 1) else -1,
            leg[tr_c],
            1 if (c1 & 1) else -1,
            leg[c1],
            1 if (c0 & 1) else -1,
            leg[c0],
            # 57-64
            1 if (xt1 & 1) else -1,
            1 if (yt1 & 1) else -1,
            leg[xt1],
            leg_disc_tau,
            1 if (xt2 & 1) else -1,
            1 if (xd3 & 1) else -1,
            leg[xd3],
            leg[x2Q],
            # 65-68
            1 if (x2Q & 1) else -1,
            1 if (x3Q & 1) else -1,
            1 if (xQpG & 1) else -1,
            leg[xQpG],
        ]
        for j in range(M):
            obs_vals[j].append(row[j])

    # Korelasyon hesapla:
    # (1) parity(k): s2_k = (-1)^k  (k = 1..n-1)
    #     Normalized Pearson |corr(obs, (-1)^k)| VE dogrudan |E[obs * (-1)^k]| (binary accuracy bias = 0.5 + 0.5*|bias|)
    # (2) k mod 3: Fourier |E[obs_centered * exp(2*pi*i*k/3)]| / std(obs)
    N = n - 1
    par_sign = [(-1 if (k & 1) else 1) for k in range(1, n)]
    # sum(par_sign) = 0 cunku n tek => N = n-1 cift, tam N/2 tek ve N/2 cift!
    assert sum(par_sign) == 0

    cos3 = [math.cos(2.0 * math.pi * k / 3.0) for k in range(1, n)]
    sin3 = [math.sin(2.0 * math.pi * k / 3.0) for k in range(1, n)]

    per_obs = {}
    max_par_corr = -1.0
    max_par_name = None
    max_mod3_corr = -1.0
    max_mod3_name = None

    galois_par_corr = None
    galois_mod3_corr = None

    for j, name in enumerate(obs_names):
        vals = obs_vals[j]
        mean_v = sum(vals) / float(N)
        var_v = sum((v - mean_v) ** 2 for v in vals) / float(N)
        if var_v < 1e-12:
            # Sabit gozlemlenebilir (or. kubik Galois grubu tum noktalar icin sabit!)
            corr_par = 0.0
            corr_m3 = 0.0
        else:
            std_v = math.sqrt(var_v)
            # Pearson corr with (-1)^k (mean of par_sign is 0, std is 1)
            cov_par = sum((v - mean_v) * s for v, s in zip(vals, par_sign)) / float(N)
            corr_par = abs(cov_par / std_v)
            # Fourier mod-3 amplitude normalized by std_v * sqrt(2) (so perfect indicator has ~O(1))
            re3 = sum((v - mean_v) * c for v, c in zip(vals, cos3)) / float(N)
            im3 = sum((v - mean_v) * s for v, s in zip(vals, sin3)) / float(N)
            corr_m3 = math.hypot(re3, im3) / std_v

        per_obs[name] = {
            "parity_corr": corr_par,
            "mod3_corr": corr_m3,
            "is_constant": (var_v < 1e-12),
        }
        if corr_par > max_par_corr:
            max_par_corr = corr_par
            max_par_name = name
        if corr_m3 > max_mod3_corr:
            max_mod3_corr = corr_m3
            max_mod3_name = name
        if name == "cubic_galois_A3_vs_S3":
            galois_par_corr = corr_par
            galois_mod3_corr = corr_m3

    sqrt_p = math.sqrt(float(p))
    return {
        "p": p,
        "n": n,
        "a": p - n,
        "num_observables": M,
        "halving_unique_root_asserted": True,
        "cubic_galois_counts": {"A3": a3_count, "S3": s3_count},
        "cubic_galois_parity_corr": galois_par_corr,
        "cubic_galois_mod3_corr": galois_mod3_corr,
        "tau_quad_counts": {"split_2roots_in_twist": tau_quad_split_count, "irred": tau_quad_irred_count},
        "max_parity_corr": max_par_corr,
        "max_parity_obs": max_par_name,
        "max_parity_implied_accuracy": 0.5 + 0.5 * max_par_corr,
        "max_parity_times_sqrt_p": max_par_corr * sqrt_p,
        "max_mod3_corr": max_mod3_corr,
        "max_mod3_obs": max_mod3_name,
        "max_mod3_times_sqrt_p": max_mod3_corr * sqrt_p,
        "weil_1_over_sqrt_p": 1.0 / sqrt_p,
        "per_observable": per_obs,
    }


def loglog_slope(xs, ys):
    """
    log(y) = c - delta * log(x) icin en kucuk kareler egimi delta dondurur.
    """
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pts) < 3:
        return None
    mx = sum(a for a, _ in pts) / len(pts)
    my = sum(b for _, b in pts) / len(pts)
    num = sum((a - mx) * (b - my) for a, b in pts)
    den = sum((a - mx) ** 2 for a, _ in pts)
    if den == 0:
        return None
    slope = num / den
    return -slope  # delta where y ~ C * x^(-delta)


def main():
    t0 = time.time()
    print("[Exp2] 2-burulmali ve 3-burulmali kontrol egrileri dogrulaniyor...")
    controls = run_torsion_controls()
    print(f"   -> 2|#E kontrol: p={controls['control_2_torsion']['p']}, n={controls['control_2_torsion']['n']}, parity acc={controls['control_2_torsion']['parity_accuracy']:.4f}")
    print(f"   -> 3|#E kontrol: p={controls['control_3_torsion']['p']}, n={controls['control_3_torsion']['n']}, k%3==0 acc={controls['control_3_torsion']['k_mod_3_zero_accuracy']:.4f}")

    all_valid, selected = select_prime_order_e7_primes(67, 4000)
    print(f"[Exp2] p in [67, 4000] araliginda toplam {len(all_valid)} asal mertebeli E_7(F_p) bulundu; {len(selected)} tanesi tam taranacak.")

    prime_results = []
    for (p, n, a) in selected:
        res = build_observables_for_curve(p, n)
        prime_results.append(res)
        print(
            f"   p={p:4d} (n={n:4d}): max_par={res['max_parity_corr']:.4f} ({res['max_parity_obs']}, "
            f"*sqrt(p)={res['max_parity_times_sqrt_p']:.2f}), "
            f"max_m3={res['max_mod3_corr']:.4f} (*sqrt(p)={res['max_mod3_times_sqrt_p']:.2f}), "
            f"cubic A3/S3={res['cubic_galois_counts']['A3']}/{res['cubic_galois_counts']['S3']}"
        )

    # Olcekleme analizi (tum asallar boyunca!)
    ps = [r["p"] for r in prime_results]
    max_pars = [r["max_parity_corr"] for r in prime_results]
    max_m3s = [r["max_mod3_corr"] for r in prime_results]
    delta_max_par = loglog_slope(ps, max_pars)
    delta_max_m3 = loglog_slope(ps, max_m3s)

    # Her tekil gozlemlenebilir icin tum asallar uzerinde ortalama rho*sqrt(p) ve log-log egimi
    obs_names = list(prime_results[0]["per_observable"].keys())
    per_obs_summary = {}
    best_persistent_par_obs = None
    best_persistent_par_mean_scaled = -1.0
    for name in obs_names:
        corrs_p = [r["per_observable"][name]["parity_corr"] for r in prime_results]
        corrs_3 = [r["per_observable"][name]["mod3_corr"] for r in prime_results]
        scaled_p = [c * math.sqrt(float(r["p"])) for c, r in zip(corrs_p, prime_results)]
        scaled_3 = [c * math.sqrt(float(r["p"])) for c, r in zip(corrs_3, prime_results)]
        d_p = loglog_slope(ps, corrs_p)
        d_3 = loglog_slope(ps, corrs_3)
        mean_sp = sum(scaled_p) / len(scaled_p)
        # p >= 1000 asallarindaki max parity corr (Deney H %55 esigi = corr 0.10!)
        large_p_max = max(c for c, r in zip(corrs_p, prime_results) if r["p"] >= 1000)
        per_obs_summary[name] = {
            "mean_parity_times_sqrt_p": round(mean_sp, 4),
            "max_parity_times_sqrt_p": round(max(scaled_p), 4),
            "large_p_ge_1000_max_parity_corr": round(large_p_max, 5),
            "parity_scaling_delta": round(d_p, 4) if d_p is not None else None,
            "mean_mod3_times_sqrt_p": round(sum(scaled_3) / len(scaled_3), 4),
            "mod3_scaling_delta": round(d_3, 4) if d_3 is not None else None,
        }
        if mean_sp > best_persistent_par_mean_scaled:
            best_persistent_par_mean_scaled = mean_sp
            best_persistent_par_obs = name

    # Kill-switch: Herhangi bir gozlemlenebilir O(1/sqrt(p)) Weil sinirini SISTEMATIK olarak asiyor mu?
    # Kriter: (1) log-log olcekleme egimi delta < 0.35 (yani p^{-1/2}'den anlamli olcude yavas sonum)
    #         VEYA (2) herhangi bir gozlemlenebilir p >= 2000 asallarinin TAMAMINDA corr >= 0.10 (%55 parite) veriyor!
    large_p_overall_max_par = max(r["max_parity_corr"] for r in prime_results if r["p"] >= 1000)
    large_p_overall_max_acc = 0.5 + 0.5 * large_p_overall_max_par
    p2000_results = [r for r in prime_results if r["p"] >= 2000]
    any_obs_systematic_above_55 = any(
        all(r["per_observable"][name]["parity_corr"] >= 0.10 for r in p2000_results)
        for name in obs_names
    )
    kill_switch_exceeded = bool(any_obs_systematic_above_55 or (delta_max_par is not None and delta_max_par < 0.35))

    # Cift (x-bazli, f(-Q) = f(Q)) fonksiyonlarin parity(k) korelasyonunun OZDES SIFIR oldugunu assert et!
    # Cunku n tek => k ve n-k zit paritede, [-k]G = (x, -y) => sum_k f(x(Q_k))*(-1)^k === 0!
    even_x_only_obs = [
        "x_mod2", "x_lt_half", "x_sq_mod2", "x_cube_mod2", "y_sq_mod2", "x_mod3_is0",
        "leg_x", "leg_x_p1", "leg_x_p7", "leg_x2_p_x_p1", "cub_x",
        "halv1_x_mod2", "halv1_x_lt_half", "leg_halv1_x",
        "cubic_galois_A3_vs_S3", "cubic_disc_mod2", "cubic_trace_mod2",
        "tau1_x_mod2", "leg_tau1_x", "leg_tau_quad_disc", "div3_x_mod2", "x_2Q_mod2"
    ]
    for ename in even_x_only_obs:
        max_err = max(r["per_observable"][ename]["parity_corr"] for r in prime_results)
        assert max_err < 1e-12, f"Cift fonksiyon {ename} icin parity corr 0 olmali, max={max_err}"

    # Ayrica tum asal mertebeli E_7(F_p) (p == 1 mod 3) uzerinde kalan kubik C_Q(x) Galois grubu %100 A_3!
    total_a3 = sum(r["cubic_galois_counts"]["A3"] for r in prime_results)
    total_s3 = sum(r["cubic_galois_counts"]["S3"] for r in prime_results)
    assert total_s3 == 0 and total_a3 > 0, f"Beklenen %100 A_3, bulundu A3={total_a3}, S3={total_s3}"

    # JSON'u temiz tutmak icin Sage tiplerini Python temel tiplerine cevir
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

    compact_prime_results = []
    for r in prime_results:
        rc = dict(r)
        rc.pop("per_observable")
        compact_prime_results.append(rc)

    payload = _py_clean({
        "experiment": "exp2_real_division_vs_trick_halving",
        "elapsed_sec": float(round(time.time() - t0, 3)),
        "torsion_controls": controls,
        "structural_theorems_asserted": {
            "even_x_observables_parity_corr_identically_zero": True,
            "even_x_observables_checked_count": len(even_x_only_obs),
            "reason_even_zero": "n tek oldugundan [-k]G = (x, -y) ile k <-> n-k parite tersler; f(x,-y)=f(x,y) olan her fonksiyon icin sum_k f(Q_k)(-1)^k === 0.",
            "halving_cubic_galois_100pct_A3": True,
            "total_A3_points": total_a3,
            "total_S3_points": total_s3,
            "reason_A3": "E_7 (p == 1 mod 3) uzerinde x^3+7 diskriminanti -27*49 = -3*21^2 tam karedir ((-3/p)=+1); dolayisiyla F_p(E[2])/F_p siklik A_3 genislemesidir ve C_Q(x) her noktada %100 A_3 verir.",
        },
        "total_prime_order_e7_in_67_4000": len(all_valid),
        "num_primes_scanned": len(prime_results),
        "num_observables_per_prime": len(obs_names),
        "observable_names": obs_names,
        "scaling_summary": {
            "max_parity_corr_loglog_delta": float(round(delta_max_par, 4)) if delta_max_par is not None else None,
            "max_mod3_corr_loglog_delta": float(round(delta_max_m3, 4)) if delta_max_m3 is not None else None,
            "mean_max_parity_times_sqrt_p": float(round(sum(r["max_parity_times_sqrt_p"] for r in prime_results) / len(prime_results), 4)),
            "mean_max_mod3_times_sqrt_p": float(round(sum(r["max_mod3_times_sqrt_p"] for r in prime_results) / len(prime_results), 4)),
            "p_ge_1000_max_parity_corr": float(round(large_p_overall_max_par, 5)),
            "p_ge_1000_max_parity_accuracy": float(round(large_p_overall_max_acc, 5)),
            "p_ge_2000_max_parity_corr": float(round(max(r["max_parity_corr"] for r in prime_results if r["p"] >= 2000), 5)),
            "p_ge_2000_max_parity_accuracy": float(round(0.5 + 0.5 * max(r["max_parity_corr"] for r in prime_results if r["p"] >= 2000), 5)),
            "deney_h_break_threshold_accuracy": 0.55,
            "deney_h_break_threshold_corr": 0.10,
            "best_persistent_parity_obs": best_persistent_par_obs,
            "best_persistent_parity_mean_scaled": float(round(best_persistent_par_mean_scaled, 4)),
            "kill_switch_exceeded": bool(kill_switch_exceeded),
        },
        "prime_scan_results": compact_prime_results,
        "per_observable_summary": per_obs_summary,
    })

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Exp2] TAMAMLANDI -> {OUT_JSON} ({payload['elapsed_sec']} s)")
    print(f"   -> max_par log-log delta = {delta_max_par:.4f} (Weil beklentisi = 0.5000)")
    print(f"   -> p>=1000 max parity corr = {large_p_overall_max_par:.5f} (acc = {large_p_overall_max_acc:.5f}), kill_switch_exceeded = {kill_switch_exceeded}")


if __name__ == "__main__":
    main()

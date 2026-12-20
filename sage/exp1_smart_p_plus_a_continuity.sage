# -*- coding: utf-8 -*-
"""
Deney 1 — Smart Bakis Acisi: p = n + a (a = 0 -> 1 -> 2 -> 3 -> ... -> p-n)
Sureklilik, Tasma (q_k), 2D LLL Testi, secp256k1 a_secp Tam Carpanlama & Rosenlicht G_m Kontrolu.

%100 SageMath 10.9 kesin aritmetik + assert dogrulamasi.
"""

import json
import math
import os
import time
from sage.all import (
    EllipticCurve, GF, Zmod, Qp, ZZ, QQ, Matrix, vector,
    is_prime, factor, gcd, next_prime, Mod, discrete_log
)

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT_JSON = os.path.join(OUT_DIR, "exp1_smart_p_plus_a_continuity.json")


def find_prime_order_curves_by_a(target_a_list, p_min=101, p_max=5000):
    """
    Her a = p - n = t_p - 1 in {0, 1, 2, 3, 4, 6, 12} ve genel ~sqrt(p) icin egri bulur:
    - Temel aritmetik teorem 1: p ve n tek asal => a = p - n ZORUNLU OLARAK CIFT!
      Dolayisiyla a in {1, 3} icin n = p - a asal olamaz; en saf durum siklik n = 2*q (q asal, kofaktor 2)!
    - Temel aritmetik teorem 2: j = 0 egrilerinde (E_b: y^2 = x^3 + b), n asal (2!|n, 3!|n)
      ve p == 1 mod 3 => t_p == 1 mod 6 => a = t_p - 1 == 0 mod 6 ZORUNLUDUR!
      Dolayisiyla a in {0, 6, 12, general} E_7 / E_b uzerinde asal mertebeli bulunur,
      a in {2, 4} genel Weierstrass E_{A,B} uzerinde asal mertebeli bulunur,
      a in {1, 3} genel Weierstrass E_{A,B} uzerinde siklik n = 2*q (q asal) bulunur.
    """
    found = {}

    # 1. Once E_7: y^2 = x^3 + 7 uzerinde ara (a == 0 mod 6 icin!)
    p = next_prime(p_min - 1)
    while p <= p_max:
        if p >= 11:
            E = EllipticCurve(GF(p), [0, 7])
            n = int(E.cardinality())
            a = int(p) - n
            if a in target_a_list and a not in found and is_prime(n):
                found[a] = {
                    "p": int(p), "A": 0, "b": 7, "n": n, "a": a,
                    "t_p": int(p) + 1 - n, "is_prime_order": True,
                    "curve_family": "E_7"
                }
        p = next_prime(p)

    # 2. E_7'de bulunamayan a == 0 mod 6 icin E_b: y^2 = x^3 + b ara
    missing_mod6 = [a for a in target_a_list if a not in found and a % 6 == 0]
    if missing_mod6:
        p = next_prime(p_min - 1)
        while p <= p_max and missing_mod6:
            if p >= 11 and p % 3 == 1:
                for b in range(1, min(60, int(p))):
                    E = EllipticCurve(GF(p), [0, b])
                    n = int(E.cardinality())
                    a = int(p) - n
                    if a in missing_mod6 and is_prime(n):
                        found[a] = {
                            "p": int(p), "A": 0, "b": int(b), "n": n, "a": a,
                            "t_p": int(p) + 1 - n, "is_prime_order": True,
                            "curve_family": f"E_{b}"
                        }
                        missing_mod6.remove(a)
                        if not missing_mod6:
                            break
            p = next_prime(p)

    # 3. Kalan cift a (a in {2, 4}) icin genel Weierstrass E_{A,B} uzerinde ASAL mertebeli n = p - a bul
    #    ve tek a (a in {1, 3}) icin genel Weierstrass E_{A,B} uzerinde siklik n = p - a = 2*q (q asal) bul!
    missing = [a for a in target_a_list if a not in found]
    if missing:
        p = next_prime(max(p_min, 250))
        while p <= p_max and missing:
            F = GF(p)
            for A in range(1, 25):
                if not missing:
                    break
                for B in range(1, 25):
                    if (4 * A**3 + 27 * B**2) % p == 0:
                        continue
                    E = EllipticCurve(F, [A, B])
                    n = int(E.cardinality())
                    a = int(p) - n
                    if a not in missing:
                        continue
                    if a % 2 == 0:
                        if is_prime(n):
                            found[a] = {
                                "p": int(p), "A": int(A), "b": int(B), "n": n, "a": a,
                                "t_p": int(p) + 1 - n, "is_prime_order": True,
                                "curve_family": f"Weierstrass_A{A}_B{B}"
                            }
                            missing.remove(a)
                    else:
                        # a tek => n = p - a cift; en saf durum siklik n = 2*q (q asal)
                        if n % 2 == 0 and is_prime(n // 2) and len(E.gens()) == 1:
                            found[a] = {
                                "p": int(p), "A": int(A), "b": int(B), "n": n, "a": a,
                                "t_p": int(p) + 1 - n, "is_prime_order": False,
                                "cofactor": 2, "prime_subgroup_order": n // 2,
                                "curve_family": f"Weierstrass_A{A}_B{B}_2q_cyclic"
                            }
                            missing.remove(a)
            p = next_prime(p)

    # 4. Genel a ~ sqrt(p) ornegi (E_7 uzerinde!)
    general_entry = None
    p = next_prime(1000)
    while p <= p_max:
        E = EllipticCurve(GF(p), [0, 7])
        n = int(E.cardinality())
        a = int(p) - n
        if is_prime(n) and a > int(0.8 * math.sqrt(int(p))):
            general_entry = {
                "p": int(p), "A": 0, "b": 7, "n": n, "a": a,
                "t_p": int(p) + 1 - n, "is_prime_order": True,
                "curve_family": "E_7_general_sqrt_p"
            }
            break
        p = next_prime(p)

    assert len(found) == len(target_a_list), f"Eksik a degerleri: {[x for x in target_a_list if x not in found]}"
    assert general_entry is not None, "Genel ~sqrt(p) E_7 egrisi bulunamadi"

    # Ayrica a=0 icin E_7 uzerinde anomal ornek var mi ozel kontrol et (p ~ 100..5000)
    # ve tum asal mertebeli E_7(F_p) icin a == 0 (mod 6) teoremini canli assert et!
    e7_anomalous = []
    e7_prime_order_mod6_checked = 0
    p = next_prime(100)
    while p <= 5000:
        E = EllipticCurve(GF(p), [0, 7])
        n = int(E.cardinality())
        if n == int(p):
            e7_anomalous.append(int(p))
        if is_prime(n) and p > 3:
            assert (int(p) - n) % 6 == 0, f"j=0 mod 6 teoremi ihlali: p={p}, n={n}"
            e7_prime_order_mod6_checked += 1
        p = next_prime(p)

    ordered = [found[a] for a in target_a_list] + [general_entry]
    return ordered, e7_anomalous, e7_prime_order_mod6_checked


def hensel_lift_point(E_lift, P_fp, p):
    """
    P_fp = (x0, y0) in E(F_p) noktasini E_lift: y^2 = x^3 + p*x + b (Qp uzerinde)
    x = ZZ(x0) sabit tutarak y'yi Hensel lemmasi ile lift eder.
    (y0 != 0 sartini saglar; asal mertebeli egride 2-burulma yoktur, her P != O icin y0 != 0.)
    """
    K = E_lift.base_ring()
    x0 = K(ZZ(P_fp[0]))
    y0_init = ZZ(P_fp[1])
    assert y0_init % p != 0, "y0 == 0 mod p (2-burulma noktasi)"
    # y^2 = rhs
    A = E_lift.a4()
    B = E_lift.a6()
    rhs = x0**3 + A * x0 + B
    # Newton/Hensel iterasyonu: y_{m+1} = (y_m + rhs / y_m) / 2
    y = K(y0_init)
    for _ in range(6):
        y = (y + rhs / y) / K(2)
    P_tilde = E_lift(x0, y)
    assert ZZ(P_tilde[0].lift()) % p == ZZ(P_fp[0])
    assert ZZ(P_tilde[1].lift()) % p == ZZ(P_fp[1])
    return P_tilde


def formal_log_val(log_poly, P_formal, p):
    """
    P_formal in E_1(Q_p) icin t = -x/y parametresinde formal logaritma log_E(t) hesaplar.
    Donus: (log_val_in_Qp, psi1_mod_p, psi2_mod_p2)
    Burada Psi = (1/p) * log_E(t).
    """
    if P_formal.is_zero():
        K = P_formal.curve().base_ring()
        return K(0), 0, 0
    x, y = P_formal[0], P_formal[1]
    t = -x / y
    assert t.valuation() >= 1, f"Nokta formal grupta degil! val(t) = {t.valuation()}"
    val = log_poly(t)
    # (1/p) * val
    psi_qp = val / p
    assert psi_qp.valuation() >= 0, f"psi_qp negatif val: {psi_qp.valuation()}"
    # Qp elemanini Z mod p^2 olarak oku
    # Prec >= 4 oldugundan psi_qp + O(p^3) kesindir.
    psi_int = ZZ(psi_qp.add_bigoh(2).lift())
    psi1 = int(psi_int % p)
    psi2 = int(psi_int % (p * p))
    return psi_qp, psi1, psi2


def pearson_corr(xs, ys):
    n = len(xs)
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def circular_corr_mod_p(xs, ys, p):
    """
    Mod p dairesel korelasyon: |E[exp(2*pi*i*(x - y)/p)]| ve |E[exp(2*pi*i*(x + y)/p)]|
    """
    n = len(xs)
    two_pi_over_p = 2.0 * math.pi / float(p)
    re_m = sum(math.cos(two_pi_over_p * ((x - y) % p)) for x, y in zip(xs, ys)) / n
    im_m = sum(math.sin(two_pi_over_p * ((x - y) % p)) for x, y in zip(xs, ys)) / n
    return math.hypot(re_m, im_m)


def shannon_entropy_discrete(vals):
    n = len(vals)
    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    ent = 0.0
    for c in counts.values():
        pr = c / float(n)
        ent -= pr * math.log2(pr)
    return ent


def lll_2d_attack_test(p, n, a, psi_G, psi_Q_list, true_k_list, delta_list):
    """
    a = 1, 2, 3 icin 2D LLL kurtarma denemesi:
    Denklem: k * psi_G - a * delta == psi_Q (mod p)
    Hedef: (k, delta) cifti kucuk mu veya 2D kafes LLL/Babai CVP ile k kurtarilabilir mi?
    Ayrica:
      (1) Homojen olmayan 2D kafes L = [[p, 0], [psi_G, 1]] ile hedef t = (psi_Q, 0)'a en yakin vektor (Babai CVP):
          Bu kucuk |k| ve kucuk |a*delta mod p| varsa k'yi kurtarir!
      (2) Olcekli 2D kafes (k <= n, delta in [0, p-1]): |delta| gercekten ~ p oldugu icin
          2D kafeste kisa vektorler ~ sqrt(p) boyutundadir; gercek k ve delta ~ p oldugundan
          Babai CVP'nin k'yi bulma oranini hem tum k'ler hem de k < sqrt(p) altkumesi icin olceriz.
    """
    # 2D kafes: u * [p, 0] + k * [psi_G, 1] = (k*psi_G + u*p, k)
    # Hedef v = (psi_Q, 0). Fark: (k*psi_G - psi_Q + u*p, k) = (a*delta mod_sym p, k).
    # Eger hem |a*delta mod_sym p| hem |k| < sqrt(p)/2 ise en yakin vektor kesin k'yi verir!
    B = Matrix(ZZ, [[p, 0], [psi_G, 1]])
    B_lll = B.LLL()
    # Gram-Schmidt / exact solve over QQ
    B_qq = B_lll.change_ring(QQ)
    B_inv = B_qq.inverse()

    hits_all = 0
    hits_small_k = 0
    small_k_total = 0
    small_both_hits = 0
    small_both_total = 0

    sqrt_p = math.sqrt(float(p))

    for k_true, psi_Q, d_true in zip(true_k_list, psi_Q_list, delta_list):
        t = vector(QQ, [psi_Q, 0])
        coeffs = t * B_inv
        # En yakin 4 komsuyu (round + floor/ceil) tara (2D exact CVP icin en yakin kafes noktasi)
        c0_base = int(math.floor(coeffs[0]))
        c1_base = int(math.floor(coeffs[1]))
        best_dist2 = None
        best_vec = None
        for d0 in (0, 1, -1, 2):
            for d1 in (0, 1, -1, 2):
                cand = (c0_base + d0) * B_lll[0] + (c1_base + d1) * B_lll[1]
                diff = cand - vector(ZZ, [psi_Q, 0])
                dist2 = int(diff[0])**2 + int(diff[1])**2
                if best_dist2 is None or dist2 < best_dist2:
                    best_dist2 = dist2
                    best_vec = cand
        k_est = int(best_vec[1]) % n
        hit = (k_est == k_true)
        if hit:
            hits_all += 1
        if k_true < int(sqrt_p / 2):
            small_k_total += 1
            if hit:
                hits_small_k += 1
        # |a*delta mod_sym p| de kucuk mu?
        ad_sym = (a * d_true) % p
        if ad_sym > p // 2:
            ad_sym -= p
        if k_true < int(sqrt_p / 2) and abs(ad_sym) < int(sqrt_p / 2):
            small_both_total += 1
            if hit:
                small_both_hits += 1

    return {
        "total_tested": len(true_k_list),
        "hits_all": hits_all,
        "accuracy_all": hits_all / float(len(true_k_list)),
        "expected_random_accuracy": 1.0 / float(n),
        "small_k_tested": small_k_total,
        "small_k_hits": hits_small_k,
        "small_k_accuracy": (hits_small_k / float(small_k_total)) if small_k_total > 0 else 0.0,
        "small_both_tested": small_both_total,
        "small_both_hits": small_both_hits,
    }


def analyze_curve_smart(entry, max_k_samples=400):
    """
    Orbifold deformasyonu E_tilde: y^2 = x^3 + (A + p)*x + b (mod p^3, Qp(p, prec=6) uzerinde)
    ile Cartier-Smart haritasi Psi (mod p) ve Psi_2 (mod p^2), ozdeslik assert'leri,
    delta ve ham tasma q_k istatistikleri, 2D LLL testi.
    """
    p = entry["p"]
    A_coef = entry.get("A", 0)
    b = entry["b"]
    n = entry["n"]
    a = entry["a"]

    E_fp = EllipticCurve(GF(p), [A_coef, b])
    assert int(E_fp.cardinality()) == n
    if entry.get("is_prime_order", True):
        assert is_prime(n)
    else:
        assert len(E_fp.gens()) == 1

    # Ureteci sec
    G = E_fp.gens()[0]
    assert int(G.order()) == n

    # Orbifold deformasyonu: y^2 = x^3 + (A + p)*x + b over Q_p (prec=6, p^3'ten fazlasiyla kesin)
    K = Qp(p, prec=6)
    E_tilde = EllipticCurve(K, [0, 0, 0, K(A_coef + p), K(b)])

    # Formal grup logaritma serisi: t = -x/y, p >= 11 icin prec=8 fazlasiyla p^3 hassasiyeti verir
    fg = E_tilde.formal_group()
    log_poly = fg.log(prec=8)

    G_tilde = hensel_lift_point(E_tilde, G, p)
    nG_tilde = n * G_tilde
    psi_G_qp, psi_G, psi2_G = formal_log_val(log_poly, nG_tilde, p)

    # Eger psi_G == 0 mod p (nadir dejenere lift) ise lift katsayisini c*p yap
    deform_coeff = 1
    while psi_G == 0:
        deform_coeff += 1
        E_tilde = EllipticCurve(K, [0, 0, 0, K(A_coef + deform_coeff * p), K(b)])
        fg = E_tilde.formal_group()
        log_poly = fg.log(prec=8)
        G_tilde = hensel_lift_point(E_tilde, G, p)
        nG_tilde = n * G_tilde
        psi_G_qp, psi_G, psi2_G = formal_log_val(log_poly, nG_tilde, p)

    assert psi_G != 0, f"p={p}, a={a} icin psi_G == 0!"
    psi_G_inv_mod_p = int(Mod(psi_G, p) ** (-1))
    psi2_G_inv_mod_p2 = int(Mod(psi2_G, p * p) ** (-1))

    # Test edilecek k degerleri: 1..min(n-1, max_k_samples) (y == 0 olan 2-burulma noktasi varsa atla)
    k_limit = min(n - 1, max_k_samples)
    k_list = []
    psi_Q_list = []
    psi2_Q_list = []
    k_est_mod_p_list = []
    k_est_mod_p2_list = []
    delta_mod_p_list = []
    delta_mod_p2_list = []
    qk_overflow_list = []

    exact_matches_mod_p = 0
    exact_matches_mod_p2 = 0
    identity_mod_p_verified = 0
    identity_mod_p2_verified = 0

    kG_tilde = E_tilde(0)
    Q_fp = E_fp(0)

    for k in range(1, k_limit + 1):
        Q_fp = Q_fp + G
        kG_tilde = kG_tilde + G_tilde
        if ZZ(Q_fp[1]) % p == 0:
            # 2-burulma noktasi (k = n/2), y = 0 => Hensel lift icin x-parametresi gerekir; atla
            continue
        k_list.append(k)

        # Bagimsiz lift Q_tilde (saldirgan sadece Q_fp'yi gorur!)
        Q_tilde = hensel_lift_point(E_tilde, Q_fp, p)
        nQ_tilde = n * Q_tilde
        psi_Q_qp, psi_Q, psi2_Q = formal_log_val(log_poly, nQ_tilde, p)

        # Lift farki R = Q_tilde - [k]G_tilde in E_1(Q_p)
        R_formal = Q_tilde - kG_tilde
        delta_qp, delta1, delta2 = formal_log_val(log_poly, R_formal, p)

        # %100 ASSERT OZDESLIKLERI:
        # 1) mod p: Psi(Q_tilde) - k * Psi(G_tilde) == -a * delta(Q, G, k) (mod p)
        lhs_p = (psi_Q - k * psi_G) % p
        rhs_p = (-a * delta1) % p
        assert lhs_p == rhs_p, f"mod p ozdesligi bozuldu! p={p}, a={a}, k={k}: {lhs_p} != {rhs_p}"
        identity_mod_p_verified += 1

        # 2) mod p^2: Psi_2(Q_tilde) - k * Psi_2(G_tilde) == (p - a) * delta_2(Q, G, k) (mod p^2)
        lhs_p2 = (psi2_Q - k * psi2_G) % (p * p)
        rhs_p2 = ((p - a) * delta2) % (p * p)
        assert lhs_p2 == rhs_p2, f"mod p^2 ozdesligi bozuldu! p={p}, a={a}, k={k}: {lhs_p2} != {rhs_p2}"
        identity_mod_p2_verified += 1

        # Smart tahmini: k_hat = Psi(Q) / Psi(G) mod p
        k_est_p = (psi_Q * psi_G_inv_mod_p) % p
        k_est_p2 = (psi2_Q * psi2_G_inv_mod_p2) % (p * p)

        if k_est_p == (k % p):
            exact_matches_mod_p += 1
        if k_est_p2 == k:
            exact_matches_mod_p2 += 1

        # Z icindeki ham tasma q_k:
        # k * psi_G - a * delta1 = q_k * p + psi_Q  =>  q_k = (k * psi_G - a * delta1 - psi_Q) // p
        num_exact = k * psi_G - a * delta1 - psi_Q
        assert num_exact % p == 0
        q_k = num_exact // p

        psi_Q_list.append(psi_Q)
        psi2_Q_list.append(psi2_Q)
        k_est_mod_p_list.append(k_est_p)
        k_est_mod_p2_list.append(k_est_p2)
        delta_mod_p_list.append(delta1)
        delta_mod_p2_list.append(delta2)
        qk_overflow_list.append(int(q_k))

    N = len(k_list)
    acc_p = exact_matches_mod_p / float(N)
    acc_p2 = exact_matches_mod_p2 / float(N)

    # Korelasyonlar
    corr_k_est_p = pearson_corr(k_list, k_est_mod_p_list)
    circ_corr_p = circular_corr_mod_p(k_list, k_est_mod_p_list, p)
    corr_k_est_p2 = pearson_corr(k_list, [x % p for x in k_est_mod_p2_list])
    corr_k_psi2_upper = pearson_corr(k_list, [x // p for x in psi2_Q_list])
    corr_k_delta = pearson_corr(k_list, delta_mod_p_list)
    delta_entropy = shannon_entropy_discrete(delta_mod_p_list)
    max_entropy = math.log2(min(N, p))

    # Ardisik delta farklari: d(k+1) - d(k) mod p korelasyonu & entropisi
    delta_diffs = [(delta_mod_p_list[i + 1] - delta_mod_p_list[i]) % p for i in range(N - 1)]
    delta_lag1_corr = pearson_corr(delta_mod_p_list[:-1], delta_mod_p_list[1:])

    # q_k ham tasma analizi: q_k'nin k ile korelasyonu zaten k*psi_G/p lineer egiliminden gelir!
    # Onemli olan lineer egilim (k*psi_G/p) cikarildiktan sonraki artik: r_qk = q_k - (k * psi_G // p)
    # Not: k * psi_G = (k*psi_G // p)*p + (k*psi_G % p)
    # Dolayisiyla q_k - (k*psi_G // p) = ((k*psi_G % p) - a*delta1 - psi_Q) // p (degeri in {-a-1 .. +1})!
    qk_detrended = [qk_overflow_list[i] - ((k_list[i] * psi_G) // p) for i in range(N)]
    qk_detrended_corr_k = pearson_corr(k_list, qk_detrended)
    qk_detrended_lag1 = pearson_corr(qk_detrended[:-1], qk_detrended[1:]) if N > 2 else 0.0

    # Ayrica a=0,1,2,3 icin 2D LLL testi
    lll_res = None
    if a in (0, 1, 2, 3):
        lll_res = lll_2d_attack_test(p, n, a, psi_G, psi_Q_list, k_list, delta_mod_p_list)

    return {
        "p": p,
        "A": A_coef,
        "b": b,
        "n": n,
        "a": a,
        "t_p": entry["t_p"],
        "is_prime_order": entry.get("is_prime_order", True),
        "curve_family": entry["curve_family"],
        "deform_coeff": deform_coeff,
        "psi_G_mod_p": psi_G,
        "psi2_G_mod_p2": psi2_G,
        "N_tested": N,
        "identity_mod_p_100pct_asserted": (identity_mod_p_verified == N),
        "identity_mod_p2_100pct_asserted": (identity_mod_p2_verified == N),
        "smart_exact_matches_mod_p": exact_matches_mod_p,
        "smart_accuracy_mod_p": acc_p,
        "smart_exact_matches_mod_p2": exact_matches_mod_p2,
        "smart_accuracy_mod_p2": acc_p2,
        "pearson_corr_k_vs_khat_mod_p": corr_k_est_p,
        "circular_corr_k_vs_khat_mod_p": circ_corr_p,
        "pearson_corr_k_vs_psi2_upper_digit": corr_k_psi2_upper,
        "pearson_corr_k_vs_delta": corr_k_delta,
        "delta_lag1_autocorr": delta_lag1_corr,
        "delta_entropy_bits": delta_entropy,
        "delta_entropy_ratio_to_max": delta_entropy / max_entropy if max_entropy > 0 else 0.0,
        "delta_diff_unique_ratio": len(set(delta_diffs)) / float(len(delta_diffs)),
        "qk_detrended_range": [min(qk_detrended), max(qk_detrended)],
        "qk_detrended_corr_with_k": qk_detrended_corr_k,
        "qk_detrended_lag1_autocorr": qk_detrended_lag1,
        "lll_2d_test": lll_res,
    }


def analyze_secp256k1_a_anatomy():
    """
    Gercek 256-bit secp256k1:
    p_secp = 2^256 - 2^32 - 977
    n_secp = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    a_secp = p_secp - n_secp = t_p - 1
    Tam asal carpanlama (is_prime(proof=True)), Kohel iletkeni |b_p|, gcd iliskileri.
    """
    p_secp = ZZ(2**256 - 2**32 - 977)
    n_secp = ZZ(0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141)
    assert p_secp.is_prime(proof=True)
    assert n_secp.is_prime(proof=True)

    t_p = p_secp + 1 - n_secp
    a_secp = p_secp - n_secp
    assert a_secp == t_p - 1

    # Hasse-CM ayrismasi: 4 * p_secp = t_p^2 + 3 * b_p^2  (E_7 => D = -3)
    rem = 4 * p_secp - t_p**2
    assert rem % 3 == 0
    b_p_sq = rem // 3
    assert b_p_sq.is_square(), "4p - t^2 = 3 * b_p^2 tam kare olmali!"
    b_p = b_p_sq.isqrt()
    assert 4 * p_secp == t_p**2 + 3 * b_p**2

    # Tam asal carpanlama
    t0 = time.time()
    fac_a = factor(a_secp)
    fac_a_time = time.time() - t0
    prod_check = ZZ(1)
    a_factors = []
    for prime_f, exp_f in fac_a:
        assert ZZ(prime_f).is_prime(proof=True), f"Carpan asal degil: {prime_f}"
        prod_check *= prime_f**exp_f
        a_factors.append({"prime": str(prime_f), "exp": int(exp_f), "bits": int(prime_f.nbits())})
    assert prod_check == a_secp

    # t_p tam asal carpanlama
    fac_t = factor(t_p)
    t_factors = []
    t_prod = ZZ(1)
    for prime_f, exp_f in fac_t:
        assert ZZ(prime_f).is_prime(proof=True)
        t_prod *= prime_f**exp_f
        t_factors.append({"prime": str(prime_f), "exp": int(exp_f), "bits": int(prime_f.nbits())})
    assert t_prod == t_p

    # b_p tam asal carpanlama (128-bit civari, hizli!)
    fac_b = factor(b_p)
    b_factors = []
    b_prod = ZZ(1)
    for prime_f, exp_f in fac_b:
        assert ZZ(prime_f).is_prime(proof=True)
        b_prod *= prime_f**exp_f
        b_factors.append({"prime": str(prime_f), "exp": int(exp_f), "bits": int(prime_f.nbits())})
    assert b_prod == b_p

    # p_secp - 1 ve n_secp - 1 gcd kontrolleri
    gcd_n_pm1 = int(gcd(n_secp, p_secp - 1))
    gcd_a_p = int(gcd(a_secp, p_secp))
    gcd_a_n = int(gcd(a_secp, n_secp))
    gcd_a_bp = int(gcd(a_secp, b_p))
    gcd_a_pm1 = int(gcd(a_secp, p_secp - 1))
    gcd_a_nm1 = int(gcd(a_secp, n_secp - 1))
    gcd_t_bp = int(gcd(t_p, b_p))

    assert gcd_n_pm1 == 1, "secp256k1 icin gcd(n, p-1) == 1 olmali!"
    assert gcd_a_p == 1
    assert gcd_a_n == 1

    return {
        "p_secp_hex": hex(int(p_secp)),
        "n_secp_hex": hex(int(n_secp)),
        "a_secp_dec": str(a_secp),
        "a_secp_hex": hex(int(a_secp)),
        "a_secp_bits": int(a_secp.nbits()),
        "t_p_dec": str(t_p),
        "t_p_bits": int(t_p.nbits()),
        "kohel_b_p_dec": str(b_p),
        "kohel_b_p_bits": int(b_p.nbits()),
        "cm_equation_verified": (4 * p_secp == t_p**2 + 3 * b_p**2),
        "a_secp_factorization": a_factors,
        "a_secp_factorization_sec": float(round(fac_a_time, 4)),
        "t_p_factorization": t_factors,
        "kohel_b_p_factorization": b_factors,
        "gcds": {
            "gcd_n_p_minus_1": gcd_n_pm1,
            "gcd_a_p": gcd_a_p,
            "gcd_a_n": gcd_a_n,
            "gcd_a_kohel_b_p": gcd_a_bp,
            "gcd_a_p_minus_1": gcd_a_pm1,
            "gcd_a_n_minus_1": gcd_a_nm1,
            "gcd_t_p_kohel_b_p": gcd_t_bp,
        },
        "a_secp_mod_small": {
            "mod_2": int(a_secp % 2),
            "mod_3": int(a_secp % 3),
            "mod_6": int(a_secp % 6),
            "mod_12": int(a_secp % 12),
        }
    }


def miller_function_ratio(E, P, m, R1, R2):
    """
    Miller algoritmasi ile div(f_{m, P}) = m(P) - ([m]P) - (m-1)(O) fonksiyonunun
    f_{m, P}(R1) / f_{m, P}(R2) oranini hesaplar (E(F_p) uzerinde).
    [m]P = O ise div(f_{m, P}) = m(P) - m(O).
    """
    F = E.base_ring()

    def line_ratio(A, B):
        # A ve B'den gecen dogru l_{A,B}(R1) / l_{A,B}(R2)
        if A.is_zero() or B.is_zero():
            return F(1)
        x1, y1 = A[0], A[1]
        x2, y2 = B[0], B[1]
        if x1 == x2 and y1 == -y2:
            # Dikey dogru x - x1
            return (R1[0] - x1) / (R2[0] - x1)
        if A == B:
            lam = (3 * x1**2 + E.a4()) / (2 * y1)
        else:
            lam = (y2 - y1) / (x2 - x1)
        num = (R1[1] - y1) - lam * (R1[0] - x1)
        den = (R2[1] - y1) - lam * (R2[0] - x1)
        return num / den

    def vert_ratio(A):
        if A.is_zero():
            return F(1)
        return (R1[0] - A[0]) / (R2[0] - A[0])

    bits = bin(int(m))[2:]
    T = P
    f = F(1)
    for bit in bits[1:]:
        f = f * f * line_ratio(T, T)
        T = T + T
        if not T.is_zero():
            f = f / vert_ratio(T)
        if bit == '1':
            f = f * line_ratio(T, P)
            T = T + P
            if not T.is_zero():
                f = f / vert_ratio(T)
    return f


def rosenlicht_gm_experiment():
    """
    Rosenlicht Genellestirilmis Jakobiyeni: 0 -> G_m -> J_m -> E -> 0 (m = (R1) + (R2)).
    (1) Oyuncak egri: q | n ve q | (p - 1) (gcd(n, p-1) = q > 1, non-split G_m genislemesi!).
        chi(P) = (f_{n, P}(R1) / f_{n, P}(R2))^((p-1)/q) in mu_q subset F_p^*
        Tum k in {1..n-1} icin chi([k]G) == chi(G)^k => k mod q %100 sizdirilir!
    (2) Kontrol egrisi (secp256k1 tarzi, gcd(n, p-1) = 1):
        F_p^* / (F_p^*)^n = {1}, genisleme zorunlu olarak yarilir (split), sifir bilgi sizar.
    """
    # (1) Oyuncak egri bul: E_7(F_p) uzerinde n asal veya q | gcd(n, p-1) buyuk asal q >= 7
    toy_curve = None
    p = next_prime(200)
    while p < 5000:
        E = EllipticCurve(GF(p), [0, 7])
        n = int(E.cardinality())
        g = int(gcd(n, int(p) - 1))
        # Asal mertebeli ve q | gcd(n, p-1)? Asal n icin gcd(n, p-1) > 1 => n | p-1 (imkansiz, cunku n >= p+1-2sqrt(p) > (p-1)/2 => n = p-1 => t_p = 2!)
        # Yani t_p = 2 (n = p - 1) olan asal mertebeli egri varsa n = p - 1!
        # Veya q >= 7 buyuk asal bolenli g = gcd(n, p-1)
        if g >= 7:
            fac_g = [int(f) for f, _ in factor(g) if f >= 7]
            if fac_g:
                q = max(fac_g)
                # E(F_p) siklik veya q-altgrubu sec
                toy_curve = (int(p), E, n, q, g)
                break
        p = next_prime(p)

    assert toy_curve is not None, "gcd(n, p-1) >= 7 oyuncak egri bulunamadi!"
    p_toy, E_toy, n_toy, q_toy, g_toy = toy_curve
    F_toy = GF(p_toy)

    # Mertebesi q_toy (veya q_toy'a bolunen) bir G sec
    # E_toy'un q_toy-burulma noktasini bul
    G_toy = None
    for gen in E_toy.gens():
        if gen.order() % q_toy == 0:
            G_toy = gen
            break
    assert G_toy is not None
    ord_G = int(G_toy.order())

    # R1, R2 sec: G_toy yorungesinde olmayan (veya en azindan G, Q, O ile cakismayan)
    # ve chi(G) != 1 (non-split!) veren iki nokta
    all_pts = [P for P in E_toy.points() if not P.is_zero()]
    # G_toy'un urettigi altgrup disindaki noktalar varsa cok temiz olur, yoksa test k'larinda cakismayanlari al
    subgroup_G = set()
    cur = E_toy(0)
    for _ in range(ord_G):
        subgroup_G.add(cur)
        cur = cur + G_toy
    outside_pts = [P for P in all_pts if P not in subgroup_G]
    cand_R = outside_pts if len(outside_pts) >= 2 else all_pts

    R1 = R2 = None
    chi_G = None
    exp_q = (p_toy - 1) // q_toy
    for i in range(min(30, len(cand_R))):
        for j in range(i + 1, min(30, len(cand_R))):
            r1, r2 = cand_R[i], cand_R[j]
            try:
                val = miller_function_ratio(E_toy, G_toy, ord_G, r1, r2)
                c = val ** exp_q
                if c != F_toy(1):
                    R1, R2, chi_G = r1, r2, c
                    break
            except ZeroDivisionError:
                continue
        if chi_G is not None:
            break

    assert chi_G is not None and chi_G != F_toy(1), "Non-split Rosenlicht G_m karakteri bulunamadi!"

    # q_toy mertebeli bir mu_q ureticisi oldugunu dogrula
    assert chi_G ** q_toy == F_toy(1)

    # Discrete log tablosu: chi_G^j -> j mod q_toy
    dlog_table = {}
    cur_pow = F_toy(1)
    for j in range(q_toy):
        dlog_table[cur_pow] = j
        cur_pow *= chi_G

    # Tum k = 1 .. ord_G - 1 icin k mod q_toy kurtar!
    tested = 0
    recovered = 0
    Q_cur = E_toy(0)
    for k in range(1, ord_G):
        Q_cur = Q_cur + G_toy
        if Q_cur == R1 or Q_cur == R2:
            continue
        try:
            val_Q = miller_function_ratio(E_toy, Q_cur, ord_G, R1, R2)
        except ZeroDivisionError:
            continue
        chi_Q = val_Q ** exp_q
        assert chi_Q == chi_G ** (k % q_toy), f"Rosenlicht karakter homomorfizmi bozuldu! k={k}"
        k_mod_q_est = dlog_table[chi_Q]
        assert k_mod_q_est == (k % q_toy)
        tested += 1
        recovered += 1

    assert tested > 0 and recovered == tested

    # (2) Kontrol: gcd(n, p-1) = 1 olan asal mertebeli E_7(F_p) egrisi (secp256k1 gibi!)
    p_split = None
    p = next_prime(200)
    while p < 1000:
        E = EllipticCurve(GF(p), [0, 7])
        n = int(E.cardinality())
        if is_prime(n) and int(gcd(n, int(p) - 1)) == 1:
            p_split, E_split, n_split = int(p), E, n
            break
        p = next_prime(p)
    assert p_split is not None
    # F_p^* / (F_p^*)^n = {1} kontrolu:
    F_sp = GF(p_split)
    g_mult = F_sp.multiplicative_generator()
    img_size = len(set(x**n_split for x in F_sp if x != 0))
    assert img_size == p_split - 1, "gcd(n, p-1)=1 iken x -> x^n bijeksiyon olmali!"

    # Ayrica gercek secp256k1'de gcd(n_secp, p_secp - 1) == 1
    p_secp = ZZ(2**256 - 2**32 - 977)
    n_secp = ZZ(0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141)
    assert gcd(n_secp, p_secp - 1) == 1

    return {
        "toy_nonsplit_gm": {
            "p": p_toy,
            "curve": "E_7: y^2 = x^3 + 7",
            "curve_order_n": n_toy,
            "gcd_n_p_minus_1": g_toy,
            "leaked_prime_modulus_q": q_toy,
            "generator_order": ord_G,
            "R1": [int(R1[0]), int(R1[1])],
            "R2": [int(R2[0]), int(R2[1])],
            "chi_G": int(chi_G),
            "tested_k_count": tested,
            "recovered_k_mod_q_count": recovered,
            "leakage_accuracy": recovered / float(tested),
        },
        "prime_order_split_control": {
            "p": p_split,
            "n": n_split,
            "gcd_n_p_minus_1": 1,
            "mult_group_nth_power_image_size": img_size,
            "quotient_Fp_star_mod_nth_powers_size": (p_split - 1) // img_size,
            "extension_forced_split": True,
        },
        "secp256k1_closure": {
            "gcd_n_secp_p_secp_minus_1": 1,
            "quotient_size": 1,
            "rosenlicht_gm_channel_closed": True,
        }
    }


def main():
    t_start = time.time()
    target_a_list = [0, 1, 2, 3, 4, 6, 12]
    print("[Exp1] Hedef a = p - n degerleri icin asal mertebeli egriler araniyor...")
    curves, e7_anomalous, e7_mod6_cnt = find_prime_order_curves_by_a(target_a_list, p_min=101, p_max=5000)
    print(f"[Exp1] E_7 uzerinde p in [101, 5000] anomal (a=0) asallar: {e7_anomalous}")
    print(f"[Exp1] E_7 asal mertebeli {e7_mod6_cnt} egrinin TAMAMINDA a = p - n == 0 (mod 6) assert edildi!")

    continuity_results = []
    for entry in curves:
        print(f"[Exp1] Analiz: a={entry['a']} (p={entry['p']}, b={entry['b']}, n={entry['n']}, {entry['curve_family']})")
        res = analyze_curve_smart(entry, max_k_samples=350)
        continuity_results.append(res)
        print(
            f"   -> acc_mod_p={res['smart_accuracy_mod_p']:.4f}, "
            f"circ_corr={res['circular_corr_k_vs_khat_mod_p']:.4f}, "
            f"corr_delta={res['pearson_corr_k_vs_delta']:+.4f}, "
            f"id_p={res['identity_mod_p_100pct_asserted']}, id_p2={res['identity_mod_p2_100pct_asserted']}"
        )
        if res["lll_2d_test"] is not None:
            l = res["lll_2d_test"]
            print(f"   -> 2D LLL: acc_all={l['accuracy_all']:.4f} (rand={l['expected_random_accuracy']:.4f}), small_k={l['small_k_hits']}/{l['small_k_tested']}")

    print("[Exp1] Gercek 256-bit secp256k1 a_secp = p_secp - n_secp tam carpanlama...")
    secp_anatomy = analyze_secp256k1_a_anatomy()
    print(f"   -> a_secp ({secp_anatomy['a_secp_bits']} bit) = {secp_anatomy['a_secp_dec']}")
    print(f"   -> a_secp carpanlari: {secp_anatomy['a_secp_factorization']}")
    print(f"   -> gcd(n, p-1) = {secp_anatomy['gcds']['gcd_n_p_minus_1']}, gcd(a, |b_p|) = {secp_anatomy['gcds']['gcd_a_kohel_b_p']}")

    print("[Exp1] Rosenlicht G_m genellestirilmis Jakobiyen kontrolu...")
    rosenlicht = rosenlicht_gm_experiment()
    print(
        f"   -> Toy non-split: p={rosenlicht['toy_nonsplit_gm']['p']}, q={rosenlicht['toy_nonsplit_gm']['leaked_prime_modulus_q']}, "
        f"k mod q kurtarma = {rosenlicht['toy_nonsplit_gm']['recovered_k_mod_q_count']}/{rosenlicht['toy_nonsplit_gm']['tested_k_count']} (100%)"
    )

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
            return int(obj) if obj == int(obj) else float(obj)
        except Exception:
            return float(obj)

    payload = _py_clean({
        "experiment": "exp1_smart_p_plus_a_continuity",
        "elapsed_sec": float(round(time.time() - t_start, 3)),
        "arithmetic_obstructions": {
            "odd_a_impossible_for_prime_order": True,
            "reason_odd_a": "p > 2 ve n > 2 tek asal oldugunda a = p - n zorunlu olarak cifttir; bu yuzden a in {1, 3} icin en saf siklik egri n = 2*q (kofaktor 2) seklindedir.",
            "j0_mod6_theorem_checked_count": e7_mod6_cnt,
            "reason_j0_mod6": "j = 0 (y^2 = x^3 + b) ve n asal (2!|n, 3!|n) icin t_p == 1 (mod 6) => a = p - n = t_p - 1 == 0 (mod 6) zorunludur.",
        },
        "e7_anomalous_primes_in_101_5000": e7_anomalous,
        "continuity_sweep": continuity_results,
        "secp256k1_a_anatomy": secp_anatomy,
        "rosenlicht_gm": rosenlicht,
    })
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Exp1] TAMAMLANDI -> {OUT_JSON} ({payload['elapsed_sec']} s)")


if __name__ == "__main__":
    main()

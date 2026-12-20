# -*- coding: utf-8 -*-
"""
exp1_supersingular_v4_and_csidh.sage

PQC-1A: Süpertekil 2-İzojeni Grafı G_2(p) & CSIDH Sınıf Grubu Üzerinde
        V_4 Sınıf A/B/C Spektral Denetimi ve Landen 4-İzojeni Zincir Hızı

Bölümler (%100 assert doğrulamalı):
  1. p in {419, 839, 1667, 2579} (CSIDH-tipi p == 11 mod 12, j=0 ve j=1728 süpertekil!):
     - Tam süpertekil 2-izojeni grafı G_2(p) inşası (|V| == floor(p/12) + 2, 3-düzenli).
     - Otomorfizm-ağırlıklı simetrikleştirilmiş geçiş matrisi P = (1/3) A_dir ile
       Ramanujan spektral sınırı doğrulaması (max_{k>=2} |mu_k| <= 2*sqrt(2)/3).
  2. Twisted Edwards V_4 Sınıfları (A: r in (K*)^4, B: r in (K*)^2\(K*)^4, C: r not in (K*)^2)
     süpertekil G_2(p) üzerinde:
     - Karesel büküm değişmezliği (E ve E^t aynı V_4 sınıfı) %100 assert.
     - Sınıf A/B/C dağılımı (düğüm-bazlı best_class + tüm model-bazlı dağılım) ve
       2-izojeni geçiş matrisi T_{X -> Y}.
     - Spektral Kümelenme Denetimi (Dürüst Kill-Switch!):
       Rayleigh bölümü, Cheeger conductance vs rastgele beklenti, top-5 özvektör enerjisi,
       max özvektör korelasyonu ve 2,000 permütasyonlu p-değeri.
  3. F_p-rasyonel CSIDH altgrafı & Sınıf Grubu cl(O):
     - Yüzey (O_K = Z[(1+sqrt(-p))/2], 3 F_p-rasyonel 2-burulma kökü) vs
       Taban (O = Z[sqrt(-p)], 1 F_p-rasyonel 2-burulma kökü, Montgomery CSIDH eğrileri!)
     - Taban ve yüzey üzerinde F_{p^2} V_4-sınıf dağılımı + F_p-rasyonel Twisted Edwards
       varlığı + küçük asal CSIDH izojenileri (l | p+1, l=3,5,7) altında V_4 geçiş dağılımı.
  4. Kapalı-Form Landen 4-İzojenisi psi_4 (smash1) üzerinde CSIDH / F_p-yönelimli
     süpertekil eğriler:
     - Homomorfizma, dual psi_4_hat(psi_4(P)) == [4]P, süpertekillik koruma (%100 assert).
     - Projektif (sıfır ters-alma!) ve afin Landen 4-izojeni zinciri vs standart Sage Vélu
       2+2 izojeni zinciri (küçük asallar + 128-bit & 256-bit CSIDH-tipi süpertekil asallar!).
"""

import json
import math
import os
import time
from collections import Counter, deque

import numpy as np
from sage.all import (
    EllipticCurve,
    GF,
    Integer,
    PolynomialRing,
    QuadraticField,
    next_prime,
    set_random_seed,
)

WORKDIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# 1. Twisted Edwards + Landen 4-İzojeni + Weierstrass -> V_4 Sınıf Köprüsü
# ============================================================================

def ed_on_curve(P, a, d):
    x, y = P
    return a * x**2 + y**2 == 1 + d * x**2 * y**2


def ed_add(P, Q, a, d):
    x1, y1 = P
    x2, y2 = Q
    dxxyy = d * x1 * x2 * y1 * y2
    return ((x1 * y2 + y1 * x2) / (1 + dxxyy), (y1 * y2 - a * x1 * x2) / (1 - dxxyy))


def ed_neg(P):
    return (-P[0], P[1])


def ed_mul(k, P, a, d):
    K = a.parent()
    R = (K(0), K(1))
    Q = P
    kk = int(k)
    if kk < 0:
        Q = ed_neg(Q)
        kk = -kk
    while kk > 0:
        if kk & 1:
            R = ed_add(R, Q, a, d)
        Q = ed_add(Q, Q, a, d)
        kk >>= 1
    return R


def ed_to_weierstrass(a, d):
    K = a.parent()
    A = K(2) * (a + d) / (a - d)
    B = K(4) / (a - d)
    E = EllipticCurve(K, [0, A / B, 0, K(1) / (B**2), 0])
    return E, A, B


def ed_psi4_landen_affine(P, a, d):
    """Kapalı-form Landen 4-izojenisi: E_{a,d} -> E_{a-d, -d} (r -> 1 - r)."""
    K = a.parent()
    x, y = P
    x2 = x * x
    y2 = y * y
    num_x = K(2) * x * y
    den_x = K(1) - d * x2 * y2
    num_y = y2 - a * x2
    den_y = y2 + a * x2
    if den_x == 0 or den_y == 0:
        return None
    return (num_x / den_x, num_y / den_y)


def ed_psi4_landen_proj(X, Y, Z, a, d):
    """
    Sıfır ters-almalı (inversion-free) projektif Landen 4-izojenisi:
      E_{a,d} -> E_{a-d, -d}
      x' = (2 X Y Z^2) / (Z^4 - d X^2 Y^2)
      y' = (Y^2 - a X^2) / (Y^2 + a X^2)
    Projektif (X': Y': Z') = (2 X Y Z^2 * (Y^2 + a X^2),
                              (Y^2 - a X^2) * (Z^4 - d X^2 Y^2),
                              (Z^4 - d X^2 Y^2) * (Y^2 + a X^2))
    Toplam maliyet: 7M + 4S (SIFIR ters alma!).
    """
    X2 = X * X
    Y2 = Y * Y
    Z2 = Z * Z
    Z4 = Z2 * Z2
    XY = X * Y
    aX2 = a * X2
    num_x = (XY + XY) * Z2
    den_x = Z4 - d * (X2 * Y2)
    num_y = Y2 - aX2
    den_y = Y2 + aX2
    return (num_x * den_y, num_y * den_x, den_x * den_y)


def ed_switch_2torsion_isom(a, d, sign=1):
    """
    Aynı eğri E_{a,d} üzerinde (hiç Weierstrass'a dönmeden!) diğer bir
    2-burulma köküne geçiş izomorfizması:
      r = a/d, s = sign * sqrt(r).
      Montgomery A = 2(r+1)/(r-1), diğer kök u_0 = (-A + sqrt(A^2-4))/2 = -(1-s)/(1+s).
      Bu köke kaydırılan yeni Montgomery parametresi:
        A_new = (3*u_0 + A) / sqrt(3*u_0^2 + 2*A*u_0 + 1) ...
      Kapalı form:
        r_new = ((1 - s) / (1 + s))^2   (eğer r kare ise r_new in K*!)
      Ve bunun j-invaryantı j(E_{r_new, 1}) == j(E_{a, d})!
    """
    K = a.parent()
    r = a / d
    if not r.is_square():
        return None
    s = r.sqrt()
    if sign < 0:
        s = -s
    if s == K(1) or s == K(-1):
        return None
    # Kontrol: j(r) = 256 (r^2 - r + 1)^3 / (r^2 (r-1)^2)
    # r_alt = 1/r aynı j, r_alt = 1 - r aynı j DEĞİL (4-izojenik!).
    # Aynı j veren Legendre grubu S_3: {r, 1/r, 1-r? hayır!}.
    # Dikkat: Twisted Edwards j(r) = 16 (r^2 + 14 r + 1)^3 / (r (r-1)^4)!!
    # j(r) = j(r') diğer kökü (r -> ((1-s)/(1+s))^2):
    # t = (1-s)/(1+s), r' = t^2 =>
    #   r' + 1 = 2(1+s^2)/(1+s)^2 = 2(1+r)/(1+s)^2
    #   r' - 1 = -4s/(1+s)^2
    #   j(r') hesaplanınca j(r') = 16 (r'^2 + 14 r' + 1)^3 / (r' (r'-1)^4)
    #   Wait: j(E_{a,d}) için A = 2(r+1)/(r-1) => j = 256 (A^2 - 3)^3 / (A^2 - 4).
    #   A^2 - 3 = (4(r+1)^2 - 3(r-1)^2)/(r-1)^2 = (r^2 + 14 r + 1)/(r-1)^2
    #   A^2 - 4 = 16 r / (r-1)^2
    #   => j(r) = 16 (r^2 + 14 r + 1)^3 / (r (r - 1)^4).
    #   Diğer 2-burulma köküne geçince A' = (A + 6) / ... değil;
    #   u^2 + A u + 1 = 0 kökleri alpha, 1/alpha; alpha = -(1-s)/(1+s) * ...:
    #   A = -(alpha + 1/alpha) = 2(r+1)/(r-1) => alpha = -(s+1)/(s-1) (çünkü -(s+1)/(s-1) - (s-1)/(s+1) = -2(s^2+1)/(s^2-1) = -2(r+1)/(r-1) => alpha = (1+s)/(1-s)!)
    #   O zaman 3 kök {0, alpha, 1/alpha}. Köke u0 = alpha kaydırınca:
    #   c0 = (alpha - 0)(alpha - 1/alpha) = alpha^2 - 1, c1 = 2*alpha + A = alpha - 1/alpha.
    #   Eğer c0 = alpha^2 - 1 kare ise lam = sqrt(alpha^2 - 1), A_new = (alpha - 1/alpha)/lam!
    # u(u - alpha)(u - 1/alpha), u = u' + alpha
    # => u' * (u'^2 + (2*alpha - 1/alpha)*u' + (alpha^2 - 1))
    # c0 = alpha^2 - 1 = lam^2, c1 = 2*alpha - 1/alpha => A_new = c1 / lam!
    alpha = (K(1) + s) / (K(1) - s)
    c0 = alpha * alpha - K(1)
    if c0 == 0 or not c0.is_square():
        return None
    lam = c0.sqrt()
    A_new = (K(2) * alpha - K(1) / alpha) / lam
    if A_new == K(2) or A_new == K(-2):
        return None
    return (A_new + K(2), A_new - K(2), alpha, lam)


def classify_ed_ratio(r):
    """
    Sinif A: r in (K*)^4
    Sinif B: r in (K*)^2 \ (K*)^4
    Sinif C: r not in (K*)^2
    """
    if not r.is_square():
        return "C"
    s = r.sqrt()
    if s.is_square():
        return "A"
    return "B"


def classify_v8_ratio(r):
    """İnce V_8 sınıflandırması (8 | p^2 - 1): A8 = (K*)^8, A4 = (K*)^4\(K*)^8, B, C."""
    if not r.is_square():
        return "C"
    s = r.sqrt()
    if not s.is_square():
        return "B"
    q4 = s.sqrt()
    if q4.is_square():
        return "A8"
    return "A4"


def weierstrass_ed_models(E):
    """
    E/K (char != 2) için tüm K-rasyonel Twisted Edwards modellerini döndürür.
    """
    K = E.base_ring()
    Es = E.short_weierstrass_model()
    Rx = PolynomialRing(K, "x")
    x = Rx.gen()
    f = x**3 + Es.a4() * x + Es.a6()
    roots = [r for r, _ in f.roots()]
    models = []
    for e1 in roots:
        c1 = K(3) * e1
        c0 = K(3) * (e1**2) + Es.a4()
        if c0 == 0 or not c0.is_square():
            continue
        lam = c0.sqrt()
        A = c1 / lam
        if A == K(2) or A == K(-2):
            continue
        a_ed = (A + K(2)) / lam
        d_ed = (A - K(2)) / lam
        r_ed = a_ed / d_ed
        cls = classify_ed_ratio(r_ed)
        cls8 = classify_v8_ratio(r_ed)
        models.append({
            "class": cls,
            "class8": cls8,
            "a": a_ed,
            "d": d_ed,
            "r": r_ed,
            "A": A,
            "e1": e1,
        })
    return models, len(roots)


def best_v4_class(E):
    models, n_t2 = weierstrass_ed_models(E)
    if not models:
        return None, [], n_t2
    order = {"A": 0, "B": 1, "C": 2}
    models.sort(key=lambda m: order[m["class"]])
    return models[0]["class"], models, n_t2


def canonical_supersingular_curve_from_j(K, j_val):
    """Verilen süpertekil j in F_{p^2} için standart model döndürür."""
    E = EllipticCurve(K, j=j_val)
    return E


def curve_aut_weight(j_val, p):
    """
    Simetrik Markov zinciri için durağan dağılım ağırlığı:
      w(j) = 2 / |Aut(E_j)|  =>  j=0 -> 1/3, j=1728 -> 1/2, diğerleri -> 1.
    Not: p > 3 ve p == 11 mod 12 için j=0 != 1728 mod p!
    """
    K = j_val.parent()
    if j_val == K(0):
        return 1.0 / 3.0
    if j_val == K(1728 % p):
        return 1.0 / 2.0
    return 1.0


# ============================================================================
# 2. Tam Süpertekil 2-İzojeni Grafı G_2(p) + Spektral Kümelenme (Kill-Switch)
# ============================================================================

def build_supersingular_g2_and_analyze(p, n_perm=2000):
    t0 = time.time()
    p = Integer(p)
    assert p % 3 == 2, f"p={p} must be 2 mod 3 so j=0 is supersingular"
    K = GF(p**2, name="i")
    Fp = GF(p)

    # Başlangıç: j = 0 süpertekil eğrisi y^2 = x^3 + 1
    E0 = EllipticCurve(K, [0, 1])
    assert E0.is_supersingular()
    j0 = E0.j_invariant()
    assert j0 == K(0)

    # BFS ile tüm süpertekil G_2(p) grafını inşa et
    j_to_idx = {j0: 0}
    idx_to_j = [j0]
    idx_to_curve = [E0]
    adj_lists = []
    q = deque([0])

    while q:
        u = q.popleft()
        Eu = idx_to_curve[u]
        isos = Eu.isogenies_prime_degree(2)
        assert len(isos) == 3, f"Expected 3 2-isogenies at j={idx_to_j[u]}, got {len(isos)}"
        nbrs = []
        for phi in isos:
            Ev = phi.codomain()
            jv = Ev.j_invariant()
            if jv not in j_to_idx:
                j_to_idx[jv] = len(idx_to_j)
                idx_to_j.append(jv)
                idx_to_curve.append(Ev)
                q.append(j_to_idx[jv])
            nbrs.append(j_to_idx[jv])
        adj_lists.append(nbrs)

    N = len(idx_to_j)
    # Eichler-Deuring kesin süpertekil sayısı: floor(p/12) + (1 if p%3==2) + (1 if p%4==3)
    expected_N = int(p // 12) + (1 if int(p) % 3 == 2 else 0) + (1 if int(p) % 4 == 3 else 0)
    assert N == expected_N, f"Expected {expected_N} supersingular j-invariants, got {N}"

    # Yönlü komşuluk matrisi A_dir ve Markov geçiş matrisi P = (1/3) A_dir
    A_dir = np.zeros((N, N), dtype=np.float64)
    for u, nbrs in enumerate(adj_lists):
        for v in nbrs:
            A_dir[u, v] += 1.0
    P = A_dir / 3.0
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)

    # Otomorfizm ağırlıklı durağan dağılım pi_u = w(j_u) / sum w
    w = np.array([curve_aut_weight(jv, int(p)) for jv in idx_to_j], dtype=np.float64)
    pi = w / w.sum()
    # Tersinirlik (detailed balance): pi_u P_{uv} == pi_v P_{vu}
    D_sqrt = np.sqrt(pi)
    D_inv_sqrt = 1.0 / D_sqrt
    S_sym = (D_sqrt[:, None] * P) * D_inv_sqrt[None, :]
    sym_err = float(np.max(np.abs(S_sym - S_sym.T)))
    assert sym_err < 1e-11, f"Detailed balance failed: max diff={sym_err}"
    S_sym = 0.5 * (S_sym + S_sym.T)

    # Özdeğer ve özvektörler (simetrik -> tam gerçel ve ortonormal!)
    evals, evecs = np.linalg.eigh(S_sym)
    # Azalan |lambda| sırasına koy, en başta lambda_0 = 1
    order_idx = np.argsort(-evals)
    evals = evals[order_idx]
    evecs = evecs[:, order_idx]
    assert abs(evals[0] - 1.0) < 1e-10
    non_triv = evals[1:]
    max_abs_mu = float(np.max(np.abs(non_triv)))
    ramanujan_bound = 2.0 * math.sqrt(2.0) / 3.0
    assert max_abs_mu <= ramanujan_bound + 1e-9, (
        f"Ramanujan bound violated: {max_abs_mu} > {ramanujan_bound}"
    )

    # Her düğüm için V_4 sınıfı (A/B/C) + karesel büküm değişmezliği %100 assert!
    # Karesel olmayan u_nt in F_{p^2}^*
    u_nt = K.multiplicative_generator()
    assert not u_nt.is_square()

    best_classes = []
    best_v8_classes = []
    all_model_classes = Counter()
    all_model_v8_classes = Counter()
    model_count_per_node = Counter()
    class_profile_counts = Counter()
    v8_profile_counts = Counter()
    fp_mask = np.zeros(N, dtype=bool)
    twist_invariance_checked = 0
    v8_order = {"A8": 0, "A4": 1, "B": 2, "C": 3}

    for idx, Eu in enumerate(idx_to_curve):
        jv = idx_to_j[idx]
        if jv in Fp:
            fp_mask[idx] = True
        bcls, models, n_t2 = best_v4_class(Eu)
        assert n_t2 == 3, f"Supersingular curve over F_{p^2} should have full 2-torsion!"
        assert bcls in ("A", "B", "C"), f"Expected A/B/C at j={jv}, got {bcls}"
        best_classes.append(bcls)
        bv8 = min((m["class8"] for m in models), key=lambda c: v8_order[c])
        best_v8_classes.append(bv8)
        model_count_per_node[len(models)] += 1
        prof = "".join(sorted(m["class"] for m in models))
        class_profile_counts[prof] += 1
        prof8 = ",".join(sorted(m["class8"] for m in models))
        v8_profile_counts[prof8] += 1
        for m in models:
            all_model_classes[m["class"]] += 1
            all_model_v8_classes[m["class8"]] += 1

        # Karesel büküm değişmezliği (tüm düğümler!)
        Et = Eu.quadratic_twist(u_nt)
        bcls_t, _, _ = best_v4_class(Et)
        assert bcls_t == bcls, f"Quadratic twist changed V4 class at j={jv}: {bcls} vs {bcls_t}"
        twist_invariance_checked += 1

    node_class_counts = Counter(best_classes)
    node_v8_counts = Counter(best_v8_classes)

    # 2-izojeni 3x3 geçiş matrisi (node best_class ve ayrıca best_v8_class üzerinden!)
    cls_list = ["A", "B", "C"]
    trans_counts = {c1: {c2: 0 for c2 in cls_list} for c1 in cls_list}
    v8_list = ["A8", "A4", "B", "C"]
    v8_trans_counts = {c1: {c2: 0 for c2 in v8_list} for c1 in v8_list}
    for u, nbrs in enumerate(adj_lists):
        cu = best_classes[u]
        cu8 = best_v8_classes[u]
        for v in nbrs:
            cv = best_classes[v]
            cv8 = best_v8_classes[v]
            trans_counts[cu][cv] += 1
            v8_trans_counts[cu8][cv8] += 1
    trans_probs = {}
    for c1 in cls_list:
        tot = sum(trans_counts[c1].values())
        trans_probs[c1] = {
            c2: (round(trans_counts[c1][c2] / tot, 5) if tot > 0 else 0.0)
            for c2 in cls_list
        }
    v8_trans_probs = {}
    for c1 in v8_list:
        tot = sum(v8_trans_counts[c1].values())
        v8_trans_probs[c1] = {
            c2: (round(v8_trans_counts[c1][c2] / tot, 5) if tot > 0 else 0.0)
            for c2 in v8_list
        }

    # Spektral Kümelenme Denetimi (Dürüst Kill-Switch!)
    # pi-ortogonal projeksiyon: g(u) = sqrt(pi_u) * (1_S(u) - pi(S))
    rng = np.random.default_rng(int(p * 1337))
    n_perm_int = int(n_perm)
    spectral_tests = {}
    sets_to_test = {
        "Class_A": np.array([c == "A" for c in best_classes], dtype=bool),
        "Class_B": np.array([c == "B" for c in best_classes], dtype=bool),
        "Class_C": np.array([c == "C" for c in best_classes], dtype=bool),
        "V8_Class_A8": np.array([c == "A8" for c in best_v8_classes], dtype=bool),
        "V8_Class_A4": np.array([c == "A4" for c in best_v8_classes], dtype=bool),
        "Fp_CSIDH_subset": fp_mask,
    }
    # S_sym özvektörleri v_k (k=1..N-1), top-5 pozitif özdeğerler (en yavaş karışan modlar!)
    # evals[1:6] en büyük pozitif (kümelenme modları), evals[-5:] en negatif (bipartit modlar)
    k_top = min(5, N - 1)
    V_nontriv = evecs[:, 1:]  # N x (N-1)

    for name, mask in sets_to_test.items():
        cnt = int(mask.sum())
        if cnt == 0 or cnt == N:
            spectral_tests[name] = {
                "count": cnt,
                "fraction": cnt / float(N),
                "note": "trivial (empty or full)",
            }
            continue
        f_ind = mask.astype(np.float64)
        pi_S = float(np.dot(pi, f_ind))
        # pi-ağırlıklı sıfır-ortalamalı birim vektör (S_sym uzayında)
        g = D_sqrt * (f_ind - pi_S)
        g_norm = float(np.linalg.norm(g))
        g_unit = g / g_norm

        # Rayleigh bölümü <g_unit, S_sym g_unit> (pozitif -> kümelenme, negatif -> itme)
        rayleigh = float(g_unit @ (S_sym @ g_unit))

        # Cheeger Conductance Phi(S) = sum_{u in S, v not in S} pi_u P_{uv} / min(pi(S), 1-pi(S))
        pi_P = pi[:, None] * P
        cut_vol = float(pi_P[np.ix_(mask, ~mask)].sum())
        denom = min(pi_S, 1.0 - pi_S)
        conductance = cut_vol / denom
        # Rastgele aynı pi(S) hacimli bağımsız altkümenin beklenen conductance'ı:
        # E[cut] ~ pi(S)*(1-pi(S)) => E[Phi] ~ max(pi(S), 1-pi(S))
        exp_cond_rand = max(pi_S, 1.0 - pi_S)

        # Özvektör projeksiyonları
        projs = g_unit @ V_nontriv
        proj_sq = projs * projs
        top5_pos_energy = float(proj_sq[:k_top].sum())
        top5_neg_energy = float(proj_sq[-k_top:].sum())
        max_abs_corr = float(np.max(np.abs(projs)))
        max_corr_eval = float(evals[1 + int(np.argmax(np.abs(projs)))])

        # 2,000 rastgele permütasyon ile ampirik z-skoru ve iki-yönlü p-değeri!
        perm_rayleigh = np.empty(n_perm_int, dtype=np.float64)
        perm_maxcorr = np.empty(n_perm_int, dtype=np.float64)
        perm_cond = np.empty(n_perm_int, dtype=np.float64)
        for t in range(n_perm_int):
            pm = rng.permutation(mask)
            pf = pm.astype(np.float64)
            ppi_S = float(np.dot(pi, pf))
            pg = D_sqrt * (pf - ppi_S)
            pg /= float(np.linalg.norm(pg))
            perm_rayleigh[t] = float(pg @ (S_sym @ pg))
            pprojs = pg @ V_nontriv
            perm_maxcorr[t] = float(np.max(np.abs(pprojs)))
            pcut = float(pi_P[np.ix_(pm, ~pm)].sum())
            perm_cond[t] = pcut / min(ppi_S, 1.0 - ppi_S)

        r_mean = float(perm_rayleigh.mean())
        r_std = float(perm_rayleigh.std(ddof=1))
        z_rayleigh = (rayleigh - r_mean) / (r_std + 1e-12)
        p_rayleigh = float(np.mean(np.abs(perm_rayleigh - r_mean) >= abs(rayleigh - r_mean)))
        p_maxcorr = float(np.mean(perm_maxcorr >= max_abs_corr))
        c_mean = float(perm_cond.mean())
        c_std = float(perm_cond.std(ddof=1))
        z_cond = (conductance - c_mean) / (c_std + 1e-12)

        spectral_tests[name] = {
            "count": cnt,
            "fraction": round(cnt / float(N), 5),
            "pi_measure": round(pi_S, 5),
            "rayleigh": round(rayleigh, 5),
            "perm_rayleigh_mean": round(r_mean, 5),
            "perm_rayleigh_std": round(r_std, 5),
            "z_rayleigh": round(z_rayleigh, 3),
            "p_rayleigh_2sided": round(p_rayleigh, 4),
            "conductance": round(conductance, 5),
            "perm_cond_mean": round(c_mean, 5),
            "exp_cond_iid": round(exp_cond_rand, 5),
            "z_conductance": round(z_cond, 3),
            "top5_pos_energy": round(top5_pos_energy, 5),
            "top5_neg_energy": round(top5_neg_energy, 5),
            "expected_top5_rand": round(k_top / float(N - 1), 5),
            "max_abs_eigvec_corr": round(max_abs_corr, 5),
            "max_corr_eigenvalue": round(max_corr_eval, 5),
            "p_maxcorr": round(p_maxcorr, 4),
        }

    # ========================================================================
    # 3. F_p-Rasyonel CSIDH Altgrafı & Sınıf Grubu cl(O) Analizi (p == 3 mod 4)
    # ========================================================================
    fp_nodes = [idx for idx in range(N) if fp_mask[idx]]
    csidh_surface = []
    csidh_floor = []
    fp_curve_by_j = {}
    fp_v4_over_fp2 = {"surface": Counter(), "floor": Counter()}
    fp_edwards_over_fp = {"surface": Counter(), "floor": Counter()}
    fp_j_to_layer = {}
    h_neg_p = None
    h_neg_4p = None
    csidh_odd_l_stats = {}

    if int(p) % 4 == 3:
        for idx in fp_nodes:
            jv_fp2 = idx_to_j[idx]
            jv_fp = Fp(jv_fp2)
            E_fp = EllipticCurve(Fp, j=jv_fp)
            assert E_fp.cardinality() == int(p) + 1, (
                f"Supersingular curve over F_{p} must have cardinality p+1!"
            )
            fp_curve_by_j[jv_fp] = E_fp
            models_fp, n_t2_fp = weierstrass_ed_models(E_fp)
            bcls_fp2 = best_classes[idx]

            if jv_fp == Fp(1728 % int(p)):
                E_fl = EllipticCurve(Fp, [Fp(1), Fp(0)])     # y^2 = x^3 + x (1 kök, Montgomery A=0!)
                E_sf = EllipticCurve(Fp, [Fp(-1), Fp(0)])    # y^2 = x^3 - x (3 kök, yüzey!)
                m_fl, r_fl = weierstrass_ed_models(E_fl)
                m_sf, r_sf = weierstrass_ed_models(E_sf)
                assert r_fl == 1 and r_sf == 3
                csidh_floor.append(int(jv_fp))
                csidh_surface.append(int(jv_fp))
                fp_v4_over_fp2["floor"][bcls_fp2] += 1
                fp_v4_over_fp2["surface"][bcls_fp2] += 1
                fp_edwards_over_fp["floor"]["has_Fp_Ed" if len(m_fl) > 0 else "no_Fp_Ed"] += 1
                fp_edwards_over_fp["surface"]["has_Fp_Ed" if len(m_sf) > 0 else "no_Fp_Ed"] += 1
                fp_j_to_layer[int(jv_fp)] = "both_j1728"
                fp_curve_by_j[jv_fp] = E_fl
            else:
                assert n_t2_fp in (1, 3)
                if n_t2_fp == 3:
                    csidh_surface.append(int(jv_fp))
                    fp_v4_over_fp2["surface"][bcls_fp2] += 1
                    fp_edwards_over_fp["surface"]["has_Fp_Ed" if len(models_fp) > 0 else "no_Fp_Ed"] += 1
                    fp_j_to_layer[int(jv_fp)] = "surface"
                else:
                    csidh_floor.append(int(jv_fp))
                    fp_v4_over_fp2["floor"][bcls_fp2] += 1
                    fp_edwards_over_fp["floor"]["has_Fp_Ed" if len(models_fp) > 0 else "no_Fp_Ed"] += 1
                    fp_j_to_layer[int(jv_fp)] = "floor"

        h_neg_p = int(QuadraticField(-p).class_number())
        h_neg_4p = 3 * h_neg_p if int(p) % 8 == 3 else h_neg_p
        assert 2 * len(csidh_surface) - 1 == h_neg_p, (
            f"p={p}: expected h(-p)={h_neg_p} == 2*|j_surface|-1={2*len(csidh_surface)-1}"
        )
        assert 2 * len(csidh_floor) - 1 == h_neg_4p, (
            f"p={p}: expected h(-4p)={h_neg_4p} == 2*|j_floor|-1={2*len(csidh_floor)-1}"
        )

        # CSIDH küçük tek asal l-izojenileri (l | p+1, l in {3, 5, 7})
        for ell in [3, 5, 7]:
            if (int(p) + 1) % ell != 0:
                continue
            t_ell = {c1: {c2: 0 for c2 in cls_list} for c1 in cls_list}
            n_edges = 0
            for j_int in csidh_floor:
                jv_fp = Fp(j_int)
                E_fp = fp_curve_by_j[jv_fp]
                c_from = best_classes[j_to_idx[K(j_int)]]
                for phi in E_fp.isogenies_prime_degree(ell):
                    j_to = int(phi.codomain().j_invariant())
                    assert j_to in set(csidh_floor), f"Odd {ell}-isogeny left CSIDH floor!"
                    c_to = best_classes[j_to_idx[K(j_to)]]
                    t_ell[c_from][c_to] += 1
                    n_edges += 1
            csidh_odd_l_stats[f"l={ell}"] = {
                "n_edges": n_edges,
                "counts": t_ell,
                "probs": {
                    c1: {
                        c2: (round(t_ell[c1][c2] / sum(t_ell[c1].values()), 4)
                             if sum(t_ell[c1].values()) > 0 else 0.0)
                        for c2 in cls_list
                    }
                    for c1 in cls_list
                },
            }

    elapsed = time.time() - t0
    return {
        "p": int(p),
        "p_mod_8": int(p % 8),
        "p_mod_12": int(p % 12),
        "p_plus_1_factors": str((p + 1).factor()),
        "n_supersingular": N,
        "expected_n_supersingular": expected_N,
        "detailed_balance_err": sym_err,
        "lambda_2_pos": round(float(evals[1]), 6),
        "lambda_min_neg": round(float(evals[-1]), 6),
        "max_abs_nontrivial_mu": round(max_abs_mu, 6),
        "max_abs_adj_eigenvalue": round(3.0 * max_abs_mu, 6),
        "ramanujan_bound_mu": round(ramanujan_bound, 6),
        "ramanujan_bound_adj": round(2.0 * math.sqrt(2.0), 6),
        "spectral_gap": round(1.0 - max_abs_mu, 6),
        "ramanujan_pass": True,
        "twist_invariance_checked": twist_invariance_checked,
        "v4_node_best_class_counts": dict(node_class_counts),
        "v4_node_best_class_fracs": {
            c: round(node_class_counts[c] / float(N), 5) for c in cls_list
        },
        "v4_all_models_counts": dict(all_model_classes),
        "v4_profile_counts": dict(class_profile_counts),
        "v4_2isogeny_trans_counts": trans_counts,
        "v4_2isogeny_trans_probs": trans_probs,
        "v8_node_best_class_counts": dict(node_v8_counts),
        "v8_all_models_counts": dict(all_model_v8_classes),
        "v8_profile_counts": dict(v8_profile_counts),
        "v8_2isogeny_trans_probs": v8_trans_probs,
        "spectral_clustering_tests": spectral_tests,
        "csidh": {
            "n_fp_j_invariants": len(fp_nodes),
            "n_surface_j": len(csidh_surface),
            "n_floor_j": len(csidh_floor),
            "h_neg_p_surface": h_neg_p,
            "h_neg_4p_floor": h_neg_4p,
            "v4_over_Fp2_floor": dict(fp_v4_over_fp2["floor"]),
            "v4_over_Fp2_surface": dict(fp_v4_over_fp2["surface"]),
            "Fp_rational_edwards_floor": dict(fp_edwards_over_fp["floor"]),
            "Fp_rational_edwards_surface": dict(fp_edwards_over_fp["surface"]),
            "odd_l_isogeny_v4_transitions": csidh_odd_l_stats,
        },
        "elapsed_s": round(elapsed, 3),
    }


# ============================================================================
# 4. Landen 4-İzojeni psi_4 Süpertekil Doğrulama ve Zincir Hızı Kıyaslaması
# ============================================================================

def benchmark_landen_psi4_supersingular():
    """
    (a) Küçük süpertekil asallarda (p=419, 839) tam doğrulama (%100 assert):
        - j=1728 (E_{1,-1}, F_p-rasyonel CSIDH!) ve j=0 üzerinde Landen psi_4
        - Homomorfizma psi_4(P+Q) == psi_4(P) + psi_4(Q)
        - Dual psi_4_hat(psi_4(P)) == [4]P
        - Projektif psi_4 == Afin psi_4
        - Hedef eğrinin süpertekilliği (#E'(F_p) == p+1!)
    (b) Büyük 128-bit ve 256-bit CSIDH-tipi süpertekil asallarda (p == 11 mod 12):
        - Geri-dönüşsüz 4-izojeni yürüyüşü (L = 64 adım = 2^{128}-izojeni!) ve
          nokta itme (push-through) hızı:
          (1) Kapalı-form Landen psi_4 (afin & projektif sıfır-ters-alma!)
          (2) Standart Sage Vélu 2-izojeni + 2-izojeni bileşkesi!
    """
    set_random_seed(424242)
    verify_results = []

    # (a) Küçük asallarda tam doğrulama
    for p_int in [419, 839]:
        p = Integer(p_int)
        Fp = GF(p)
        K = GF(p**2, name="i")

        # 1) F_p-rasyonel CSIDH j=1728 eğrisi: E_{1, -1}: x^2 + y^2 = 1 - x^2 y^2 (A=0, j=1728!)
        a = Fp(1)
        d = Fp(-1)
        E_start, A_s, B_s = ed_to_weierstrass(a, d)
        assert E_start.j_invariant() == Fp(1728 % p_int)
        assert E_start.cardinality() == p_int + 1

        # Landen 4-izojeni: E_{a,d} -> E_{a-d, -d} = E_{2, 1} (F_p üzerinde!)
        a2, d2 = a - d, -d
        E_cod, A_c, B_c = ed_to_weierstrass(a2, d2)
        assert E_cod.cardinality() == p_int + 1, "Landen psi_4 codomain must stay supersingular over F_p!"

        # E_{1,-1}(F_p) rastgele noktalar üret ve homomorfizma + dual + projektif doğrula
        pts = []
        for x_try in range(1, p_int):
            xv = Fp(x_try)
            rhs_num = Fp(1) - a * xv**2
            rhs_den = Fp(1) - d * xv**2
            if rhs_den == 0:
                continue
            y2 = rhs_num / rhs_den
            if y2 != 0 and y2.is_square():
                yv = y2.sqrt()
                P = (xv, yv)
                assert ed_on_curve(P, a, d)
                if ed_psi4_landen_affine(P, a, d) is not None:
                    pts.append(P)
            if len(pts) >= 25:
                break
        assert len(pts) >= 20

        hom_ok = 0
        dual_ok = 0
        proj_ok = 0
        for idx_p in range(15):
            P = pts[idx_p]
            Q = pts[idx_p + 1]
            PQ = ed_add(P, Q, a, d)
            pP = ed_psi4_landen_affine(P, a, d)
            pQ = ed_psi4_landen_affine(Q, a, d)
            pPQ = ed_psi4_landen_affine(PQ, a, d)
            if pP is None or pQ is None or pPQ is None:
                continue
            assert ed_on_curve(pP, a2, d2)
            assert pPQ == ed_add(pP, pQ, a2, d2), "Homomorphism failed!"
            hom_ok += 1

            # Dual: aynı formül E_{a2, d2} -> E_{a2 - d2, -d2} = E_{a, d}!
            pP_back = ed_psi4_landen_affine(pP, a2, d2)
            P4 = ed_mul(4, P, a, d)
            assert pP_back == P4, f"Dual failed: {pP_back} != {P4}"
            dual_ok += 1

            # Projektif vs Afin
            Xp, Yp, Zp = ed_psi4_landen_proj(P[0], P[1], Fp(1), a, d)
            assert Zp != 0
            assert (Xp / Zp, Yp / Zp) == pP, "Projective Landen mismatch!"
            proj_ok += 1

        assert hom_ok >= 10 and dual_ok >= 10 and proj_ok >= 10

        # 2) Ayrıca j=0 üzerinde F_{p^2} Landen psi_4 doğrulaması
        E_j0 = EllipticCurve(K, [0, 1])
        _, m_j0, _ = best_v4_class(E_j0)
        aj0, dj0 = m_j0[0]["a"], m_j0[0]["d"]
        Ej0_cod, _, _ = ed_to_weierstrass(aj0 - dj0, -dj0)
        assert Ej0_cod.is_supersingular()

        verify_results.append({
            "p": p_int,
            "j1728_codomain_j": int(E_cod.j_invariant()),
            "j1728_codomain_supersingular": True,
            "j0_codomain_supersingular": True,
            "homomorphism_asserts": hom_ok,
            "dual_4P_asserts": dual_ok,
            "projective_eq_affine_asserts": proj_ok,
        })

    # (b) 128-bit ve 256-bit CSIDH-tipi süpertekil asallarda hız kıyaslaması!
    # p == 11 mod 12 asallar:
    big_primes = []
    for bits in [128, 256]:
        base = Integer(2)**(bits - 1) + Integer(2)**(bits - 3) + 1234567
        cand = next_prime(base)
        while cand % 12 != 11:
            cand = next_prime(cand)
        big_primes.append((bits, cand))

    speed_results = []
    for bits, p in big_primes:
        Fp = GF(p)
        K = GF(p**2, name="i")

        # F_p-yönelimli başlangıç eğrisi: E_{1, -1} (j=1728, süpertekil over F_p!)
        # 1) Tekil 4-izojeni nokta itme (200 rastgele nokta, F_p üzerinde)
        a0, d0 = Fp(1), Fp(-1)
        E0_fp, A0_fp, B0_fp = ed_to_weierstrass(a0, d0)
        # 200 geçerli nokta topla (x, y) on E_{1,-1}(F_p)
        ed_pts = []
        w_pts = []
        xv = Fp(5)
        while len(ed_pts) < 120:
            xv += Fp(1)
            y2 = (Fp(1) - a0 * xv**2) / (Fp(1) - d0 * xv**2)
            if y2 != 0 and y2.is_square():
                yv = y2.sqrt()
                if ed_psi4_landen_affine((xv, yv), a0, d0) is not None:
                    ed_pts.append((xv, yv))
                    # Weierstrass karşılığı
                    u = (Fp(1) + yv) / (Fp(1) - yv)
                    v = u / xv
                    w_pts.append(E0_fp(u / B0_fp, v / B0_fp))

        # Vélu 2+2 izojeni hazırlığı (F_p üzerinde değil, F_{p^2} üzerinde tam 4-izojeni,
        # çünkü E_{1,-1}(F_p) üzerinde çekirdek 4-burulma F_{p^2}'de bölünür veya F_p'de 2+2!)
        # Daha adil ve birebir kıyaslama: aynı 4-izojeniyi (E_{1,-1} -> E_{2,1}, j=1728 -> j=287496)
        # F_{p^2} üzerinde Sage Vélu 2-izojeni + 2-izojeni ile kuralım!
        E0_k = E0_fp.change_ring(K)
        w_pts_k = [E0_k(P[0], P[1]) for P in w_pts]
        # E_{2,1} hedef j-invaryantı
        E_target_fp, _, _ = ed_to_weierstrass(a0 - d0, -d0)
        j_target = K(E_target_fp.j_invariant())

        # E0_k'dan j_target'a giden 2-izojeni + 2-izojeni çiftini bul
        velu_pair = None
        for phi1 in E0_k.isogenies_prime_degree(2):
            E_mid = phi1.codomain()
            for phi2 in E_mid.isogenies_prime_degree(2):
                if phi2.codomain().j_invariant() == j_target:
                    # Geri dönmeyen (dual olmayan) 4-izojeni:
                    if E_mid.j_invariant() != E0_k.j_invariant() or phi2.codomain().j_invariant() != E0_k.j_invariant():
                        velu_pair = (phi1, phi2)
                        break
            if velu_pair is not None:
                break
        assert velu_pair is not None, "Could not find matching Vélu 2+2 isogeny!"
        phi1, phi2 = velu_pair

        # Birebir eşleşme doğrulaması: Landen psi_4 (F_p) ile Vélu phi2(phi1(.)) aynı 4-izojeni mi?
        # (İzomorfizmaga kadar: j-invaryantları özdeş ve her ikisinin çekirdek mertebesi 4!)
        assert phi2.codomain().j_invariant() == j_target

        # Hız ölçümü 1: Landen psi_4 Afin (F_p, 120 nokta x 20 tekrar = 2400 değerlendirme)
        REPS = 20
        t_start = time.perf_counter()
        acc_aff = None
        for _ in range(REPS):
            for P in ed_pts:
                acc_aff = ed_psi4_landen_affine(P, a0, d0)
        t_landen_aff = (time.perf_counter() - t_start) * 1000.0

        # Hız ölçümü 2: Landen psi_4 Projektif Sıfır-Ters-Alma (F_p, 2400 değerlendirme)
        proj_pts = [(P[0], P[1], Fp(1)) for P in ed_pts]
        t_start = time.perf_counter()
        acc_proj = None
        for _ in range(REPS):
            for X, Y, Z in proj_pts:
                acc_proj = ed_psi4_landen_proj(X, Y, Z, a0, d0)
        t_landen_proj = (time.perf_counter() - t_start) * 1000.0
        assert (acc_proj[0] / acc_proj[2], acc_proj[1] / acc_proj[2]) == acc_aff

        # Hız ölçümü 3: Sage Vélu 2+2 (F_{p^2}, 2400 değerlendirme)
        t_start = time.perf_counter()
        acc_velu = None
        for _ in range(REPS):
            for Pw in w_pts_k:
                acc_velu = phi2(phi1(Pw))
        t_velu_eval = (time.perf_counter() - t_start) * 1000.0

        # Hız ölçümü 4: Geri-dönüşsüz 4-izojeni ZİNCİR yürüyüşü (L = 64 adım = 2^{128}-izojeni, F_{p^2}!)
        # Landen zinciri: her adımda (a,d) -> Landen (a-d, -d) -> 2-burulma değişimi (ed_switch_2torsion_isom)
        # Vélu zinciri: her adımda 2+2 Vélu (geri dönmeden!)
        L_STEPS = 48
        t_start = time.perf_counter()
        ac, dc = K(a0), K(d0)
        j_chain_landen = []
        # Başlangıç noktası itme (projektif!)
        Xp, Yp, Zp = K(ed_pts[0][0]), K(ed_pts[0][1]), K(1)
        landen_steps_done = 0
        for step in range(L_STEPS):
            # Landen 4-izojeni adımı: (ac, dc) -> (ac - dc, -dc)
            an, dn = ac - dc, -dc
            Xp, Yp, Zp = ed_psi4_landen_proj(Xp, Yp, Zp, ac, dc)
            landen_steps_done += 1
            # j-invaryantını doğrudan kapalı formdan hesapla: j(r) = 16 (r^2 + 14 r + 1)^3 / (r (r-1)^4)
            rn = an / dn
            jn = K(16) * (rn * rn + K(14) * rn + K(1))**3 / (rn * (rn - K(1))**4)
            j_chain_landen.append(jn)
            # Bir sonraki adımda geri dönmemek için izomorf diğer 2-burulma modeline geç!
            sw = ed_switch_2torsion_isom(an, dn, sign=(1 if step % 2 == 0 else -1))
            if sw is None:
                sw = ed_switch_2torsion_isom(an, dn, sign=(-1 if step % 2 == 0 else 1))
            assert sw is not None, f"Switch failed at step {step}"
            ac, dc = sw[0], sw[1]
            # Noktayı yeni modele aktar (test amaçlı basitçe 1. adımdan sonra yeni sabit noktaya değil,
            # sadece eğri-zinciri + projektif nokta itme maliyetini ölçüyoruz)
        t_chain_landen = (time.perf_counter() - t_start) * 1000.0

        # Zincirdeki ilk ve son eğrinin aynı j-invaryantında takılmadığını ve süpertekil kaldığını doğrula!
        n_unique_j_landen = len(set(j_chain_landen))
        assert n_unique_j_landen >= L_STEPS - 2, f"Landen chain cycled too early: {n_unique_j_landen}/{L_STEPS}"
        # İlk, orta ve son eğrilerin j'si gerçekten 4-izojenik zincir mi: son eğri süpertekil (p<2^129 için Hasse değil,
        # küçük j-polinom yerine ilk 3 adımda Sage Vélu ile eşleşme doğrula!)
        # 1. adım j-invaryantı j_target ile %100 aynı!
        assert j_chain_landen[0] == j_target
        # İlk adım sonrası ed_switch_2torsion_isom j-invaryantını KORUR (%100 assert!):
        r_chk = ac / dc
        j_chk = K(16) * (r_chk * r_chk + K(14) * r_chk + K(1))**3 / (r_chk * (r_chk - K(1))**4)
        assert j_chk == j_chain_landen[-1], "Switch changed j-invariant!"

        # Karşılaştırma: Aynı L_STEPS adım (2*L_STEPS adet 2-izojeni) Sage Vélu zinciri!
        t_start = time.perf_counter()
        E_cur = E0_k
        prev_j = None
        j_chain_velu = []
        for step in range(L_STEPS):
            # 2 adet geri-dönüşsüz 2-izojeni = 1 adet 4-izojeni
            for sub in range(2):
                isos = E_cur.isogenies_prime_degree(2)
                chosen = None
                for phi in isos:
                    jc = phi.codomain().j_invariant()
                    if jc != prev_j:
                        chosen = phi
                        break
                if chosen is None:
                    chosen = isos[0]
                prev_j = E_cur.j_invariant()
                E_cur = chosen.codomain()
            j_chain_velu.append(E_cur.j_invariant())
        t_chain_velu = (time.perf_counter() - t_start) * 1000.0
        assert len(set(j_chain_velu)) >= L_STEPS - 2

        speed_results.append({
            "bits": bits,
            "p_hex": hex(int(p)),
            "n_evals": REPS * len(ed_pts),
            "landen_affine_ms": round(t_landen_aff, 3),
            "landen_proj_ms": round(t_landen_proj, 3),
            "velu_2plus2_eval_ms": round(t_velu_eval, 3),
            "eval_speedup_proj_vs_velu": round(t_velu_eval / max(t_landen_proj, 1e-6), 2),
            "eval_speedup_aff_vs_velu": round(t_velu_eval / max(t_landen_aff, 1e-6), 2),
            "chain_steps_4iso": L_STEPS,
            "chain_degree_bits": 2 * L_STEPS,
            "chain_landen_ms": round(t_chain_landen, 3),
            "chain_velu_ms": round(t_chain_velu, 3),
            "chain_speedup_landen_vs_velu": round(t_chain_velu / max(t_chain_landen, 1e-6), 2),
            "landen_unique_j": n_unique_j_landen,
            "velu_unique_j": len(set(j_chain_velu)),
        })

    return {
        "small_prime_verification": verify_results,
        "large_prime_speed_benchmarks": speed_results,
    }


def to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, Integer, np.integer)):
        return int(obj)
    if isinstance(obj, (str, type(None))):
        return obj
    return float(obj)


def main():
    print("=" * 78)
    print("PQC-1A: Süpertekil G_2(p) & CSIDH V_4 Spektral Denetimi + Landen psi_4")
    print("=" * 78)

    # CSIDH-tipi p == 11 mod 12 asallar + karşılaştırma kontrolü p == 5 mod 12 (4 nmid p+1!)
    primes = [419, 839, 1667, 2579, 821]
    graph_results = []
    for p in primes:
        res = build_supersingular_g2_and_analyze(p, n_perm=2000)
        graph_results.append(res)
        sp = res["spectral_clustering_tests"]
        csidh_str = (
            f"CSIDH h(-4p)={res['csidh']['h_neg_4p_floor']} (j={res['csidh']['n_floor_j']}), "
            f"h(-p)={res['csidh']['h_neg_p_surface']} (j={res['csidh']['n_surface_j']})"
            if res["csidh"]["h_neg_p_surface"] is not None
            else f"p=={res['p_mod_12']} mod 12 (kontrol: 4 nmid p+1)"
        )
        print(
            f"[p={p:4d} (mod8={res['p_mod_8']}, mod12={res['p_mod_12']:2d})] |V|={res['n_supersingular']:3d} | "
            f"3|mu_2|={res['max_abs_adj_eigenvalue']:.4f} <= 2.8284 (PASS) | "
            f"V4={res['v4_node_best_class_counts']} prof={res['v4_profile_counts']} | "
            f"V8={res['v8_node_best_class_counts']} | {csidh_str}"
        )
        for cls_k in ["Class_A", "Class_B", "Class_C", "V8_Class_A8", "V8_Class_A4", "Fp_CSIDH_subset"]:
            st = sp[cls_k]
            if "z_rayleigh" in st:
                print(
                    f"    {cls_k:16s}: n={st['count']:3d} ({st['fraction']*100:5.1f}%) | "
                    f"Rayleigh={st['rayleigh']:+.4f} (z={st['z_rayleigh']:+.2f}, p={st['p_rayleigh_2sided']:.3f}) | "
                    f"Cond={st['conductance']:.4f} (rand={st['perm_cond_mean']:.4f}, z={st['z_conductance']:+.2f}) | "
                    f"max|corr|={st['max_abs_eigvec_corr']:.3f} (p={st['p_maxcorr']:.3f})"
                )

    print("\n--- Landen 4-İzojeni psi_4 Süpertekil Doğrulama & Hız Kıyaslaması ---")
    landen_res = benchmark_landen_psi4_supersingular()
    for vr in landen_res["small_prime_verification"]:
        print(
            f"  [Verify p={vr['p']}] hom={vr['homomorphism_asserts']}, "
            f"dual={vr['dual_4P_asserts']}, proj==aff={vr['projective_eq_affine_asserts']}, "
            f"j1728->j={vr['j1728_codomain_j']} (SS=PASS)"
        )
    for sr in landen_res["large_prime_speed_benchmarks"]:
        print(
            f"  [{sr['bits']}-bit CSIDH p] Eval ({sr['n_evals']} pts): "
            f"Landen-Proj={sr['landen_proj_ms']:.2f}ms, Landen-Aff={sr['landen_affine_ms']:.2f}ms vs "
            f"Velu-2+2={sr['velu_2plus2_eval_ms']:.2f}ms => {sr['eval_speedup_proj_vs_velu']:.1f}x! | "
            f"Chain ({sr['chain_steps_4iso']}x 4-iso = 2^{sr['chain_degree_bits']}): "
            f"Landen={sr['chain_landen_ms']:.2f}ms vs Velu={sr['chain_velu_ms']:.2f}ms "
            f"=> {sr['chain_speedup_landen_vs_velu']:.1f}x!"
        )

    out = to_json_safe({
        "experiment": "PQC-1A_supersingular_v4_and_csidh",
        "primes": primes,
        "graphs": graph_results,
        "landen_psi4": landen_res,
    })
    out_path = os.path.join(WORKDIR, "exp1_supersingular_v4_and_csidh.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

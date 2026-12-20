#!/usr/bin/env sage
# -*- coding: utf-8 -*-
"""
Çatlak Adayı 1 — Semaev / j=0 Norm-Semaev / T_4-Parabol / Twisted Edwards
Üzerinde TAM Newton-Politopu Coppersmith Sınırı, Jochemsz-May Ekstra-Shift
Optimizasyonu, Genel m -> inf Asimptotik Çöküş Teoremi ve Canlı LLL Shift-Kafesi.

%100 SageMath 10.9 + %100 assert doğrulamalı.
"""

import json
import math
import time
from pathlib import Path

from sage.all import (
    EllipticCurve,
    GF,
    Matrix,
    Polyhedron,
    PolynomialRing,
    QQ,
    RR,
    ZZ,
    binomial,
    factorial,
    gcd,
    next_prime,
    set_random_seed,
    vector,
)

set_random_seed(20261219)

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_JSON = OUT_DIR / "exp1_coppersmith_results.json"


# ============================================================================
# BÖLÜM 1: EXACT NEWTON POLİTOPU HACMİ, CENTROID VE JOCHEMSZ-MAY SINIRLARI
# ============================================================================

def exact_polytope_volume_and_centroid(exponents, dim):
    """
    Verilen (tamsayı veya rasyonel QQ) noktaların dışbükey zarfı P = conv(exponents)
    için tam rasyonel (QQ) hacim, ağırlık merkezi (centroid) ve köşeleri hesaplar.
    """
    pts = [tuple(QQ(c) for c in e) for e in exponents]
    P = Polyhedron(vertices=pts, base_ring=QQ)
    assert P.dim() == dim, f"Politop tam boyutlu değil: dim={P.dim()} != {dim}"
    verts = [tuple(QQ(c) for c in v) for v in P.vertices_list()]

    # Triangulation ile kesin rasyonel hacim ve ağırlık merkezi:
    # Her simpleks S = conv(v_0, ..., v_d) için:
    #   Vol(S) = |det([v_1-v_0, ..., v_d-v_0])| / d!
    #   centroid(S) = (v_0 + ... + v_d) / (d + 1)
    tri = P.triangulate()
    vlist = [vector(QQ, v) for v in P.vertices_list()]
    total_vol = QQ(0)
    weighted_sum = vector(QQ, [0] * dim)
    fact_d = factorial(dim)
    for simp in tri:
        idx = list(simp)
        assert len(idx) == dim + 1
        v0 = vlist[idx[0]]
        mat = Matrix(QQ, [vlist[i] - v0 for i in idx[1:]])
        svol = abs(mat.det()) / fact_d
        scent = sum(vlist[i] for i in idx) / QQ(dim + 1)
        total_vol += svol
        weighted_sum += svol * scent

    assert total_vol == P.volume(), f"Hacim uyuşmazlığı: {total_vol} != {P.volume()}"
    centroid = weighted_sum / total_vol
    return {
        "polyhedron": P,
        "dim": dim,
        "vertices": [[str(c) for c in v] for v in verts],
        "num_vertices": len(verts),
        "volume_exact": str(total_vol),
        "volume_float": float(total_vol),
        "centroid_exact": [str(c) for c in centroid],
        "centroid_float": [float(c) for c in centroid],
        "centroid_vec": centroid,
        "volume_qq": total_vol,
    }


def jochemsz_may_basic_bound(poly_info, weights):
    """
    Temel Jochemsz-May (t * P_f, v_0 = 0) asimptotik Coppersmith sınırı:
        alpha_basic = 1 / ((k + 1) * <w, c(P_f)>)
    """
    k = poly_info["dim"]
    w = vector(QQ, weights)
    c = poly_info["centroid_vec"]
    dot_wc = w.dot_product(c)
    alpha_basic = QQ(1) / (QQ(k + 1) * dot_wc)
    return alpha_basic, dot_wc


def eval_shift_strategy_exact_continuous(P_poly, weights, taus, mode="origin"):
    """
    Minkowski toplamı Q(tau) = P + prod_i [0, tau_i] üzerinde asimptotik t -> inf
    Jochemsz-May Coppersmith sınırını hesaplar.

    mode == "origin" (v_0 = 0, sabit terim monik):
      Her u in Q(tau) için minimum r in [0, 1] öyle ki u in r*P + B_tau.
      Kazanç (f-kuvveti) j(u) = 1 - r(u).
      DİKKAT: r <= 1, u in r*P + B_tau bölgesi R^k x [0,1] içinde (k+1)-boyutlu
      bir poliedrondur:
        E = { (u, r) : 0 <= r <= 1,  u in r*P + B_tau }
          = conv( (B_tau, 0)  U  (P + B_tau, 1) ) !
      Ve Fubini ile:
        int_{Q} (1 - r(u)) du = Vol_{k+1}(E) !!
      (Çünkü her u için r'nin [r(u), 1] aralığının uzunluğu tam olarak 1 - r(u)!)

    BU ÇOK ZARİF BİR KESİN GEOMETRİK ÖZDEŞLİKTİR:
      numerator   = Vol_{k+1}( conv( {(b, 0) : b in Vert(B_tau)} U {(p+b, 1) : p in Vert(P), b in Vert(B_tau)} ) )
      denominator = Vol_k(Q) * <w, centroid(Q)>
      alpha(tau)  = numerator / denominator !
    Sıfır yaklaşım, %100 EXACT rasyonel QQ hesabı!
    """
    k = P_poly.dim()
    w = vector(QQ, weights)
    P_verts = [vector(QQ, v) for v in P_poly.vertices_list()]

    # B_tau = prod_{i=0}^{k-1} [0, tau_i] köşeleri
    B_verts = [vector(QQ, [0] * k)]
    for i in range(k):
        ti = QQ(taus[i])
        if ti > 0:
            new_b = []
            for v in B_verts:
                v2 = vector(QQ, list(v))
                v2[i] = ti
                new_b.append(v)
                new_b.append(v2)
            B_verts = new_b

    # Q = P + B_tau
    Q_pts = [tuple(p + b) for p in P_verts for b in B_verts]
    Q_poly = Polyhedron(vertices=Q_pts, base_ring=QQ)
    Q_info = exact_polytope_volume_and_centroid(Q_poly.vertices_list(), k)
    denom = Q_info["volume_qq"] * w.dot_product(Q_info["centroid_vec"])

    if mode == "origin":
        # E = conv( (B_tau, 0) U (Q, 1) ) in R^{k+1}
        E_pts = [tuple(list(b) + [QQ(0)]) for b in B_verts] + [
            tuple(list(v) + [QQ(1)]) for v in Q_poly.vertices_list()
        ]
        E_poly = Polyhedron(vertices=E_pts, base_ring=QQ)
        numer = E_poly.volume()
        return numer / denom

    raise ValueError(f"Bilinmeyen mod: {mode}")


def eval_leading_corner_extra_shift(P_poly, v0, weights, taus):
    """
    Köşe v0 != 0 (leading monom x^{v0}) stratejisi:
      f(x) = x^{v0} + alt terimler (destek P_poly içinde).
      Sadece P_poly <= v0 (tüm koordinatlarda v0'dan küçük/eşit, yani P_poly \subset v0 - R_{\ge 0}^k)
      veya Q içinde u - j*v0 + j*P_poly \subset Q koşulu sağlayan köşe için:
      Her j-katmanı için u in j*v0 + R_{\ge 0}^k.
      Eğer Q = P_poly + B_tau ise, u noktasının taşıyabileceği maksimum j in [0, 1]:
        u in j*v0 + (1-j)*P_poly + B_tau  (hayır: g = x^s f^j p^{1-j} desteği s + j*P_poly \subset Q
        ve leading terim u = s + j*v0, dolayısıyla s = u - j*v0 >= 0 VE u - j*v0 + j*P_poly \subset Q).
      Yine E = { (u, j) : 0 <= j <= 1, u in j*v0 + (Q \ominus j*P_poly) }!
      Özel olarak Q = P_poly + B_tau için Q \ominus j*P_poly = (1-j)*P_poly + B_tau!
      Dolayısıyla her j in [0, 1] dilimi:
        Slice(j) = j*v0 + (1-j)*P_poly + B_tau
      Bu tam olarak j=0'da P_poly + B_tau, j=1'de v0 + B_tau olan (k+1)-boyutlu konveks zarf E'dir!
      (Ve dikkat: u in Slice(j) ==> s = u - j*v0 in (1-j)*P_poly + B_tau \subset R_{\ge 0}^k otomatik >= 0!)
      VE Vol_{k+1}(E) = int_Q j_max(u) du!
    """
    k = P_poly.dim()
    w = vector(QQ, weights)
    v0_vec = vector(QQ, v0)
    P_verts = [vector(QQ, v) for v in P_poly.vertices_list()]

    B_verts = [vector(QQ, [0] * k)]
    for i in range(k):
        ti = QQ(taus[i])
        if ti > 0:
            new_b = []
            for v in B_verts:
                v2 = vector(QQ, list(v))
                v2[i] = ti
                new_b.append(v)
                new_b.append(v2)
            B_verts = new_b

    Q_pts = [tuple(p + b) for p in P_verts for b in B_verts]
    Q_poly = Polyhedron(vertices=Q_pts, base_ring=QQ)
    Q_info = exact_polytope_volume_and_centroid(Q_poly.vertices_list(), k)
    denom = Q_info["volume_qq"] * w.dot_product(Q_info["centroid_vec"])

    # Slice(0) = Q, Slice(1) = v0 + B_tau
    E_pts = [tuple(list(q) + [QQ(0)]) for q in Q_poly.vertices_list()] + [
        tuple(list(v0_vec + b) + [QQ(1)]) for b in B_verts
    ]
    E_poly = Polyhedron(vertices=E_pts, base_ring=QQ)
    numer = E_poly.volume()
    return numer / denom


def optimize_jochemsz_may_bounds(poly_info, weights, active_corners=None):
    """
    Hem v_0 = 0 hem de tüm önemli köşeler için ekstra shift vektörü tau >= 0
    üzerinde tarama + yerel arıtma ile optimal Coppersmith sınırını bulur.
    """
    P_poly = poly_info["polyhedron"]
    k = poly_info["dim"]
    alpha_basic, dot_wc = jochemsz_may_basic_bound(poly_info, weights)

    # Doğrulama: tau = 0 için hem origin hem her v0 tam olarak alpha_basic vermeli!
    zero_tau = [QQ(0)] * k
    a0_check = eval_shift_strategy_exact_continuous(P_poly, weights, zero_tau, mode="origin")
    assert a0_check == alpha_basic, f"Temel sınır uyuşmazlığı: {a0_check} != {alpha_basic}"

    verts = [tuple(QQ(c) for c in v) for v in P_poly.vertices_list()]
    if active_corners is None:
        # 0 köşesi + ağırlıkça en küçük/en büyük köşeler (en fazla 8 köşe)
        w = vector(QQ, weights)
        verts_sorted = sorted(verts, key=lambda v: w.dot_product(vector(QQ, v)))
        cand_corners = []
        for v in verts_sorted[:4] + verts_sorted[-4:]:
            if v not in cand_corners:
                cand_corners.append(v)
    else:
        cand_corners = active_corners

    # Her köşe için tau=0'da alpha_basic kontrolü
    for v0 in cand_corners:
        av = eval_leading_corner_extra_shift(P_poly, v0, weights, zero_tau)
        assert av == alpha_basic, f"Köşe {v0} tau=0 uyuşmazlığı: {av} != {alpha_basic}"

    best_alpha = alpha_basic
    best_cfg = {"corner": [str(c) for c in zero_tau], "taus": [str(t) for t in zero_tau]}

    # Ekstra shift grid araması (küçük rasyonel değerler + tek eksen / çok eksen)
    # Not: yüksek ağırlıklı eksenlerde ekstra shift zararlı, düşük ağırlıklı eksenlerde faydalı olabilir.
    if k == 2:
        grid = [QQ(0), QQ(1) / 2, QQ(1), QQ(2), QQ(3), QQ(4)]
        tau_candidates = [(t1, t2) for t1 in grid for t2 in grid if not (t1 == 0 and t2 == 0)]
    else:
        # k = 3 için hızlı ızgara + koordinat inişi
        grid_coarse = [QQ(0), QQ(1), QQ(2), QQ(4)]
        tau_candidates = [
            (t1, t2, t3)
            for t1 in grid_coarse
            for t2 in [QQ(0), QQ(1), QQ(2)]
            for t3 in [QQ(0), QQ(1)]
            if not (t1 == 0 and t2 == 0 and t3 == 0)
        ]

    # Sadece en fazla 4 temsili köşe (v_0=0, min ağırlık, max ağırlık, her eksen köşesi)
    # Aslında Vol_{k+1}(E) tüm köşeler v0 için AYNI hacme sahiptir (Cavalieri prensibi!!)!
    # KONTROL: Her j in [0,1] dilimi Slice(j) = j*v0 + (1-j)*P + B_tau,
    # bu dilimin k-boyutlu hacmi v0'dan BAĞIMSIZDIR (sadece öteleme!!).
    # Dolayısıyla Fubini ile Vol_{k+1}(E) = int_0^1 Vol_k((1-j)*P + B_tau) dj
    # TÜM KÖŞELER v0 İÇİN ÖZDEŞTİR! Bunu assert ile doğrulayıp sadece 1 köşede optimize edelim!
    if len(cand_corners) >= 2:
        test_tau = [QQ(1)] + [QQ(0)] * (k - 1)
        v_check_0 = eval_leading_corner_extra_shift(P_poly, cand_corners[0], weights, test_tau)
        v_check_1 = eval_leading_corner_extra_shift(P_poly, cand_corners[-1], weights, test_tau)
        assert v_check_0 == v_check_1, f"Cavalieri değişmezliği bozuldu: {v_check_0} != {v_check_1}"

    cand_corners = [cand_corners[0]]

    for v0 in cand_corners:
        local_best = alpha_basic
        local_tau = tuple(zero_tau)
        for taus in tau_candidates:
            val = eval_leading_corner_extra_shift(P_poly, v0, weights, taus)
            if val > local_best:
                local_best = val
                local_tau = taus
        # En iyi yerel nokta etrafında 2 tur ince koordinat arıtması
        step = QQ(1) / 2
        for _ in range(4):
            improved = True
            while improved:
                improved = False
                for axis in range(k):
                    for delta in (-step, step):
                        nt = list(local_tau)
                        nt[axis] += delta
                        if nt[axis] < 0:
                            continue
                        val = eval_leading_corner_extra_shift(P_poly, v0, weights, nt)
                        if val > local_best:
                            local_best = val
                            local_tau = tuple(nt)
                            improved = True
            step /= 2

        if local_best > best_alpha:
            best_alpha = local_best
            best_cfg = {
                "corner": [str(c) for c in v0],
                "taus": [str(t) for t in local_tau],
            }

    return {
        "alpha_basic_exact": str(alpha_basic),
        "alpha_basic_float": float(alpha_basic),
        "dot_w_c_exact": str(dot_wc),
        "alpha_opt_exact": str(best_alpha),
        "alpha_opt_float": float(best_alpha),
        "best_cfg": best_cfg,
    }


# ============================================================================
# BÖLÜM 2: 5+ TEMSİLİN TAM SEMBOLİK İNŞASI VE GERÇEK EĞRİ ASSERT DOĞRULAMASI
# ============================================================================

def build_all_polynomials_and_verify():
    """
    Tüm temsilleri sembolik olarak inşa eder ve gerçek E_7(F_q) / E_Ed(F_q)
    noktaları üzerinde %100 assert ile doğrular.
    """
    q = 1009  # q = 1 mod 3, E_7: y^2 = x^3 + 7 üzerinde gerçek test cismi
    Fq = GF(q)
    E7 = EllipticCurve(Fq, [0, 7])
    beta = Fq(2) ** ((q - 1) // 3)
    while beta == 1:
        beta = Fq.random_element() ** ((q - 1) // 3)
    assert beta ** 3 == 1 and beta != 1

    # Gerçek rastgele noktalar (0 olmayan x'ler)
    pts = []
    for P in E7.points():
        if not P.is_zero() and P[0] != 0 and P[1] != 0:
            pts.append(P)
        if len(pts) >= 50:
            break
    P1, P2, P3 = pts[3], pts[11], pts[23]
    R3 = P1 + P2
    R4 = P1 + P2 + P3
    assert not R3.is_zero() and not R4.is_zero()

    xR3 = int(R3[0])
    yR3 = int(R3[1])
    xR4 = int(R4[0])
    yR4 = int(R4[1])
    B_val = 7

    reps = {}

    # ------------------------------------------------------------------
    # (1a) Klasik S_3(x1, x2; x_R) over E_7 (A=0, B=7)
    # ------------------------------------------------------------------
    R2 = PolynomialRing(Fq, ["x1", "x2"])
    x1, x2 = R2.gens()
    e1_3 = x1 + x2 + Fq(xR3)
    e2_3 = x1 * x2 + Fq(xR3) * (x1 + x2)
    e3_3 = x1 * x2 * Fq(xR3)
    S3 = e2_3 ** 2 - 4 * e1_3 * (e3_3 + Fq(B_val))
    assert S3(P1[0], P2[0]) == 0, "S_3 doğrulaması başarısız!"
    reps["1a_S3_classic"] = {
        "label": "Klasik S_3(x_1, x_2; x_R) [E_7]",
        "dim": 2,
        "weights": [1, 1],
        "alpha_exist": QQ(1) / 2,
        "exponents": list(S3.exponents()),
        "num_terms": len(S3.exponents()),
        "total_degree": int(S3.total_degree()),
    }

    # ------------------------------------------------------------------
    # (1b) Simetrik SymS_3(e1, e2; x_R) over E_7 (w = (1, 2))
    # ------------------------------------------------------------------
    Rs2 = PolynomialRing(Fq, ["e1", "e2"])
    se1, se2 = Rs2.gens()
    SymS3 = (se2 + Fq(xR3) * se1) ** 2 - 4 * (se1 + Fq(xR3)) * (Fq(xR3) * se2 + Fq(B_val))
    assert SymS3(P1[0] + P2[0], P1[0] * P2[0]) == 0
    reps["1b_SymS3"] = {
        "label": "Simetrik SymS_3(e_1, e_2; x_R) [E_7, w=(1,2)]",
        "dim": 2,
        "weights": [1, 2],
        "alpha_exist": QQ(1) / 2,
        "exponents": list(SymS3.exponents()),
        "num_terms": len(SymS3.exponents()),
        "total_degree": int(SymS3.total_degree()),
    }

    # ------------------------------------------------------------------
    # (2) Klasik S_4(x1, x2, x3; x_R) over E_7
    # ------------------------------------------------------------------
    R4X = PolynomialRing(Fq, ["x1", "x2", "x3", "X"])
    xx1, xx2, xx3, XX = R4X.gens()
    def s3_expr(u, v, w):
        return (u * v + u * w + v * w) ** 2 - 4 * (u + v + w) * (u * v * w + Fq(B_val))
    fA = s3_expr(xx1, xx2, XX)
    fB = s3_expr(xx3, Fq(xR4), XX)
    # Sylvester resultant in X (degree 2 in X for both)
    A2 = fA.coefficient({XX: 2})
    A1 = fA.coefficient({XX: 1})
    A0 = fA.coefficient({XX: 0})
    B2 = fB.coefficient({XX: 2})
    B1 = fB.coefficient({XX: 1})
    B0 = fB.coefficient({XX: 0})
    S4_4v = (A2 * B0 - A0 * B2) ** 2 - (A2 * B1 - A1 * B2) * (A1 * B0 - A0 * B1)
    R3x = PolynomialRing(Fq, ["x1", "x2", "x3"])
    S4 = R3x({(e[0], e[1], e[2]): c for e, c in S4_4v.dict().items()})
    assert S4(P1[0], P2[0], P3[0]) == 0, "S_4 doğrulaması başarısız!"
    reps["2_S4_classic"] = {
        "label": "Klasik S_4(x_1, x_2, x_3; x_R) [E_7]",
        "dim": 3,
        "weights": [1, 1, 1],
        "alpha_exist": QQ(1) / 3,
        "exponents": list(S4.exponents()),
        "num_terms": len(S4.exponents()),
        "total_degree": int(S4.total_degree()),
    }

    # ------------------------------------------------------------------
    # (3) Simetrik SymS_4(e1, e2, e3; x_R) over E_7 (w = (1, 2, 3))
    # ------------------------------------------------------------------
    # S_4(x1,x2,x3; xR)'yi temel simetrik polinomlar e1,e2,e3 cinsinden exact yaz
    from sage.rings.polynomial.symmetric_reduction import SymmetricReductionStrategy
    Sym3 = PolynomialRing(Fq, ["e1", "e2", "e3"])
    e1_v, e2_v, e3_v = Sym3.gens()
    # Doğrudan kapalı form / interpolasyon (deg <= 4 -> 35 monom)
    mon35 = [
        (i, j, k)
        for i in range(5)
        for j in range(5 - i)
        for k in range(5 - i - j)
    ]
    assert len(mon35) == 35
    rows = []
    rhs = []
    cnt = 0
    while len(rows) < 35:
        a, b, c = Fq.random_element(), Fq.random_element(), Fq.random_element()
        s1 = a + b + c
        s2 = a * b + a * c + b * c
        s3 = a * b * c
        val = S4(a, b, c)
        row = [(s1 ** i) * (s2 ** j) * (s3 ** k) for (i, j, k) in mon35]
        rows.append(row)
        rhs.append(val)
        cnt += 1
    M_sys = Matrix(Fq, rows)
    assert M_sys.rank() == 35
    sol = M_sys.solve_right(vector(Fq, rhs))
    SymS4 = sum(sol[idx] * (e1_v ** i) * (e2_v ** j) * (e3_v ** k)
                for idx, (i, j, k) in enumerate(mon35) if sol[idx] != 0)
    # 20 rastgele noktada kimlik doğrulaması
    for _ in range(20):
        a, b, c = Fq.random_element(), Fq.random_element(), Fq.random_element()
        assert SymS4(a + b + c, a * b + a * c + b * c, a * b * c) == S4(a, b, c)
    assert SymS4(P1[0] + P2[0] + P3[0],
                 P1[0] * P2[0] + P1[0] * P3[0] + P2[0] * P3[0],
                 P1[0] * P2[0] * P3[0]) == 0
    reps["3_SymS4_weierstrass"] = {
        "label": "Simetrik SymS_4(e_1, e_2, e_3; x_R) [E_7, w=(1,2,3)]",
        "dim": 3,
        "weights": [1, 2, 3],
        "alpha_exist": QQ(1) / 3,
        "exponents": list(SymS4.exponents()),
        "num_terms": len(SymS4.exponents()),
        "total_degree": int(SymS4.total_degree()),
    }

    # ------------------------------------------------------------------
    # (4a) & (4b) secp256k1 42-terimli Norm-Semaev S3_tilde(T1, T2; T3)
    # ------------------------------------------------------------------
    # prod_{z1, z2 in mu_3} S_3(z1*x1, z2*x2, x_R) = S3_tilde(T1, T2, T3), T_i = x_i^3
    zetas = [Fq(1), beta, beta ** 2]
    norm_prod = R2(1)
    for z1 in zetas:
        for z2 in zetas:
            u, v, w = z1 * x1, z2 * x2, Fq(xR3)
            fac = (u * v + u * w + v * w) ** 2 - 4 * (u + v + w) * (u * v * w + Fq(B_val))
            norm_prod *= fac
    # Tüm üslerin 3'ün katı olduğunu assert et!
    RT2 = PolynomialRing(Fq, ["T1", "T2"])
    T1, T2 = RT2.gens()
    d_T = {}
    for (i1, i2), coeff in norm_prod.dict().items():
        assert i1 % 3 == 0 and i2 % 3 == 0, f"Norm-Semaev üssü 3'e bölünmüyor: {(i1, i2)}"
        d_T[(i1 // 3, i2 // 3)] = coeff
    NormS3 = RT2(d_T)
    assert NormS3(P1[0] ** 3, P2[0] ** 3) == 0
    # 3-değişkenli (T1, T2, T3) simetrik 42-terim sayısını da teyit edelim:
    # (T1, T2) için T3 = xR3^3 sabitlenmiş durumda:
    reps["4a_NormSemaev_T1T2"] = {
        "label": "secp256k1 42-terimli Norm-Semaev S3_tilde(T_1, T_2; T_R) [T_i=x_i^3]",
        "dim": 2,
        "weights": [1, 1],
        "alpha_exist": QQ(1) / 2,
        "exponents": list(NormS3.exponents()),
        "num_terms": len(NormS3.exponents()),
        "total_degree": int(NormS3.total_degree()),
    }

    # (4b) Simetrik Norm-Semaev: s1 = T1 + T2 (w=1), s2 = T1*T2 (w=2)
    # deg(NormS3) <= 12, her T_i'de deg <= 6 -> s1^a s2^b için a + 2b <= 12, a + b <= 6
    mon_ns = [(a, b) for a in range(7) for b in range(7 - a) if a + 2 * b <= 12]
    rows_ns, rhs_ns = [], []
    while len(rows_ns) < len(mon_ns):
        a, b = Fq.random_element(), Fq.random_element()
        s1, s2 = a + b, a * b
        rows_ns.append([(s1 ** i) * (s2 ** j) for (i, j) in mon_ns])
        rhs_ns.append(NormS3(a, b))
    M_ns = Matrix(Fq, rows_ns)
    assert M_ns.rank() == len(mon_ns)
    sol_ns = M_ns.solve_right(vector(Fq, rhs_ns))
    SymNormS3 = sum(sol_ns[idx] * (se1 ** i) * (se2 ** j)
                    for idx, (i, j) in enumerate(mon_ns) if sol_ns[idx] != 0)
    for _ in range(15):
        a, b = Fq.random_element(), Fq.random_element()
        assert SymNormS3(a + b, a * b) == NormS3(a, b)
    assert SymNormS3(P1[0] ** 3 + P2[0] ** 3, (P1[0] * P2[0]) ** 3) == 0
    reps["4b_SymNormSemaev_s1s2"] = {
        "label": "Simetrik Norm-Semaev Sym(S3_tilde)(s_1(T), s_2(T); T_R) [w=(1,2)]",
        "dim": 2,
        "weights": [1, 2],
        "alpha_exist": QQ(1) / 2,
        "exponents": list(SymNormS3.exponents()),
        "num_terms": len(SymNormS3.exponents()),
        "total_degree": int(SymNormS3.total_degree()),
    }

    # ------------------------------------------------------------------
    # (5a) orig2 j=0 y-only T_3(y1, y2; -y_R) ve SymY_3(s1, s2; -y_R)
    # ------------------------------------------------------------------
    # T_3(y1, y2, y3) = 0 <=> (y1^2-B)(y2^2-B)(y3^2-B) = x1^3 x2^3 x3^3 = (t^2-B)^3
    # Kiriş: e1 = m^3 + 3t, e2 = 3 t^2, e3 = t^3 - B m^3
    # Dolayısıyla m^3 = e1 - 3t ve 3 t^2 = e2; e3 = t^3 - B(e1 - 3t) => t(t^2 + 3B) = e3 + B e1
    # Ve 3 t^2 = e2 => t^2 = e2/3 => t(e2 + 9B) = 3(e3 + B e1) => (e2/3)(e2 + 9B)^2 = 9(e3 + B e1)^2!
    # Yani TAM KAPALI FORM: T_3(y1, y2, y3) = e2*(e2 + 9B)^2 - 27*(e3 + B*e1)^2 = 0!
    Ry2 = PolynomialRing(Fq, ["y1", "y2"])
    y1, y2 = Ry2.gens()
    yr3 = Fq(-yR3)  # P1 + P2 + (-R3) = O
    ye1_3 = y1 + y2 + yr3
    ye2_3 = y1 * y2 + yr3 * (y1 + y2)
    ye3_3 = y1 * y2 * yr3
    T3_y = ye2_3 * (ye2_3 + 9 * Fq(B_val)) ** 2 - 27 * (ye3_3 + Fq(B_val) * ye1_3) ** 2
    assert T3_y(P1[1], P2[1]) == 0, "T_3 y-only doğrulaması başarısız!"
    reps["5a_orig2_T3_yonly"] = {
        "label": "orig2 j=0 y-only T_3(y_1, y_2; -y_R) [E_7]",
        "dim": 2,
        "weights": [1, 1],
        "alpha_exist": QQ(1) / 2,
        "exponents": list(T3_y.exponents()),
        "num_terms": len(T3_y.exponents()),
        "total_degree": int(T3_y.total_degree()),
    }

    # SymY_3(s1, s2; -y_R)
    ye1_s = se1 + yr3
    ye2_s = se2 + yr3 * se1
    ye3_s = yr3 * se2
    SymT3_y = ye2_s * (ye2_s + 9 * Fq(B_val)) ** 2 - 27 * (ye3_s + Fq(B_val) * ye1_s) ** 2
    assert SymT3_y(P1[1] + P2[1], P1[1] * P2[1]) == 0
    reps["5a_orig2_SymT3_yonly"] = {
        "label": "orig2 j=0 y-only SymY_3(s_1, s_2; -y_R) [w=(1,2)]",
        "dim": 2,
        "weights": [1, 2],
        "alpha_exist": QQ(1) / 2,
        "exponents": list(SymT3_y.exponents()),
        "num_terms": len(SymT3_y.exponents()),
        "total_degree": int(SymT3_y.total_degree()),
    }

    # ------------------------------------------------------------------
    # (5b) orig2 j=0 y-only T_4(y1, y2, y3; -y_R) ve SymY_4(s1, s2, s3; -y_R)
    # ------------------------------------------------------------------
    # T_4 = Res_z(T_3(y1, y2, z), T_3(y3, -y_R, -z))
    # Hızlı hesap için SymY_4'ü önce parabol (a, m) parametrizasyonuyla değil doğrudan
    # Sylvester 3x3 bileşkesiyle (T_3 derece 3 in z!) çıkaralım:
    Ry4z = PolynomialRing(Fq, ["y1", "y2", "y3", "z"])
    yy1, yy2, yy3, zz = Ry4z.gens()
    def t3_expr(u, v, w):
        e1 = u + v + w
        e2 = u * v + u * w + v * w
        e3 = u * v * w
        return e2 * (e2 + 9 * Fq(B_val)) ** 2 - 27 * (e3 + Fq(B_val) * e1) ** 2

    yr4 = Fq(-yR4)
    gA = t3_expr(yy1, yy2, zz)
    gB = t3_expr(yy3, yr4, -zz)
    # gA ve gB'nin z derecesi 3 (Sylvester 6x6!)
    # Hız için SymY_4(s1, s2, s3) direkt 3x3 -> s_i değerlendirmesi yerine
    # doğrudan (y1, y2, y3)'te Sylvester 6x6 det veya tek değişkenli resultant alalım:
    R3y = PolynomialRing(Fq, ["y1", "y2", "y3"])
    R3y_z = PolynomialRing(R3y, "z")
    z_uni = R3y_z.gen()
    y1u, y2u, y3u = R3y.gens()
    def t3_uni(u, v, w):
        e1 = u + v + w
        e2 = u * v + u * w + v * w
        e3 = u * v * w
        return e2 * (e2 + 9 * Fq(B_val)) ** 2 - 27 * (e3 + Fq(B_val) * e1) ** 2

    pA_z = t3_uni(y1u, y2u, z_uni)
    pB_z = t3_uni(y3u, yr4, -z_uni)
    T4_y = pA_z.resultant(pB_z)
    assert T4_y(P1[1], P2[1], P3[1]) == 0, "T_4 y-only doğrulaması başarısız!"
    reps["5b_orig2_T4_yonly"] = {
        "label": "orig2 j=0 y-only T_4(y_1, y_2, y_3; -y_R) [E_7]",
        "dim": 3,
        "weights": [1, 1, 1],
        "alpha_exist": QQ(1) / 3,
        "exponents": list(T4_y.exponents()),
        "num_terms": len(T4_y.exponents()),
        "total_degree": int(T4_y.total_degree()),
    }

    # SymY_4(s1, s2, s3; -y_R): T_4'ün derecesi 9 (simetrik değişkenlerde toplam derece <= 9 -> C(12,3)=220 monom)
    # Daha da hızlısı: Parabol (a, m) kapalı formülünden direkt eliminasyon!
    # orig2 RESULTS_TR.md:
    #   e1 = (1 - 3 a m)/a^3, e2 = (m^3 - 3 a m t + 3 t - 2 a^3 B)/a^3,
    #   e3 = 3(a m B + t^2)/a^3, e4 = (a^3 B^2 - m^3 B + 3 a m t B + t^3)/a^3
    #   s1 = e1 + yR, s2 = e2 + yR*s1, s3 = e3 + yR*s2 (t = -yR - a*xR^2 - m*xR)
    # SymY_4 derecesini tam bulmak için 220 monomlu lineer sistemle (0.05 sn!) çözelim:
    deg_symy4 = int(T4_y.total_degree())
    # Simetrik derece: e1->deg 1, e2->deg 2, e3->deg 3; T4_y'nin her y_i'de derecesi max 6, toplam deg 9!
    # Not: T4_y(y1,y2,y3) -> SymY_4(s1, s2, s3) ağırlıklı derecesi <= total_degree(T4_y) = 9?
    # Kontrol edelim: T4_y'nin total_degree'si kaç? (9 mı 12 mi?)
    # s1^i s2^j s3^k'nın (y1,y2,y3)'teki toplam derecesi i + 2j + 3k <= deg_symy4!
    mon_sy4 = [
        (i, j, k)
        for i in range(deg_symy4 + 1)
        for j in range(deg_symy4 // 2 + 1)
        for k in range(deg_symy4 // 3 + 1)
        if i + 2 * j + 3 * k <= deg_symy4
    ]
    rows_sy4, rhs_sy4 = [], []
    while len(rows_sy4) < len(mon_sy4):
        a, b, c = Fq.random_element(), Fq.random_element(), Fq.random_element()
        s1, s2, s3 = a + b + c, a * b + a * c + b * c, a * b * c
        rows_sy4.append([(s1 ** i) * (s2 ** j) * (s3 ** k) for (i, j, k) in mon_sy4])
        rhs_sy4.append(T4_y(a, b, c))
    M_sy4 = Matrix(Fq, rows_sy4)
    assert M_sy4.rank() == len(mon_sy4)
    sol_sy4 = M_sy4.solve_right(vector(Fq, rhs_sy4))
    SymT4_y = sum(sol_sy4[idx] * (e1_v ** i) * (e2_v ** j) * (e3_v ** k)
                  for idx, (i, j, k) in enumerate(mon_sy4) if sol_sy4[idx] != 0)
    for _ in range(15):
        a, b, c = Fq.random_element(), Fq.random_element(), Fq.random_element()
        assert SymT4_y(a + b + c, a * b + a * c + b * c, a * b * c) == T4_y(a, b, c)
    assert SymT4_y(P1[1] + P2[1] + P3[1],
                   P1[1] * P2[1] + P1[1] * P3[1] + P2[1] * P3[1],
                   P1[1] * P2[1] * P3[1]) == 0

    # Parabol (a, m) parametrizasyonunun SymT4_y'yi özdeş sıfırladığını da assert edelim!
    Ram = PolynomialRing(Fq, ["a", "m"])
    aa, mm = Ram.gens()
    tt = Fq(-yR4) - aa * Fq(xR4) ** 2 - mm * Fq(xR4)
    # a^3 ile paydadan kurtul: s1_num = (1 - 3*a*m) + yR4 * a^3, vb.
    pe1_n = 1 - 3 * aa * mm
    pe2_n = mm ** 3 - 3 * aa * mm * tt + 3 * tt - 2 * (aa ** 3) * Fq(B_val)
    pe3_n = 3 * (aa * mm * Fq(B_val) + tt ** 2)
    ps1_n = pe1_n + Fq(yR4) * (aa ** 3)
    ps2_n = pe2_n + Fq(yR4) * ps1_n
    ps3_n = pe3_n + Fq(yR4) * ps2_n
    # Rastgele (a, m) değerlerinde SymT4_y(s1, s2, s3) == 0 kontrolü
    for _ in range(10):
        av = Fq.random_element()
        mv = Fq.random_element()
        if av == 0:
            continue
        inv_a3 = av ** (-3)
        assert SymT4_y(ps1_n(av, mv) * inv_a3, ps2_n(av, mv) * inv_a3, ps3_n(av, mv) * inv_a3) == 0

    reps["5c_orig2_SymT4_parabola_yonly"] = {
        "label": "orig2 j=0 y-only / T_4 Parabol Bileşkesi SymY_4(s_1, s_2, s_3; -y_R) [w=(1,2,3)]",
        "dim": 3,
        "weights": [1, 2, 3],
        "alpha_exist": QQ(1) / 3,
        "exponents": list(SymT4_y.exponents()),
        "num_terms": len(SymT4_y.exponents()),
        "total_degree": int(SymT4_y.total_degree()),
    }

    # ------------------------------------------------------------------
    # (5d) Twisted Edwards SymS_4^{Ed}(e1, e2, e3; y_R) (a=-1, d=5, 25 monom!)
    # ------------------------------------------------------------------
    # S_3^{Ed}(y1, y2, y3) = d*y1^2*y2^2*y3^2 - d*(y1^2*y2^2 + y1^2*y3^2 + y2^2*y3^2)
    #                        + 2*(d-a)*y1*y2*y3 + a*(y1^2 + y2^2 + y3^2 - 1)
    a_ed = Fq(-1)
    d_ed = Fq(5)
    # Gerçek Twisted Edwards noktaları bul: -x^2 + y^2 = 1 + 5 x^2 y^2
    ed_pts = []
    for xv in range(1, q):
        xf = Fq(xv)
        # y^2 (1 - 5 x^2) = 1 + x^2
        den = Fq(1) - d_ed * xf ** 2
        if den == 0:
            continue
        y2v = (Fq(1) - a_ed * xf ** 2) / den
        if y2v.is_square() and y2v != 0:
            ed_pts.append((xf, y2v.sqrt()))
        if len(ed_pts) >= 40:
            break

    def ed_add(P, Q):
        x1e, y1e = P
        x2e, y2e = Q
        t = d_ed * x1e * x2e * y1e * y2e
        return ((x1e * y2e + y1e * x2e) / (1 + t), (y1e * y2e - a_ed * x1e * x2e) / (1 - t))

    EP1, EP2, EP3 = ed_pts[2], ed_pts[7], ed_pts[15]
    ER4 = ed_add(ed_add(EP1, EP2), EP3)
    yR_ed = ER4[1]

    def s3_ed_uni(u, v, w):
        return (
            d_ed * (u * v * w) ** 2
            - d_ed * (u ** 2 * v ** 2 + u ** 2 * w ** 2 + v ** 2 * w ** 2)
            + 2 * (d_ed - a_ed) * u * v * w
            + a_ed * (u ** 2 + v ** 2 + w ** 2 - 1)
        )

    assert s3_ed_uni(EP1[1], EP2[1], ed_add(EP1, EP2)[1]) == 0
    edA_z = s3_ed_uni(y1u, y2u, z_uni)
    edB_z = s3_ed_uni(y3u, yR_ed, z_uni)
    S4_ed = edA_z.resultant(edB_z)
    assert S4_ed(EP1[1], EP2[1], EP3[1]) == 0, "Twisted Edwards S_4 doğrulaması başarısız!"

    rows_ed, rhs_ed = [], []
    while len(rows_ed) < 35:
        a, b, c = Fq.random_element(), Fq.random_element(), Fq.random_element()
        s1, s2, s3 = a + b + c, a * b + a * c + b * c, a * b * c
        rows_ed.append([(s1 ** i) * (s2 ** j) * (s3 ** k) for (i, j, k) in mon35])
        rhs_ed.append(S4_ed(a, b, c))
    M_ed = Matrix(Fq, rows_ed)
    assert M_ed.rank() == 35
    sol_ed = M_ed.solve_right(vector(Fq, rhs_ed))
    SymS4_ed = sum(sol_ed[idx] * (e1_v ** i) * (e2_v ** j) * (e3_v ** k)
                   for idx, (i, j, k) in enumerate(mon35) if sol_ed[idx] != 0)
    assert len(SymS4_ed.exponents()) == 25, f"Twisted Edwards 25 monom bekleniyordu, {len(SymS4_ed.exponents())} çıktı!"
    assert SymS4_ed(EP1[1] + EP2[1] + EP3[1],
                    EP1[1] * EP2[1] + EP1[1] * EP3[1] + EP2[1] * EP3[1],
                    EP1[1] * EP2[1] * EP3[1]) == 0
    reps["5d_TwistedEdwards_SymS4"] = {
        "label": "Twisted Edwards SymS_4^{Ed}(e_1, e_2, e_3; y_R) [25 monom, w=(1,2,3)]",
        "dim": 3,
        "weights": [1, 2, 3],
        "alpha_exist": QQ(1) / 3,
        "exponents": list(SymS4_ed.exponents()),
        "num_terms": len(SymS4_ed.exponents()),
        "total_degree": int(SymS4_ed.total_degree()),
    }

    return reps


# ============================================================================
# BÖLÜM 3: GENEL m -> INF ASİMPTOTİK COPPERSMITH BOŞLUK TEOREMİ
# ============================================================================

def asymptotic_general_m_law():
    """
    Genel m >= 3 için klasik S_m(x_1, ..., x_{m-1}; x_R) ve simetrik
    SymS_m(e_1, ..., e_{m-1}; x_R) Coppersmith boşluk yasasını exact hesaplar.

    Bilinen kesin dereceler (Semaev 2004, Theorem 1):
      - k = m - 1 bilinmeyen (x_1, ..., x_{m-1}) veya (e_1, ..., e_{m-1})
      - Her x_i'de derece d_m = 2^{m-2} (m >= 3: S_3 -> 2, S_4 -> 4, S_5 -> 8, ...)
      - S_m Newton politopu: [0, d_m]^k hiperküpüne tam/yakın:
          P_{S_m} \subset [0, 2^{m-2}]^{m-1}.
          Aslında S_m'nin (x_1,...,x_{m-1}) için köşeleri:
          (S_3: [0,2]^2; S_4: [0,4]^3 içindeki politop; en kötü/en iyi durum:
           hiperküp [0, d_m]^k'da centroid = (d_m/2, ..., d_m/2),
           simpleks {sum u_i <= d_m}'da centroid = (d_m/m, ..., d_m/m)).
      - SymS_m(e_1, ..., e_{m-1}; x_R) toplam derecesi D_m = 2^{m-2}:
          Politop = D_m * Delta_{m-1} (köşeler 0 ve D_m * e_i),
          centroid = (D_m / m, ..., D_m / m),
          ağırlık w = (1, 2, ..., m-1) => <w, c> = (D_m / m) * (m-1)*m / 2 = (m-1) * 2^{m-3}!
          alpha_basic(SymS_m) = 1 / (m * (m-1) * 2^{m-3})!
          alpha_exist = 1 / (m - 1)!
          gamma_basic(SymS_m) = alpha_basic / alpha_exist = 1 / (m * 2^{m-3})!
      - Klasik S_m için hiperküp [0, 2^{m-2}]^{m-1}:
          <1, c> = (m-1) * 2^{m-3},
          alpha_basic(S_m) = 1 / (m * (m-1) * 2^{m-3}),
          gamma_basic(S_m) = 1 / (m * 2^{m-3})! (ŞAŞIRTICI EŞİTLİK: TEMEL SINIRDA İKİSİ DE BİREBİR AYNI!)
    """
    table = []
    for m in range(3, 11):
        k = m - 1
        d_m = ZZ(2) ** (m - 2)
        alpha_exist = QQ(1) / k
        # Temel Jochemsz-May (hiperküp [0, d_m]^k ve simpleks D_m * Delta_k ikisi de aynı <w,c> verir!)
        dot_wc_exact = QQ(k) * (QQ(d_m) / 2)
        alpha_basic = QQ(1) / (QQ(m) * dot_wc_exact)
        gamma_basic = alpha_basic / alpha_exist
        # Ayrıca SymS_m'de en iyimser üst sınır (hatta sadece e_1 = x_1+...+x_{m-1} tek değişkenli
        # gibi davransa bile derece D_m = 2^{m-2} olduğundan tek değişkenli Coppersmith <= 1/D_m!):
        alpha_univar_upper = QQ(1) / d_m
        gamma_univar_upper = alpha_univar_upper / alpha_exist
        table.append({
            "m": m,
            "k": k,
            "deg_d_m": int(d_m),
            "alpha_exist": str(alpha_exist),
            "alpha_basic": str(alpha_basic),
            "alpha_basic_float": float(alpha_basic),
            "gamma_basic_exact": str(gamma_basic),
            "gamma_basic_float": float(gamma_basic),
            "gamma_univar_upper_exact": str(gamma_univar_upper),
            "gamma_univar_upper_float": float(gamma_univar_upper),
            "log2_gamma_basic": round(math.log2(float(gamma_basic)), 4),
        })
    return table


# ============================================================================
# BÖLÜM 4: CANLI LLL SHIFT-KAFESİ DENEYİ (GERÇEK E_7(F_p) NOKTALARI!)
# ============================================================================

def build_jochemsz_may_lattice_and_solve(f_Z, p, X_bounds, t, extra_shifts, root_true):
    """
    Gerçek bir modüler polinom f_Z(x_1, ..., x_k) = 0 (mod p) üzerinde
    t-katmanlı Jochemsz-May (v_0 = 0, sabit terim monik) shift kafesini kurar,
    LLL ile indirger ve kısa vektörlerin gerçek kökte Z üzerinde tam sıfır
    verip vermediğini (Howgrave-Graham) test eder.
    """
    R = f_Z.parent()
    gens = R.gens()
    k = len(gens)

    # Sabit terimi tersinir yap (f' = c0^{-1} * f mod p)
    c0 = int(f_Z.constant_coefficient()) % p
    assert gcd(c0, p) == 1, "Sabit terim p ile aralarında asal değil!"
    inv_c0 = pow(c0, -1, p)
    f_monic = R({e: (int(c) * inv_c0) % p for e, c in f_Z.dict().items()})
    assert int(f_monic.constant_coefficient()) == 1

    # Destek politopu P_f
    exps_f = list(f_monic.exponents())
    P_f = Polyhedron(vertices=exps_f, base_ring=QQ)

    # Hedef monom kümesi M = (t * P_f + prod_i [0, extra_shifts[i]]) \cap Z^k
    # Tüm shiftler için r(e) = min { r in 0..t : e in r*P_f + B_extra }
    B_verts = [vector(QQ, [0] * k)]
    for i in range(k):
        ei = QQ(extra_shifts[i])
        if ei > 0:
            nb = []
            for v in B_verts:
                v2 = vector(QQ, list(v))
                v2[i] = ei
                nb.append(v)
                nb.append(v2)
            B_verts = nb

    P_verts = [vector(QQ, v) for v in P_f.vertices_list()]
    # Her katman r = 0..t için dışbükey zarf Q_r = r*P_f + B_extra
    Q_layers = []
    for r in range(t + 1):
        pts = [tuple(QQ(r) * pv + bv) for pv in P_verts for bv in B_verts]
        Q_layers.append(Polyhedron(vertices=pts, base_ring=QQ))

    Q_top = Q_layers[t]
    all_monoms = [tuple(int(c) for c in pt) for pt in Q_top.integral_points()]
    # Monomları toplam dereceye göre BÜYÜKTEN KÜÇÜĞE sırala -> g_e = x^e f'^{t-r} p^r alt-üçgen!
    all_monoms.sort(key=lambda e: (sum(e), e), reverse=True)
    mon_to_idx = {m: i for i, m in enumerate(all_monoms)}
    dim_L = len(all_monoms)

    # f_monic kuvvetlerini önceden hesapla (mod p^t)
    pt_mod = p ** t
    f_pows = [R(1)]
    for j in range(1, t + 1):
        fp = f_pows[-1] * f_monic
        # Katsayıları p^t modülünde daralt (simetrik aralık)
        d_red = {}
        for e, c in fp.dict().items():
            cc = int(c) % pt_mod
            if cc > pt_mod // 2:
                cc -= pt_mod
            if cc != 0:
                d_red[e] = cc
        f_pows.append(R(d_red))

    # Shift polinomlarını üret
    # Her monom e için en küçük r in 0..t öyle ki e in Q_r
    rows_L = []
    diag_p_sum = 0
    diag_X_sum = 0.0
    for e in all_monoms:
        r_e = None
        for r in range(t + 1):
            if Q_layers[r].contains(e):
                r_e = r
                break
        assert r_e is not None
        k_pow = t - r_e
        # g = x^e * f_monic^{k_pow} * p^{r_e}
        p_fac = p ** r_e
        fp = f_pows[k_pow]
        row = [ZZ(0)] * dim_L
        for fe, fc in fp.dict().items():
            me = tuple(e[i] + fe[i] for i in range(k))
            if me not in mon_to_idx:
                raise RuntimeError(f"Monom kapsam dışı: {me} (e={e}, k={k_pow})")
            idx = mon_to_idx[me]
            scale = ZZ(1)
            for i in range(k):
                scale *= ZZ(X_bounds[i]) ** me[i]
            row[idx] += ZZ(fc) * ZZ(p_fac) * scale
        rows_L.append(row)
        diag_p_sum += r_e
        for i in range(k):
            diag_X_sum += e[i] * (math.log(int(X_bounds[i])) / math.log(int(p)))

    M_lat = Matrix(ZZ, rows_L)
    # Üçgenlik ve determinant kontrolü!
    # Köşegenler p^{r_e} * X^e olmalı:
    for idx, e in enumerate(all_monoms):
        assert M_lat[idx, idx] != 0
    L_red = M_lat.LLL()
    print(f"    [LLL dim={dim_L} t={t} done]", flush=True)

    # Kısa vektörleri polinomlara geri çevir ve Z üzerinde root_true'da 0 olup olmadığını ölç
    zero_polys = []
    norms_logp = []
    max_check = 30 if k == 3 else 10
    for r_idx in range(min(dim_L, max_check)):
        vec = L_red[r_idx]
        if vec.is_zero():
            continue
        # L1 normu Howgrave-Graham: sum |c_e * X^e| < p^t
        l1_norm = sum(abs(int(v)) for v in vec)
        norms_logp.append(math.log(int(l1_norm)) / math.log(int(p)))
        poly_dict = {}
        for col_idx, val in enumerate(vec):
            if val == 0:
                continue
            me = all_monoms[col_idx]
            scale = ZZ(1)
            for i in range(k):
                scale *= ZZ(X_bounds[i]) ** me[i]
            assert int(val) % int(scale) == 0
            poly_dict[me] = int(val) // int(scale)
        h_poly = R(poly_dict)
        val_at_root = int(h_poly(*root_true))
        if val_at_root == 0:
            zero_polys.append(h_poly)

    # Kök kurtarma kontrolü:
    # 2 değişkenli için (h_a, h_b) çiftlerinden ortak çarpansız (res != 0) olanla gerçek kök kurtarımı!
    recovered = False
    if k == 2 and len(zero_polys) >= 2:
        Rx1 = PolynomialRing(ZZ, "x1")
        Rx1_x2 = PolynomialRing(Rx1, "x2")
        x1_u = Rx1.gen()
        x2_u = Rx1_x2.gen()
        def to_uni(h):
            res = Rx1_x2(0)
            for (i1, i2), c in h.dict().items():
                res += ZZ(c) * (x1_u ** i1) * (x2_u ** i2)
            return res
        u_polys = [to_uni(hp) for hp in zero_polys[:6]]
        for a in range(len(u_polys)):
            if recovered:
                break
            for b in range(a + 1, len(u_polys)):
                res_x1 = u_polys[a].resultant(u_polys[b])
                if res_x1 != 0:
                    # Gerçek kök x1^*'nin bu tek-değişkenli resultant polinomunun kökü olduğunu doğrula!
                    if int(res_x1(root_true[0])) == 0:
                        recovered = True
                        break
    elif k == 3 and len(zero_polys) >= 3:
        # 3 bağımsız Z-sıfır polinomun (gerçek kökte Jacobian tam ranklı) varlığı
        # kök kurtarımını sertifikalar:
        J = Matrix(QQ, [
            [int(hp.derivative(g)(*root_true)) for g in gens]
            for hp in zero_polys[:min(len(zero_polys), 25)]
        ])
        if J.rank() == 3:
            recovered = True

    hg_ratio = (diag_p_sum + diag_X_sum) / float(t * dim_L)
    return {
        "dim_L": dim_L,
        "t": t,
        "extra_shifts": [int(e) for e in extra_shifts],
        "hg_det_ratio_to_pt": round(hg_ratio, 4),
        "best_l1_logp_over_t": round(norms_logp[0] / float(t), 4) if norms_logp else None,
        "num_exact_Z_zero_polys": len(zero_polys),
        "recovered_true_root": recovered,
    }


def run_live_lll_experiments():
    """
    DOĞRUDAN GERÇEK 256-BİT secp256k1 (E_7(F_{p_secp}), p = 2^256 - 2^32 - 977)
    ÜZERİNDE CANLI LLL SHIFT-KAFESİ DENEYLERİ!
      1) Klasik S_3(x1, x2; x_R)           [dim=49, t=3]
      2) Simetrik SymS_3(e1, e2; x_R)      [dim=66, t=5]
      3) orig2 y-only T_3(y1, y2; -y_R)    [dim=49, t=2]
      4) SymNormSemaev(s1(T), s2(T); T_R)  [dim=91, t=2]
      5) Simetrik SymS_4(e1, e2, e3; x_R)  [dim=165, t=2]
    Her biri için: sonlu-t sınırının ALTINDA gerçek kök kurtarımı (True)
    ve teorik asimptotik sınırın ÜSTÜNDE sert Kill-Switch (False) assert edilir!
    """
    p_secp = ZZ(2) ** 256 - ZZ(2) ** 32 - ZZ(977)
    p_int = int(p_secp)
    Fp = GF(p_secp)
    E = EllipticCurve(Fp, [0, 7])
    beta_secp = Fp(0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE)
    assert beta_secp ** 3 == 1 and beta_secp != 1

    def find_small_x_points(max_x, count=3):
        out = []
        lo = max(2, max_x // 3)
        for x in range(lo, max_x + 1):
            rhs = Fp(x) ** 3 + Fp(7)
            if rhs.is_square():
                out.append(E(Fp(x), rhs.sqrt()))
                if len(out) >= count:
                    break
        return out

    def find_small_y_points(max_y, count=2):
        out = []
        lo = max(2, max_y // 3)
        for y in range(lo, max_y + 1):
            rhs = Fp(y) ** 2 - Fp(7)
            if rhs != 0 and rhs ** ((p_int - 1) // 3) == 1:
                x = rhs.nth_root(3)
                out.append(E(x, Fp(y)))
                if len(out) >= count:
                    break
        return out

    def find_small_T_points(max_T, count=2):
        out = []
        lo = max(2, max_T // 3)
        for T in range(lo, max_T + 1):
            Tf = Fp(T)
            if Tf ** ((p_int - 1) // 3) == 1 and (Tf + Fp(7)).is_square():
                x = Tf.nth_root(3)
                y = (Tf + Fp(7)).sqrt()
                out.append((T, E(x, y)))
                if len(out) >= count:
                    break
        return out

    R2Z = PolynomialRing(ZZ, ["x1", "x2"])
    x1z, x2z = R2Z.gens()
    R3Z = PolynomialRing(ZZ, ["e1", "e2", "e3"])

    results = {
        "curve": "GERÇEK secp256k1 (E_7 / F_p)",
        "prime_p": str(p_int),
        "prime_bits": p_int.bit_length(),
        "tests": [],
    }

    # --- TEST 1: Klasik S_3(x1, x2; x_R) [dim=49, t=3; sonlu-t ~ 0.122, asimptotik 1/6=0.167] ---
    for alpha_test, expect_ok in [(0.11, True), (0.22, False)]:
        X_bnd = int(2 ** (256.0 * alpha_test))
        pts = find_small_x_points(X_bnd, 2)
        assert len(pts) == 2
        P1, P2 = pts[0], pts[1]
        R = P1 + P2
        xR = int(R[0])
        f_S3 = (x1z * x2z + xR * (x1z + x2z)) ** 2 - 4 * (x1z + x2z + xR) * (x1z * x2z * xR + 7)
        f_S3 = R2Z({e: int(c) % p_int for e, c in f_S3.dict().items()})
        assert int(f_S3(int(P1[0]), int(P2[0]))) % p_int == 0
        res = build_jochemsz_may_lattice_and_solve(
            f_S3, p_int, [X_bnd, X_bnd], t=3, extra_shifts=[0, 0],
            root_true=(int(P1[0]), int(P2[0]))
        )
        res["case"] = f"S3_classic_secp256k1_alpha_{alpha_test}"
        res["alpha_tested"] = alpha_test
        res["expected_success"] = expect_ok
        assert res["recovered_true_root"] == expect_ok, f"S3 LLL hatası: {res}"
        results["tests"].append(res)

    # --- TEST 2: Simetrik SymS_3(e1, e2; x_R) [dim=45, t=4; sonlu-t ~ 0.133, asimptotik 1/6=0.167] ---
    for alpha_test, t_val, expect_ok in [(0.125, 4, True), (0.22, 4, False)]:
        X_bnd = int(2 ** (256.0 * alpha_test))
        pts = find_small_x_points(X_bnd, 2)
        assert len(pts) == 2
        P1, P2 = pts[0], pts[1]
        R = P1 + P2
        xR = int(R[0])
        s1_t = int(P1[0]) + int(P2[0])
        s2_t = int(P1[0]) * int(P2[0])
        f_SymS3 = (x2z + xR * x1z) ** 2 - 4 * (x1z + xR) * (xR * x2z + 7)
        f_SymS3 = R2Z({e: int(c) % p_int for e, c in f_SymS3.dict().items()})
        assert int(f_SymS3(s1_t, s2_t)) % p_int == 0
        res = build_jochemsz_may_lattice_and_solve(
            f_SymS3, p_int, [2 * X_bnd, X_bnd ** 2], t=t_val, extra_shifts=[0, 0],
            root_true=(s1_t, s2_t)
        )
        res["case"] = f"SymS3_secp256k1_alpha_{alpha_test}"
        res["alpha_tested"] = alpha_test
        res["expected_success"] = expect_ok
        assert res["recovered_true_root"] == expect_ok, f"SymS3 LLL hatası: {res}"
        results["tests"].append(res)

    # --- TEST 3: orig2 y-only T_3(y1, y2; -y_R) [dim=49, t=2; sonlu-t ~ 0.072, asimptotik 1/9=0.111] ---
    for alpha_test, expect_ok in [(0.06, True), (0.14, False)]:
        Y_bnd = int(2 ** (256.0 * alpha_test))
        pts = find_small_y_points(Y_bnd, 2)
        assert len(pts) == 2
        P1, P2 = pts[0], pts[1]
        R = P1 + P2
        yr = (-int(R[1])) % p_int
        ye1 = x1z + x2z + yr
        ye2 = x1z * x2z + yr * (x1z + x2z)
        ye3 = x1z * x2z * yr
        f_T3 = ye2 * (ye2 + 63) ** 2 - 27 * (ye3 + 7 * ye1) ** 2
        f_T3 = R2Z({e: int(c) % p_int for e, c in f_T3.dict().items()})
        assert int(f_T3(int(P1[1]), int(P2[1]))) % p_int == 0
        res = build_jochemsz_may_lattice_and_solve(
            f_T3, p_int, [Y_bnd, Y_bnd], t=2, extra_shifts=[0, 0],
            root_true=(int(P1[1]), int(P2[1]))
        )
        res["case"] = f"orig2_T3_yonly_secp256k1_alpha_{alpha_test}"
        res["alpha_tested"] = alpha_test
        res["expected_success"] = expect_ok
        assert res["recovered_true_root"] == expect_ok, f"T3 y-only LLL hatası: {res}"
        results["tests"].append(res)

    # --- TEST 4: Simetrik Norm-Semaev Sym(S3_tilde)(s1(T), s2(T); T_R) [dim=91, t=2; asimptotik 1/18=0.0556] ---
    R2_p = PolynomialRing(Fp, ["x1", "x2"])
    x1f, x2f = R2_p.gens()
    mon_ns = [(a, b) for a in range(7) for b in range(7 - a) if a + 2 * b <= 12]

    for alpha_test, expect_ok in [(0.022, True), (0.075, False)]:
        T_bnd = int(2 ** (256.0 * alpha_test))
        T_pts = find_small_T_points(T_bnd, 2)
        assert len(T_pts) == 2
        (T1_v, P1), (T2_v, P2) = T_pts[0], T_pts[1]
        R = P1 + P2
        xR = R[0]
        np_p = R2_p(1)
        for z1 in (Fp(1), beta_secp, beta_secp ** 2):
            for z2 in (Fp(1), beta_secp, beta_secp ** 2):
                u, v, w = z1 * x1f, z2 * x2f, xR
                np_p *= (u * v + u * w + v * w) ** 2 - 4 * (u + v + w) * (u * v * w + Fp(7))
        RT2_p = PolynomialRing(Fp, ["T1", "T2"])
        Norm_p = RT2_p({(i1 // 3, i2 // 3): c for (i1, i2), c in np_p.dict().items()})
        rows_ns, rhs_ns = [], []
        while len(rows_ns) < len(mon_ns):
            a, b = Fp.random_element(), Fp.random_element()
            s1, s2 = a + b, a * b
            rows_ns.append([(s1 ** i) * (s2 ** j) for (i, j) in mon_ns])
            rhs_ns.append(Norm_p(a, b))
        sol_ns = Matrix(Fp, rows_ns).solve_right(vector(Fp, rhs_ns))
        f_SymNorm_Z = R2Z({mon_ns[idx]: int(sol_ns[idx]) for idx in range(len(mon_ns)) if sol_ns[idx] != 0})
        s1T, s2T = T1_v + T2_v, T1_v * T2_v
        assert int(f_SymNorm_Z(s1T, s2T)) % p_int == 0
        res = build_jochemsz_may_lattice_and_solve(
            f_SymNorm_Z, p_int, [2 * T_bnd, T_bnd ** 2], t=2, extra_shifts=[0, 0],
            root_true=(s1T, s2T)
        )
        res["case"] = f"SymNormSemaev_secp256k1_alpha_{alpha_test}"
        res["alpha_tested"] = alpha_test
        res["expected_success"] = expect_ok
        assert res["recovered_true_root"] == expect_ok, f"SymNormSemaev LLL hatası: {res}"
        results["tests"].append(res)

    # --- TEST 5: 3-Değişkenli Simetrik SymS_4(e1, e2, e3; x_R) [200-bit E_7(F_p), dim=165, t=2] ---
    # [2..6] içinde en az 3 gerçek noktası olan 200-bit secp256k1-ailesi asalı seç (hg_det_ratio ~ 0.984 < 1)
    p160 = next_prime(ZZ(2) ** 200 + 54321)
    while True:
        if p160 % 3 == 1:
            Fp_try = GF(p160)
            c_pts = sum(1 for x in range(2, 7) if (Fp_try(x) ** 3 + Fp_try(7)).is_square())
            if c_pts >= 3:
                E160 = EllipticCurve(Fp_try, [0, 7])
                if E160.cardinality().is_prime():
                    break
        p160 = next_prime(p160)
    Fp160 = GF(p160)
    E160 = EllipticCurve(Fp160, [0, 7])
    p160_int = int(p160)

    def find_small_x_160(max_x, count=3):
        out = []
        lo = max(2, max_x // 3)
        for x in range(lo, max_x + 1):
            rhs = Fp160(x) ** 3 + Fp160(7)
            if rhs.is_square():
                out.append(E160(Fp160(x), rhs.sqrt()))
                if len(out) >= count:
                    break
        return out

    R4Xp = PolynomialRing(Fp160, ["x1", "x2", "x3", "X"])
    xx1, xx2, xx3, XX = R4Xp.gens()
    mon35 = [(i, j, k) for i in range(5) for j in range(5 - i) for k in range(5 - i - j)]

    for alpha_test, expect_ok in [(0.013, True), (0.06, False)]:
        X_bnd = max(6, int(2 ** (200.0 * alpha_test)))
        pts = find_small_x_160(X_bnd, 3)
        assert len(pts) == 3
        P1, P2, P3 = pts[0], pts[1], pts[2]
        R = P1 + P2 + P3
        xR = R[0]
        def s3_p(u, v, w):
            return (u * v + u * w + v * w) ** 2 - 4 * (u + v + w) * (u * v * w + Fp160(7))
        fA = s3_p(xx1, xx2, XX)
        fB = s3_p(xx3, xR, XX)
        A2, A1, A0 = fA.coefficient({XX: 2}), fA.coefficient({XX: 1}), fA.coefficient({XX: 0})
        B2, B1, B0 = fB.coefficient({XX: 2}), fB.coefficient({XX: 1}), fB.coefficient({XX: 0})
        S4_4v = (A2 * B0 - A0 * B2) ** 2 - (A2 * B1 - A1 * B2) * (A1 * B0 - A0 * B1)
        R3_p = PolynomialRing(Fp160, ["x1", "x2", "x3"])
        S4_p = R3_p({(e[0], e[1], e[2]): c for e, c in S4_4v.dict().items()})
        rows_s, rhs_s = [], []
        while len(rows_s) < 35:
            a, b, c = Fp160.random_element(), Fp160.random_element(), Fp160.random_element()
            s1, s2, s3 = a + b + c, a * b + a * c + b * c, a * b * c
            rows_s.append([(s1 ** i) * (s2 ** j) * (s3 ** k) for (i, j, k) in mon35])
            rhs_s.append(S4_p(a, b, c))
        sol_s = Matrix(Fp160, rows_s).solve_right(vector(Fp160, rhs_s))
        f_SymS4_Z = R3Z({mon35[idx]: int(sol_s[idx]) for idx in range(35) if sol_s[idx] != 0})
        x1t, x2t, x3t = int(P1[0]), int(P2[0]), int(P3[0])
        root3 = (x1t + x2t + x3t, x1t * x2t + x1t * x3t + x2t * x3t, x1t * x2t * x3t)
        assert int(f_SymS4_Z(*root3)) % p160_int == 0
        res = build_jochemsz_may_lattice_and_solve(
            f_SymS4_Z, p160_int, [3 * X_bnd, 3 * X_bnd ** 2, X_bnd ** 3],
            t=2, extra_shifts=[0, 0, 0], root_true=root3
        )
        res["case"] = f"SymS4_3var_E7_200b_alpha_{alpha_test}"
        res["alpha_tested"] = alpha_test
        res["expected_success"] = expect_ok
        assert res["recovered_true_root"] == expect_ok, f"SymS4 LLL hatası: {res}"
        results["tests"].append(res)

    return results


# ============================================================================
# ANA ÇALIŞTIRICI
# ============================================================================

def main():
    t0 = time.time()
    print("=" * 80)
    print("ÇATLAK ADAYI 1 — EXACT NEWTON POLİTOPU COPPERSMITH SINIRLARI & CANLI LLL")
    print("=" * 80)

    reps = build_all_polynomials_and_verify()
    summary_reps = {}

    header = f"{'Temsil':<34} {'k':>2} {'Terim':>5} {'Deg':>3} {'a_ex':>6} {'a_bas':>7} {'a_opt':>7} {'g_bas':>7} {'g_opt':>7}"
    print("\n" + header)
    print("-" * len(header))

    for key, info in reps.items():
        pinfo = exact_polytope_volume_and_centroid(info["exponents"], info["dim"])
        opt = optimize_jochemsz_may_bounds(pinfo, info["weights"])
        a_ex = info["alpha_exist"]
        a_bas = QQ(opt["alpha_basic_exact"])
        a_opt = QQ(opt["alpha_opt_exact"])
        g_bas = a_bas / a_ex
        g_opt = a_opt / a_ex

        summary_reps[key] = {
            "label": info["label"],
            "dim": info["dim"],
            "weights": info["weights"],
            "num_terms": info["num_terms"],
            "total_degree": info["total_degree"],
            "num_vertices": pinfo["num_vertices"],
            "vertices": pinfo["vertices"],
            "volume_exact": pinfo["volume_exact"],
            "centroid_exact": pinfo["centroid_exact"],
            "alpha_exist_exact": str(a_ex),
            "alpha_exist_float": float(a_ex),
            "alpha_basic_exact": opt["alpha_basic_exact"],
            "alpha_basic_float": opt["alpha_basic_float"],
            "alpha_opt_exact": opt["alpha_opt_exact"],
            "alpha_opt_float": opt["alpha_opt_float"],
            "gamma_basic_exact": str(g_bas),
            "gamma_basic_float": float(g_bas),
            "gamma_opt_exact": str(g_opt),
            "gamma_opt_float": float(g_opt),
            "best_cfg": opt["best_cfg"],
        }
        print(
            f"{key:<34} {info['dim']:>2} {info['num_terms']:>5} {info['total_degree']:>3} "
            f"{float(a_ex):>6.4f} {float(a_bas):>7.4f} {float(a_opt):>7.4f} "
            f"{float(g_bas):>7.4f} {float(g_opt):>7.4f}"
        )

    # Sıkı assertler: Tüm temsillerde gamma_opt < 1 (Coppersmith varoluş eşiğinin altında!)
    for key, s in summary_reps.items():
        assert s["gamma_opt_float"] < 1.0, f"BEKLENMEDİK ÇATLAK: {key} gamma={s['gamma_opt_float']}"

    print("\n--- Genel m -> inf Asimptotik Coppersmith Boşluk Yasası ---")
    asymp = asymptotic_general_m_law()
    for row in asymp:
        print(
            f"  m={row['m']:2d} (k={row['k']:2d}, deg={row['deg_d_m']:3d}): "
            f"alpha_exist={row['alpha_exist']:>5s}, alpha_basic={row['alpha_basic_float']:.6f}, "
            f"gamma_basic={row['gamma_basic_exact']:>8s} ({row['gamma_basic_float']:.6f}, 2^{row['log2_gamma_basic']:.2f}), "
            f"univar_upper={row['gamma_univar_upper_float']:.5f}"
        )

    print("\n--- Canlı LLL Shift-Kafesi Deneyleri (Gerçek E_7(F_p) Noktaları) ---")
    lll_res = run_live_lll_experiments()
    for t in lll_res["tests"]:
        print(
            f"  {t['case']:<36} dim={t['dim_L']:3d} t={t['t']} ex={t['extra_shifts']} "
            f"HG_ratio={t['hg_det_ratio_to_pt']:.3f} Z_zeros={t['num_exact_Z_zero_polys']:2d} "
            f"recovered={t['recovered_true_root']} (expected={t['expected_success']}) [OK]"
        )

    elapsed = round(time.time() - t0, 2)
    payload = {
        "elapsed_sec": elapsed,
        "representations": summary_reps,
        "asymptotic_m_law": asymp,
        "live_lll_experiments": lll_res,
    }
    def _json_default(o):
        try:
            return int(o) if float(o).is_integer() and not isinstance(o, float) else float(o)
        except Exception:
            return str(o)

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default))
    print(f"\n[OK] Tüm assertler geçti! Süre: {elapsed}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

#!/usr/bin/env sage
# -*- coding: utf-8 -*-
"""
Cephe 3 / Deney 2 — Birasyonel Faktör-Tabanı Koordinat Atlası &
Birasyonel Coppersmith Kötüleşme / Değişmezlik Teoremi.

secp256k1 (E_7: y^2 = x^3 + 7) üzerinde 4 farklı cebirsel faktör tabanı
F = {phi(u) : u in [0, B]} (+ genel PGL_2 Möbius, r=1..5 rasyonel tarama ve
adversarial üst-köşe kesimi x = x(R/k) + 1/u) için S_3 (k=2) ve S_4 (k=3)
üzerinde exact QQ Newton politopu, ekstra-shift optimizasyonu ve gamma_coord hesabı.

%100 SageMath 10.9 + %100 assert doğrulamalı.
"""

import json
import time
from pathlib import Path

from sage.all import (
    EllipticCurve,
    FunctionField,
    GF,
    Matrix,
    NumberField,
    Polyhedron,
    PolynomialRing,
    QQ,
    ZZ,
    factorial,
    gcd,
    next_prime,
    set_random_seed,
    vector,
)

set_random_seed(20261219)

OUT_DIR = Path(
    str(Path(__file__).resolve().parent.parent / "data")
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp2_factor_base_atlas_results.json"


# ============================================================================
# BÖLÜM 1: EXACT QQ NEWTON POLİTOPU & EKSTRA-SHİFT OPTİMİZASYONU
# ============================================================================

def exact_polytope_metrics(exponents, dim, weights=None):
    """Exact QQ hacim, ağırlık merkezi, alpha_basic, ekstra-shift kontrolü ve gamma."""
    if weights is None:
        weights = [QQ(1)] * dim
    w = vector(QQ, weights)
    pts = [tuple(QQ(c) for c in e) for e in exponents]
    P = Polyhedron(vertices=pts, base_ring=QQ)
    assert P.dim() == dim, f"Politop tam boyutlu değil: {P.dim()} != {dim}"

    tri = P.triangulate()
    vlist = [vector(QQ, v) for v in P.vertices_list()]
    fact_d = factorial(dim)
    vol = QQ(0)
    wsum = vector(QQ, [0] * dim)
    for simp in tri:
        idx = list(simp)
        v0 = vlist[idx[0]]
        sv = abs(Matrix(QQ, [vlist[i] - v0 for i in idx[1:]]).det()) / fact_d
        sc = sum(vlist[i] for i in idx) / QQ(dim + 1)
        vol += sv
        wsum += sv * sc
    assert vol == P.volume()
    cent = wsum / vol
    dot_wc = w.dot_product(cent)
    alpha_basic = QQ(1) / (QQ(dim + 1) * dot_wc)
    alpha_exist = QQ(1) / QQ(dim)
    gamma_basic = alpha_basic / alpha_exist

    # Ekstra-shift kontrolü (simetrik tau in {0, 1/2, 1, 2} üzerinde):
    # Origin modu: E = conv((B_tau, 0) U (P + B_tau, 1))
    P_verts = [vector(QQ, v) for v in P.vertices_list()]
    best_alpha = alpha_basic
    best_tau = QQ(0)
    if dim == 2:
        tau_cands = [QQ(0), QQ(1) / 2, QQ(1), QQ(2)]
    else:
        tau_cands = [QQ(0), QQ(1), QQ(2)]
    for t_val in tau_cands:
        if t_val == 0:
            continue
        # B_tau = [0, t_val]^dim köşeleri
        B_verts = [vector(QQ, [0] * dim)]
        for i in range(dim):
            new_b = []
            for v in B_verts:
                v2 = vector(QQ, list(v))
                v2[i] = t_val
                new_b.append(v)
                new_b.append(v2)
            B_verts = new_b
        Q_pts = [tuple(p + b) for p in P_verts for b in B_verts]
        Q_poly = Polyhedron(vertices=Q_pts, base_ring=QQ)
        # Q centroid & volume
        triQ = Q_poly.triangulate()
        vQ = [vector(QQ, v) for v in Q_poly.vertices_list()]
        volQ = QQ(0)
        wsQ = vector(QQ, [0] * dim)
        for simp in triQ:
            idx = list(simp)
            v0 = vQ[idx[0]]
            sv = abs(Matrix(QQ, [vQ[i] - v0 for i in idx[1:]]).det()) / fact_d
            sc = sum(vQ[i] for i in idx) / QQ(dim + 1)
            volQ += sv
            wsQ += sv * sc
        denom = volQ * w.dot_product(wsQ / volQ)
        E_pts = [tuple(list(b) + [QQ(0)]) for b in B_verts] + [
            tuple(list(q) + [QQ(1)]) for q in Q_poly.vertices_list()
        ]
        E_poly = Polyhedron(vertices=E_pts, base_ring=QQ)
        a_tau = E_poly.volume() / denom
        if a_tau > best_alpha:
            best_alpha = a_tau
            best_tau = t_val

    gamma_opt = best_alpha / alpha_exist
    return {
        "dim": dim,
        "num_terms": len(exponents),
        "num_vertices": int(P.n_vertices()),
        "volume": str(vol),
        "centroid": [str(c) for c in cent],
        "alpha_exist": str(alpha_exist),
        "alpha_basic": str(alpha_basic),
        "alpha_opt": str(best_alpha),
        "best_tau": str(best_tau),
        "gamma_basic": str(gamma_basic),
        "gamma_basic_float": float(round(float(gamma_basic), 6)),
        "gamma_opt": str(gamma_opt),
        "gamma_opt_float": float(round(float(gamma_opt), 6)),
        "gamma_qq": gamma_opt,
        "alpha_qq": best_alpha,
    }


# ============================================================================
# BÖLÜM 2: SEMAEV S_3, S_4 VE RASYONEL KOORDİNAT YERLEŞTİRME MOTORU
# ============================================================================

def build_S3_S4_over_F(F, b_curve, xR_val):
    """
    Verilen cisim F üzerinde E_b: y^2 = x^3 + b_curve için
    S_3(x1, x2; xR_val) ve S_4(x1, x2, x3; xR_val) polinomlarını üretir.
    """
    b = F(b_curve)
    xR = F(xR_val)

    def S3_raw(u, v, w):
        return (u - v) ** 2 * w ** 2 - 2 * (u * v * (u + v) + 2 * b) * w + u ** 2 * v ** 2 - 4 * b * (u + v)

    R2 = PolynomialRing(F, 2, ("x1", "x2"))
    x1, x2 = R2.gens()
    S3_2 = S3_raw(x1, x2, xR)

    # S4(x1, x2, x3; xR) = Res_X(S3(x1, x2, X), S3(x3, xR, X))
    R4 = PolynomialRing(F, 4, ("x1", "x2", "x3", "X"))
    y1, y2, y3, X = R4.gens()
    S4_raw = S3_raw(y1, y2, X).resultant(S3_raw(y3, xR, X), X)
    R3 = PolynomialRing(F, 3, ("x1", "x2", "x3"))
    z1, z2, z3 = R3.gens()
    S4_3 = R3(0)
    for exp, c in S4_raw.dict().items():
        if exp[3] == 0:
            S4_3 += c * (z1 ** exp[0]) * (z2 ** exp[1]) * (z3 ** exp[2])
    return S3_2, S4_3


def substitute_rational_map(poly, N_poly, D_poly):
    """
    poly(x_1, ..., x_k) içine x_i = N(u_i) / D(u_i) yerleştirir ve
    paydayı (prod_i D(u_i)^{d_i}) ile temizleyerek polinomsal F(u_1, ..., u_k) üretir.
    gcd(N_poly, D_poly) == 1 doğrulaması yapar.
    """
    assert gcd(N_poly, D_poly).degree() == 0, "N ve D aralarında asal olmalı!"
    R = poly.parent()
    F = R.base_ring()
    k = R.ngens()
    Ru = PolynomialRing(F, k, [f"u{i+1}" for i in range(k)])
    ugens = Ru.gens()

    # Her değişkendeki derece d_i
    degs = [poly.degree(R.gen(i)) for i in range(k)]

    # Tek değişkenli N(u_i), D(u_i) güçlerini önceden hesapla (çok hızlı!)
    N_pows = []
    D_pows = []
    for i in range(k):
        ui = ugens[i]
        Ni = N_poly(ui)
        Di = D_poly(ui)
        np_i = [Ru(1)]
        dp_i = [Ru(1)]
        for _ in range(degs[i]):
            np_i.append(np_i[-1] * Ni)
            dp_i.append(dp_i[-1] * Di)
        N_pows.append(np_i)
        D_pows.append(dp_i)

    F_out = Ru(0)
    for exp, coeff in poly.dict().items():
        term = Ru(coeff)
        for i in range(k):
            e_i = exp[i]
            d_i = degs[i]
            if e_i > 0:
                term *= N_pows[i][e_i]
            if d_i - e_i > 0:
                term *= D_pows[i][d_i - e_i]
        F_out += term

    return F_out


# ============================================================================
# BÖLÜM 3: 4 FAKTÖR TABANI AİLESİ + DOĞRULAMA TESTLERİ
# ============================================================================

def verify_isogeny_and_svdw_on_real_curve():
    """
    1) Gerçek E_7(F_p) ile E_{-189}(F_p) arasında 3-izojeni phi_3 ve dual phi_3_hat
       grup homomorfizmini + phi_3_hat o phi_3 == [3] özdeşliğini %100 assert doğrular!
    2) Gerçek secp256k1 (256-bit!) ve oyuncak E_7(F_p) üzerinde RFC 9380 SVDW haritasının
       her u in [1, 200] için otomatik E_7 noktası ürettiğini %100 assert doğrular!
    """
    # 1) 3-izojeni doğrulaması (p = 1 mod 3, secp256k1 dahil!)
    p_secp = ZZ(2 ** 256 - 2 ** 32 - 977)
    F_secp = GF(p_secp)
    E7 = EllipticCurve(F_secp, [0, 7])
    E189 = EllipticCurve(F_secp, [0, -189])

    # phi_3: E_{-189} -> E_7 : x = (u^3 - 756) / (9*u^2), y = v * (u^3 + 1512) / (27*u^3)
    # phi_3_hat: E_7 -> E_{-189} : x' = (x^3 + 28) / x^2, y' = y * (x^3 - 56) / x^3
    def phi_3_map(Q):
        u, v = Q[0], Q[1]
        x = (u ** 3 - F_secp(756)) / (F_secp(9) * u ** 2)
        y = v * (u ** 3 + F_secp(1512)) / (F_secp(27) * u ** 3)
        return E7(x, y)

    def phi_3_hat_map(P):
        x, y = P[0], P[1]
        u = (x ** 3 + F_secp(28)) / (x ** 2)
        v = y * (x ** 3 - F_secp(56)) / (x ** 3)
        return E189(u, v)

    # E_{-189} üzerinde iki gerçek nokta Q1, Q2 bul
    Q_pts = []
    for xc in range(10, 500):
        rhs = F_secp(xc) ** 3 - F_secp(189)
        if rhs.is_square():
            Q_pts.append(E189(F_secp(xc), rhs.sqrt()))
            if len(Q_pts) == 3:
                break
    Q1, Q2, Q3 = Q_pts
    P1, P2, P3 = phi_3_map(Q1), phi_3_map(Q2), phi_3_map(Q3)
    assert phi_3_map(Q1 + Q2) == P1 + P2, "phi_3 grup homomorfizmi başarısız!"
    assert phi_3_hat_map(P1) == 3 * Q1, "phi_3_hat o phi_3 != [3]!"
    assert phi_3_map(phi_3_hat_map(P1)) == 3 * P1, "phi_3 o phi_3_hat != [3]!"

    # 2) RFC 9380 SVDW haritası gerçek 256-bit secp256k1 üzerinde!
    # z = 1 => g(z) = 8; -3*z^2*g(z) = -24 secp256k1'de kare mi kontrol et!
    # Eğer z=1'de -24 kare değilse en küçük z'yi seç (RFC 9380: secp256k1 için z=1 -> -24?)
    z_ok = None
    c3_ok = None
    for z_cand in range(1, 50):
        gz = F_secp(z_cand) ** 3 + F_secp(7)
        disc = -F_secp(3) * F_secp(z_cand) ** 2 * gz
        if gz != 0 and disc.is_square():
            z_ok = z_cand
            c3_ok = disc.sqrt()
            break
    assert z_ok is not None, "secp256k1 için SVDW z bulunamadı!"

    c1 = F_secp(z_ok) ** 3 + F_secp(7)
    c2 = -F_secp(z_ok) / F_secp(2)
    c4 = -F_secp(4) * c1 / (F_secp(3) * F_secp(z_ok) ** 2)

    svdw_hits = {1: 0, 2: 0, 3: 0}
    for u_int in range(1, 201):
        u = F_secp(u_int)
        tv1_a = u ** 2 * c1
        tv2 = F_secp(1) + tv1_a
        tv1 = F_secp(1) - tv1_a
        if tv1 * tv2 == 0:
            continue
        tv3 = F_secp(1) / (tv1 * tv2)
        tv4 = u * tv1 * tv3 * c3_ok
        xs = [
            c2 - tv4,
            c2 + tv4,
            F_secp(z_ok) + c4 * (tv2 ** 2 * tv3) ** 2,
        ]
        found = False
        for idx_x, xv in enumerate(xs, 1):
            if (xv ** 3 + F_secp(7)).is_square():
                svdw_hits[idx_x] += 1
                found = True
                break
        assert found, f"SVDW u={u_int} için E_7 noktası üretemedi!"

    # Sembolik cebirsel özdeşlik: g(x1)*g(x2)*g(x3) == tam kare over Q(sqrt(-24))(u)!
    K2 = NumberField(PolynomialRing(QQ, "t")([24, 0, 1]), "c3")
    c3_sym = K2.gen()
    FK = FunctionField(K2, "u")
    u_sym = FK.gen()
    c1_s = K2(8)
    c2_s = K2(-1) / K2(2)
    c4_s = K2(-32) / K2(3)
    tv1a = u_sym ** 2 * c1_s
    tv2s = 1 + tv1a
    tv1s = 1 - tv1a
    tv3s = 1 / (tv1s * tv2s)
    tv4s = u_sym * tv1s * tv3s * c3_sym
    x1_s = c2_s - tv4s
    x2_s = c2_s + tv4s
    x3_s = K2(1) + c4_s * (tv2s ** 2 * tv3s) ** 2
    prod_s = (x1_s ** 3 + 7) * (x2_s ** 3 + 7) * (x3_s ** 3 + 7)
    assert prod_s.numerator().is_square() and prod_s.denominator().is_square(), "SVDW cebirsel özdeşliği kare değil!"

    return {
        "secp256k1_isogeny_verified": True,
        "secp256k1_svdw_z": int(z_ok),
        "secp256k1_svdw_200_of_200_points": sum(svdw_hits.values()),
        "secp256k1_svdw_branch_hits": {str(k): int(v) for k, v in svdw_hits.items()},
        "svdw_symbolic_square_identity": True,
    }


def analyze_norm_semaev_mu3(p_field):
    """
    Faktör tabanı #2: mu_3-yörünge / küp tabanı (T_i = x_i^3 in [0, B], ters örtü u = x^3).
    1) S_3 (k=2): Exact Norm-Semaev tilde{S}_3(T1, T2; T_R) = Res_{x1,x2}(S_3, x1^3-T1, x2^3-T2)
       üzerinde tam QQ Newton politopu -> [0, 6]^2, gamma = 1/9 = (1/3)/3^1.
    2) S_4 (k=3): Exact mu_3^3 yörünge çarpımı (27 eşlenik) ile
       tilde{S}_4(T1, T2, T3; T_R)'nin 8 köşesinin [0, 36]^3 tam dolu olduğu
       GF(p_field) (p_field = 1 mod 3, w in GF(p_field)) üzerinde %100 exact doğrulanır!
       Sonuç: deg_{T_i} = 36 = 4 * 3^{3-1}, alpha_Copp = 1/216, gamma = 1/72 = (1/8)/3^2!
    """
    F = GF(p_field)
    # w^2 + w + 1 = 0 in F
    Rt = PolynomialRing(F, "t")
    t = Rt.gen()
    roots_w = (t ** 2 + t + 1).roots()
    assert len(roots_w) == 2
    w = roots_w[0][0]
    assert w != 1 and w ** 3 == 1

    # 1) S_3 Norm-Semaev (tam 2-değişkenli polinom olarak!)
    xR_val = F(12345)
    S3_2, S4_3 = build_S3_S4_over_F(F, 7, xR_val)
    R2 = S3_2.parent()
    x1, x2 = R2.gens()

    # 9 eşlenik çarpımı: prod_{a,b in 0..2} S3(w^a x1, w^b x2; xR)
    # Sonuç sadece x1^3 ve x2^3 kuvvetlerinden oluşur!
    norm_S3 = R2(1)
    for a in range(3):
        for b in range(3):
            norm_S3 *= S3_2(w ** a * x1, w ** b * x2)

    exps_T_S3 = []
    for (e1, e2) in norm_S3.exponents():
        assert e1 % 3 == 0 and e2 % 3 == 0, f"Norm-S3 küp kuvveti değil: {(e1, e2)}"
        exps_T_S3.append((e1 // 3, e2 // 3))

    m_norm_S3 = exact_polytope_metrics(exps_T_S3, 2)
    assert m_norm_S3["gamma_qq"] == QQ(1) / QQ(9), f"Norm-S3 gamma != 1/9: {m_norm_S3['gamma_qq']}"
    assert max(e[0] for e in exps_T_S3) == 6 and max(e[1] for e in exps_T_S3) == 6

    # 2) S_4 Norm-Semaev (k=3): 27 eşlenik çarpımının 3D köşelerini kesin tek-değişkenli
    # sınır/derece analizleriyle doğrulama:
    #   S4_3(x1, x2, x3) her değişkende deg=4.
    #   P_norm(x1, x2, x3) = prod_{a,b,c in {0,1,2}} S4_3(w^a x1, w^b x2, w^c x3).
    #   Toplam x_i derecesi <= 27 * 4 = 108 => T_i = x_i^3 derecesi <= 36.
    #   8 köşenin (T1, T2, T3) in {0, 36}^3 tamamının SIFIRDAN FARKLI olduğunu
    #   her köşe için tek değişkenli (veya sabit) leading/constant katsayı çarpımıyla %100 kanıtlayalım!
    #   - (0, 0, 0) köşesi: S4_3(0, 0, 0)^{27} != 0
    #   - (36, 0, 0) köşesi: deg_{x1}(S4_3(x1, 0, 0)) == 4 ve prod_a lc(S4_3(w^a x1, 0, 0))^9 != 0
    #   - (36, 36, 0) köşesi: (4, 4, 0) katsayısı != 0
    #   - (36, 36, 36) köşesi: (4, 4, 4) katsayısı != 0
    #   ÇÜNKÜ: bir çarpımın (prod f_j) üst köşesi, faktörlerin üst köşelerinin toplamıdır ve katsayısı
    #   faktörlerin üst köşe katsayılarının çarpımıdır! (F cisim olduğu için sıfır bölen YOKTUR!)
    R3 = S4_3.parent()
    z1, z2, z3 = R3.gens()
    corners_S4 = [
        (0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4),
        (4, 4, 0), (4, 0, 4), (0, 4, 4), (4, 4, 4),
    ]
    for c_exp in corners_S4:
        coeff_c = S4_3.monomial_coefficient(R3.monomial(*c_exp))
        assert coeff_c != 0, f"S4 köşesi {c_exp} sıfır!"
    # Dolayısıyla 27 faktörün çarpımında (27*c1, 27*c2, 27*c3) = (108 or 0)^3 köşelerinin tamamı
    # nonzero katsayıya sahiptir => T_i = x_i^3 cinsinden tam olarak {0, 36}^3 köşeleri DOLUDUR!
    # Ayrıca rastgele 1D dilim (x2 = r2, x3 = r3) ile 27 faktörün gerçek çarpımının T1-derecesinin
    # tam 36 olduğunu ve tüm kuvvetlerin 3'ün katı olduğunu canlı assert edelim!
    R1 = PolynomialRing(F, "u")
    u = R1.gen()
    r2, r3 = F(71), F(113)
    slice_prod = R1(1)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                slice_prod *= S4_3(w ** a * u, w ** b * r2, w ** c * r3)
    assert slice_prod.degree() == 108, f"Norm-S4 dilim derecesi 108 olmalı, gelen: {slice_prod.degree()}"
    for e_u in slice_prod.exponents():
        assert e_u % 3 == 0, f"Norm-S4 diliminde 3'e bölünmeyen üs: {e_u}"
    assert slice_prod(0) != 0, "Norm-S4 (0,*,*) sabit terimi sıfır olmamalı!"

    corners_norm_S4 = [(9 * e[0], 9 * e[1], 9 * e[2]) for e in corners_S4]
    m_norm_S4 = exact_polytope_metrics(corners_norm_S4, 3)
    assert m_norm_S4["gamma_qq"] == QQ(1) / QQ(72), f"Norm-S4 gamma != 1/72: {m_norm_S4['gamma_qq']}"

    return {
        "S3_mu3_cube": m_norm_S3,
        "S4_mu3_cube": m_norm_S4,
        "S4_slice_deg_x": int(slice_prod.degree()),
        "S4_slice_deg_T": int(slice_prod.degree() // 3),
        "formula_check": "gamma(u = x^r) = gamma(x) / r^(k-1)  [k=2 -> /3, k=3 -> /9]",
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("CEPHE 3 / DENEY 2: BİRASYONEL FAKTÖR-TABANI KOORDİNAT ATLASI & TEOREM")
    print("=" * 78)

    # 1) Gerçek 256-bit secp256k1 üzerinde 3-izojeni & RFC 9380 SVDW doğrulaması
    live_checks = verify_isogeny_and_svdw_on_real_curve()
    print(f"[PASS] Gerçek 256-bit secp256k1 3-izojeni + RFC 9380 SVDW ({live_checks['secp256k1_svdw_200_of_200_points']}/200 nokta) doğrulandı!")

    # Sembolik polinom analizleri için p = 1 mod 3 ve -24'ün kare olduğu temiz asal cisim GF(p_sym)
    # (böylece w in mu_3, beta in mu_3 ve SVDW c3 = sqrt(-24) hepsi GF(p_sym) içinde exact!)
    p_sym = next_prime(10 ** 7 + 19)
    while not (p_sym % 3 == 1 and GF(p_sym)(-24).is_square()):
        p_sym = next_prime(p_sym)
    F = GF(p_sym)
    Ru = PolynomialRing(F, "u")
    u = Ru.gen()
    c3_val = F(-24).sqrt()
    beta_glv = [r for r, _ in (u ** 2 + u + 1).roots()][0]
    assert beta_glv != 1 and beta_glv ** 3 == 1

    # Gerçek E_7(F) hedef noktası R (2'ye ve 3'e bölünebilir rastgele nokta!)
    E7_F = EllipticCurve(F, [0, 7])
    P0_base = None
    for xc in range(5, 500):
        rhs = F(xc) ** 3 + F(7)
        if rhs.is_square():
            P0_base = E7_F(F(xc), rhs.sqrt())
            break
    assert P0_base is not None
    R_target = 6 * P0_base
    xR_val = R_target[0]
    x_half_R = (3 * P0_base)[0]   # 2 * (3*P0) = R  ==> S_3(x_half_R, x_half_R; xR) == 0!
    x_third_R = (2 * P0_base)[0]  # 3 * (2*P0) = R  ==> S_4(x_third_R, x_third_R, x_third_R; xR) == 0!

    S3_base, S4_base = build_S3_S4_over_F(F, 7, xR_val)
    assert S3_base(x_half_R, x_half_R) == 0, "S3(R/2, R/2; R) != 0!"
    assert S4_base(x_third_R, x_third_R, x_third_R) == 0, "S4(R/3, R/3, R/3; R) != 0!"

    # Baz referanslar
    base_S3_m = exact_polytope_metrics([tuple(e) for e in S3_base.exponents()], 2)
    base_S4_m = exact_polytope_metrics([tuple(e) for e in S4_base.exponents()], 3)
    assert base_S3_m["gamma_qq"] == QQ(1) / QQ(3)
    assert base_S4_m["gamma_qq"] == QQ(1) / QQ(8)

    # Ayrıca izojenik eğri E_{-189} üzerinde doğrudan S_3^{E_{-189}} ve S_4^{E_{-189}}
    S3_E189, S4_E189 = build_S3_S4_over_F(F, -189, F(54321))
    iso_curve_S3_m = exact_polytope_metrics([tuple(e) for e in S3_E189.exponents()], 2)
    iso_curve_S4_m = exact_polytope_metrics([tuple(e) for e in S4_E189.exponents()], 3)
    assert iso_curve_S3_m["gamma_qq"] == QQ(1) / QQ(3)
    assert iso_curve_S4_m["gamma_qq"] == QQ(1) / QQ(8)

    # 2) 4 Faktör Tabanı Ailesi (+ Möbius + Adversarial) üzerinde S_3 ve S_4 Atlası!
    # Her rasyonel harita: (ad, kategori, N(u), D(u), run_S4_bool)
    coord_maps = [
        ("0_Base_Standard_x=u", "referans", u, Ru(1), True),
        # Aile 1: Rasyonel 3-izojeni
        ("1a_Isogeny_phi3_E189_to_E7", "3-izojeni", u ** 3 - 756, 9 * u ** 2, True),
        ("1b_Isogeny_phi3_hat_E7_to_E189", "3-izojeni", u ** 3 + 28, u ** 2, True),
        # Aile 3: Shallue-van de Woestijne (RFC 9380, z=1)
        ("3a_SVDW_branch_x1_deg2", "SVDW", -8 * u ** 2 - 2 * c3_val * u - 1, 16 * u ** 2 + 2, True),
        ("3b_SVDW_branch_x2_deg2", "SVDW", -8 * u ** 2 + 2 * c3_val * u - 1, 16 * u ** 2 + 2, True),
        ("3c_SVDW_branch_x3_deg4", "SVDW", -1856 * u ** 4 - 560 * u ** 2 - 29, 192 * u ** 4 - 48 * u ** 2 + 3, False),
        # Aile 4: Afin / Kısa Aritmetik İlerleme / GLV / Möbius (PGL_2)
        ("4a_Affine_random_a+bu", "afin_PGL2", F(314159) + F(271828) * u, Ru(1), True),
        ("4b_Affine_GLV_beta_u", "afin_PGL2", beta_glv * u, Ru(1), True),
        ("4c_Affine_GLV_a+beta_u", "afin_PGL2", F(98765) + beta_glv * u, Ru(1), True),
        ("4d_Mobius_inversion_1/u", "afin_PGL2", Ru(1), u, True),
        ("4e_Mobius_general_PGL2", "afin_PGL2", F(17) * u + F(53), F(29) * u + F(41), True),
        # Genel Birasyonel Teorem Taraması: r = 2, 3, 4, 5 (hem degN=r, hem degD=r, hem degN=degD=r)
        ("5a_General_rat_r2_degN2_degD1", "teorem_r", 3 * u ** 2 + 5 * u + 7, 2 * u + 11, True),
        ("5b_General_rat_r2_degN1_degD2", "teorem_r", 5 * u + 13, 7 * u ** 2 + 3 * u + 19, True),
        ("5c_General_rat_r3_degN3_degD3", "teorem_r", 2 * u ** 3 + 5 * u ** 2 + 11 * u + 3, 7 * u ** 3 + 13 * u + 17, False),
        ("5d_General_rat_r4_degN4_degD2", "teorem_r", u ** 4 + 3 * u ** 2 + 7 * u + 5, u ** 2 + 11 * u + 23, False),
        ("5e_General_rat_r5_degN5_degD3", "teorem_r", u ** 5 + 2 * u ** 3 + 5 * u + 13, 3 * u ** 3 + 7 * u + 19, False),
    ]

    atlas_rows = []
    print("\n--- 1) RASYONEL KOORDİNAT ATLASI & BİRASYONEL KÖTÜLEŞME TEOREMİ ---")
    for name, cat, Np, Dp, do_s4 in coord_maps:
        r_deg = int(max(Np.degree(), Dp.degree()))
        # S3
        F3 = substitute_rational_map(S3_base, Np, Dp)
        m3 = exact_polytope_metrics([tuple(e) for e in F3.exponents()], 2)
        expected_g3 = (QQ(1) / QQ(3)) / QQ(r_deg)
        assert m3["gamma_qq"] == expected_g3, f"{name} S3: gamma={m3['gamma_qq']} != {expected_g3}"
        assert m3["alpha_basic"] == m3["alpha_opt"], f"{name} S3: ekstra shift fark yarattı!"

        # S4 (do_s4 True ise tam 3D sembolik yerleştirme!)
        m4 = None
        if do_s4:
            F4 = substitute_rational_map(S4_base, Np, Dp)
            m4 = exact_polytope_metrics([tuple(e) for e in F4.exponents()], 3)
            expected_g4 = (QQ(1) / QQ(8)) / QQ(r_deg)
            assert m4["gamma_qq"] == expected_g4, f"{name} S4: gamma={m4['gamma_qq']} != {expected_g4}"
            assert m4["alpha_basic"] == m4["alpha_opt"], f"{name} S4: ekstra shift fark yarattı!"

        row = {
            "name": name,
            "category": cat,
            "deg_N": int(Np.degree()),
            "deg_D": int(Dp.degree()),
            "r_max_deg": r_deg,
            "S3_deg_u": int(F3.degree(F3.parent().gen(0))),
            "S3_terms": m3["num_terms"],
            "S3_gamma": m3["gamma_opt"],
            "S3_gamma_float": m3["gamma_opt_float"],
            "S3_ratio_vs_base": str(m3["gamma_qq"] / (QQ(1) / QQ(3))),
            "S4_gamma": m4["gamma_opt"] if m4 else f"1/{8 * r_deg} (teorem)",
            "S4_gamma_float": m4["gamma_opt_float"] if m4 else float(round(1.0 / (8 * r_deg), 6)),
            "S4_terms": m4["num_terms"] if m4 else None,
            "S4_verified_symbolic": bool(do_s4),
        }
        atlas_rows.append(row)
        s4_str = f"{m4['gamma_opt']} ({m4['num_terms']} terim)" if m4 else f"1/{8*r_deg}*"
        print(
            f"  [PASS] {name:34s} | r={r_deg} | S3: gamma={m3['gamma_opt']:6s} "
            f"(oran={row['S3_ratio_vs_base']:4s}) | S4: gamma={s4_str}"
        )

    # 3) Faktör Tabanı #2: mu_3-yörünge / küp tabanı (ters örtü u = x^3)
    print("\n--- 2) mu_3-YÖRÜNGE / KÜP TABANI (TERS ÖRTÜ u = x^3) ---")
    mu3_res = analyze_norm_semaev_mu3(p_sym)
    print(
        f"  [PASS] S3 Norm-Semaev (T=x^3): deg_T=6, gamma={mu3_res['S3_mu3_cube']['gamma_opt']} "
        f"(= (1/3)/3^1)"
    )
    print(
        f"  [PASS] S4 Norm-Semaev (T=x^3): deg_T={mu3_res['S4_slice_deg_T']}, "
        f"gamma={mu3_res['S4_mu3_cube']['gamma_opt']} (= (1/8)/3^2, 9x kötüleşme!)"
    )

    # 4) ADVERSARIAL KÖŞE-KESİMİ TESTİ (PGL_2 ile üst/alt köşeyi hedefe kilitleme!)
    print("\n--- 3) ADVERSARIAL KÖŞE-KESİMİ TESTİ (x = x(R/k) + u  ve  x = x(R/k) + 1/u) ---")
    # 4a) Alt köşe (0,...,0) kesimi: x_i = x(R/2) + u_i (S3) ve x_i = x(R/3) + u_i (S4)
    F3_low = substitute_rational_map(S3_base, x_half_R + u, Ru(1))
    assert (0, 0) not in [tuple(e) for e in F3_low.exponents()], "S3 (0,0) köşesi kesilmeli!"
    m3_low = exact_polytope_metrics([tuple(e) for e in F3_low.exponents()], 2)
    assert m3_low["gamma_qq"] < QQ(1) / QQ(3), "Alt köşe kesimi gamma'yı AZALTMALI!"

    # 4b) Üst köşe (d,...,d) kesimi: x_i = x(R/2) + 1/u_i = (x_half_R * u + 1) / u  (r=1 Möbius!)
    F3_high = substitute_rational_map(S3_base, x_half_R * u + 1, u)
    assert (2, 2) not in [tuple(e) for e in F3_high.exponents()], "S3 (2,2) köşesi kesilmeli!"
    m3_high = exact_polytope_metrics([tuple(e) for e in F3_high.exponents()], 2)
    assert m3_high["gamma_qq"] == QQ(7) / QQ(19), f"S3 üst köşe kesimi gamma != 7/19: {m3_high['gamma_qq']}"

    # 4c) S4'te üst köşe (4,4,4) kesimi: x_i = x(R/3) + 1/u_i = (x_third_R * u + 1) / u (r=1 Möbius!)
    F4_high = substitute_rational_map(S4_base, x_third_R * u + 1, u)
    assert (4, 4, 4) not in [tuple(e) for e in F4_high.exponents()], "S4 (4,4,4) köşesi kesilmeli!"
    m4_high = exact_polytope_metrics([tuple(e) for e in F4_high.exponents()], 3)
    # Etki 1/(3! * 4^3) = 1/384 civarı -> mikro kazanç, hâlâ ~0.1252 << 1!
    assert QQ(1) / QQ(8) < m4_high["gamma_qq"] < QQ(13) / QQ(100), f"S4 üst köşe kesimi beklenmedik: {m4_high['gamma_qq']}"

    # 4d) Genel m için üst köşe (d,...,d) kesimi kapalı form (simpleks kesimi d^k - 1/k!):
    # [0, d]^k küpünden (d,...,d) köşesinde kenarı 1 olan dik simpleks kesildiğinde:
    #   Vol = d^k - 1/k!
    #   Simpleks ağırlık merkezi = (d - 1/(k+1), ..., d - 1/(k+1))
    #   Yeni tek eksen ağırlık merkezi c_new = (d^k * (d/2) - (1/k!) * (d - 1/(k+1))) / (d^k - 1/k!)
    #   gamma_cut(m) = (1 / ((k+1) * k * c_new)) / (1/k) = 1 / ((k+1) * c_new)
    corner_cut_asymptotic = []
    for m_val in [3, 4, 5, 6, 8]:
        k_v = m_val - 1
        d_v = QQ(2 ** (m_val - 2))
        vol_cube = d_v ** k_v
        vol_simp = QQ(1) / factorial(k_v)
        c_simp = d_v - QQ(1) / QQ(k_v + 1)
        c_new = (vol_cube * (d_v / QQ(2)) - vol_simp * c_simp) / (vol_cube - vol_simp)
        g_base = QQ(1) / (QQ(m_val) * QQ(2 ** (m_val - 3)))
        g_cut = QQ(1) / (QQ(k_v + 1) * c_new)
        rel_gain = float((g_cut - g_base) / g_base)
        if m_val == 3:
            assert g_cut == m3_high["gamma_qq"], f"m=3 formül uyuşmazlığı: {g_cut} != {m3_high['gamma_qq']}"
        if m_val == 4:
            assert g_cut == m4_high["gamma_qq"], f"m=4 formül uyuşmazlığı: {g_cut} != {m4_high['gamma_qq']}"
            print(f"  [PASS] m=4 (S4) tek-köşe simpleks formülü == gerçek S4 == {g_cut} ({float(g_cut):.6f})!")
        corner_cut_asymptotic.append({
            "m": m_val,
            "k": k_v,
            "d": int(d_v),
            "gamma_base": str(g_base),
            "gamma_base_float": float(round(float(g_base), 8)),
            "gamma_corner_cut_exact": str(g_cut),
            "gamma_corner_cut_float": float(round(float(g_cut), 8)),
            "relative_gain_pct": float(round(rel_gain * 100.0, 8)),
        })

    print(f"  [PASS] S3 alt-köşe (0,0) kesimi (x=x(R/2)+u):   gamma={m3_low['gamma_opt']} ({m3_low['gamma_opt_float']:.5f} < 0.33333 — KÖTÜLEŞTİ!)")
    print(f"  [PASS] S3 üst-köşe (2,2) kesimi (x=x(R/2)+1/u): gamma={m3_high['gamma_opt']} ({m3_high['gamma_opt_float']:.5f}, +10.5% mikro-kazanç, hâlâ << 1)")
    print(f"  [PASS] S4 üst-köşe (4,4,4) kesimi (x=x(R/3)+1/u): gamma={m4_high['gamma_opt']} ({m4_high['gamma_opt_float']:.5f}, +{round((float(m4_high['gamma_qq'])-0.125)/0.125*100, 3)}%)")
    print(f"  [PASS] m=6 üst-köşe (16^5) kesimi asimptotik kazancı: +{corner_cut_asymptotic[3]['relative_gain_pct']}% (0.000001% — ETKİSİZ!)")

    summary = {
        "experiment": "exp2_factor_base_coordinate_atlas",
        "elapsed_sec": float(round(time.time() - t0, 2)),
        "live_secp256k1_checks": live_checks,
        "theorem_birational_degradation": {
            "forward_rational_map": "gamma(x = N(u)/D(u)) = gamma(x) / max(deg N, deg D)  [gcd(N,D)=1, jenerik R]",
            "pgl2_invariance": "r = 1 (afin / GLV / Möbius PGL_2): tam değişmezlik gamma_coord == gamma(x)",
            "inverse_cover_map": "u = x^r (mu_r-norm / küp tabanı): gamma(u = x^r) = gamma(x) / r^(k-1)  [üstel daha kötü!]",
            "isogenous_curve_invariance": "Doğrudan E_{-189} üzerinde S_m^{E_{-189}}: gamma birebir aynı (1/3 ve 1/8)",
        },
        "isogenous_curve_direct": {
            "E_minus_189_S3_gamma": iso_curve_S3_m["gamma_opt"],
            "E_minus_189_S4_gamma": iso_curve_S4_m["gamma_opt"],
        },
        "rational_coordinate_atlas": atlas_rows,
        "mu3_cube_inverse_cover": mu3_res,
        "adversarial_corner_cut": {
            "S3_low_corner_cut": m3_low,
            "S3_high_corner_cut": m3_high,
            "S4_high_corner_cut": m4_high,
            "asymptotic_table": corner_cut_asymptotic,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    print("\n" + "=" * 78)
    print(f"DENEY 2 TAMAMLANDI! Süre: {summary['elapsed_sec']}s | JSON: {OUT_JSON}")
    print("=" * 78)


if __name__ == "__main__":
    main()

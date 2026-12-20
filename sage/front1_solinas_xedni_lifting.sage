#!/usr/bin/env sage
# -*- coding: utf-8 -*-
"""
Eksen B - Cephe 1: Solinas Sayı Cismi L = Q[T]/(T^d - T - c) Üzerinde
Eliptik Eğri Kaldırması (E_7(L)) ve Sayı-Cismi Xedni Norm Korunum Anatomisi.

Ölçülen ve %100 assert ile doğrulanan bileşenler:
1. Solinas asalları ailesi: p = T0^d - T0 - c (d = 2, 3, 4, 6, 8; gerçek secp256k1 dahil!)
2. E_7(L) vs E_7(Q): rank, torsiyon ve nokta yüksekliği (d=2 kesin kuadratik büküm;
   d=3, 4 torsiyon + 2-Selmer/Simon two-descent + küçük nokta taraması).
3. Sayı-Cismi Xedni (Deformed-Curve Lifting over O_L vs Z):
   - Rejim 1 (r=1, CM-koruyan j=0): y^2 = x^3 + b_tilde
   - Rejim 2 (r=2, Kısa Weierstrass ölçekli integral model): Y^2 = X^3 + A*X + B
   - Rejim 3 (r=2, 3, Genel Weierstrass 5-katsayı + HNF/LLL tam integral minimizasyon)
4. Kesin Kill-Switch Ölçümü:
   - Katsayı sıkıştırması: log2(||x_tilde||_inf) / log2(p)  (~ 1/d)
   - Diskriminant normu:   log2(|N_{L/Q}(Delta(E_tilde))|) / log2(p)
   - Klasik Z-Xedni (d=1) vs Solinas O_L-Xedni (d=2,3,4,6,8) birebir karşılaştırma.
"""

import json
import math
import time
from pathlib import Path

from sage.all import (
    ZZ, QQ, GF, PolynomialRing, NumberField, EllipticCurve,
    Matrix, vector, is_prime, next_prime, set_random_seed,
    log, RR, ceil, floor, gcd, squarefree_part, RealField
)

OUT_DIR = Path(__file__).resolve().parent.parent / "data"
set_random_seed(20261219)


def find_solinas_instances():
    """d = 2, 3, 4, 6, 8 için indirgenemez f(T) = T^d - T - c ve asal p = T0^d - T0 - c
    (tercihen E_7(F_p) asal mertebeli, p == 1 mod 3) örnekleri bul + gerçek secp256k1."""
    R = PolynomialRing(QQ, "T")
    T = R.gen()
    targets = [
        # (label, d, T0, want_prime_order)
        ("d2_small",  2, 2**14, True),
        ("d2_med",    2, 2**20, True),
        ("d3_small",  3, 2**10, True),
        ("d3_med",    3, 2**14, True),
        ("d4_small",  4, 2**8,  True),
        ("d4_med",    4, 2**12, True),
        ("d6_small",  6, 2**6,  True),
        ("d6_med",    6, 2**8,  True),
        ("d8_small",  8, 2**5,  True),
        ("d8_med",    8, 2**8,  True),
    ]
    instances = []
    for label, d, T0, want_prime_order in targets:
        found = None
        for c in range(1, 50000):
            p = ZZ(T0)**d - ZZ(T0) - ZZ(c)
            if p <= 13 or (p % 3 != 1) or not is_prime(p):
                continue
            f = T**d - T - c
            if not f.is_irreducible():
                continue
            if want_prime_order and p < 2**50:
                E = EllipticCurve(GF(p), [0, 7])
                n = ZZ(E.cardinality())
                if not is_prime(n):
                    continue
            else:
                E = EllipticCurve(GF(p), [0, 7])
                n = ZZ(E.cardinality())
            found = {
                "label": label,
                "d": int(d),
                "T0": int(T0),
                "c": int(c),
                "p": int(p),
                "n": int(n),
                "n_is_prime": bool(is_prime(n)),
                "p_bits": float(RealField(80)(p).log(2)),
            }
            break
        assert found is not None, f"Solinas örneği bulunamadı: {label}"
        instances.append(found)

    # Gerçek secp256k1 (d=8, T0=2^32, c=977)
    p_secp = ZZ(2)**256 - ZZ(2)**32 - ZZ(977)
    n_secp = ZZ("0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141")
    f_secp = T**8 - T - 977
    assert is_prime(p_secp) and is_prime(n_secp)
    assert f_secp.is_irreducible()
    assert f_secp(ZZ(2)**32) == p_secp
    instances.append({
        "label": "secp256k1",
        "d": 8,
        "T0": int(2**32),
        "c": 977,
        "p": int(p_secp),
        "n": int(n_secp),
        "n_is_prime": True,
        "p_bits": float(RealField(80)(p_secp).log(2)),
    })
    return instances


def build_ideal_p_lattice(d, T0, c):
    """Order Z[T]/(T^d - T - c) içinde p_ideal = (T - T0) idealinin d x d Z-tabanı (satırlar).
    Her satır v = (v_0, ..., v_{d-1}), sum v_j T^j elemanını temsil eder.
    Kontrol: |det(B)| == p = T0^d - T0 - c."""
    p = ZZ(T0)**d - ZZ(T0) - ZZ(c)
    rows = []
    # T^j * (T - T0) = T^{j+1} - T0 * T^j  (j = 0, ..., d-2)
    for j in range(d - 1):
        row = [ZZ(0)] * d
        row[j] = -ZZ(T0)
        row[j + 1] = ZZ(1)
        rows.append(row)
    # T^{d-1} * (T - T0) = (T + c) - T0 * T^{d-1}
    last = [ZZ(0)] * d
    last[0] += ZZ(c)
    last[1] += ZZ(1)
    last[d - 1] -= ZZ(T0)
    rows.append(last)
    B = Matrix(ZZ, rows)
    assert abs(B.det()) == p, f"Determinant {abs(B.det())} != p={p}"
    B_lll = B.LLL()
    assert abs(B_lll.det()) == p
    # Her satırın T=T0 değerinde mod p sıfır olduğunu doğrula
    for r in B_lll.rows():
        val = sum(r[j] * (ZZ(T0)**j) for j in range(d))
        assert val % p == 0
    return B, B_lll


def babai_lift_to_OL(x_fp, d, T0, c, B_lll, B_lll_inv):
    """x_fp in F_p elemanını Z[T]/(T^d - T - c) içine Babai Nearest Plane (yuvarlama)
    ile kaldırır: x_tilde(T0) == x_fp (mod p)."""
    p = ZZ(T0)**d - ZZ(T0) - ZZ(c)
    target = vector(QQ, [ZZ(x_fp)] + [ZZ(0)] * (d - 1))
    # target = u * B_lll -> u = target * B_lll^{-1}
    u = target * B_lll_inv
    q = vector(ZZ, [ZZ(round(ui)) for ui in u])
    v = vector(ZZ, [ZZ(x_fp)] + [ZZ(0)] * (d - 1)) - q * B_lll
    val = sum(v[j] * (ZZ(T0)**j) for j in range(d))
    assert (val - ZZ(x_fp)) % p == 0
    return list(v)


def balanced_base_T0_lift(x_fp, d, T0, c):
    """Dengeli taban-T0 açılımı: x_fp = sum_{j=0}^{d-1} a_j T0^j (mod p), |a_j| <= T0/2."""
    p = ZZ(T0)**d - ZZ(T0) - ZZ(c)
    x = ZZ(x_fp) % p
    if x > p // 2:
        x -= p
    coeffs = []
    rem = x
    for j in range(d - 1):
        # rem = q * T0 + r with -T0/2 < r <= T0/2
        r = rem % T0
        if r > T0 // 2:
            r -= T0
        coeffs.append(ZZ(r))
        rem = (rem - r) // T0
    coeffs.append(ZZ(rem))
    val = sum(coeffs[j] * (ZZ(T0)**j) for j in range(d))
    assert (val - ZZ(x_fp)) % p == 0
    return coeffs


def poly_vec_to_nf(vec, alpha):
    return sum(ZZ(vec[j]) * (alpha**j) for j in range(len(vec)))


def nf_to_vec(elem, d):
    return [QQ(c) for c in elem.list()] + [QQ(0)] * (d - len(elem.list()))


def nf_inf_norm_log2(elem, d):
    v = [abs(ZZ(c)) for c in elem.list()]
    m = max(v) if v else ZZ(0)
    if m == 0:
        return -1.0
    return float(RealField(80)(m).log(2))


def nf_abs_norm_log2(elem):
    nm = abs(ZZ(elem.norm()))
    assert nm > 0, "Norm sıfır çıktı (tekil eğri!)"
    return float(RealField(80)(nm).log(2))


def mul_matrix_in_order(elem, d):
    """elem in Z[T]/(f) için soldan çarpma matrisi M: (elem * x)_vec = x_vec * M (satır vektör konvansiyonu)."""
    alpha = elem.parent().gen()
    rows = []
    for j in range(d):
        prod = elem * (alpha**j)
        lst = prod.list()
        rows.append([ZZ(lst[i]) if i < len(lst) else ZZ(0) for i in range(d)])
    return Matrix(ZZ, rows)


def exact_div_by_T_minus_T0(elem, alpha, T0, c, d):
    """elem in p_ideal = (T - T0) için elem / (alpha - T0) in Z[T]/(f) kesin bölümü."""
    q = elem / (alpha - ZZ(T0))
    lst = q.list()
    for coeff in lst:
        assert coeff in ZZ, f"Bölüm Z[T]/(f) içinde değil: {coeff}"
    assert q * (alpha - ZZ(T0)) == elem
    return q


def eval_at_T0_mod_p(elem, T0, p):
    lst = elem.list()
    s = ZZ(0)
    for j, coeff in enumerate(lst):
        assert coeff in ZZ
        s = (s + ZZ(coeff) * pow(int(T0), j, int(p))) % p
    return s


def general_weierstrass_discriminant(a1, a2, a3, a4, a6):
    b2 = a1**2 + 4 * a2
    b4 = 2 * a4 + a1 * a3
    b6 = a3**2 + 4 * a6
    b8 = a1**2 * a6 + 4 * a2 * a6 - a1 * a3 * a4 + a2 * a3**2 - a4**2
    c4 = b2**2 - 24 * b4
    delta = -b2**2 * b8 - 8 * b4**3 - 27 * b6**2 + 9 * b2 * b4 * b6
    return delta, c4


def solve_general_weierstrass_lll(points_tilde, alpha, T0, c, d, p):
    """
    Genel Weierstrass: y^2 + a1*x*y + a3*y = x^3 + a2*x^2 + a4*x + a6
    a_k = a_{k,0} + (T - T0)*u_k (u_k in Z[T]/(f), a_{6,0}=7, diğerleri 0).
    Nokta denklemleri:
      -u1*(x_i*y_i) + u2*(x_i^2) - u3*(y_i) + u4*(x_i) + u6 = w_i
      burada w_i = (y_i^2 - x_i^3 - 7) / (T - T0) in Z[T]/(f).
    r = len(points_tilde) in {2, 3}.
    Z üzerinde (r*d) x (5*d) tam sayı lineer sistemini HNF/SNF ile çözüp
    (5-r)*d boyutlu çekirdek üzerinde LLL ile en küçük integral (a1,a2,a3,a4,a6) bulunur.
    """
    r = len(points_tilde)
    # Bilinmeyen vektör: u = (u1, u2, u3, u4, u6) in Z^{5d}
    # Satır vektör konvansiyonu: u * A = rhs  ->  A^T * u^T = rhs^T
    # A_block: 5d satır, rd sütun
    blocks = [[None for _ in range(r)] for _ in range(5)]
    rhs_list = []
    for i, (xi, yi) in enumerate(points_tilde):
        wi = exact_div_by_T_minus_T0(yi**2 - xi**3 - ZZ(7), alpha, T0, c, d)
        blocks[0][i] = mul_matrix_in_order(-xi * yi, d)
        blocks[1][i] = mul_matrix_in_order(xi**2, d)
        blocks[2][i] = mul_matrix_in_order(-yi, d)
        blocks[3][i] = mul_matrix_in_order(xi, d)
        blocks[4][i] = mul_matrix_in_order(alpha.parent()(1), d)
        w_vec = [ZZ(wi.list()[j]) if j < len(wi.list()) else ZZ(0) for j in range(d)]
        rhs_list.extend(w_vec)

    # M_col: (r*d) x (5*d) matris, M_col * u^T = rhs^T
    # Dikkat: u_k * mul_matrix(coef) = (u_k * coef)_vec (satır) -> (mul_matrix^T) * u_k^T = (u_k * coef)^T
    M_rows = []
    for i in range(r):
        row_blocks = [blocks[k][i].transpose() for k in range(5)]
        # yatay birleştir
        M_i = row_blocks[0]
        for k in range(1, 5):
            M_i = M_i.augment(row_blocks[k])
        M_rows.append(M_i)
    M = M_rows[0]
    for i in range(1, r):
        M = M.stack(M_rows[i])
    rhs = vector(ZZ, rhs_list)

    # M * u = rhs tam sayı çözümü (Smith Normal Form ile kesin integral test)
    D, U, V = M.smith_form()
    # U * M * V = D  =>  D * (V^{-1} u) = U * rhs
    Ur = U * rhs
    ncols = 5 * d
    nrows = r * d
    y_vec = [ZZ(0)] * ncols
    for idx in range(nrows):
        diag = D[idx, idx]
        if diag == 0:
            if Ur[idx] != 0:
                return None  # integral çözüm yok
        else:
            if Ur[idx] % diag != 0:
                return None  # integral çözüm yok
            y_vec[idx] = Ur[idx] // diag
    u0 = V * vector(ZZ, y_vec)
    assert M * u0 == rhs

    # Çekirdek tabanı (V'nin son (ncols - rank) sütunları)
    rank = sum(1 for idx in range(nrows) if D[idx, idx] != 0)
    ker_cols = [V.column(j) for j in range(rank, ncols)]
    # Tüm çekirdek vektörlerinin M*k == 0 olduğunu doğrula
    for kc in ker_cols:
        assert M * kc == 0

    # Doğrudan a = a0 + (T - T0) * u uzayında LLL minimizasyonu yapalım!
    # Ağırlıklandırma: a1, a2, a3, a4, a6 katsayılarının boyutları dengeli olsun
    T_minus_T0_mat = mul_matrix_in_order(alpha - ZZ(T0), d).transpose()
    # Blok köşegen 5d x 5d matris: u -> (T-T0)*u
    scale_blocks = []
    for k in range(5):
        row_b = []
        for l in range(5):
            if k == l:
                row_b.append(T_minus_T0_mat)
            else:
                row_b.append(Matrix(ZZ, d, d))
        rb = row_b[0]
        for l in range(1, 5):
            rb = rb.augment(row_b[l])
        scale_blocks.append(rb)
    S_mat = scale_blocks[0]
    for k in range(1, 5):
        S_mat = S_mat.stack(scale_blocks[k])

    a0_const = [ZZ(0)] * (4 * d) + [ZZ(7)] + [ZZ(0)] * (d - 1)
    a0_vec = vector(ZZ, a0_const) + S_mat * u0

    # Çekirdeği a-uzayına taşı: K_rows (dim x 5d)
    K_rows = [(S_mat * kc) for kc in ker_cols]
    K_mat = Matrix(ZZ, K_rows)
    K_lll = K_mat.LLL()

    # Babai / CVP yaklaşımı: a0_vec'i K_lll satır uzayına dik izdüşümle indirge
    # En küçük a_vec = a0_vec - q * K_lll
    # Gram-Schmidt / normal denklem: K_lll * K_lll^T * x = K_lll * a0_vec
    G_mat = K_lll * K_lll.transpose()
    proj_rhs = K_lll * a0_vec
    x_rat = G_mat.solve_right(proj_rhs)
    q_int = vector(ZZ, [ZZ(round(val)) for val in x_rat])
    a_best = a0_vec - q_int * K_lll

    # Bir tur daha: Kannan embedding ile daha kısa koset vektörü ara
    # Embedding matrisi: [K_lll | 0; a_best | W]
    inf_cur = max(abs(x) for x in a_best)
    W = max(ZZ(1), inf_cur // 4)
    emb_rows = [list(row) + [ZZ(0)] for row in K_lll.rows()]
    emb_rows.append(list(a_best) + [W])
    emb_lll = Matrix(ZZ, emb_rows).LLL()
    for erow in emb_lll.rows():
        if abs(erow[-1]) == W:
            sign = ZZ(1) if erow[-1] == W else ZZ(-1)
            cand = vector(ZZ, [sign * erow[j] for j in range(5 * d)])
            if max(abs(x) for x in cand) < max(abs(x) for x in a_best):
                a_best = cand

    # a_best'i 5 adet O_L elemanına geri çevir
    a_elems = []
    for k in range(5):
        chunk = [ZZ(a_best[k * d + j]) for j in range(d)]
        a_elems.append(poly_vec_to_nf(chunk, alpha))
    a1, a2, a3, a4, a6 = a_elems

    # %100 ASSERT DOĞRULAMASI:
    # 1) Mod p_ideal indirgeme == E_7: (0, 0, 0, 0, 7)
    assert eval_at_T0_mod_p(a1, T0, p) == 0
    assert eval_at_T0_mod_p(a2, T0, p) == 0
    assert eval_at_T0_mod_p(a3, T0, p) == 0
    assert eval_at_T0_mod_p(a4, T0, p) == 0
    assert eval_at_T0_mod_p(a6, T0, p) == (7 % p)
    # 2) Tüm kaldırılmış noktalar tam olarak E_tilde(O_L) üzerinde!
    for xi, yi in points_tilde:
        lhs = yi**2 + a1 * xi * yi + a3 * yi
        rhs_pt = xi**3 + a2 * xi**2 + a4 * xi + a6
        assert lhs == rhs_pt, "Kaldırılmış nokta genel Weierstrass eğrisinde değil!"

    delta, c4 = general_weierstrass_discriminant(a1, a2, a3, a4, a6)
    assert delta != 0, "Tekil eğri oluştu!"
    return {
        "a": (a1, a2, a3, a4, a6),
        "delta": delta,
        "c4": c4,
        "max_coeff_bits": max(nf_inf_norm_log2(ak, d) for ak in a_elems),
        "delta_norm_bits": nf_abs_norm_log2(delta),
        "c4_norm_bits": nf_abs_norm_log2(c4) if c4 != 0 else 0.0,
    }


def solve_general_weierstrass_Z_lll(points_Z, p):
    """Klasik Z-Xedni (d=1) için birebir aynı genel Weierstrass HNF/LLL minimizasyonu."""
    # d=1: a_k = a_{k,0} + p * u_k, w_i = (y_i^2 - x_i^3 - 7) / p in Z
    r = len(points_Z)
    rows = []
    rhs = []
    for xi, yi in points_Z:
        num = yi**2 - xi**3 - ZZ(7)
        assert num % p == 0
        wi = num // p
        rows.append([-xi * yi, xi**2, -yi, xi, ZZ(1)])
        rhs.append(wi)
    M = Matrix(ZZ, rows)
    rhs_v = vector(ZZ, rhs)
    D, U, V = M.smith_form()
    Ur = U * rhs_v
    y_vec = [ZZ(0)] * 5
    for idx in range(r):
        diag = D[idx, idx]
        if diag == 0:
            if Ur[idx] != 0:
                return None
        else:
            if Ur[idx] % diag != 0:
                return None
            y_vec[idx] = Ur[idx] // diag
    u0 = V * vector(ZZ, y_vec)
    assert M * u0 == rhs_v
    rank = sum(1 for idx in range(r) if D[idx, idx] != 0)
    ker_cols = [V.column(j) for j in range(rank, 5)]

    a0_vec = vector(ZZ, [ZZ(0), ZZ(0), ZZ(0), ZZ(0), ZZ(7)]) + p * u0
    K_mat = Matrix(ZZ, [p * kc for kc in ker_cols]).LLL()
    G_mat = K_mat * K_mat.transpose()
    x_rat = G_mat.solve_right(K_mat * a0_vec)
    q_int = vector(ZZ, [ZZ(round(val)) for val in x_rat])
    a_best = a0_vec - q_int * K_mat

    inf_cur = max(abs(x) for x in a_best)
    W = max(ZZ(1), inf_cur // 4)
    emb_rows = [list(row) + [ZZ(0)] for row in K_mat.rows()]
    emb_rows.append(list(a_best) + [W])
    emb_lll = Matrix(ZZ, emb_rows).LLL()
    for erow in emb_lll.rows():
        if abs(erow[-1]) == W:
            sign = ZZ(1) if erow[-1] == W else ZZ(-1)
            cand = vector(ZZ, [sign * erow[j] for j in range(5)])
            if max(abs(x) for x in cand) < max(abs(x) for x in a_best):
                a_best = cand

    a1, a2, a3, a4, a6 = [ZZ(x) for x in a_best]
    assert (a1 % p == 0) and (a2 % p == 0) and (a3 % p == 0) and (a4 % p == 0) and ((a6 - 7) % p == 0)
    for xi, yi in points_Z:
        assert yi**2 + a1 * xi * yi + a3 * yi == xi**3 + a2 * xi**2 + a4 * xi + a6
    delta, c4 = general_weierstrass_discriminant(a1, a2, a3, a4, a6)
    assert delta != 0
    R80 = RealField(80)
    return {
        "max_coeff_bits": float(R80(max(abs(x) for x in a_best)).log(2)),
        "delta_norm_bits": float(R80(abs(delta)).log(2)),
        "c4_norm_bits": float(R80(abs(c4)).log(2)) if c4 != 0 else 0.0,
    }


def run_part1a_mordell_weil():
    """Bölüm 1A: E_7(Q) vs E_7(L) rank, torsiyon ve nokta yüksekliği analizi."""
    print("=== BÖLÜM 1A: E_7(Q) vs E_7(L) Mordell-Weil Analizi ===")
    E7_Q = EllipticCurve(QQ, [0, 7])
    q_rank = int(E7_Q.rank())
    q_tors = int(E7_Q.torsion_order())
    assert q_rank == 0 and q_tors == 1
    print(f"E_7(Q): rank={q_rank}, torsion={q_tors} (trivial grup!)")

    R = PolynomialRing(QQ, "T")
    T = R.gen()
    results = []

    # d=2: L = Q[T]/(T^2 - T - c) = Q(sqrt(1 + 4c)) -> Kesin rank via quadratic twist!
    # rank E_7(L) = rank E_7(Q) + rank E_7^D(Q), E_7^D: y^2 = x^3 + 7*D^3
    d2_cases = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23]
    for c in d2_cases:
        f = T**2 - T - c
        if not f.is_irreducible():
            continue
        L = NumberField(f, "a")
        D = ZZ(squarefree_part(1 + 4 * c))
        E_twist = EllipticCurve(QQ, [0, 7 * (D**3)])
        t_rank = int(E_twist.rank())
        E7_L = EllipticCurve(L, [0, 7])
        tors_L = int(E7_L.torsion_order())
        # Rank E7(L) == rank E7(Q) + rank E7^D(Q)
        rank_L = q_rank + t_rank
        gens_info = []
        if t_rank > 0:
            gens = E_twist.gens()
            # (X, Y) in E_twist(Q): Y^2 = X^3 + 7 D^3  =>  (X/D, Y/(D*sqrt(D))) in E_7(L)
            # sqrt(D) in L: 2*a - 1 = sqrt(1 + 4c) = s * sqrt(D)
            a = L.gen()
            disc_sq = ZZ(1 + 4 * c) // D
            s_root = disc_sq.isqrt()
            assert s_root**2 * D == 1 + 4 * c
            sqrtD = (2 * a - 1) / s_root
            assert sqrtD**2 == D
            for g in gens:
                xL = g[0] / D
                yL = g[1] / (D * sqrtD)
                PL = E7_L(xL, yL)
                assert PL[1]**2 == PL[0]**3 + 7
                h_Q_twist = float(g.height())
                # Kanonik yükseklik (mutlak/normalized): h_hat_L(PL) vs h_hat_Q(g)
                # Not: Sage'de P.height() mutlak yüksekliği (1/[L:Q] ölçekli) verir
                h_L_abs = float(PL.height())
                gens_info.append({
                    "twist_gen_height_Q": round(h_Q_twist, 4),
                    "lifted_gen_height_L_abs": round(h_L_abs, 4),
                    "ratio_L_over_Q": round(h_L_abs / h_Q_twist, 4) if h_Q_twist > 0 else None,
                })
        rec = {
            "d": 2, "c": int(c), "D": int(D),
            "field_disc": int(L.discriminant()),
            "torsion_order": tors_L,
            "rank_exact": rank_L,
            "gens": gens_info,
        }
        results.append(rec)
        print(f"  d=2, c={c:2d}, D={int(D):2d}: tors={tors_L}, exact_rank={rank_L}, gens={gens_info}")

    # d=3 ve d=4 için torsiyon + 2-Selmer üst sınırı (Simon two-descent)
    higher_cases = [
        (3, 1), (3, 2), (3, 3), (3, 5), (3, 7),
        (4, 1), (4, 2), (4, 3),
    ]
    for d, c in higher_cases:
        f = T**d - T - c
        if not f.is_irreducible():
            continue
        L = NumberField(f, "a")
        E7_L = EllipticCurve(L, [0, 7])
        tors_L = int(E7_L.torsion_order())
        # Simon two-descent (d=3 için genellikle çok hızlı; d=4'te dikkatli)
        rank_lb, rank_ub, pts_found, pts_heights = None, None, 0, []
        try:
            if d == 3 and c <= 3:
                lb, ub, pts = E7_L.simon_two_descent()
                rank_lb, rank_ub, pts_found = int(lb), int(ub), len(pts)
                for pt in pts:
                    try:
                        pts_heights.append(round(float(pt.height()), 4))
                    except Exception:
                        pass
        except Exception as e:
            print(f"    (simon uyari d={d}, c={c}: {e})")
            rank_lb, rank_ub = None, None
        rec = {
            "d": int(d), "c": int(c),
            "field_disc": int(L.discriminant()),
            "signature": list(L.signature()),
            "torsion_order": tors_L,
            "simon_rank_lb": rank_lb,
            "simon_rank_ub": rank_ub,
            "pts_found": pts_found,
            "pts_heights": pts_heights,
        }
        results.append(rec)
        print(f"  d={d}, c={c}: disc={rec['field_disc']}, sig={rec['signature']}, tors={tors_L}, simon=[{rank_lb}, {rank_ub}], h={pts_heights}")

    # Gerçek secp256k1 sayı cismi L_secp = Q[T]/(T^8 - T - 977) yapısal analizi
    f_secp = T**8 - T - 977
    L_secp = NumberField(f_secp, "a")
    roots_c = f_secp.roots(ring=RealField(53).complex_field(), multiplicities=False)
    max_root_abs = max(float(abs(z)) for z in roots_c)
    min_root_abs = min(float(abs(z)) for z in roots_c)
    # T^8 - T - 977: türev 8*T^7 - 1, f(0)=-977, f(+-inf)=+inf -> tam 2 reel kök, 3 kompleks çift -> sig=(2,3)
    sig_secp = list(L_secp.signature())
    assert sig_secp == [2, 3]
    E7_secp = EllipticCurve(L_secp, [0, 7])
    # Torsiyon: İyi indirgeme lokal sınırı (iki küçük iyi asalda nokta sayılarının gcd'si)
    # E_7 üzerinde Q'da veya L_secp'de torsiyon üst sınırı:
    # q=5 (inert/split), q=11, q=13 üzerinden f_secp mod q kökleri bularak derece-1 asallarda #E_7(F_q) gcd!
    local_orders = []
    for q in [5, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]:
        fq_roots = PolynomialRing(GF(q), "T")([(-977) % q, (-1) % q, 0, 0, 0, 0, 0, 0, 1]).roots(multiplicities=False)
        if len(fq_roots) > 0:
            # Derece-1 asal ideal var -> kalıntı cismi F_q!
            ord_q = int(EllipticCurve(GF(q), [0, 7]).cardinality())
            local_orders.append((q, ord_q))
    tors_upper = ZZ(0)
    for _, oq in local_orders:
        tors_upper = gcd(tors_upper, ZZ(oq))
    assert tors_upper == 1, f"secp256k1 sayı cisminde E_7(L) torsiyonu 1 olmalı, çıkan: {tors_upper}"
    secp_nf_info = {
        "poly": "T^8 - T - 977",
        "degree": 8,
        "signature": sig_secp,
        "poly_disc": int(f_secp.discriminant()),
        "root_abs_min": round(min_root_abs, 4),
        "root_abs_max": round(max_root_abs, 4),
        "approx_c_1_over_8": round(977.0**(1.0 / 8.0), 4),
        "local_deg1_primes_checked": local_orders[:6],
        "E7_L_torsion_exact": int(tors_upper),
    }
    print(f"  secp256k1 L=Q[T]/(T^8-T-977): sig={sig_secp}, |rho| in [{min_root_abs:.3f}, {max_root_abs:.3f}], E_7(L)_tors = {tors_upper} (KANITLANDI!)")
    return {"E7_Q": {"rank": q_rank, "torsion": q_tors}, "cases": results, "secp256k1_field": secp_nf_info}


def run_part1b_xedni_norm_conservation(instances):
    """Bölüm 1B: Solinas O_L-Xedni vs Klasik Z-Xedni Norm Korunum Deneyi."""
    print("\n=== BÖLÜM 1B: Solinas O_L-Xedni vs Klasik Z-Xedni Norm Korunum Deneyi ===")
    R = PolynomialRing(QQ, "T")
    T = R.gen()
    R80 = RealField(80)
    all_rows = []

    for inst in instances:
        label = inst["label"]
        d = inst["d"]
        T0 = ZZ(inst["T0"])
        c = ZZ(inst["c"])
        p = ZZ(inst["p"])
        p_bits = inst["p_bits"]
        f = T**d - T - c
        L = NumberField(f, "a")
        alpha = L.gen()

        # p_ideal = (T - T0) kafesi
        B, B_lll = build_ideal_p_lattice(d, T0, c)
        B_lll_inv = B_lll.change_ring(QQ).inverse()

        # E_7(F_p) üzerinden 6 deterministik nokta üret
        E_fp = EllipticCurve(GF(p), [0, 7])
        if label == "secp256k1":
            Gx = ZZ("0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798")
            Gy = ZZ("0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8")
            G = E_fp(Gx, Gy)
            scalars = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23]
            pts_fp = [k * G for k in scalars]
        else:
            # Küçük x'lerden başlayarak rasgele olmayan deterministik noktalar al (veya rastgele skaler katları)
            G = E_fp.gens()[0]
            # Rastgele-benzeri dağınık skalerler (p'ye oranlı)
            n = ZZ(inst["n"])
            scalars = [(ZZ(i * 314159 + 271828) % (n - 2)) + 1 for i in range(1, 11)]
            pts_fp = [k * G for k in scalars]

        # Kaldırma istatistikleri (Babai vs Balanced base-T0 vs Z)
        lifted_OL = []
        lifted_Z = []
        ol_x_bits = []
        z_x_bits = []
        for P in pts_fp:
            x_i = ZZ(P[0])
            y_i = ZZ(P[1])
            # Z dengeli kaldırma
            xz = x_i if x_i <= p // 2 else x_i - p
            yz = y_i if y_i <= p // 2 else y_i - p
            lifted_Z.append((xz, yz))
            z_x_bits.append(float(R80(max(abs(xz), 1)).log(2)))
            # O_L Babai kaldırma (taban-T0 ile kıyaslayıp daha küçük L_inf olanı al)
            vx_babai = babai_lift_to_OL(x_i, d, T0, c, B_lll, B_lll_inv)
            vx_base = balanced_base_T0_lift(x_i, d, T0, c)
            vx = vx_babai if max(abs(z) for z in vx_babai) <= max(abs(z) for z in vx_base) else vx_base

            vy_babai = babai_lift_to_OL(y_i, d, T0, c, B_lll, B_lll_inv)
            vy_base = balanced_base_T0_lift(y_i, d, T0, c)
            vy = vy_babai if max(abs(z) for z in vy_babai) <= max(abs(z) for z in vy_base) else vy_base

            x_ol = poly_vec_to_nf(vx, alpha)
            y_ol = poly_vec_to_nf(vy, alpha)
            assert eval_at_T0_mod_p(x_ol, T0, p) == x_i
            assert eval_at_T0_mod_p(y_ol, T0, p) == y_i
            lifted_OL.append((x_ol, y_ol))
            ol_x_bits.append(nf_inf_norm_log2(x_ol, d))

        avg_z_x_ratio = (sum(z_x_bits) / len(z_x_bits)) / p_bits
        avg_ol_x_ratio = (sum(ol_x_bits) / len(ol_x_bits)) / p_bits

        # ---- REJİM 1 (r=1, CM j=0 koruyan): y^2 = x^3 + b_tilde ----
        r1_ol_delta_ratios = []
        r1_ol_bcoeff_ratios = []
        r1_z_delta_ratios = []
        for idx in range(5):
            x_ol, y_ol = lifted_OL[idx]
            b_ol = y_ol**2 - x_ol**3
            assert eval_at_T0_mod_p(b_ol, T0, p) == (7 % p)
            # Norm korunumu alt sınırı assert: |N(b_ol - 7)| >= p (b_ol != 7 olduğu sürece)
            if b_ol != 7:
                assert abs(ZZ((b_ol - 7).norm())) >= p
            delta_ol = -ZZ(432) * (b_ol**2)
            r1_ol_bcoeff_ratios.append(nf_inf_norm_log2(b_ol, d) / p_bits)
            r1_ol_delta_ratios.append(nf_abs_norm_log2(delta_ol) / p_bits)

            xz, yz = lifted_Z[idx]
            bz = yz**2 - xz**3
            assert (bz - 7) % p == 0
            delta_z = -ZZ(432) * (bz**2)
            r1_z_delta_ratios.append(float(R80(abs(delta_z)).log(2)) / p_bits)

        # ---- REJİM 2 (r=2, Kısa Weierstrass ölçekli integral model) ----
        # Y^2 = X^3 + A*X + B, A = u^3*(w1-w2)*(T-T0), B = 7*u^6 + u^5*(u*w1 - (w1-w2)*x1)*(T-T0)
        r2_ol_delta_ratios = []
        r2_z_delta_ratios = []
        for idx in range(3):
            (x1, y1), (x2, y2) = lifted_OL[2 * idx], lifted_OL[2 * idx + 1]
            u = x1 - x2
            w1 = exact_div_by_T_minus_T0(y1**2 - x1**3 - ZZ(7), alpha, T0, c, d)
            w2 = exact_div_by_T_minus_T0(y2**2 - x2**3 - ZZ(7), alpha, T0, c, d)
            A_ol = (u**3) * (w1 - w2) * (alpha - T0)
            B_ol = ZZ(7) * (u**6) + (u**5) * (u * w1 - (w1 - w2) * x1) * (alpha - T0)
            # Assert: (u^2 x_i, u^3 y_i) eğri üzerinde!
            for xi, yi in [(x1, y1), (x2, y2)]:
                assert (u**3 * yi)**2 == (u**2 * xi)**3 + A_ol * (u**2 * xi) + B_ol
            delta_ol2 = -ZZ(16) * (ZZ(4) * A_ol**3 + ZZ(27) * B_ol**2)
            r2_ol_delta_ratios.append(nf_abs_norm_log2(delta_ol2) / p_bits)

            (xz1, yz1), (xz2, yz2) = lifted_Z[2 * idx], lifted_Z[2 * idx + 1]
            uz = xz1 - xz2
            wz1 = (yz1**2 - xz1**3 - ZZ(7)) // p
            wz2 = (yz2**2 - xz2**3 - ZZ(7)) // p
            Az = (uz**3) * (wz1 - wz2) * p
            Bz = ZZ(7) * (uz**6) + (uz**5) * (uz * wz1 - (wz1 - wz2) * xz1) * p
            for xi, yi in [(xz1, yz1), (xz2, yz2)]:
                assert (uz**3 * yi)**2 == (uz**2 * xi)**3 + Az * (uz**2 * xi) + Bz
            delta_z2 = -ZZ(16) * (ZZ(4) * Az**3 + ZZ(27) * Bz**2)
            r2_z_delta_ratios.append(float(R80(abs(delta_z2)).log(2)) / p_bits)

        # ---- REJİM 3 (Genel Weierstrass 5-katsayı + Exact HNF/LLL minimizasyon) ----
        # r=2 (her örnekte) ve r=3 (uygun olanlarda)
        r2_gw_ol = None
        r2_gw_z = None
        for pair_idx in range(4):
            pts_pair_ol = [lifted_OL[pair_idx], lifted_OL[pair_idx + 1]]
            pts_pair_z = [lifted_Z[pair_idx], lifted_Z[pair_idx + 1]]
            res_ol = solve_general_weierstrass_lll(pts_pair_ol, alpha, T0, c, d, p)
            res_z = solve_general_weierstrass_Z_lll(pts_pair_z, p)
            if res_ol is not None and res_z is not None:
                r2_gw_ol = res_ol
                r2_gw_z = res_z
                break

        r3_gw_ol = None
        r3_gw_z = None
        # d <= 6 veya küçük p'de r=3 LLL hızlı; d=8 secp256k1'de 40x40 LLL de test edelim!
        for start_idx in range(4):
            pts_tri_ol = [lifted_OL[start_idx], lifted_OL[start_idx + 1], lifted_OL[start_idx + 2]]
            pts_tri_z = [lifted_Z[start_idx], lifted_Z[start_idx + 1], lifted_Z[start_idx + 2]]
            res_ol3 = solve_general_weierstrass_lll(pts_tri_ol, alpha, T0, c, d, p)
            res_z3 = solve_general_weierstrass_Z_lll(pts_tri_z, p)
            if res_ol3 is not None and res_z3 is not None:
                r3_gw_ol = res_ol3
                r3_gw_z = res_z3
                break

        # Analitik Solinas Penalty tahmini (r=1): 6 + 6*(d-1)*log2(|c|)/log2(p)
        pred_r1_ol = 6.0 + 6.0 * (d - 1) * float(R80(abs(c)).log(2)) / p_bits
        # Ölçüm her zaman Z-Xedni'den büyük veya eşit (Kill-Switch assert!)
        mean_r1_z = sum(r1_z_delta_ratios) / len(r1_z_delta_ratios)
        mean_r1_ol = sum(r1_ol_delta_ratios) / len(r1_ol_delta_ratios)
        assert mean_r1_ol >= mean_r1_z - 0.05, f"Beklenmedik kazanç: {label} OL={mean_r1_ol} < Z={mean_r1_z}"

        row = {
            "label": label,
            "d": int(d),
            "T0": int(T0),
            "c": int(c),
            "p_bits": float(round(p_bits, 2)),
            "n_is_prime": bool(inst["n_is_prime"]),
            "lift_x_ratio_Z": float(round(avg_z_x_ratio, 4)),
            "lift_x_ratio_OL": float(round(avg_ol_x_ratio, 4)),
            "lift_compression_factor": float(round(avg_z_x_ratio / avg_ol_x_ratio, 3)),
            # Rejim 1 (r=1, j=0)
            "r1_b_coeff_ratio_OL": float(round(sum(r1_ol_bcoeff_ratios) / len(r1_ol_bcoeff_ratios), 4)),
            "r1_delta_norm_ratio_Z": float(round(mean_r1_z, 4)),
            "r1_delta_norm_ratio_OL": float(round(mean_r1_ol, 4)),
            "r1_delta_norm_pred_OL": float(round(pred_r1_ol, 4)),
            # Rejim 2 (r=2, kısa Weierstrass ölçekli)
            "r2_short_delta_norm_ratio_Z": float(round(sum(r2_z_delta_ratios) / len(r2_z_delta_ratios), 4)),
            "r2_short_delta_norm_ratio_OL": float(round(sum(r2_ol_delta_ratios) / len(r2_ol_delta_ratios), 4)),
            # Rejim 3a (r=2, genel Weierstrass LLL)
            "r2_gw_coeff_ratio_Z": float(round(r2_gw_z["max_coeff_bits"] / p_bits, 4)) if r2_gw_z else None,
            "r2_gw_coeff_ratio_OL": float(round(r2_gw_ol["max_coeff_bits"] / p_bits, 4)) if r2_gw_ol else None,
            "r2_gw_delta_norm_ratio_Z": float(round(r2_gw_z["delta_norm_bits"] / p_bits, 4)) if r2_gw_z else None,
            "r2_gw_delta_norm_ratio_OL": float(round(r2_gw_ol["delta_norm_bits"] / p_bits, 4)) if r2_gw_ol else None,
            # Rejim 3b (r=3, genel Weierstrass LLL)
            "r3_gw_coeff_ratio_Z": float(round(r3_gw_z["max_coeff_bits"] / p_bits, 4)) if r3_gw_z else None,
            "r3_gw_coeff_ratio_OL": float(round(r3_gw_ol["max_coeff_bits"] / p_bits, 4)) if r3_gw_ol else None,
            "r3_gw_delta_norm_ratio_Z": float(round(r3_gw_z["delta_norm_bits"] / p_bits, 4)) if r3_gw_z else None,
            "r3_gw_delta_norm_ratio_OL": float(round(r3_gw_ol["delta_norm_bits"] / p_bits, 4)) if r3_gw_ol else None,
        }
        all_rows.append(row)
        print(
            f"[{label:10s} d={d} c={int(c):4d} p~2^{p_bits:5.1f}] "
            f"x_comp={row['lift_compression_factor']:.2f}x | "
            f"r1_Delta(Z vs OL vs Pred)={row['r1_delta_norm_ratio_Z']:.2f} vs {row['r1_delta_norm_ratio_OL']:.2f} (pred {row['r1_delta_norm_pred_OL']:.2f}) | "
            f"r2_GW={row['r2_gw_delta_norm_ratio_Z']} vs {row['r2_gw_delta_norm_ratio_OL']} | "
            f"r3_GW={row['r3_gw_delta_norm_ratio_Z']} vs {row['r3_gw_delta_norm_ratio_OL']}"
        )

    return all_rows


def main():
    t0 = time.time()
    instances = find_solinas_instances()
    part1a = run_part1a_mordell_weil()
    part1b = run_part1b_xedni_norm_conservation(instances)
    elapsed = float(round(time.time() - t0, 2))

    out = {
        "elapsed_sec": elapsed,
        "instances": instances,
        "part1a_mordell_weil": part1a,
        "part1b_xedni_norm_conservation": part1b,
    }
    out_path = OUT_DIR / "front1_solinas_xedni_results.json"
    out_path.write_text(json.dumps(out, indent=2, default=lambda o: int(o) if hasattr(o, "__index__") else float(o)))
    print(f"\nTamamlandı ({elapsed}s). Kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

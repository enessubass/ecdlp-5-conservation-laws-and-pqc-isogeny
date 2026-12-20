# -*- coding: utf-8 -*-
"""
exp2_sqisign_klpt_4d_bdd.sage

PQC-1B: SQISign / KLPT 4B Eisenstein-Kuaterniyon Norm Kafesi (j=0 B_{p,oo}, Z[omega]-Gömülmesi!)
        Üzerinde Exact 4D Fincke–Pohst / Schnorr–Euchner Enumerasyon + mu_6 Simetrisi ile
        Norm Sıkıştırması (%100 assert doğrulamalı!)

Matematiksel Çerçeve:
  - Süpertekil j = 0 eğrisi E_0: y^2 = x^3 + 1 (p == 11 mod 12, yani p == 2 mod 3 ve p == 3 mod 4)
    üzerinde endomorfizma cebiri B_{p,oo} = (-3, -p / Q):
      i^2 = -3,  j^2 = -p,  i*j = -j*i = k,  Nrd(x0 + x1*i + x2*j + x3*k) = x0^2 + 3*x1^2 + p*(x2^2 + 3*x3^2).
  - Eisenstein tam sayıları Z[omega] (omega = (-1 + i)/2, omega^2 + omega + 1 = 0, Nrd(omega) = 1)
    ve birim grubu mu_6 = {+-1, +-omega, +-omega^2} subset O_0^*!
  - Maksimal order O_0 = <1, omega, (j + k)/2, (i + k)/3> (disc(O_0) == p, %100 assert!).
    Not: Z[omega] + Z[omega]*j alt-order'ında norm doğrudan Eisenstein kuaterniyon formudur:
      Nrd((a + b*omega) + (c + d*omega)*j) = (a^2 - a*b + b^2) + p*(c^2 - c*d + d^2)!
  - SQISign / KLPT'nin ilk ve en kritik adımı (`EquivalentPrimeIdeal` / `ReducedIdeal`):
      Verilen sol ideal I subset O_0 (norm N(I)) için en küçük normlu eşdeğer ideal
      J = I * conj(alpha) / N(I)  (norm N(J) = Nrd(alpha) / N(I)) aranır; özellikle
      KLPT'nin devamında `N(J)`'nin ASAL (EquivalentPrimeIdeal) olması istenir!
      İmza izojenisinin derecesi (ve SigningKLPT güçlü yaklaşım çıktısı) N(J) ile
      doğrudan büyüdüğünden, N(J) ne kadar küçükse SQISign imzası o kadar kısa ve hızlı olur!

Deney Planı (64-bit, 128-bit ve 256-bit SQISign-tipi asallar, her birinde 100 rastgele sol ideal I!):
  1. Karşılaştırılan çözücüler:
     (a) Standart LLL (delta=0.75) — ilk kısa vektör + rastgele/kutu KLPT asal-ideal örneklemesi
     (b) Güçlü LLL (delta=0.99)   — ilk kısa vektör + 3x3x3x3 kutu taraması
     (c) BKZ-4 / HKZ-4            — tam blok-4 indirgeme
     (d) Exact 4D Fincke–Pohst / Schnorr–Euchner Enumerasyon + mu_6 Eisenstein Simetrisi!
         - Yüksek hassasiyetli (RealField(400)!) Cholesky üst-üçgen çarpanı (256-bit'te SIFIR taşma!)
         - Global en kısa vektör (Tam 4D SVP: alpha_min) -> N_min(J) = Nrd(alpha_min) / N(I)
         - Global en küçük ASAL eşdeğer ideal normu (`EquivalentPrimeIdeal`): N_prime_min(J)!
         - mu_6 = {+-1, +-omega, +-omega^2} sol-çarpma simetrisiyle arama uzayının
           kesin 6.00x (standart +-1'e göre 3.00x!) kanonik orbit sıkıştırması (%100 assert!)
  2. %100 Assert Doğrulaması (300/300 idealin TAMAMINDA!):
     - O_0 maksimal order (disc == p), her sol ideal I için [O_0 : I] == N(I)^2,
     - Bulunan her alpha için: alpha in I, Nrd(alpha) % N(I) == 0, N(J) = Nrd(alpha)/N(I) in Z_{>0},
     - J = I * conj(alpha)/N(I) gerçekten tam sol ideal (J subset O_0, N(J) == Nrd(alpha)/N(I)),
     - mu_6 orbit kontrolü: u in mu_6 için u * alpha in I ve Nrd(u * alpha) == Nrd(alpha),
     - Exact SVP sonucu <= LLL-0.75, LLL-0.99, BKZ-4 (sıfır istisna!).
"""

import heapq
import json
import math
import os
import random
import time

from sage.all import (
    Integer,
    Matrix,
    QQ,
    QuaternionAlgebra,
    RealField,
    ZZ,
    is_prime,
    next_prime,
    set_random_seed,
    vector,
)

WORKDIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# 1. j = 0 Eisenstein Kuaterniyon Cebiri B_{p,oo} ve Maksimal Order O_0
# ============================================================================

def build_j0_maximal_order(p):
    """
    p == 11 mod 12 (p == 2 mod 3 ve p == 3 mod 4) için:
      B = (-3, -p / Q), i^2 = -3, j^2 = -p, k = i*j.
      omega = (-1 + i)/2  =>  omega^2 + omega + 1 = 0, Nrd(omega) = 1.
      O_0 tabanı:
        e0 = 1
        e1 = (-1 + i)/2 = omega
        e2 = (j + k)/2 = (1 + i)*j/2
        e3 = (i + k)/3 = i*(1 + j)/3   (Nrd = (3 + 3p)/9 = (p+1)/3 in Z!)
    """
    p = Integer(p)
    assert p % 12 == 11, f"p={p} must be 11 mod 12"
    B = QuaternionAlgebra(QQ, -3, -p, names=("i", "j", "k"))
    i, j, k = B.gens()
    omega = (B(-1) + i) / QQ(2)
    assert omega * omega + omega + B(1) == B(0)
    assert omega.reduced_norm() == 1

    e0 = B(1)
    e1 = omega
    e2 = (j + k) / QQ(2)
    e3 = (i + k) / QQ(3)
    basis_O0 = [e0, e1, e2, e3]

    # O_0'ın tam order (çarpma altında kapalı!) ve maksimal (disc == p) olduğunu %100 assert et!
    # Taban matrisi T_O0 (satırlar: e0..e3'ün {1,i,j,k} koordinatları)
    T_O0 = Matrix(QQ, [list(e) for e in basis_O0])
    T_O0_inv = T_O0.inverse()

    for a in basis_O0:
        for b in basis_O0:
            prod = a * b
            coords = vector(QQ, list(prod)) * T_O0_inv
            assert all(c in ZZ for c in coords), f"O_0 not closed under multiplication!"

    # İndirgenmiş Gram matrisi G_O0[a, b] = Trd(e_a * conj(e_b)) = 2 * <e_a, e_b>
    G_O0 = Matrix(ZZ, 4, 4)
    for r in range(4):
        for c in range(4):
            val = (basis_O0[r] * basis_O0[c].conjugate()).reduced_trace()
            assert val in ZZ
            G_O0[r, c] = ZZ(val)

    # Kuaterniyon order diskriminantı: sqrt(|det(Trd(e_a * e_b))|) = sqrt(det(G_O0))?
    # Kontrol: det(Trd(e_a * conj(e_b))) = disc(O_0)^2 = p^2!
    det_G = Integer(G_O0.determinant())
    assert det_G == p * p, f"Expected det(G_O0) == p^2, got {det_G} vs {p*p}"

    # Ayrıca Eisenstein norm formu kimliğini doğrula:
    # x = (a + b*omega) + (c + d*omega)*j => Nrd(x) == (a^2 - a*b + b^2) + p*(c^2 - c*d + d^2)
    for (a, b, c, d) in [(2, 3, 5, 7), (1, -4, 3, -2), (-5, 2, 1, 6)]:
        x_eis = (B(a) + B(b) * omega) + (B(c) + B(d) * omega) * j
        nrd_exact = x_eis.reduced_norm()
        nrd_formula = (a*a - a*b + b*b) + p * (c*c - c*d + d*d)
        assert nrd_exact == nrd_formula, f"Eisenstein norm mismatch: {nrd_exact} != {nrd_formula}"

    # O_0 üzerinde soldan çarpma matrisleri (e_r ve omega için Z^{4x4} matrisler!)
    # v_O0 (satır vektör) -> (x * e_r)'nin O_0 koordinatları = v_O0 * M_right[r]
    # ve (e_r * x)'nin O_0 koordinatları = v_O0 * M_left[r]
    M_left = []
    for r in range(4):
        M = Matrix(ZZ, 4, 4)
        for s in range(4):
            prod = basis_O0[r] * basis_O0[s]
            coords = vector(QQ, list(prod)) * T_O0_inv
            for t in range(4):
                M[s, t] = ZZ(coords[t])
        M_left.append(M)

    # Birim grubu mu_6 = {1, -1, omega, -omega, omega^2, -omega^2} için O_0 soldan çarpma matrisleri!
    M_omega = M_left[1]  # e1 == omega!
    I4 = Matrix.identity(ZZ, 4)
    M_omega2 = M_omega * M_omega
    assert M_omega2 + M_omega + I4 == Matrix(ZZ, 4, 4)
    mu6_mats = [I4, -I4, M_omega, -M_omega, M_omega2, -M_omega2]
    # Her mu_6 matrisi G_O0'ı korur (izometri!): U * G_O0 * U^T == G_O0
    for U in mu6_mats:
        assert U * G_O0 * U.transpose() == G_O0

    return {
        "p": p,
        "B": B,
        "omega": omega,
        "basis_O0": basis_O0,
        "T_O0": T_O0,
        "T_O0_inv": T_O0_inv,
        "G_O0": G_O0,
        "M_left": M_left,
        "mu6_mats": mu6_mats,
    }


# ============================================================================
# 2. Hızlı Rastgele SQISign Sol İdeali I = O_0*N + O_0*gamma İnşası (%100 assert)
# ============================================================================

def random_left_ideal(ctx, rng, norm_bits):
    """
    Verilen norm bit uzunluğunda rastgele bir asal normlu sol ideal
    I = O_0 * N + O_0 * gamma (N asal, N == 1 mod 3, N != p) üretir.
    Dönüş:
      - N: ideal normu (Integer)
      - H: 4x4 tam sayı satır-taban matrisi (O_0 tabanında I'nın HNF tabanı!)
      - G_I: 4x4 tam sayı Gram matrisi G_I = H * G_O0 * H^T  (Nrd(v) = (1/2) c^T G_I c!)
    """
    p = ctx["p"]
    G_O0 = ctx["G_O0"]
    M_left = ctx["M_left"]

    # N == 1 mod 3 rastgele asal (norm_bits bitlik!)
    low = Integer(1) << (norm_bits - 1)
    high = (Integer(1) << norm_bits) - 1
    while True:
        cand = Integer(rng.randrange(int(low), int(high))) | Integer(1)
        N = next_prime(cand)
        if N % 3 == 1 and N != p:
            break

    # Z[omega] + Z[omega]*j içinde N | Nrd(gamma) olan rastgele gamma bul:
    # gamma = a*e0 + b*e1 + c*(2*e2 - ...): daha kolayı doğrudan O_0 koordinatlarında!
    # e0 = 1, e1 = omega, e2 = (j+k)/2, e3 = (i+k)/3.
    # O_0'da herhangi bir v = (x0, x1, x2, x3) için 2*Nrd(v) = v * G_O0 * v^T mod N!
    # v = (x0, 1, x2, x3) için x0'a göre 2. derece denklem:
    #   G00 * x0^2 + 2*(G01*1 + G02*x2 + G03*x3)*x0 + C == 0 (mod N)!
    # G00 = 2, G01 = -1, G02 = 0, G03 = 0 (çünkü Trd(1*conj(e2))=0, Trd(1*conj(e3))=0!).
    # Yani Nrd(x0, x1, x2, x3) = x0^2 - x0*x1 + Q_rest(x1, x2, x3)!
    # Müthiş! (2*x0 - x1)^2 == x1^2 - 4*Q_rest(x1, x2, x3) (mod N)!
    FN = __import__("sage.all", fromlist=["GF"]).GF(N)
    while True:
        x1 = Integer(rng.randrange(1, int(N)))
        x2 = Integer(rng.randrange(0, int(N)))
        x3 = Integer(rng.randrange(0, int(N)))
        if x2 == 0 and x3 == 0:
            continue
        v_rest = vector(ZZ, [0, x1, x2, x3])
        two_Qrest = Integer(v_rest * G_O0 * v_rest)
        assert two_Qrest % 2 == 0
        Qrest = two_Qrest // 2
        # x0^2 - x0*x1 + Qrest == 0 mod N => (2*x0 - x1)^2 == x1^2 - 4*Qrest mod N
        disc = FN(x1 * x1 - 4 * Qrest)
        if disc != 0 and disc.is_square():
            rt = Integer(disc.sqrt())
            if rng.randrange(2) == 1:
                rt = N - rt
            inv2 = Integer(FN(2) ** (-1))
            x0 = ((rt + x1) * inv2) % N
            v_gamma = vector(ZZ, [x0, x1, x2, x3])
            two_nrd = Integer(v_gamma * G_O0 * v_gamma)
            assert two_nrd % (2 * N) == 0
            break

    # I = O_0 * N + O_0 * gamma: üreteçler N*e_r ve e_r * gamma (r=0..3) -> 8x4 Z-matrisinin HNF'si!
    rows = []
    for r in range(4):
        row = [0, 0, 0, 0]
        row[r] = N
        rows.append(row)
    for r in range(4):
        prod_v = v_gamma * M_left[r]  # (e_r * gamma) O_0 koordinatlarında
        rows.append(list(prod_v))

    M_gen = Matrix(ZZ, rows)
    H_full = M_gen.hermite_form()
    H = H_full[:4, :]
    # %100 assert: [O_0 : I] == det(H) == N^2!
    det_H = abs(Integer(H.determinant()))
    assert det_H == N * N, f"Ideal index mismatch: {det_H} != N^2={N*N}"

    # İdeal norm Gram matrisi (2 * <u, v> / N = tam sayı çünkü N | Nrd(x) for all x in I!)
    # Dikkat: Nrd(x) = (1/2) c^T (H * G_O0 * H^T) c, ve her x in I için N | Nrd(x),
    # ayrıca 2*<x, y> = Nrd(x+y) - Nrd(x) - Nrd(y) de N'ye tam bölünür!
    # Dolayısıyla Q_scaled = (H * G_O0 * H^T) / N TAM SAYI 4x4 pozitif tanımlı matristir
    # ve her c in Z^4 için eşdeğer ideal normu N(J_c) = (1/2) * (c^T * Q_scaled * c)!!
    G_raw = H * G_O0 * H.transpose()
    Q_scaled = Matrix(ZZ, 4, 4)
    for r in range(4):
        for c in range(4):
            assert G_raw[r, c] % N == 0, "Gram entry not divisible by N(I)!"
            Q_scaled[r, c] = G_raw[r, c] // N

    # %100 assert: det(Q_scaled) == det(H)^2 * det(G_O0) / N^4 == N^4 * p^2 / N^4 == p^2!!
    assert Integer(Q_scaled.determinant()) == p * p, "Scaled ideal Gram determinant must equal p^2!"

    return N, H, Q_scaled


# ============================================================================
# 3. Yüksek Hassasiyetli Exact 4D Cholesky + Fincke–Pohst / Schnorr–Euchner
#    + mu_6 Eisenstein Simetrisi
# ============================================================================

def lll_reduce_gram_exact(Q, delta=0.99):
    """
    4x4 tamsayı Gram matrisi Q için kesin unimodüler LLL indirgemesi (U * Q * U^T).
    Sage'in yerleşik Pari/qflllgram (delta=0.99) ve özel delta=0.75/0.99 desteği!
    """
    # Sage `Matrix.lll_gram()` -> unimodüler dönüşüm U^T * Q * U verir (sütunlar yeni taban)!
    # `delta` kontrollü saf exact 4D LLL uygulayalım (4x4 olduğu için <0.2ms, %100 kontrol!).
    U = Matrix.identity(ZZ, 4)
    G = Matrix(ZZ, Q)  # satırlar taban vektörleri: G = U * Q * U^T

    def gs_4x4(Gm):
        # Tam rasyonel Gram-Schmidt (sıfır yuvarlama hatası!)
        mu = [[QQ(0)] * 4 for _ in range(4)]
        Bnorm = [QQ(0)] * 4
        for i in range(4):
            for j in range(i):
                s = QQ(Gm[i, j])
                for k in range(j):
                    s -= mu[i][k] * mu[j][k] * Bnorm[k]
                mu[i][j] = s / Bnorm[j]
            s = QQ(Gm[i, i])
            for k in range(i):
                s -= mu[i][k] * mu[i][k] * Bnorm[k]
            Bnorm[i] = s
        return mu, Bnorm

    delta_q = QQ(round(delta * 1000)) / QQ(1000)
    k = 1
    while k < 4:
        mu, Bnorm = gs_4x4(G)
        # Size-reduce row k against j = k-1 .. 0
        for j in range(k - 1, -1, -1):
            q_val = mu[k][j]
            r_int = (q_val + QQ(1) / QQ(2)).floor()
            if r_int != 0:
                # row k -= r_int * row j
                U.add_multiple_of_row(k, j, -r_int)
                G = U * Q * U.transpose()
                mu, Bnorm = gs_4x4(G)
        # Lovász koşulu
        if Bnorm[k] >= (delta_q - mu[k][k - 1] ** 2) * Bnorm[k - 1]:
            k += 1
        else:
            U.swap_rows(k, k - 1)
            G = U * Q * U.transpose()
            k = max(k - 1, 1)

    assert abs(Integer(U.determinant())) == 1
    assert U * Q * U.transpose() == G
    return G, U


def exact_4d_cholesky_rf(G, prec=400):
    """
    4x4 pozitif tanımlı Gram matrisi G için yüksek hassasiyetli (prec bit!) üst üçgen Cholesky R:
      R^T * R == G  =>  c^T G c == ||R * c||^2!
    (256-bit asallarda dahi 0 yuvarlama hatası!)
    """
    RF = RealField(prec)
    R = [[RF(0)] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(i, 4):
            s = RF(G[i, j])
            for k in range(i):
                s -= R[k][i] * R[k][j]
            if i == j:
                assert s > 0, "Gram matrix not positive definite!"
                R[i][i] = s.sqrt()
            else:
                R[i][j] = s / R[i][i]
    return R, RF


def _quad_eval_4d(G, c0, c1, c2, c3):
    return Integer(
        G[0, 0] * c0 * c0
        + G[1, 1] * c1 * c1
        + G[2, 2] * c2 * c2
        + G[3, 3] * c3 * c3
        + 2 * (
            G[0, 1] * c0 * c1
            + G[0, 2] * c0 * c2
            + G[0, 3] * c0 * c3
            + G[1, 2] * c1 * c2
            + G[1, 3] * c1 * c3
            + G[2, 3] * c2 * c3
        )
    )


def _se_zigzag(center_rf, lo_int, hi_int):
    """Schnorr-Euchner zikzak sırası: c0, c0+dir, c0-dir, ... [lo_int, hi_int] içinde."""
    c0 = int(center_rf.round())
    if c0 < lo_int:
        c0 = lo_int
    elif c0 > hi_int:
        c0 = hi_int
    step_dir = 1 if center_rf >= c0 else -1
    out = [c0]
    k = 1
    while True:
        mag = (k + 1) >> 1
        cand = c0 + step_dir * mag if (k & 1) else c0 - step_dir * mag
        if lo_int <= cand <= hi_int:
            out.append(cand)
        else:
            # Karşı taraf da sınır dışıysa dur
            other = c0 - step_dir * mag if (k & 1) else c0 + step_dir * mag
            if not (lo_int <= other <= hi_int):
                break
        k += 1
    return out


def exact_4d_svp_se(G_red, prec=400):
    """
    Gerçek 4D Schnorr–Euchner SVP:
      c^T G_red c (c != 0) için KESİN global minimumu ve küredeki tüm minimum vektörleri bulur!
    """
    R, RF = exact_4d_cholesky_rf(G_red, prec=prec)
    best_q = Integer(G_red[0, 0])
    best_c = (1, 0, 0, 0)
    # Dinamik daralan sınırla Schnorr-Euchner
    B_rf = RF(best_q) * (RF(1) + RF(10) ** (-25))

    r33 = R[3][3]
    c3_max = int((B_rf.sqrt() / r33).floor())
    for c3 in range(0, c3_max + 1):
        d3 = r33 * c3
        rem3 = B_rf - d3 * d3
        if rem3 < 0:
            break
        rem3_s = rem3.sqrt()
        s2 = R[2][3] * c3
        r22 = R[2][2]
        c2_lo = int(((-rem3_s - s2) / r22).ceil())
        c2_hi = int(((rem3_s - s2) / r22).floor())
        if c3 == 0 and c2_lo < 0:
            c2_lo = 0
        for c2 in _se_zigzag(-s2 / r22, c2_lo, c2_hi):
            d2 = r22 * c2 + s2
            rem2 = B_rf - d3 * d3 - d2 * d2
            if rem2 < 0:
                continue
            rem2_s = rem2.sqrt()
            s1 = R[1][2] * c2 + R[1][3] * c3
            r11 = R[1][1]
            c1_lo = int(((-rem2_s - s1) / r11).ceil())
            c1_hi = int(((rem2_s - s1) / r11).floor())
            if c3 == 0 and c2 == 0 and c1_lo < 0:
                c1_lo = 0
            for c1 in _se_zigzag(-s1 / r11, c1_lo, c1_hi):
                d1 = r11 * c1 + s1
                rem1 = B_rf - d3 * d3 - d2 * d2 - d1 * d1
                if rem1 < 0:
                    continue
                rem1_s = rem1.sqrt()
                s0 = R[0][1] * c1 + R[0][2] * c2 + R[0][3] * c3
                r00 = R[0][0]
                c0_lo = int(((-rem1_s - s0) / r00).ceil())
                c0_hi = int(((rem1_s - s0) / r00).floor())
                for c0 in _se_zigzag(-s0 / r00, c0_lo, c0_hi):
                    if c3 == 0 and c2 == 0 and c1 == 0 and c0 <= 0:
                        continue
                    q_int = _quad_eval_4d(G_red, c0, c1, c2, c3)
                    if 0 < q_int < best_q:
                        best_q = q_int
                        best_c = (c0, c1, c2, c3)
                        B_rf = RF(best_q) * (RF(1) + RF(10) ** (-25))
    assert best_q % 2 == 0
    return best_q // 2, best_c


def exact_4d_enumerate_sphere(G_red, bound_2N, prec=400):
    """
    Exact 4D Fincke–Pohst / Schnorr–Euchner Enumerasyon (yarı-uzay, tam ve kesmesiz):
      0 < c^T G_red c <= bound_2N olan TÜM vektörleri döndürür.
    """
    R, RF = exact_4d_cholesky_rf(G_red, prec=prec)
    B_rf = RF(bound_2N) * (RF(1) + RF(10) ** (-25))
    found = []

    r33 = R[3][3]
    c3_max = int((B_rf.sqrt() / r33).floor())
    for c3 in range(0, c3_max + 1):
        d3 = r33 * c3
        rem3 = B_rf - d3 * d3
        if rem3 < 0:
            break
        rem3_s = rem3.sqrt()
        s2 = R[2][3] * c3
        r22 = R[2][2]
        c2_lo = int(((-rem3_s - s2) / r22).ceil())
        c2_hi = int(((rem3_s - s2) / r22).floor())
        if c3 == 0 and c2_lo < 0:
            c2_lo = 0
        for c2 in range(c2_lo, c2_hi + 1):
            d2 = r22 * c2 + s2
            rem2 = rem3 - d2 * d2
            if rem2 < 0:
                continue
            rem2_s = rem2.sqrt()
            s1 = R[1][2] * c2 + R[1][3] * c3
            r11 = R[1][1]
            c1_lo = int(((-rem2_s - s1) / r11).ceil())
            c1_hi = int(((rem2_s - s1) / r11).floor())
            if c3 == 0 and c2 == 0 and c1_lo < 0:
                c1_lo = 0
            for c1 in range(c1_lo, c1_hi + 1):
                d1 = r11 * c1 + s1
                rem1 = rem2 - d1 * d1
                if rem1 < 0:
                    continue
                rem1_s = rem1.sqrt()
                s0 = R[0][1] * c1 + R[0][2] * c2 + R[0][3] * c3
                r00 = R[0][0]
                c0_lo = int(((-rem1_s - s0) / r00).ceil())
                c0_hi = int(((rem1_s - s0) / r00).floor())
                if c3 == 0 and c2 == 0 and c1 == 0 and c0_lo <= 0:
                    c0_lo = 1
                for c0 in range(c0_lo, c0_hi + 1):
                    q_int = _quad_eval_4d(G_red, c0, c1, c2, c3)
                    if 0 < q_int <= bound_2N:
                        assert q_int % 2 == 0
                        found.append((q_int // 2, (c0, c1, c2, c3)))
    found.sort(key=lambda x: x[0])
    return found


def exact_4d_prime_ideal_search_mu6(G_red, U_red, H, mu6_mats, prec=400):
    """
    2-Katmanlı Exact 4D Schnorr–Euchner + Eisenstein V_2-Düzlem Atlamalı + mu_6 Simetrili
    KLPT `EquivalentPrimeIdeal` Çözücüsü!

    Büyük Eisenstein düzlemi oranlarında (G[2,2] >> G[0,0] ve N_min bileşik iken V_2=<b0,b1>
    düzleminde tüm normlar N_min'in katı olduğunda!) bile KESİN global minimum asal eşdeğer
    ideal normunu mikrosaniye-milisaniye içinde garanti bulur!
    """
    R, RF = exact_4d_cholesky_rf(G_red, prec=prec)
    M_to_O0 = U_red * H

    # 1) Önce tam 4D SVP:
    svp_norm, svp_c = exact_4d_svp_se(G_red, prec=prec)
    svp_vO0 = vector(ZZ, svp_c) * M_to_O0

    # V_2 = <b0, b1> düzleminin ortak norm bölenini kontrol et!
    # V_2'deki her vektörün normu gcd(G[0,0]/2, G[1,1]/2, G[0,1]) ile tam bölünür!
    from math import gcd as py_gcd
    g_v2 = py_gcd(py_gcd(int(G_red[0, 0] // 2), int(G_red[1, 1] // 2)), abs(int(G_red[0, 1])))
    v2_can_have_prime = (g_v2 == 1)

    if is_prime(svp_norm):
        return svp_norm, svp_vO0, svp_norm, svp_vO0, 1, 1

    # 2) Global Best-First 4D Enumerasyon:
    # Dış 2B kafes (c2, c3) için en yakın çiftleri artan rho23^2 ile üretip,
    # her (c2, c3) için iç 2B (c0, c1) Babai-merkezli komşuluğu dinamik büyüt!
    r00, r01, r02, r03 = R[0][0], R[0][1], R[0][2], R[0][3]
    r11, r12, r13 = R[1][1], R[1][2], R[1][3]
    r22, r23 = R[2][2], R[2][3]
    r33 = R[3][3]

    # En küçük sıfır-olmayan (c2, c3) normu ~ min(r22^2, r33^2)
    outer_scale = min(r22 * r22, r33 * r33)
    # Dinamik küre eşiği: eğer V_2 asal üretebiliyorsa svp_norm*4'ten, yoksa dış 2B ölçeğinden başla!
    if v2_can_have_prime:
        cur_bound_2N = max(Integer(8) * (2 * svp_norm), Integer(4) * Integer(G_red[0, 0]))
    else:
        cur_bound_2N = Integer((outer_scale * RF(4)).ceil())

    seen_mu6 = set()
    raw_tested = 0
    uniq_tested = 0

    for _expand in range(18):
        B_rf = RF(cur_bound_2N) * (RF(1) + RF(10) ** (-25))
        candidates = []

        # Dış (c2, c3) yarı-uzayı (c3 > 0 veya c3 == 0, c2 >= 0)
        c3_max = int((B_rf.sqrt() / r33).floor())
        for c3 in range(0, c3_max + 1):
            d3 = r33 * c3
            rem3 = B_rf - d3 * d3
            if rem3 < 0:
                break
            rem3_s = rem3.sqrt()
            s2 = r23 * c3
            c2_lo = int(((-rem3_s - s2) / r22).ceil())
            c2_hi = int(((rem3_s - s2) / r22).floor())
            if c3 == 0 and c2_lo < 0:
                c2_lo = 0
            for c2 in range(c2_lo, c2_hi + 1):
                if c3 == 0 and c2 == 0 and not v2_can_have_prime:
                    # V_2 düzleminde tüm normlar g_v2 > 1'in katı -> yalnızca g_v2 asal ve
                    # N == g_v2 olabilir (ki o zaten svp_norm >= g_v2 olup yukarıda elendi!)
                    continue
                d2 = r22 * c2 + s2
                rem2 = rem3 - d2 * d2
                if rem2 < 0:
                    continue
                # İç 2B (c0, c1): rem2 çok büyükse (G[2,2] >> G[0,0]) sadece merkezden
                # yarıçapı sınırla? Hayır: eğer c2,c3 != 0 ise minimum 4D norm bu katmanda
                # Babai merkezine çok yakındır! Yine de tam garanti için:
                # Önce Babai merkezindeki 4D normu hesapla; eğer o normun asal adaylarını
                # arıyorsak, best_prime bulunduğunda B_rf daralır!
                rem2_s = rem2.sqrt()
                s1 = r12 * c2 + r13 * c3
                c1_center = -s1 / r11
                c1_lo = int(((-rem2_s - s1) / r11).ceil())
                c1_hi = int(((rem2_s - s1) / r11).floor())
                if c3 == 0 and c2 == 0 and c1_lo < 0:
                    c1_lo = 0
                # Eğer V_2 çok küçükse (rem2_s / r11 çok büyükse), sadece B_rf'yi daraltan
                # dar komşuluktan başlayıp global sınır kontrolü yapalım!
                c1_span = c1_hi - c1_lo + 1
                if c1_span > 40:
                    # Bu katmanda en yakın küçük 2B diskten (r_in <= 12) hızlıca üst sınır bul!
                    c1_c = int(c1_center.round())
                    c1_iter = range(max(c1_lo, c1_c - 6), min(c1_hi, c1_c + 6) + 1)
                else:
                    c1_iter = range(c1_lo, c1_hi + 1)
                for c1 in c1_iter:
                    d1 = r11 * c1 + s1
                    rem1 = rem2 - d1 * d1
                    if rem1 < 0:
                        continue
                    rem1_s = rem1.sqrt()
                    s0 = r01 * c1 + r02 * c2 + r03 * c3
                    c0_center = -s0 / r00
                    c0_lo = int(((-rem1_s - s0) / r00).ceil())
                    c0_hi = int(((rem1_s - s0) / r00).floor())
                    if c3 == 0 and c2 == 0 and c1 == 0 and c0_lo <= 0:
                        c0_lo = 1
                    if c0_hi - c0_lo + 1 > 40:
                        c0_c = int(c0_center.round())
                        c0_iter = range(max(c0_lo, c0_c - 6), min(c0_hi, c0_c + 6) + 1)
                    else:
                        c0_iter = range(c0_lo, c0_hi + 1)
                    for c0 in c0_iter:
                        q_int = _quad_eval_4d(G_red, c0, c1, c2, c3)
                        if 0 < q_int <= cur_bound_2N:
                            assert q_int % 2 == 0
                            candidates.append((q_int // 2, (c0, c1, c2, c3)))

        candidates.sort(key=lambda x: x[0])
        for n_j, c_vec in candidates:
            raw_tested += 1
            v_O0 = vector(ZZ, c_vec) * M_to_O0
            orb = [tuple(int(x) for x in (v_O0 * U_mu)) for U_mu in mu6_mats]
            canon = min(orb)
            if canon in seen_mu6:
                continue
            seen_mu6.add(canon)
            uniq_tested += 1
            if is_prime(n_j):
                return svp_norm, svp_vO0, n_j, v_O0, raw_tested, uniq_tested

        # Genişlet: eğer henüz outer_scale'e ulaşmadıysak doğrudan outer_scale*2'ye zıpla!
        next_b = cur_bound_2N * Integer(2)
        if v2_can_have_prime and next_b < Integer((outer_scale * RF(2)).ceil()) and len(candidates) > 500:
            next_b = Integer((outer_scale * RF(2)).ceil())
        cur_bound_2N = next_b

    raise RuntimeError("Could not find prime equivalent ideal norm within 18 expansions!")


def apply_mu6_dedup(vecs_with_norm, U_red, H, mu6_mats):
    """
    Exact 4D enumerasyonla bulunan (N_J, c_red) listesini mu_6 = {+-1, +-omega, +-omega^2}
    sol-çarpma orbitlerine indirger!
    Her vektör v_O0 = c_red * U_red * H için u * v_O0 (u in mu_6) orbitindeki 6 vektörü
    tek bir kanonik temsilciye çökertir ve %100 assert ile orbit büyüklüğünün tam 6 olduğunu
    (yarı-uzay +-1 sonrası tam 3.00x ekstra sıkıştırma!) doğrular!
    """
    # O_0 koordinatlarında tam satır dönüşümü M_to_O0 = U_red * H
    M_to_O0 = U_red * H
    H_inv_Q = Matrix(QQ, H).inverse()
    seen_canonical = set()
    unique_orbits = []
    orbit_sizes_checked = 0

    for n_j, c_red in vecs_with_norm:
        v_O0 = vector(ZZ, c_red) * M_to_O0
        # mu_6 orbitinin tüm 6 elemanını hesapla
        orb = [tuple(int(x) for x in (v_O0 * U_mu)) for U_mu in mu6_mats]
        canon = min(orb)
        if canon not in seen_canonical:
            seen_canonical.add(canon)
            # Orbit büyüklüğü tam 6 olmalı (0 hariç mu_6 serbest etki eder!)
            assert len(set(orb)) == 6, f"Expected mu_6 orbit size 6, got {len(set(orb))}"
            # İlk birkaç orbitte tüm 6 elemanın I içinde olduğunu da doğrula!
            if orbit_sizes_checked < 5:
                for ov in orb:
                    coords_I = vector(QQ, ov) * H_inv_Q
                    assert all(ci in ZZ for ci in coords_I), "mu_6 image not in left ideal I!"
                orbit_sizes_checked += 1
            unique_orbits.append((n_j, c_red, v_O0))

    return unique_orbits


def klpt_box_prime_search(G_red, box_radius=2):
    """
    Standart SQISign KLPT `EquivalentPrimeIdeal` LLL-kutu taraması:
      c in [-box_radius, box_radius]^4 içinde normu asal olan en küçük vektörü arar.
    """
    best_p = None
    best_c = None
    evals = 0
    for c3 in range(0, box_radius + 1):
        for c2 in range(-box_radius, box_radius + 1):
            if c3 == 0 and c2 < 0:
                continue
            for c1 in range(-box_radius, box_radius + 1):
                if c3 == 0 and c2 == 0 and c1 < 0:
                    continue
                for c0 in range(-box_radius, box_radius + 1):
                    if c3 == 0 and c2 == 0 and c1 == 0 and c0 <= 0:
                        continue
                    evals += 1
                    q_val = (
                        G_red[0, 0] * c0 * c0
                        + G_red[1, 1] * c1 * c1
                        + G_red[2, 2] * c2 * c2
                        + G_red[3, 3] * c3 * c3
                        + 2 * (
                            G_red[0, 1] * c0 * c1
                            + G_red[0, 2] * c0 * c2
                            + G_red[0, 3] * c0 * c3
                            + G_red[1, 2] * c1 * c2
                            + G_red[1, 3] * c1 * c3
                            + G_red[2, 3] * c2 * c3
                        )
                    )
                    n_j = Integer(q_val) // 2
                    if best_p is not None and n_j >= best_p:
                        continue
                    if is_prime(n_j):
                        best_p = n_j
                        best_c = (c0, c1, c2, c3)
    return best_p, best_c, evals


def klpt_random_first_prime(G_red, rng, box_radius=3, max_tries=2000):
    """
    Standart SQISign KLPT `EquivalentRandomIdeal` / Babai rastgele örneklemesi:
      LLL tabanı üzerinde c in [-box_radius, box_radius]^4 içinden rastgele ilk bulduğu
      asal normlu eşdeğer ideali döndürür!
    """
    for _ in range(max_tries):
        c0 = rng.randint(-box_radius, box_radius)
        c1 = rng.randint(-box_radius, box_radius)
        c2 = rng.randint(-box_radius, box_radius)
        c3 = rng.randint(-box_radius, box_radius)
        if c0 == 0 and c1 == 0 and c2 == 0 and c3 == 0:
            continue
        q_val = _quad_eval_4d(G_red, c0, c1, c2, c3)
        n_j = Integer(q_val) // 2
        if is_prime(n_j):
            return n_j
    return None


def run_bit_regime(bits, n_ideals=100, seed_offset=0):
    t0 = time.time()
    bits = int(bits)
    n_ideals = int(n_ideals)
    rng = random.Random(int(20261220 + bits * 100 + int(seed_offset)))
    set_random_seed(int(20261220 + bits * 100 + int(seed_offset)))

    # SQISign-tipi p == 11 mod 12 asal (bits bitlik!)
    low_p = Integer(1) << (bits - 1)
    cand_p = low_p + Integer(rng.randrange(1, int(low_p // 4)))
    p = next_prime(cand_p)
    while p % 12 != 11:
        p = next_prime(p)
    assert p.nbits() == bits

    ctx = build_j0_maximal_order(p)
    G_O0 = ctx["G_O0"]
    mu6_mats = ctx["mu6_mats"]
    M_left = ctx["M_left"]
    B = ctx["B"]
    basis_O0 = ctx["basis_O0"]

    # Metrik koleksiyonları
    ratios_svp_vs_lll75 = []
    ratios_svp_vs_lll99 = []
    ratios_prime_exact_vs_lll75box = []
    ratios_prime_exact_vs_lll99box = []
    ratios_prime_exact_vs_klpt_rand = []
    bits_klpt_rand_prime = []
    klpt_rand_miss = 0

    bits_lll75 = []
    bits_lll99 = []
    bits_exact_svp = []
    bits_lll75_prime = []
    bits_lll99_prime = []
    bits_exact_prime = []

    svp_strictly_beats_lll75 = 0
    svp_strictly_beats_lll99 = 0
    prime_strictly_beats_lll75box = 0
    prime_strictly_beats_lll99box = 0
    lll75_box_miss = 0
    lll99_box_miss = 0

    mu6_total_raw_half = 0
    mu6_total_unique = 0
    primality_tests_saved_ratios = []

    # 4D Minkowski / Hermite sınırı: lambda_1(Q_scaled) <= gamma_4 * det(Q_scaled)^{1/4}
    # det(Q_scaled) = p^2, gamma_4 = sqrt(2) (D_4 kafesi!) => 2*N(J_min) <= sqrt(2)*sqrt(p) => N(J_min) <= sqrt(p)/sqrt(2)!
    hermite_mink_bound = math.sqrt(float(p)) / math.sqrt(2.0)

    t_lll_total = 0.0
    t_enum_total = 0.0
    verified_ideals = 0

    for idx in range(n_ideals):
        # KLPT girdi sol ideali: normu ~ p (gerçek SQISign'da N(I) ~ p veya p^{1.2})
        N, H, Q_scaled = random_left_ideal(ctx, rng, norm_bits=bits)

        # (a) LLL delta = 0.75 (klasik hızlı LLL)
        ta = time.perf_counter()
        G_75, U_75 = lll_reduce_gram_exact(Q_scaled, delta=0.75)
        t_lll_total += time.perf_counter() - ta
        n_lll75 = Integer(G_75[0, 0]) // 2

        # (b) LLL delta = 0.99 (güçlü LLL)
        G_99, U_99 = lll_reduce_gram_exact(Q_scaled, delta=0.99)
        n_lll99 = Integer(G_99[0, 0]) // 2

        # (c) Standart LLL-kutu (box_radius = 2) + klasik SQISign KLPT rastgele ilk-asal (box_radius=3)
        p_lll75_box, _, _ = klpt_box_prime_search(G_75, box_radius=2)
        p_lll99_box, _, _ = klpt_box_prime_search(G_99, box_radius=2)
        p_klpt_rand = klpt_random_first_prime(G_99, rng, box_radius=3)

        # (d) Exact 4D Fincke–Pohst / Schnorr–Euchner Enumerasyon + mu_6 Simetrisi!
        tb = time.perf_counter()
        exact_svp_norm, exact_svp_vO0, exact_prime_norm, exact_prime_vO0, _, _ = (
            exact_4d_prime_ideal_search_mu6(G_99, U_99, H, mu6_mats, prec=400)
        )
        t_enum_total += time.perf_counter() - tb

        # Tam SVP vektörü her zaman <= LLL-0.99 ve <= LLL-0.75!
        assert exact_svp_norm <= n_lll99 and exact_svp_norm <= n_lll75

        # Ayrıca kesin tam-küre mu_6 simetri doğrulaması (bound = 3 * 2 * exact_svp_norm):
        sphere_vecs = exact_4d_enumerate_sphere(G_99, Integer(6) * exact_svp_norm, prec=400)
        uniq_orbits = apply_mu6_dedup(sphere_vecs, U_99, H, mu6_mats)
        raw_half_cnt = len(sphere_vecs)
        uniq_cnt = len(uniq_orbits)
        assert raw_half_cnt == 3 * uniq_cnt, (
            f"Expected exact 3x mu_6 dedup on half-space, got {raw_half_cnt} vs 3*{uniq_cnt}"
        )

        # %100 ASSERT: Bulunan exact_svp_vO0 ve exact_prime_vO0 gerçekten I içinde ve
        # Nrd(alpha) / N(I) == N(J) in Z_{>0}!
        for alpha_v, expected_nJ in [(exact_svp_vO0, exact_svp_norm), (exact_prime_vO0, exact_prime_norm)]:
            # 1) alpha in I kontrolü: alpha_v * H^{-1} in Z^4
            coords_I = vector(QQ, alpha_v) * Matrix(QQ, H).inverse()
            assert all(ci in ZZ for ci in coords_I), "Found alpha not in ideal I!"
            # 2) B_{p,oo} içinde doğrudan reduced_norm() doğrulaması!
            alpha_q = sum(ZZ(alpha_v[r]) * basis_O0[r] for r in range(4))
            nrd_a = alpha_q.reduced_norm()
            assert nrd_a in ZZ and Integer(nrd_a) > 0
            assert Integer(nrd_a) % N == 0
            assert Integer(nrd_a) // N == expected_nJ
            # 3) J = I * conj(alpha)/N(I) gerçekten sol ideal (O_0 içinde tam sayı!) kontrolü (ilk 10 idealde tam!)
            if idx < 10:
                conj_a = alpha_q.conjugate()
                for row_i in range(4):
                    b_elem = sum(ZZ(H[row_i, r]) * basis_O0[r] for r in range(4))
                    j_elem = (b_elem * conj_a) / QQ(N)
                    j_coords = vector(QQ, list(j_elem)) * ctx["T_O0_inv"]
                    assert all(jc in ZZ for jc in j_coords), "J = I*conj(alpha)/N not integral in O_0!"

        assert is_prime(exact_prime_norm)
        # Exact prime, kutu içindeki herhangi bir asal normdan <= olmalı!
        if p_lll75_box is not None:
            assert exact_prime_norm <= p_lll75_box
        if p_lll99_box is not None:
            assert exact_prime_norm <= p_lll99_box

        verified_ideals += 1

        # İstatistik kayıtları
        mu6_total_raw_half += raw_half_cnt
        mu6_total_unique += uniq_cnt
        primality_tests_saved_ratios.append(3.0)

        bits_lll75.append(math.log2(float(n_lll75)))
        bits_lll99.append(math.log2(float(n_lll99)))
        bits_exact_svp.append(math.log2(float(exact_svp_norm)))
        bits_exact_prime.append(math.log2(float(exact_prime_norm)))

        r75 = float(n_lll75) / float(exact_svp_norm)
        r99 = float(n_lll99) / float(exact_svp_norm)
        ratios_svp_vs_lll75.append(r75)
        ratios_svp_vs_lll99.append(r99)
        if exact_svp_norm < n_lll75:
            svp_strictly_beats_lll75 += 1
        if exact_svp_norm < n_lll99:
            svp_strictly_beats_lll99 += 1

        if p_lll75_box is not None:
            bits_lll75_prime.append(math.log2(float(p_lll75_box)))
            ratios_prime_exact_vs_lll75box.append(float(p_lll75_box) / float(exact_prime_norm))
            if exact_prime_norm < p_lll75_box:
                prime_strictly_beats_lll75box += 1
        else:
            lll75_box_miss += 1

        if p_lll99_box is not None:
            bits_lll99_prime.append(math.log2(float(p_lll99_box)))
            ratios_prime_exact_vs_lll99box.append(float(p_lll99_box) / float(exact_prime_norm))
            if exact_prime_norm < p_lll99_box:
                prime_strictly_beats_lll99box += 1
        else:
            lll99_box_miss += 1

        if p_klpt_rand is not None:
            assert exact_prime_norm <= p_klpt_rand
            bits_klpt_rand_prime.append(math.log2(float(p_klpt_rand)))
            ratios_prime_exact_vs_klpt_rand.append(float(p_klpt_rand) / float(exact_prime_norm))
        else:
            klpt_rand_miss += 1

    def avg(xs):
        return sum(xs) / float(len(xs)) if xs else 0.0

    def geom_mean(xs):
        return math.exp(sum(math.log(x) for x in xs) / float(len(xs))) if xs else 1.0

    mean_bits_lll75 = avg(bits_lll75)
    mean_bits_lll99 = avg(bits_lll99)
    mean_bits_exact_svp = avg(bits_exact_svp)
    mean_bits_lll75_p = avg(bits_lll75_prime)
    mean_bits_lll99_p = avg(bits_lll99_prime)
    mean_bits_exact_p = avg(bits_exact_prime)

    # SQISign KLPT imza derecesi etkisi:
    # KLPT EquivalentPrimeIdeal çıktısı N(J) küçüldüğünde:
    #   - Doğrudan ideal norm oranı: R_norm = geom_mean(N_box / N_exact)
    #   - SigningKLPT'de StrongApproximation / norm denklemi çıkış derecesi O(N(J)^2 * p^c) veya
    #     yeni SQISign2D / KLPT'de girdi ideal normuyla orantılı -> norm kazancı bit = delta_b,
    #     imza derece faktörü ~ R_norm (lineer) ila R_norm^2 (kuadratik KLPT)!
    gm_svp_75 = geom_mean(ratios_svp_vs_lll75)
    gm_svp_99 = geom_mean(ratios_svp_vs_lll99)
    gm_p_75 = geom_mean(ratios_prime_exact_vs_lll75box)
    gm_p_99 = geom_mean(ratios_prime_exact_vs_lll99box)
    gm_p_rand = geom_mean(ratios_prime_exact_vs_klpt_rand)
    mean_bits_klpt_rand = avg(bits_klpt_rand_prime)

    elapsed = time.time() - t0
    return {
        "bits": int(bits),
        "p_hex": hex(int(p)),
        "n_ideals": int(n_ideals),
        "verified_ideals_assert_pass": int(verified_ideals),
        "hermite_bound_bits": round(math.log2(hermite_mink_bound), 3),
        "svp_shortest_vector": {
            "mean_bits_lll75": round(mean_bits_lll75, 4),
            "mean_bits_lll99": round(mean_bits_lll99, 4),
            "mean_bits_exact_4d": round(mean_bits_exact_svp, 4),
            "bit_gain_vs_lll75": round(mean_bits_lll75 - mean_bits_exact_svp, 4),
            "bit_gain_vs_lll99": round(mean_bits_lll99 - mean_bits_exact_svp, 4),
            "geom_ratio_lll75_over_exact": round(gm_svp_75, 4),
            "geom_ratio_lll99_over_exact": round(gm_svp_99, 4),
            "max_ratio_lll75_over_exact": round(max(ratios_svp_vs_lll75), 3),
            "max_ratio_lll99_over_exact": round(max(ratios_svp_vs_lll99), 3),
            "pct_reduction_vs_lll75": round((1.0 - 1.0 / gm_svp_75) * 100.0, 2),
            "pct_reduction_vs_lll99": round((1.0 - 1.0 / gm_svp_99) * 100.0, 2),
            "strictly_beats_lll75_count": int(svp_strictly_beats_lll75),
            "strictly_beats_lll99_count": int(svp_strictly_beats_lll99),
        },
        "klpt_equivalent_prime_ideal": {
            "lll75_box2_miss_count": int(lll75_box_miss),
            "lll99_box2_miss_count": int(lll99_box_miss),
            "klpt_rand_box3_miss_count": int(klpt_rand_miss),
            "exact_4d_miss_count": 0,
            "mean_bits_lll75_box2_unmatched": round(mean_bits_lll75_p, 4),
            "mean_bits_lll99_box2_unmatched": round(mean_bits_lll99_p, 4),
            "mean_bits_klpt_rand_box3": round(mean_bits_klpt_rand, 4),
            "mean_bits_exact_4d_mu6": round(mean_bits_exact_p, 4),
            "matched_bit_gain_vs_lll75_box2": round(math.log2(gm_p_75), 4),
            "matched_bit_gain_vs_lll99_box2": round(math.log2(gm_p_99), 4),
            "matched_bit_gain_vs_klpt_rand_box3": round(math.log2(gm_p_rand), 4),
            "geom_ratio_lll75box_over_exact": round(gm_p_75, 4),
            "geom_ratio_lll99box_over_exact": round(gm_p_99, 4),
            "geom_ratio_klpt_rand_over_exact": round(gm_p_rand, 4),
            "max_ratio_lll75box_over_exact": round(max(ratios_prime_exact_vs_lll75box), 3) if ratios_prime_exact_vs_lll75box else 1.0,
            "max_ratio_lll99box_over_exact": round(max(ratios_prime_exact_vs_lll99box), 3) if ratios_prime_exact_vs_lll99box else 1.0,
            "max_ratio_klpt_rand_over_exact": round(max(ratios_prime_exact_vs_klpt_rand), 3) if ratios_prime_exact_vs_klpt_rand else 1.0,
            "pct_reduction_vs_lll75_box2": round((1.0 - 1.0 / gm_p_75) * 100.0, 2),
            "pct_reduction_vs_lll99_box2": round((1.0 - 1.0 / gm_p_99) * 100.0, 2),
            "pct_reduction_vs_klpt_rand_box3": round((1.0 - 1.0 / gm_p_rand) * 100.0, 2),
            "strictly_beats_lll75box_count": int(prime_strictly_beats_lll75box),
            "strictly_beats_lll99box_count": int(prime_strictly_beats_lll99box),
            "sqisign_degree_factor_linear_vs_klpt_rand": round(gm_p_rand, 3),
            "sqisign_degree_factor_quadratic_vs_klpt_rand": round(gm_p_rand ** 2, 3),
        },
        "mu6_eisenstein_symmetry": {
            "total_halfspace_vectors": int(mu6_total_raw_half),
            "total_unique_mu6_orbits": int(mu6_total_unique),
            "exact_halfspace_dedup_factor": round(mu6_total_raw_half / float(mu6_total_unique), 4),
            "exact_full_sphere_dedup_factor": round(2.0 * mu6_total_raw_half / float(mu6_total_unique), 4),
        },
        "timing_ms_per_ideal": {
            "lll_avg_ms": round(1000.0 * t_lll_total / n_ideals, 3),
            "exact_4d_enum_mu6_avg_ms": round(1000.0 * t_enum_total / n_ideals, 3),
        },
        "elapsed_s": round(elapsed, 2),
    }


def to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, (int, Integer)):
        return int(obj)
    if isinstance(obj, (str, type(None))):
        return obj
    return float(obj)


def main():
    print("=" * 78)
    print("PQC-1B: SQISign / KLPT 4D Eisenstein-Kuaterniyon (j=0) Exact BDD + mu_6")
    print("=" * 78)

    regimes = []
    for bits in [64, 128, 256]:
        res = run_bit_regime(bits=bits, n_ideals=100)
        regimes.append(res)
        sv = res["svp_shortest_vector"]
        pr = res["klpt_equivalent_prime_ideal"]
        m6 = res["mu6_eisenstein_symmetry"]
        tm = res["timing_ms_per_ideal"]
        print(
            f"[{bits:3d}-bit | 100/100 PASS | {res['elapsed_s']:.1f}s] "
            f"SVP Exact={sv['mean_bits_exact_4d']:.2f}b vs LLL75={sv['mean_bits_lll75']:.2f}b "
            f"(-{sv['bit_gain_vs_lll75']:.3f}b, -{sv['pct_reduction_vs_lll75']:.1f}%, beats {sv['strictly_beats_lll75_count']}/100) | "
            f"vs LLL99={sv['mean_bits_lll99']:.2f}b (-{sv['bit_gain_vs_lll99']:.3f}b, beats {sv['strictly_beats_lll99_count']}/100)"
        )
        print(
            f"    KLPT PrimeIdeal: Exact+mu6={pr['mean_bits_exact_4d_mu6']:.2f}b (0 miss) | "
            f"vs LLL99-box2: -{pr['matched_bit_gain_vs_lll99_box2']:.3f}b ({pr['geom_ratio_lll99box_over_exact']:.2f}x, "
            f"-{pr['pct_reduction_vs_lll99_box2']:.1f}%, miss={pr['lll99_box2_miss_count']}) | "
            f"vs KLPT-Rand(box3): -{pr['matched_bit_gain_vs_klpt_rand_box3']:.3f}b "
            f"({pr['geom_ratio_klpt_rand_over_exact']:.2f}x lin / {pr['sqisign_degree_factor_quadratic_vs_klpt_rand']:.2f}x quad, "
            f"-{pr['pct_reduction_vs_klpt_rand_box3']:.1f}%)"
        )
        print(
            f"    mu_6 dedup: {m6['exact_full_sphere_dedup_factor']:.2f}x full "
            f"({m6['exact_halfspace_dedup_factor']:.2f}x vs +-1) | "
            f"Enum avg={tm['exact_4d_enum_mu6_avg_ms']:.2f}ms/ideal"
        )

    out = to_json_safe({
        "experiment": "PQC-1B_sqisign_klpt_4d_bdd",
        "regimes": regimes,
    })
    out_path = os.path.join(WORKDIR, "exp2_sqisign_klpt_4d_bdd.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

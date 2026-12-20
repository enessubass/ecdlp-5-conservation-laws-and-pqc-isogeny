# -*- coding: utf-8 -*-
"""
Cephe 1 - Deney 1 & Deney 2:
  1) Tam Sembolik Riemann-Roch Kuadratik İndirgemesi (m=6, E_7: y^2 = x^3 + 7)
     P(x)^2 - L(x)^2*(x^3 + 7) = (x - x_R)*(x^5 - e1*x^4 + e2*x^3 - e3*x^2 + e4*x - e5)
     c3, c1, c0 lineer eliminasyonu -> 2 serbest parametre (c2, c4) ve 3 denklem (F3, F4, F5).
     c2^2 lineer eliminasyonu + resultant ile tek büyük değişken c4 cinsinden 2 denklem.
     E_7(F_1009) üzerinde 20 rastgele 5-nokta toplamı P1+...+P5 = R için %100 assert.
  2) Elimine Edilmemiş (Uneliminated) Riemann-Roch Coppersmith Testi:
     - Büyük değişkenler (c2, c4) ~ p^1 (veya c4 ~ p^1) + küçük değişkenler |e_j| < p^(j*alpha)
     - Tam QQ Newton politopu, çok-polinom Jochemsz-May / Herrmann-May shift kafesi,
       unravelled linearization ve büyük değişken hacim maliyeti analizi.
     - Canlı Sage LLL testi (hem karma-boyutlu gerçek beta=1 kill-switch, hem küçük-c pozitif kontrol).
"""

import json
import time
from sage.all import *

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
t_start = time.time()

print("=" * 78)
print("DENEY 1: TAM SEMBOLİK RIEMANN-ROCH KUADRATİK İNDİRGEMESİ (m=6, E_7)")
print("=" * 78)

# =============================================================================
# 1.1 Sembolik Polinom Kurulumu: K = Frac(QQ[xR, yR]) üzerinde
#     yR^2 = xR^3 + 7 bağıntısını tam olarak koruyan bölüm halkası kullanalım
#     (ya da R_base = QQ[xR, yR]/(yR^2 - xR^3 - 7)).
# =============================================================================
R_sym = PolynomialRing(QQ, ['c1', 'c2', 'c3', 'c4', 'c0', 'e1', 'e2', 'e3', 'e4', 'e5', 'xR', 'yR'], order='degrevlex')
c1, c2, c3, c4, c0, e1, e2, e3, e4, e5, xR, yR = R_sym.gens()
Rx = PolynomialRing(R_sym, 'x')
x = Rx.gen()

# Curve relation: yR^2 - (xR^3 + 7) = 0
curve_rel = yR**2 - (xR**3 + 7)

P_poly = x**3 + c3*x**2 + c1*x + c0
L_poly = c4*x + c2
U_poly = P_poly**2 - L_poly**2 * (x**3 + 7)

G5_poly = x**5 - e1*x**4 + e2*x**3 - e3*x**2 + e4*x - e5
Target_poly = (x - xR) * G5_poly

Diff_poly = U_poly - Target_poly

# x^6..x^0 katsayıları
coeffs_U = {d: U_poly[d] for d in range(7)}
coeffs_T = {d: Target_poly[d] for d in range(7)}
coeffs_D = {d: Diff_poly[d] for d in range(7)}

assert coeffs_D[6] == 0, "x^6 katsayısı özdeş 0 olmalı!"

print("\n[1.1] Ham U(x) = P(x)^2 - L(x)^2*(x^3+7) katsayıları ve e_j bağıntıları:")
raw_eqs_info = {}
for d in range(5, -1, -1):
    print(f"  [x^{d}]: {coeffs_U[d]}  ==  {coeffs_T[d]}")
    raw_eqs_info[f"x^{d}"] = {
        "U_coeff": str(coeffs_U[d]),
        "target_coeff": str(coeffs_T[d]),
        "deg_in_c": int(max(sum(m[i] for i in range(5)) for m in coeffs_U[d].exponents()))
    }
    assert raw_eqs_info[f"x^{d}"]["deg_in_c"] <= 2, "Ham sistem tam kuadratik (deg<=2) olmalı!"

# e_1..e_5'i doğrudan U(x)/(x - xR) ile (c0, c1, c2, c3, c4) cinsinden tam kuadratik ifade edelim!
# P(xR) + L(xR)*yR = 0 => c0 = -xR^3 - c3*xR^2 - c1*xR - (c4*xR + c2)*yR
c0_expr = -(xR**3 + c3*xR**2 + c1*xR + (c4*xR + c2)*yR)

# U(xR) mod (yR^2 - xR^3 - 7) == 0 doğrulaması:
U_at_xR = U_poly(xR).subs({c0: c0_expr})
# yR^2 -> xR^3 + 7 indirgemesi
def reduce_yR2(poly_in):
    """yR^2 -> xR^3 + 7 indirgemesi (tam sembolik, R_sym üzerinde)."""
    # Polinomu yR'ye göre ayrıştırıp yR^2 yerine xR^3+7 koy
    p_y = poly_in.polynomial(yR)
    res = R_sym(0)
    for deg_y, cf in enumerate(p_y.list()):
        if cf == 0:
            continue
        q_y, r_y = divmod(deg_y, 2)
        res += cf * ((xR**3 + 7)**q_y) * (yR**r_y)
    return res

U_at_xR_red = reduce_yR2(U_at_xR)
assert U_at_xR_red == 0, f"U(xR) sıfır olmalıydı, kalan: {U_at_xR_red}"
print("\n[ASSERT PASS] P(xR) + L(xR)*yR = 0 altında U(xR) == 0 (mod yR^2 - xR^3 - 7) kanıtlandı!")

# Bölme özdeşliği ile e1..e5'in (c1, c2, c3, c4) cinsinden TAM KUADRATİK formülleri:
# U(x) = (x - xR)(x^5 - e1 x^4 + e2 x^3 - e3 x^2 + e4 x - e5)
# Katsayılardan ardışık çıkarma (c0 yerine c0_expr koyarak):
U_c0_coeffs = {d: reduce_yR2(coeffs_U[d].subs({c0: c0_expr})) for d in range(7)}
e1_quad = -U_c0_coeffs[5] - xR
e2_quad = U_c0_coeffs[4] - xR * e1_quad
e3_quad = -U_c0_coeffs[3] - xR * e2_quad
e4_quad = U_c0_coeffs[2] - xR * e3_quad
e5_quad = -U_c0_coeffs[1] - xR * e4_quad

# Kalan sabit terim kontrolü: U_c0_coeffs[0] == xR * e5_quad (mod yR^2 - xR^3 - 7)
rem_const = reduce_yR2(U_c0_coeffs[0] - xR * e5_quad)
assert rem_const == 0, f"Kalan sabit terim sıfır olmalıydı: {rem_const}"
print("[ASSERT PASS] (e1..e5) tam kuadratik formülleri U(x) = (x-xR)*G5(x) özdeşliğini tam sağlar!")

e_quad_list = [e1_quad, e2_quad, e3_quad, e4_quad, e5_quad]
quad_formulas_summary = {}
for idx, eq in enumerate(e_quad_list, 1):
    deg_c = max(sum(m[i] for i in range(4)) for m in eq.exponents())
    assert deg_c == 2, f"e_{idx} (c1..c4)'te kuadratik olmalı, bulunan: {deg_c}"
    quad_formulas_summary[f"e{idx}"] = {
        "deg_in_c1_c4": int(deg_c),
        "num_terms": int(len(eq.monomials())),
        "formula": str(eq)
    }
    print(f"  e_{idx}(c1..c4): deg_c={deg_c}, terim={len(eq.monomials())}")

# =============================================================================
# 1.2 c3, c1, c0 Lineer Eliminasyonu -> 2 Serbest Parametre (c2, c4) ve 3 Denklem (F3, F4, F5)
# =============================================================================
# [x^5]: 2*c3 - c4^2 = -(e1 + xR)  =>  c3 = (c4^2 - e1 - xR)/2
c3_expr = (c4**2 - e1 - xR) / QQ(2)
assert coeffs_D[5].subs({c3: c3_expr}) == 0

# [x^4]: c3^2 + 2*c1 - 2*c4*c2 = e2 + xR*e1  =>  c1 = (e2 + xR*e1 + 2*c4*c2 - c3^2)/2
c1_expr = (e2 + xR*e1 + 2*c4*c2 - c3_expr**2) / QQ(2)
assert coeffs_D[4].subs({c3: c3_expr, c1: c1_expr}) == 0

# R şartı: c0 = -xR^3 - c3*xR^2 - c1*xR - (c4*xR + c2)*yR
c0_elim = -(xR**3 + c3_expr*xR**2 + c1_expr*xR + (c4*xR + c2)*yR)

# Kalan 3 denklem (tam katsayı ölçeklemesiyle paydaları temizleyelim):
# F3 := [x^3] of Diff_poly, F4 := [x^2] of Diff_poly, F5 := [x^1] of Diff_poly, F6 := [x^0] of Diff_poly
subs_map = {c3: c3_expr, c1: c1_expr, c0: c0_elim}
F3_raw = reduce_yR2(coeffs_D[3].subs(subs_map))
F4_raw = reduce_yR2(coeffs_D[2].subs(subs_map))
F5_raw = reduce_yR2(coeffs_D[1].subs(subs_map))
F6_raw = reduce_yR2(coeffs_D[0].subs(subs_map))

# Özdeşlik kontrolü: F3*xR^3 + F4*xR^2 + F5*xR + F6 == 0 (mod yR^2 - xR^3 - 7)
syzygy_chk = reduce_yR2(F3_raw * xR**3 + F4_raw * xR**2 + F5_raw * xR + F6_raw)
assert syzygy_chk == 0, f"Syzygy sağlanmadı: {syzygy_chk}"
print("\n[ASSERT PASS] 4. kalan denklem F6 = -(xR^3*F3 + xR^2*F4 + xR*F5) özdeş olarak bağımlı!")

# Paydaları tam sayı yapmak için ölçekleyelim (LCM of denominators)
def clear_denom(p):
    den = lcm([QQ(c).denominator() for c in p.coefficients()])
    return p * den, int(den)

F3, den3 = clear_denom(F3_raw)
F4, den4 = clear_denom(F4_raw)
F5, den5 = clear_denom(F5_raw)

# Derece ve monom istatistikleri (genel sembolik xR, yR ve sabit R üzerinde)
def poly_stats(p, name, specialize_R=None):
    if specialize_R is not None:
        p_use = p.subs(specialize_R)
    else:
        p_use = p
    exps = p_use.exponents()
    # değişken indeksleri: c1:0, c2:1, c3:2, c4:3, c0:4, e1:5, e2:6, e3:7, e4:8, e5:9, xR:10, yR:11
    deg_c2 = max(m[1] for m in exps)
    deg_c4 = max(m[3] for m in exps)
    deg_c24 = max(m[1] + m[3] for m in exps)
    deg_e_each = [max(m[5+j] for m in exps) for j in range(5)]
    deg_e_tot = max(sum(m[5+j] for j in range(5)) for m in exps)
    deg_ce_tot = max(m[1] + m[3] + sum(m[5+j] for j in range(5)) for m in exps)
    # Ağırlıklı derece w(e_j)=j, w(c2)=3, w(c4)=1 (homojen eğri ağırlığı: x~1, y~3/2, P~3, L~3/2 -> c4~1/2?
    # Hayır, L^2*x^3 ~ x^6 => c4^2*x^5 ~ x^6 => w(c4)=1/2, w(c2)=3/2; 2x ağırlıkla w(x)=2, w(c4)=1, w(c2)=3, w(e_j)=2j)
    w_deg = max(3*m[1] + 1*m[3] + sum(2*(j+1)*m[5+j] for j in range(5)) for m in exps)
    info = {
        "name": name,
        "num_monomials": int(len(exps)),
        "deg_c2": int(deg_c2),
        "deg_c4": int(deg_c4),
        "deg_total_c2_c4": int(deg_c24),
        "deg_e_each": [int(d) for d in deg_e_each],
        "deg_total_e": int(deg_e_tot),
        "deg_total_c_and_e": int(deg_ce_tot),
        "weighted_deg_2x": int(w_deg),
    }
    return info

# F_1009 üzerinde sabit bir R noktası seçelim (özel olmayan genel R)
p_test = 1009
E_test = EllipticCurve(GF(p_test), [0, 7])
pts_test = [P for P in E_test.points() if P != E_test(0) and P[0] != 0 and P[1] != 0]
R_sample = pts_test[17]
xR_val, yR_val = Integer(R_sample[0]), Integer(R_sample[1])
# Sabit rasyonel R için (xR=2, yR=sqrt(15) değil; tam tamsayı nokta seçelim: E_7(QQ)'de rasyonel nokta yok
# ama F_1009 üzerinde R_sample veya QQ üzerinde genel xR=3, yR=5 ile (yR^2=xR^3+7 yerine sembolik xR, yR'yi sabit katsayı sayabiliriz!))
# En doğrusu: katsayı halkasını Frac(QQ[xR, yR]) gibi görüp sadece (c2, c4, e1..e5) monomlarını saymak!
R_ce = PolynomialRing(QQ, ['c2', 'c4', 'e1', 'e2', 'e3', 'e4', 'e5'], order='degrevlex')

def count_ce_monomials(p):
    """(xR, yR)'yi sabit katsayı sayarak (c2, c4, e1..e5) cinsinden tekil monom sayısını ve dereceleri döner."""
    mon_set = set()
    for m in p.exponents():
        mon_set.add((m[1], m[3], m[5], m[6], m[7], m[8], m[9]))
    deg_c2 = max(t[0] for t in mon_set)
    deg_c4 = max(t[1] for t in mon_set)
    deg_c24 = max(t[0] + t[1] for t in mon_set)
    deg_e_each = [max(t[2+j] for t in mon_set) for j in range(5)]
    deg_e_tot = max(sum(t[2+j] for j in range(5)) for t in mon_set)
    deg_all = max(sum(t) for t in mon_set)
    # c2'nin baş katsayısı kontrolü
    return {
        "num_ce_monomials": int(len(mon_set)),
        "deg_c2": int(deg_c2),
        "deg_c4": int(deg_c4),
        "deg_c2_c4": int(deg_c24),
        "deg_e_each": [int(d) for d in deg_e_each],
        "deg_e_total": int(deg_e_tot),
        "deg_ce_total": int(deg_all),
        "monomials": sorted(list(mon_set))
    }

print("\n[1.2] (c3, c1, c0) elendikten sonra kalan 3 denklem (F3, F4, F5) yapısı:")
F_stats = {}
for name, Fp, den in [("F3", F3, den3), ("F4", F4, den4), ("F5", F5, den5)]:
    st_sym = poly_stats(Fp, name)
    st_ce = count_ce_monomials(Fp)
    # monomials listesini json'a sığdırmak için ayrı tutalım
    st_ce_clean = {k: v for k, v in st_ce.items() if k != "monomials"}
    st_ce_clean["scale_denom"] = den
    st_ce_clean["num_full_sym_monomials_with_xR_yR"] = st_sym["num_monomials"]
    F_stats[name] = st_ce_clean
    print(f"  {name} (x{den}): deg_c2={st_ce['deg_c2']}, deg_c4={st_ce['deg_c4']}, "
          f"deg(c2,c4)={st_ce['deg_c2_c4']}, deg_e={st_ce['deg_e_each']} (tot={st_ce['deg_e_total']}), "
          f"deg_tot={st_ce['deg_ce_total']}, #(c2,c4,e)-monom={st_ce['num_ce_monomials']}, "
          f"#tam-sembolik={st_sym['num_monomials']}")

# =============================================================================
# 1.3 c2 Eliminasyonu: c2^2 Lineer Süzme + Tek Büyük Değişken c4 Cinsinden 2 Denklem!
# =============================================================================
print("\n[1.3] c2 Eliminasyonu -> Tek büyük değişken c4 cinsinden 2 denklem:")
# F3, F4, F5'in c2'ye göre katsayılarına bakalım:
F3_c2 = F3.polynomial(c2)
F4_c2 = F4.polynomial(c2)
F5_c2 = F5.polynomial(c2)

a3, b3, d3 = R_sym(F3_c2[2]), R_sym(F3_c2[1]), R_sym(F3_c2[0])
a4, b4, d4 = R_sym(F4_c2[2]), R_sym(F4_c2[1]), R_sym(F4_c2[0])
a5, b5, d5 = R_sym(F5_c2[2]), R_sym(F5_c2[1]), R_sym(F5_c2[0])

print(f"  [c2^2] F3 = {a3}")
print(f"  [c2^2] F4 = {a4}")
print(f"  [c2^2] F5 = {a5}")
assert a3.is_constant() and a3 != 0, "F3 c2'de sabit katsayılı kuadratik olmalı!"

# c2^2'yi lineer olarak ele:
# H4 = a3*F4 - a4*F3 -> c2'de LINEER!
# H5 = a3*F5 - a5*F3 -> c2'de LINEER!
H4 = reduce_yR2(a3 * F4 - a4 * F3)
H5 = reduce_yR2(a3 * F5 - a5 * F3)

H4_c2 = H4.polynomial(c2)
H5_c2 = H5.polynomial(c2)
assert H4_c2.degree() == 1, f"H4 c2'de lineer olmalı, deg={H4_c2.degree()}"
assert H5_c2.degree() == 1, f"H5 c2'de lineer olmalı, deg={H5_c2.degree()}"
print("[ASSERT PASS] H4 = a3*F4 - a4*F3 ve H5 = a3*F5 - a5*F3 her ikisi de c2'de TAM LİNEER!")

A4, B4 = R_sym(H4_c2[1]), R_sym(H4_c2[0])
A5, B5 = R_sym(H5_c2[1]), R_sym(H5_c2[0])

# A4 ve A5'in ortak çarpanı (c4 gibi) var mı bakalım!
# Önce gcd kontrolü (R_sym üzerinde)
g_A45 = gcd(A4, A5)
print(f"  A4 = {A4}")
print(f"  A5 (kısmi kontrol): deg_c4={A5.degree(c4)}, terms={len(A5.monomials())}")
print(f"  gcd(A4, A5) = {g_A45}")

# H4 ve H5'ten c2 eliminasyonu: G_lin = A4*B5 - A5*B4 (c2 yok!)
# Ayrıca F3 ile H4'ten c2 eliminasyonu: G_quad = a3*B4^2 - b3*A4*B4 + d3*A4^2 (c2 yok!)
G_lin_raw = reduce_yR2(A4 * B5 - A5 * B4)
G_quad_raw = reduce_yR2(a3 * B4**2 - b3 * A4 * B4 + d3 * A4**2)

# Ortak/yabancı çarpanları (ör. c4^k veya sabitler) ayıklayalım:
# R_sym üzerinde (yR^2 = xR^3+7 olmadan) veya sabit R = R_sample (F_1009 üzerinde) çarpan kontrolü yapalım!
# Önce tam sembolik resultantları da alalım: Res_{c2}(F3, F4) ve Res_{c2}(F3, F5)
# Kuadratik-kuadratik resultant formülü (Sylvester 4x4, tam):
def quad_resultant(p_a, p_b, p_c, q_a, q_b, q_c):
    # Res(p_a t^2 + p_b t + p_c, q_a t^2 + q_b t + q_c)
    s0 = p_a * q_c - p_c * q_a
    s1 = p_a * q_b - p_b * q_a
    s2 = p_b * q_c - p_c * q_b
    return reduce_yR2(s0**2 - s1 * s2)

Res34 = quad_resultant(a3, b3, d3, a4, b4, d4)
Res35 = quad_resultant(a3, b3, d3, a5, b5, d5)

# G_quad_raw ile Res34 arasındaki ilişkiyi kontrol edelim!
# H4 = a3*F4 - a4*F3 = A4*c2 + B4 => Res(F3, H4) = a3 * Res(F3, F4) (mod a3^2)
# Gerçekten Res(a3 t^2 + b3 t + d3, A4 t + B4) = a3*B4^2 - b3*A4*B4 + d3*A4^2 = G_quad_raw!
# Ve Res(F3, a3*F4 - a4*F3) = a3^2 * Res(F3, F4)!
assert reduce_yR2(G_quad_raw - a3 * Res34) == 0, "G_quad_raw == a3 * Res34 olmalı!"
print("[ASSERT PASS] G_quad_raw == a3 * Res_{c2}(F3, F4) özdeşliği doğrulandı!")

# F_1009'da R_sample için çarpanlara ayırıp yabancı çarpan var mı bakalım:
Fp = GF(p_test)
R_fp = PolynomialRing(Fp, ['c4', 'e1', 'e2', 'e3', 'e4', 'e5'], order='degrevlex')
c4_f, e1_f, e2_f, e3_f, e4_f, e5_f = R_fp.gens()
sub_fp = {xR: xR_val, yR: yR_val, c4: c4_f, e1: e1_f, e2: e2_f, e3: e3_f, e4: e4_f, e5: e5_f}

def eval_to_fp(p):
    # p yalnızca (c4, e1..e5, xR, yR) içermeli
    res = R_fp(0)
    for coeff, mon in zip(p.coefficients(), p.monomials()):
        e = mon.exponents()[0]
        assert e[0] == 0 and e[1] == 0 and e[2] == 0 and e[4] == 0
        c_val = Fp(coeff) * (Fp(xR_val)**e[10]) * (Fp(yR_val)**e[11])
        if c_val != 0:
            res += c_val * (c4_f**e[3]) * (e1_f**e[5]) * (e2_f**e[6]) * (e3_f**e[7]) * (e4_f**e[8]) * (e5_f**e[9])
    return res

Res34_fp = eval_to_fp(Res34)
Res35_fp = eval_to_fp(Res35)
G_lin_fp = eval_to_fp(G_lin_raw)

fac_Res34 = Res34_fp.factor()
fac_Res35 = Res35_fp.factor()
fac_Glin = G_lin_fp.factor()

print("\n  F_1009 üzerinde sabit R için c4-denklemlerinin çarpan yapısı:")
print(f"  Res34 (deg={Res34_fp.total_degree()}, deg_c4={Res34_fp.degree(c4_f)}, terms={len(Res34_fp.monomials())}): "
      f"çarpan dereceleri = {[(f.total_degree(), f.degree(c4_f), mul) for f, mul in fac_Res34]}")
print(f"  Res35 (deg={Res35_fp.total_degree()}, deg_c4={Res35_fp.degree(c4_f)}, terms={len(Res35_fp.monomials())}): "
      f"çarpan dereceleri = {[(f.total_degree(), f.degree(c4_f), mul) for f, mul in fac_Res35]}")
print(f"  G_lin (deg={G_lin_fp.total_degree()}, deg_c4={G_lin_fp.degree(c4_f)}, terms={len(G_lin_fp.monomials())}): "
      f"çarpan dereceleri = {[(f.total_degree(), f.degree(c4_f), mul) for f, mul in fac_Glin]}")

# Gerçek (sadeleşmiş) 2 c4-denklemini ayıklayalım (yabancı tekil c4 çarpanları vs varsa çıkar):
# G_lin'in en büyük çarpanı ve Res34'ün en büyük çarpanı
G1_fp = max([f for f, _ in fac_Res34], key=lambda f: f.total_degree())
G2_fp = max([f for f, _ in fac_Glin], key=lambda f: f.total_degree())
G3_fp = max([f for f, _ in fac_Res35], key=lambda f: f.total_degree())

def fp_c4_stats(f, name):
    return {
        "name": name,
        "deg_c4": int(f.degree(c4_f)),
        "deg_e_each": [int(f.degree(v)) for v in [e1_f, e2_f, e3_f, e4_f, e5_f]],
        "deg_e_total": int(max(sum(m[1:]) for m in f.exponents())),
        "total_degree": int(f.total_degree()),
        "num_monomials": int(len(f.monomials())),
    }

c4_eqs_stats = {
    "Res34_raw": fp_c4_stats(Res34_fp, "Res34_raw"),
    "Res35_raw": fp_c4_stats(Res35_fp, "Res35_raw"),
    "G_lin_raw": fp_c4_stats(G_lin_fp, "G_lin_raw"),
    "G1_irred_from_Res34": fp_c4_stats(G1_fp, "G1_irred_from_Res34"),
    "G2_irred_from_Glin": fp_c4_stats(G2_fp, "G2_irred_from_Glin"),
    "G3_irred_from_Res35": fp_c4_stats(G3_fp, "G3_irred_from_Res35"),
}

for k, v in c4_eqs_stats.items():
    print(f"  {k:22s}: deg_c4={v['deg_c4']:2d}, deg_e={v['deg_e_each']} (e_tot={v['deg_e_total']}), "
          f"tot_deg={v['total_degree']:2d}, monoms={v['num_monomials']}")

# =============================================================================
# 1.4 Canlı Doğrulama: E_7(F_1009) Üzerinde 20 Rastgele 5-Nokta Toplamı P1+...+P5 = R
# =============================================================================
print("\n[1.4] E_7(F_1009) üzerinde 20 rastgele 5-nokta toplamı canlı doğrulaması:")
set_random_seed(20260401)
R_fp_full = PolynomialRing(Fp, ['c2', 'c4', 'e1', 'e2', 'e3', 'e4', 'e5'])

def eval_F_at_point(poly_sym, vals_dict):
    """poly_sym'i F_1009 üzerinde sayısal değerlendirir."""
    acc = Fp(0)
    # değişken sırası: c1:0, c2:1, c3:2, c4:3, c0:4, e1:5, e2:6, e3:7, e4:8, e5:9, xR:10, yR:11
    vlist = [vals_dict.get(k, Fp(0)) for k in ['c1','c2','c3','c4','c0','e1','e2','e3','e4','e5','xR','yR']]
    for cf, mon in zip(poly_sym.coefficients(), poly_sym.monomials()):
        ex = mon.exponents()[0]
        term = Fp(cf)
        for idx, pw in enumerate(ex):
            if pw:
                term *= vlist[idx]**pw
        acc += term
    return acc

verified_trials = 0
n_trials = 20
R_x_fp = PolynomialRing(Fp, 'x')
xf = R_x_fp.gen()

# Tüm nokta kümesi (0 hariç)
all_pts = [P for P in E_test.points() if P != E_test(0)]
trial_records = []

attempts = 0
while verified_trials < n_trials:
    attempts += 1
    assert attempts < 5000
    chosen = [all_pts[randint(0, len(all_pts) - 1)] for _ in range(5)]
    R_pt = sum(chosen, E_test(0))
    if R_pt == E_test(0):
        continue
    # 6 noktanın x-koordinatları farklı olsun ki tekil interpolasyon garantili olsun
    six_pts = chosen + [-R_pt]
    xs_all = [P[0] for P in six_pts]
    if len(set(xs_all)) < 6:
        continue
    # L(6O) = span{1, x, y, x^2, xy, x^3} içinde 6 noktada sıfır olan f(x,y) = P(x) - L(x)y bul:
    # P(x) = x^3 + c3*x^2 + c1*x + c0, L(x) = c4*x + c2
    # f(x_i, y_i) = 0 => c3*x_i^2 + c1*x_i + c0 - c4*(x_i*y_i) - c2*y_i = -x_i^3
    M_lin = matrix(Fp, 6, 5)
    rhs_lin = vector(Fp, 6)
    for row_i, Pt in enumerate(six_pts):
        xi, yi = Pt[0], Pt[1]
        M_lin[row_i, 0] = xi**2
        M_lin[row_i, 1] = xi
        M_lin[row_i, 2] = Fp(1)
        M_lin[row_i, 3] = -xi * yi
        M_lin[row_i, 4] = -yi
        rhs_lin[row_i] = -(xi**3)
    if M_lin.rank() < 5:
        continue
    # İlk 5 denklemden çöz, 6. denklemi Riemann-Roch gereği otomatik sağlamalı!
    sol = M_lin[:5, :].solve_right(rhs_lin[:5])
    assert M_lin.row(5).dot_product(sol) == rhs_lin[5], "Riemann-Roch 6. nokta şartı otomatik sağlanmalı!"
    c3_v, c1_v, c0_v, c4_v, c2_v = sol

    # Temel simetrik fonksiyonlar e1..e5 (chosen 5 noktasının x koordinatlarından)
    x5 = [P[0] for P in chosen]
    G5_v = prod(xf - xi for xi in x5)
    e1_v = -G5_v[4]
    e2_v = G5_v[3]
    e3_v = -G5_v[2]
    e4_v = G5_v[1]
    e5_v = -G5_v[0]

    # P(xR) + L(xR)*yR == 0 kontrolü (-R = (xR, -yR) kökü!)
    xRv, yRv = R_pt[0], R_pt[1]
    P_xR_val = xRv**3 + c3_v*xRv**2 + c1_v*xRv + c0_v
    L_xR_val = c4_v*xRv + c2_v
    assert P_xR_val + L_xR_val * yRv == 0, "P(xR) + L(xR)*yR == 0 sağlanmalı!"

    # Lineer eliminasyon formülleri kontrolü
    assert c3_v == (c4_v**2 - e1_v - xRv) / Fp(2)
    assert c1_v == (e2_v + xRv*e1_v + 2*c4_v*c2_v - c3_v**2) / Fp(2)
    assert c0_v == -(xRv**3 + c3_v*xRv**2 + c1_v*xRv + (c4_v*xRv + c2_v)*yRv)

    # F3, F4, F5, Res34, Res35, G_lin == 0 kontrolü!
    vdict = {
        'c1': c1_v, 'c2': c2_v, 'c3': c3_v, 'c4': c4_v, 'c0': c0_v,
        'e1': e1_v, 'e2': e2_v, 'e3': e3_v, 'e4': e4_v, 'e5': e5_v,
        'xR': xRv, 'yR': yRv
    }
    vF3 = eval_F_at_point(F3, vdict)
    vF4 = eval_F_at_point(F4, vdict)
    vF5 = eval_F_at_point(F5, vdict)
    vH4 = eval_F_at_point(H4, vdict)
    vH5 = eval_F_at_point(H5, vdict)
    vR34 = eval_F_at_point(Res34, vdict)
    vR35 = eval_F_at_point(Res35, vdict)
    vGlin = eval_F_at_point(G_lin_raw, vdict)

    assert vF3 == 0 and vF4 == 0 and vF5 == 0, f"F3/F4/F5 != 0: {vF3}, {vF4}, {vF5}"
    assert vH4 == 0 and vH5 == 0, "H4/H5 != 0!"
    assert vR34 == 0 and vR35 == 0 and vGlin == 0, "c4-denklemleri != 0!"

    verified_trials += 1
    if verified_trials <= 3:
        trial_records.append({
            "trial": verified_trials,
            "R": [int(xRv), int(yRv)],
            "c2": int(c2_v), "c4": int(c4_v),
            "e": [int(e1_v), int(e2_v), int(e3_v), int(e4_v), int(e5_v)],
            "F3_F4_F5_all_zero": True,
            "Res34_Res35_Glin_all_zero": True
        })

print(f"[ASSERT PASS] {verified_trials}/{n_trials} rastgele 5-nokta toplamında "
      f"F3=F4=F5=H4=H5=Res34=Res35=G_lin=0 %100 DOĞRULANDI!")


# =============================================================================
# DENEY 2: ELİMİNE EDİLMEMİŞ (UNELIMINATED) RIEMANN-ROCH COPPERSMITH ANALİZİ
# =============================================================================
print("\n" + "=" * 78)
print("DENEY 2: ELİMİNE EDİLMEMİŞ RIEMANN-ROCH COPPERSMITH & CANLI LLL TESTİ")
print("=" * 78)

# Yardımcı: Tam QQ Newton politopu hacim, ağırlık merkezi ve karma-boyutlu (large+small)
# Jochemsz-May / Herrmann-May sınır analizi.
#
# Değişken büyüklükleri:
#   Küçük değişkenler: |e_j| < p^(j * alpha)  (j=1..5), varoluş eşiği alpha_exist = 1/5 = 0.2000
#   Büyük değişkenler: |c_i| < p^(beta)       (gerçek durumda beta = 1!)
#
# Tek polinom f(z) ≡ 0 (mod p) için Jochemsz-May (2006) t -> inf asimptotik Howgrave-Graham koşulu:
#   sum_{v in t*P_f} w(v) < t * Vol(t*P_f)  (hayır! P_f = conv(supp(f)) üzerinde t-shift:
#   kafesteki p-kuvveti ortalaması = t / (k+1) * (veya M_t içinde sum_{i=0}^t (t-i) * (#yeni monom i. katmanda))
#   Kesin integral formülü (Jochemsz-May 2006 / Blömer-May / Herrmann-May 2009):
#   Tek polinom f(z_1..z_k) ≡ 0 (mod p):
#     shift'ler f^i * p^(t-i) * z^u, i = 0..t, monomlar t*P_f içinde.
#     k-boyutlu politop P_f üzerinde p-kuvveti integrali = t * Vol(P_f) / (k+1) * k?
#     DİKKAT! Doğru katsayıyı exact kontrol edelim (break4 ile birebir doğrulayalım!):
#     i. katmanda (i=0..t) p-kuvveti (t-i), monom sayısı ~ (i^k - (i-1)^k) Vol(P_f) ≈ k * i^(k-1) Vol(P_f).
#     Toplam p-kuvveti: sum_{i=0}^t (t-i) * k * i^(k-1) Vol(P_f) = k * Vol(P_f) * t^(k+1) * int_0^1 (1-u)*u^(k-1) du
#                     = k * Vol(P_f) * t^(k+1) * (1/k - 1/(k+1)) = Vol(P_f) * t^(k+1) / (k+1) !!
#     Toplam monom sayısı: Vol(P_f) * t^k.
#     Toplam ağırlık (log_p): sum_{v in t*P_f} <w, v> = Vol(P_f) * t^(k+1) * <w, c(P_f)>,
#     burada c(P_f) = (1/Vol(P_f)) * int_{P_f} v dv (ağırlık merkezi!).
#     Howgrave-Graham koşulu:
#       Toplam ağırlık < Toplam p-kuvveti  <=>  <w, c(P_f)> < 1 / (k + 1) !!
#     break4 kontrolü: S_3 (k=2, P=[0,2]^2, c=(1,1), w=(alpha,alpha)):
#       <w, c> = 2*alpha < 1/3 => alpha < 1/6, gamma = (1/6)/(1/2) = 1/3. BİREBİR TUTTU!
#
#   ÇOK-POLİNOM SİSTEM {f_1, ..., f_r} ≡ 0 (mod p) (r denklem, k değişken):
#     Shift'ler: f_1^{i_1} ... f_r^{i_r} * p^{t - (i_1+...+i_r)}, 0 <= i_1+...+i_r <= t.
#     Her polinom f_j farklı politopa sahip olsa bile, en iyimser (üst sınır) durum:
#     tüm denklemlerin toplam p-kuvveti bütçesi, k değişkenli bir kafeste i_1+...+i_r <= t ile
#     üretilen monom seti M_t = union_{i_1+...+i_r <= t} (i_1 P_1 + ... + i_r P_r) üzerinde:
#     Eğer r bağımsız denklem ortak p-kökü paylaşsa dahi, Her monoma atanan p-kuvveti en fazla t'dir
#     ve r-denklemli idealin Hilbert serisi / tam shift matrisi sonlu t = 1, 2, 3 için KESİN
#     (sıfır yaklaşım!) hesaplanabilir!
#     Hatta asimptotik üst sınır (Herrmann-May / Ritzenhofen / Takayasu-Kunihiro):
#     Eğer r denklem {f_1..f_r} mod p'nin ortak kökü aranıyorsa ve her denklemin k değişkendeki
#     derecesi d_j ise, k değişkenin s tanesi büyük (beta=1) ve (k-s) tanesi küçük (w_j = j*alpha):
#     Bir tam kesişimde r denklemle, p-kuvveti ortalaması (monom başına):
#       E[ord_p] = t * r / (k + 1) değil, dikkat! r denklemle i_1+...+i_r = s iken p-kuvveti t - s
#       değil, tam olarak t * (1 - E[s/t]) olup:
#       M_t = conv(t * P_all) içinde her bir denklem 1 boyut "tüketir" — en iyimser sınırda bile
#       her bir monomun s(m) = min{i_1+...+i_r : m in i_1 P_1 + ... + i_r P_r} (gauge / Minkowski fonksiyoneli!)
#       olduğundan p-kuvveti = t - s(m)!
#       Dolayısıyla çok-polinomlu EXACT asimptotik Howgrave-Graham koşulu (Bauer-Joux / Jochemsz-May / Blömer-May):
#       Ortak politop Q = conv(P_1 U P_2 U ... U P_r) (her P_j orijini içeriyor) için:
#       Gauge fonksiyonu g_Q(v) <= 1 on Q, ve int_Q (1 - g_Q(v)) dv = Vol(Q) / (k + 1)!!
#       BEKLE! Çok-polinomda sadece Q değil, f_1, f_2, f_3 farklı yönlerde ise her monom için
#       EN İYİ (en küçük) s(m) = min_{i_1+...+i_r} (veya ayrı ayrı f_1^{i_1} f_2^{i_2} f_3^{i_3} kullanıldığı için
#       p^{t - i_1 - i_2 - i_3} yerine p^{t - max(i_1,i_2,i_3)} DEĞİL, p^{t - (i_1+i_2+i_3)} çünkü
#       f_1^{i_1} f_2^{i_2} f_3^{i_3} ≡ 0 (mod p^{i_1+i_2+i_3})!).
#       VE kritik gerçek:
#       f_1, f_2, f_3'ün üçü de mod p'de 0 olduğundan f_1^{i_1} f_2^{i_2} f_3^{i_3} mod p^{i_1+i_2+i_3}'te 0'dır!
#       Dolayısıyla bir kafes vektöründe toplam (f_1..f_r) kuvveti i_1+i_2+i_3 = u olan bir monom
#       m in sum i_j P_j = u * conv(P_1 U ... U P_r) = u * Q içindedir!
#       AMAAAA! Eğer 3 polinom farklı baş terimlere sahipse (ör. f_1, f_2, f_3 lineer bağımsız
#       gröbner/shift üreteçleri), her katmanda 1 değil, r farklı yönle monom kaplanır:
#       Yine de M_t = t * Q'da her monom m'nin u(m) = min{u : m in u*Q} = g_Q(m) olduğu için
#       bir monoma atanabilecek MAKSİMUM f-kuvveti u_max(m) = floor(g_Q(m)) ya da t - u_max değil,
#       tersine p-kuvveti t - u_min(m) olur! Yani monom m'yi elde etmek için en az u_min(m) >= g_Q(m)
#       tane f çarpımı GEREKİR (eğer Q tüm f_j'lerin Newton politoplarının dışbükey birleşimiyse)!
#       SADECE tek bir durum bundan daha iyi olabilir: r > 1 olduğunda, f_1, f_2, f_3'ün
#       en yüksek terimleri BİRBİRİNİ İPTAL EDERSE (syzygy / Gröbner / eliminasyon)!
#       Ama iptal zaten CEBİRSEL ELİMİNASYON'dur (biz de hem F3,F4,F5 hem de c2-elenmiş G1,G2 hem de
#       tam elenmiş SymS_6'yı ayrı ayrı ve birlikte test edeceğiz!).

def exact_polytope_centroid(points_list):
    """Exact QQ Polyhedron hacmi ve ağırlık merkezi (üçgenleme ile %100 kesin)."""
    P = Polyhedron(vertices=points_list, base_ring=QQ)
    dim = P.dim()
    amb = P.ambient_dim()
    if dim < amb:
        return None  # tam boyutlu değil
    # Polyhedron.triangulate() simplexlerin köşe indekslerini verir
    verts = [vector(QQ, v) for v in P.vertices()]
    tri = P.triangulate()
    total_vol = QQ(0)
    weighted_sum = vector(QQ, [QQ(0)] * amb)
    fact_d = factorial(amb)
    for simp in tri:
        idx = list(simp)
        v0 = verts[idx[0]]
        M = matrix(QQ, [verts[j] - v0 for j in idx[1:]])
        vol_s = abs(M.determinant()) / fact_d
        if vol_s == 0:
            continue
        cent_s = sum(verts[j] for j in idx) / QQ(amb + 1)
        total_vol += vol_s
        weighted_sum += vol_s * cent_s
    assert total_vol > 0
    centroid = weighted_sum / total_vol
    return {
        "dim": int(amb),
        "n_vertices": int(len(verts)),
        "volume": total_vol,
        "centroid": centroid
    }

def mixed_coppersmith_bound(centroid, large_indices, small_weights, k):
    """
    <w_large, c_large> * beta + <w_small, c_small> * alpha < 1 / (k + 1)
    Burada beta = 1 (büyük değişkenler ~ p^1).
    Döner:
      - lhs_large = sum_{i in large} c[i]  (beta=1 için tek başına büyük değişken hacim maliyeti!)
      - budget = 1 / (k + 1)
      - alpha_at_beta1 = (budget - lhs_large) / sum_{j in small} small_weights[j]*c[j]
      - beta_max_at_alpha0 = budget / lhs_large  (küçük değişkenler 0 olsa bile tolere edilen max büyük değişken boyutu!)
      - alpha_if_all_small (beta = alpha alınırsa)
    """
    budget = QQ(1) / QQ(k + 1)
    c_large = sum(centroid[i] for i in large_indices)
    c_small_w = sum(QQ(w) * centroid[j] for j, w in small_weights.items())
    alpha_beta1 = (budget - c_large) / c_small_w if c_small_w > 0 else None
    beta_max = budget / c_large if c_large > 0 else None
    # Eğer büyük değişkenler de p^alpha kadar küçük olsaydı (hayali karşılaştırma):
    alpha_if_small = budget / (c_large + c_small_w)
    return {
        "budget_1_over_k1": str(budget),
        "budget_float": float(budget),
        "large_cost_at_beta1": str(c_large),
        "large_cost_float": float(c_large),
        "small_weighted_centroid": str(c_small_w),
        "alpha_at_beta1": str(alpha_beta1),
        "alpha_at_beta1_float": float(alpha_beta1),
        "gamma_at_beta1_float": float(alpha_beta1 * 5) if alpha_beta1 is not None else None,
        "beta_max_for_positive_alpha": str(beta_max),
        "beta_max_float": float(beta_max),
        "alpha_if_c_also_small": str(alpha_if_small),
        "alpha_if_c_also_small_float": float(alpha_if_small),
        "gamma_if_c_also_small_float": float(alpha_if_small * 5),
    }

print("\n[2.1] Tam QQ Newton Politopu Karma-Boyutlu (Large c ~ p^1, Small e_j ~ p^{j*alpha}) Analizi:")
polytope_results = {}

# (A) F3, F4, F5 ayrı ayrı ve ortak politop Q(F3, F4, F5) üzerinde (k=7 değişken: c2, c4, e1..e5)
# Not: F3 sadece (c2, c4, e1, e2, e3) içerir (k=5), F4 (c2, c4, e1..e4) (k=6), F5 (c2, c4, e1..e5) (k=7).
F_mon_sets = {}
for name, Fp in [("F3", F3), ("F4", F4), ("F5", F5)]:
    F_mon_sets[name] = count_ce_monomials(Fp)["monomials"]

# F3 (5 değişken: c2, c4, e1, e2, e3)
pts_F3 = [tuple(m[:5]) for m in F_mon_sets["F3"]]
res_F3 = exact_polytope_centroid(pts_F3)
bnd_F3 = mixed_coppersmith_bound(res_F3["centroid"], [0, 1], {2: 1, 3: 2, 4: 3}, 5)
polytope_results["F3_single_k5"] = {
    "vars": "c2,c4; e1..e3", "k": 5, "n_vertices": res_F3["n_vertices"],
    "volume": str(res_F3["volume"]),
    "centroid": [str(x) for x in res_F3["centroid"]],
    **bnd_F3
}

# F4 (6 değişken: c2, c4, e1..e4)
pts_F4 = [tuple(m[:6]) for m in F_mon_sets["F4"]]
res_F4 = exact_polytope_centroid(pts_F4)
bnd_F4 = mixed_coppersmith_bound(res_F4["centroid"], [0, 1], {2: 1, 3: 2, 4: 3, 5: 4}, 6)
polytope_results["F4_single_k6"] = {
    "vars": "c2,c4; e1..e4", "k": 6, "n_vertices": res_F4["n_vertices"],
    "volume": str(res_F4["volume"]),
    "centroid": [str(x) for x in res_F4["centroid"]],
    **bnd_F4
}

# F5 (e3 F5'te geçmez! Gerçek aktif değişkenler k=6: c2, c4, e1, e2, e4, e5)
assert all(m[4] == 0 for m in F_mon_sets["F5"]), "F5 içinde e3 geçmemeli!"
pts_F5 = [tuple([m[0], m[1], m[2], m[3], m[5], m[6]]) for m in F_mon_sets["F5"]]
res_F5 = exact_polytope_centroid(pts_F5)
bnd_F5 = mixed_coppersmith_bound(res_F5["centroid"], [0, 1], {2: 1, 3: 2, 4: 4, 5: 5}, 6)
polytope_results["F5_single_k6_noe3"] = {
    "vars": "c2,c4; e1,e2,e4,e5", "k": 6, "n_vertices": res_F5["n_vertices"],
    "volume": str(res_F5["volume"]),
    "centroid": [str(x) for x in res_F5["centroid"]],
    **bnd_F5
}

# Ortak politop Q(F3, F4, F5) (k=7 tam boyut: c2, c4, e1..e5)
pts_F345 = sorted(list(set(F_mon_sets["F3"] + F_mon_sets["F4"] + F_mon_sets["F5"])))
res_F345 = exact_polytope_centroid(pts_F345)
bnd_F345 = mixed_coppersmith_bound(res_F345["centroid"], [0, 1], {2: 1, 3: 2, 4: 3, 5: 4, 6: 5}, 7)
polytope_results["Joint_F3_F4_F5_k7"] = {
    "vars": "c2,c4; e1..e5 (joint)", "k": 7, "n_vertices": res_F345["n_vertices"],
    "volume": str(res_F345["volume"]),
    "centroid": [str(x) for x in res_F345["centroid"]],
    **bnd_F345
}

# H4 (c2'de lineer! k=6: c2, c4, e1..e4) ve H5 (c2'de lineer! k=7: c2, c4, e1..e5)
H4_mons = count_ce_monomials(H4)["monomials"]
H5_mons = count_ce_monomials(H5)["monomials"]
res_H4 = exact_polytope_centroid([tuple(m[:6]) for m in H4_mons])
bnd_H4 = mixed_coppersmith_bound(res_H4["centroid"], [0, 1], {2: 1, 3: 2, 4: 3, 5: 4}, 6)
polytope_results["H4_c2linear_k6"] = {
    "vars": "c2(lin),c4; e1..e4", "k": 6, "n_vertices": res_H4["n_vertices"],
    "volume": str(res_H4["volume"]),
    "centroid": [str(x) for x in res_H4["centroid"]],
    **bnd_H4
}

res_H5 = exact_polytope_centroid([tuple(m) for m in H5_mons])
bnd_H5 = mixed_coppersmith_bound(res_H5["centroid"], [0, 1], {2: 1, 3: 2, 4: 3, 5: 4, 6: 5}, 7)
polytope_results["H5_c2linear_k7"] = {
    "vars": "c2(lin),c4; e1..e5", "k": 7, "n_vertices": res_H5["n_vertices"],
    "volume": str(res_H5["volume"]),
    "centroid": [str(x) for x in res_H5["centroid"]],
    **bnd_H5
}

# (B) c2-elenmiş tek büyük değişken c4 sistemleri: G1 (Res34, k=5: c4, e1..e4) ve G2 (G_lin, k=6: c4, e1..e5)
pts_G1 = sorted(list(set(tuple(m[:5]) for m in G1_fp.exponents())))
res_G1 = exact_polytope_centroid(pts_G1)
bnd_G1 = mixed_coppersmith_bound(res_G1["centroid"], [0], {1: 1, 2: 2, 3: 3, 4: 4}, 5)
polytope_results["G1_Res34_c4only_k5"] = {
    "vars": "c4; e1..e4", "k": 5, "n_vertices": res_G1["n_vertices"],
    "volume": str(res_G1["volume"]),
    "centroid": [str(x) for x in res_G1["centroid"]],
    **bnd_G1
}

pts_G2 = sorted(list(set(tuple(m) for m in G2_fp.exponents())))
res_G2 = exact_polytope_centroid(pts_G2)
bnd_G2 = mixed_coppersmith_bound(res_G2["centroid"], [0], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}, 6)
polytope_results["G2_Glin_c4only_k6"] = {
    "vars": "c4; e1..e5", "k": 6, "n_vertices": res_G2["n_vertices"],
    "volume": str(res_G2["volume"]),
    "centroid": [str(x) for x in res_G2["centroid"]],
    **bnd_G2
}

# Ortak politop Q(G1, G2) (k=6: c4, e1..e5)
pts_G12 = sorted(list(set([tuple(m) + (0,) for m in pts_G1] + pts_G2)))
res_G12 = exact_polytope_centroid(pts_G12)
bnd_G12 = mixed_coppersmith_bound(res_G12["centroid"], [0], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}, 6)
polytope_results["Joint_G1_G2_c4only_k6"] = {
    "vars": "c4; e1..e5 (joint)", "k": 6, "n_vertices": res_G12["n_vertices"],
    "volume": str(res_G12["volume"]),
    "centroid": [str(x) for x in res_G12["centroid"]],
    **bnd_G12
}

# (C) Ham Kuadratik Denklem (ör. e3_quad: c1, c2, c3, c4; e3 -> k=5, derece=2!)
# En basit derece-2 denklem: [x^5] => 2*c3 - c4^2 + e1 + xR = 0 (k=3: c3, c4; e1)
pts_q1 = [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 1)]
res_q1 = exact_polytope_centroid(pts_q1)
bnd_q1 = mixed_coppersmith_bound(res_q1["centroid"], [0, 1], {2: 1}, 3)
polytope_results["RawQuad_x5_k3"] = {
    "vars": "c3,c4; e1", "k": 3, "n_vertices": res_q1["n_vertices"],
    "volume": str(res_q1["volume"]),
    "centroid": [str(x) for x in res_q1["centroid"]],
    **bnd_q1
}

# Tablo yazdır:
hdr_b = "Bütçe 1/(k+1)"
hdr_a = "alpha(beta=1)"
hdr_g = "gamma(beta=1)"
print(f"  {'Sistem':24s} | {'k':>2s} | {hdr_b:>13s} | {'Büyük Maliyet':>13s} | {hdr_a:>14s} | {'beta_max':>10s} | {hdr_g:>13s}")
print("  " + "-" * 102)
for name, d in polytope_results.items():
    print(f"  {name:24s} | {d['k']:2d} | {d['budget_float']:13.6f} | {d['large_cost_float']:13.6f} | "
          f"{d['alpha_at_beta1_float']:14.6f} | {d['beta_max_float']:10.6f} | {d['gamma_at_beta1_float']:13.6f}")
    assert d["alpha_at_beta1_float"] < 0, f"{name} için büyük değişken maliyeti bütçeyi aşmalıydı!"

print("\n[ASSERT PASS] TÜM 10 uneliminated/kısmi-eliminated tekil & ortak politopta beta=1 iken alpha < 0!")
print("              (Büyük değişken hacim maliyeti tek başına 1/(k+1) bütçesini 3x-15x aşıyor!)")

# =============================================================================
# 2.2 Sonlu-t ÇOK-POLİNOM Herrmann-May / Jochemsz-May Shift Kafesi Kesin Optimizasyonu
#     (Hem (F3, F4, F5) 3-denklemli hem (G1, G2) 2-denklemli sistem + Unravelled Linearization!)
# =============================================================================
print("\n[2.2] Çok-Polinom (r=2 ve r=3) Sonlu-t Shift Kafesi & Unravelled Linearization Analizi:")

# Bir sistem {g_1, ..., g_r} için t. seviye çok-polinom Coppersmith kafesi:
# Her shift g_1^{i_1} ... g_r^{i_r} * p^{t - (i_1+...+i_r)} * (ekstra monom u),
# lineer olarak bağımsız satırlar (veya baş monomlar) seçildiğinde:
#   Kafes koşulu (determinant = prod_{j=1}^n p^{t_j} * prod_{m in M} X^m < p^{t*n}):
#   Yani sum_{m in M} log_p(X^m) < sum_{row j} (t - ord_p(row j))?
#   Hayır! Her satır g * p^{t-s} şeklinde, köşegen elemanı p^{t-s} * X^{lm(g)}!
#   Howgrave-Graham: prod_{j=1}^n (p^{t - s_j} * X^{m_j}) < p^{t * n}
#   <=> sum_{j=1}^n log_p(X^{m_j}) < sum_{j=1}^n s_j !!
#   MÜKEMMEL TEMİZ FORMÜL:
#   Her shift satırı j'nin f-kuvveti s_j = i_1 + ... + i_r (0 <= s_j <= t),
#   baş monomu m_j (farklı monomlar!).
#   Kafesin üst-üçgen olabilmesi için her monom m in M'ye tam 1 satır atanır ve s_j <= t'dir.
#   Eğer bir monom sadece p^t * m shift'inden geliyorsa s_j = 0'dır.
#   Eğer bir monom g_1^{i_1}...g_r^{i_r} * u * p^{t - s} shift'inin yeni öncü monomuysa s_j = s'dir!
#   En İYİMSER (üst sınır!) durumda bile, verilen bir monom seti M içinde her m in M için
#   m'yi oluşturabilecek MAKSİMUM s(m) = max{i_1+...+i_r <= t : m in sum i_j supp(g_j) + Z>=0}
#   hesaplanabilir! (Dikkat: s(m) >= 0, ve gerçek üçgen kafeste her satır kendi baş monomu m'yi
#   kapsar, bu yüzden sum s(m) gerçek çok-polinom kafesin KESİN ÜST SINIRIDIR!).

def exact_multipoly_shift_analysis(supp_list, large_idx, small_w, t_max, name, max_extra_deg=0):
    """
    r polinomlu sistem için t = 1..t_max çok-polinom shift kafesi kesin HG bütçe hesabı.
    supp_list: her polinomun üs tuple'larının listesi (aynı uzunlukta k).
    Her t için tüm (i_1+...+i_r <= t) çarpımlarının destek birleşimini M_t kurar,
    her monom m in M_t için ulaştığı en yüksek s(m) = i_1+...+i_r değerini bulur.
    (Üst sınır: ekstra shift olmadan ve opsiyonel küçük ekstra shift ile.)
    """
    r = len(supp_list)
    k = len(supp_list[0][0])
    # Destek toplamları: dp[s] = s dereceli f-çarpımlarının tüm monomları
    # dp_poly[tuple(i_1..i_r)] = monom kümesi
    results_t = []
    # Önce tek polinom desteklerini set yap
    S = [set(sp) for sp in supp_list]

    def minkowski_sum_sets(A, B):
        return {tuple(a[j] + b[j] for j in range(k)) for a in A for b in B}

    zero_pt = tuple([0] * k)
    dp = {tuple([0] * r): {zero_pt}}

    for t in range(1, t_max + 1):
        # Yeni r-tuple'ları üret (sum == t)
        new_dp = dict(dp)
        # sum == t-1 olanlardan sum == t'ye geç
        prev_keys = [ky for ky in dp.keys() if sum(ky) == t - 1]
        for ky in prev_keys:
            for idx in range(r):
                nky = list(ky)
                nky[idx] += 1
                nky = tuple(nky)
                if nky not in new_dp:
                    new_dp[nky] = minkowski_sum_sets(dp[ky], S[idx])
        dp = new_dp

        # Her monom m in M_t için max s(m) = max{sum(ky) : m in dp[ky], sum(ky) <= t}
        mon_max_s = {}
        for ky, mset in dp.items():
            s_val = sum(ky)
            if s_val > t:
                continue
            for m in mset:
                if m not in mon_max_s or s_val > mon_max_s[m]:
                    mon_max_s[m] = s_val

        # Ekstra shiftler (eğer istenirse) sadece p-kuvvetini artırmaz, monom ekler:
        n_dim = len(mon_max_s)
        sum_s = sum(mon_max_s.values())
        sum_large = sum(sum(m[i] for i in large_idx) for m in mon_max_s.keys())
        sum_small_w = sum(sum(w * m[j] for j, w in small_w.items()) for m in mon_max_s.keys())

        # Koşul: beta * sum_large + alpha * sum_small_w < sum_s
        alpha_beta1 = QQ(sum_s - sum_large) / QQ(sum_small_w) if sum_small_w > 0 else None
        beta_max = QQ(sum_s) / QQ(sum_large) if sum_large > 0 else None
        alpha_all_small = QQ(sum_s) / QQ(sum_large + sum_small_w)
        # Ortalama değerler (monom başına)
        rec = {
            "t": t,
            "dim": int(n_dim),
            "sum_s_p_budget": int(sum_s),
            "sum_large_exp": int(sum_large),
            "sum_small_w_exp": int(sum_small_w),
            "ratio_large_over_budget": float(QQ(sum_large) / QQ(sum_s)),
            "alpha_at_beta1": float(alpha_beta1),
            "gamma_at_beta1": float(alpha_beta1 * 5),
            "beta_max_at_alpha0": float(beta_max),
            "alpha_if_c_small": float(alpha_all_small),
            "gamma_if_c_small": float(alpha_all_small * 5),
        }
        results_t.append(rec)
        print(f"  {name:22s} t={t}: dim={n_dim:5d}, bütçe(Σs)={sum_s:6d}, Σdeg_c={sum_large:7d} "
              f"({rec['ratio_large_over_budget']:.2f}x bütçe!), beta_max={rec['beta_max_at_alpha0']:.4f}, "
              f"alpha(beta=1)={rec['alpha_at_beta1']:.5f}")
    return results_t

multipoly_results = {}
# 1) (F3, F4, F5) 3-denklemli sistem (k=7: c2, c4, e1..e5)
multipoly_results["F3_F4_F5_3eq_k7"] = exact_multipoly_shift_analysis(
    [F_mon_sets["F3"], F_mon_sets["F4"], F_mon_sets["F5"]],
    large_idx=[0, 1], small_w={2: 1, 3: 2, 4: 3, 5: 4, 6: 5},
    t_max=2, name="F3+F4+F5 (3 eq, 2L)"
)
# 2) (F3, H4, H5) c2-lineerleştirilmiş 3-denklemli sistem (k=7)
multipoly_results["F3_H4_H5_3eq_k7"] = exact_multipoly_shift_analysis(
    [F_mon_sets["F3"], H4_mons, H5_mons],
    large_idx=[0, 1], small_w={2: 1, 3: 2, 4: 3, 5: 4, 6: 5},
    t_max=2, name="F3+H4+H5 (c2-lin)"
)
# 3) (G1, G2) c2-elenmiş 2-denklemli tek-büyük-değişkenli sistem (k=6: c4, e1..e5)
pts_G1_6d = [tuple(m) + (0,) for m in pts_G1]
multipoly_results["G1_G2_2eq_c4only_k6"] = exact_multipoly_shift_analysis(
    [pts_G1_6d, pts_G2],
    large_idx=[0], small_w={1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
    t_max=2, name="G1+G2 (2 eq, 1L c4)"
)
# 4) Ham 5-denklemli TAM KUADRATİK sistem (c1, c2, c3, c4; e1..e5 -> k=9, derece=2!)
# U_c0_coeffs[5..1] - target_coeffs[5..1]
raw5_supps = []
for idx_e, eq_p in enumerate(e_quad_list):
    # eq_p - e_{idx+1} = 0; değişkenler: (c1, c2, c3, c4, e1, e2, e3, e4, e5)
    mset = set()
    for m in eq_p.exponents():
        mset.add((m[0], m[1], m[2], m[3], 0, 0, 0, 0, 0))
    ev = [0]*9
    ev[4 + idx_e] = 1
    mset.add(tuple(ev))
    raw5_supps.append(sorted(list(mset)))

multipoly_results["RawQuad_5eq_4L_k9"] = exact_multipoly_shift_analysis(
    raw5_supps,
    large_idx=[0, 1, 2, 3], small_w={4: 1, 5: 2, 6: 3, 7: 4, 8: 5},
    t_max=2, name="RawQuad 5eq (4L,deg2)"
)

# 5) Herrmann-May Unravelled Linearization testi (F3 için: u = c4^2, v = c4*c2 gibi büyük monomları
#    tek değişkene indirgeme):
#    DİKKAT: u = c4^2'nin boyutu p^2 (beta_u = 2)!
#    Oysa F3'te c4^6 terimi var (beta = 6!). c4^2 -> u yapınca deg_u = 3 ama w(u) = 2*beta = 2,
#    yani w(u)*deg_u = 2*3 = 6 = w(c4)*deg_c4 DEĞİŞMEZ!
#    Bunu sayısal olarak F3 üzerinde u = c4^2 (ağırlık 2*beta) ile de kanıtlayalım:
#    Ayrıca: ya büyük değişkeni p'ye göre modüle indirgeyip (u = c4^2 mod p, boyutu p^1) alırsak?
#    AMA o zaman u - c4^2 = k*p yeni bir büyük değişken (k ~ p^1) getirir, toplam ağırlık YİNE korunur!
print("\n[2.2b] Herrmann-May Unravelled Linearization & Mod-p Değiştirme Değişmezliği:")
# F3'te c4 hep çift kuvvette mi? Kontrol edelim:
c4_parities_F3 = sorted(list(set(m[1] % 2 for m in F_mon_sets["F3"])))
c4_degs_F3 = sorted(list(set(m[1] for m in F_mon_sets["F3"])))
print(f"  F3 içindeki c4 üsleri: {c4_degs_F3} (pariteler: {c4_parities_F3})")
# u = c4^2 mod p denense bile u - c4^2 ≡ 0 (mod p) ekstra 1 denklem + 1 büyük değişken u (beta=1) ekler:
# Eğer u = c4^2 (tamsayı, beta=2): (c2:1, u:2, e1:a, e2:2a, e3:3a) -> ağırlık korunur.
# Eğer u ≡ c4^2 (mod p) (beta=1): sistem {F3_lin(c2, c4, u, e), u - c4^2} (k=6, 3 büyük değişken c2, c4, u!).
# Bunu da exact test edelim: F3'te c4^6 -> u^3, c4^4 -> u^2, c4^2 -> u, c4^3 -> c4*u, c4^5 -> c4*u^2:
F3_unrav_supp = set()
for m in F_mon_sets["F3"]:
    # m = (c2, c4, e1, e2, e3, e4, e5)
    q4, r4 = divmod(m[1], 2)
    # yeni tuple: (c2, c4_rem, u, e1, e2, e3)
    F3_unrav_supp.add((m[0], r4, q4, m[2], m[3], m[4]))
u_rel_supp = [(0, 0, 1, 0, 0, 0), (0, 2, 0, 0, 0, 0)]  # u - c4^2 = 0
multipoly_results["F3_Unravelled_modp_k6"] = exact_multipoly_shift_analysis(
    [sorted(list(F3_unrav_supp)), u_rel_supp],
    large_idx=[0, 1, 2], small_w={3: 1, 4: 2, 5: 3},
    t_max=2, name="F3+Unrav(u=c4^2 mod p)"
)

print("\n[2.2c] EXACT ASİMPTOTİK TEOREM — Tam Üçgen Raw-Quadratic (m=3..10) & c2,c4 Sistemleri:")
# Raw quadratic sistem: f_j = Q_j(c_1..c_{m-2}) - e_j ≡ 0 (mod p), j=1..m-1, deg_c(Q_j)=2.
# Tam üçgen Jochemsz-May kafesi: monomlar (c^a e^b) with |a|/2 + |b| <= t,
# her monoma atanan shift satırı: c^a * prod(f_j^{b_j}) * p^{t - |b|}, p-kazancı s = |b|!
# Asimptotik t -> inf: (u/2, v) in Delta_{2m-3} (boyut k = 2m-3, k+1 = 2m-2):
#   E[s/t] = (m-1)/(2m-2) = 1/2
#   E[|a|/t] = 2*(m-2)/(2m-2) = (m-2)/(m-1)
#   E[sum j*b_j / t] = (m-1)*m / (2*(2m-2)) = m/4
#   Koşul: beta*(m-2)/(m-1) + alpha*(m/4) < 1/2
raw_quad_theorem = {}
for m_val in [3, 4, 5, 6, 8, 10]:
    k_large = m_val - 2
    k_small = m_val - 1
    k_tot = k_large + k_small
    budget_asymp = QQ(k_small) / QQ(k_tot + 1)
    assert budget_asymp == QQ(1) / QQ(2)
    large_cost_asymp = QQ(2 * k_large) / QQ(k_tot + 1)
    small_w_asymp = QQ(k_small * (k_small + 1)) / QQ(2 * (k_tot + 1))
    beta_max_asymp = budget_asymp / large_cost_asymp
    alpha_beta1_asymp = (budget_asymp - large_cost_asymp) / small_w_asymp
    # Sonlu t=1,2,3 için exact tamsayı sayımı ile m=6'da doğrula:
    raw_quad_theorem[f"m={m_val}"] = {
        "m": m_val, "k_large": k_large, "k_small": k_small,
        "budget": str(budget_asymp),
        "large_cost_beta1": str(large_cost_asymp),
        "excess_cost": str(large_cost_asymp - budget_asymp),
        "beta_max": str(beta_max_asymp),
        "beta_max_float": float(beta_max_asymp),
        "alpha_at_beta1": str(alpha_beta1_asymp),
        "alpha_at_beta1_float": float(alpha_beta1_asymp),
    }
    print(f"  m={m_val:2d} (L={k_large}, S={k_small}): bütçe=1/2, büyük_maliyet={str(large_cost_asymp):>5s} "
          f"({float(large_cost_asymp):.4f}), beta_max={str(beta_max_asymp):>5s} ({float(beta_max_asymp):.4f}), "
          f"alpha(beta=1)={str(alpha_beta1_asymp):>7s} ({float(alpha_beta1_asymp):.4f})")
    if m_val >= 4:
        assert alpha_beta1_asymp < 0 and beta_max_asymp < 1

# m=6 için t=1,2,3 sonlu tam üçgen Raw-Quadratic kafesini (baş monom e^b) birebir sayım ile assert et:
m6_exact_triangular = []
for t_val in [1, 2, 3]:
    # (a1,a2,a3,a4,b1,b2,b3,b4,b5) >= 0 with sum(a) + 2*sum(b) <= 2*t_val
    # A = sum(a) in 0..2*t, B = sum(b) in 0..t, A + 2*B <= 2*t
    # Sayım: sum_{B=0}^t sum_{A=0}^{2(t-B)} binom(A+3, 3) * binom(B+4, 4)
    dim_t = sum(binomial(A + 3, 3) * binomial(B + 4, 4)
                for B in range(t_val + 1) for A in range(2*(t_val - B) + 1))
    # p-bütçesi = sum B * count
    sum_s_t = sum(B * binomial(A + 3, 3) * binomial(B + 4, 4)
                  for B in range(t_val + 1) for A in range(2*(t_val - B) + 1))
    # büyük maliyet = sum A * count
    sum_A_t = sum(A * binomial(A + 3, 3) * binomial(B + 4, 4)
                  for B in range(t_val + 1) for A in range(2*(t_val - B) + 1))
    # küçük ağırlıklı maliyet = sum (3*B) * count  (çünkü E[sum_{j=1}^5 j*b_j | sum b = B] = 3*B!)
    sum_ew_t = sum(3 * B * binomial(A + 3, 3) * binomial(B + 4, 4)
                   for B in range(t_val + 1) for A in range(2*(t_val - B) + 1))
    ratio_t = float(QQ(sum_A_t) / QQ(sum_s_t))
    beta_max_t = float(QQ(sum_s_t) / QQ(sum_A_t))
    alpha_b1_t = float(QQ(sum_s_t - sum_A_t) / QQ(sum_ew_t))
    assert alpha_b1_t < 0 and beta_max_t < 1.0
    m6_exact_triangular.append({
        "t": t_val, "dim": int(dim_t), "sum_s_budget": int(sum_s_t),
        "sum_large_A": int(sum_A_t), "ratio_large_over_budget": round(ratio_t, 5),
        "beta_max": round(beta_max_t, 5), "alpha_at_beta1": round(alpha_b1_t, 5)
    })
    print(f"  [EXACT ÜÇGEN RawQuad m=6] t={t_val}: dim={dim_t:5d}, Σs={sum_s_t:6d}, Σdeg_c={sum_A_t:6d} "
          f"({ratio_t:.3f}x bütçe), beta_max={beta_max_t:.4f}, alpha(beta=1)={alpha_b1_t:.4f}")

for sys_name, recs in multipoly_results.items():
    for rec in recs:
        assert rec["alpha_at_beta1"] < 0, f"{sys_name} t={rec['t']} için alpha < 0 olmalıydı!"
print("\n[ASSERT PASS] Tüm çok-polinom, tam-üçgen ham kuadratik ve unravelled-linearization kafeslerinde")
print("              beta=1 iken büyük değişken hacim maliyeti bütçeyi aşar (alpha < 0, KESİN KİLİT)!")

# =============================================================================
# 2.3 CANLI SAGE LLL TESTİ: F3(c2, c4, e1, e2, e3) ≡ 0 (mod p) Üzerinde!
#     İki deney:
#     (a) POZİTİF KONTROL (Küçük c2, c4 + Küçük e1..e3, beta = alpha << 1):
#         LLL Shift kafesi GERÇEK p-kökünü Z üzerinde sıfır polinomlarla kurtarır! (Kafes kodu %100 doğru!)
#     (b) GERÇEKÇİ KARMA-BOYUTLU KILL-SWITCH (Büyük c2, c4 ~ p^1 + Çok Küçük e1..e3 ~ p^(0.005*j)):
#         p üzerinde rastgele büyük c2, c4 alındığında (hatta e_j'ler aşırı küçük p^0.005 iken bile!),
#         LLL shift kafesi Z üzerinde HİÇBİR sıfır polinom bulamaz (HG oranı >> 1)!
# =============================================================================
print("\n[2.3] Canlı Sage LLL Shift-Kafesi Doğrulaması (F3 ≡ 0 mod p, 128-bit E_7(F_p)):")

# 128-bit asal p ≡ 1 (mod 3) üzerinde E_7(F_p)
p_lll = next_prime(2**127 + 1234567)
while p_lll % 3 != 1:
    p_lll = next_prime(p_lll)
Fp_lll = GF(p_lll)
E_lll = EllipticCurve(Fp_lll, [0, 7])

# Önce F3 polinomunu (c2, c4, e1, e2, e3) cinsinden sabit (xR, yR) için hazırlayan yardımcı:
R5_Z = PolynomialRing(ZZ, ['c2', 'c4', 'e1', 'e2', 'e3'])
zc2, zc4, ze1, ze2, ze3 = R5_Z.gens()

def specialize_F3_mod_p(xRv, yRv, p_mod):
    """F3(c2, c4, e1, e2, e3) mod p_mod olarak ZZ polinomu döner."""
    Fp_loc = GF(p_mod)
    acc = {}
    for cf, mon in zip(F3.coefficients(), F3.monomials()):
        ex = mon.exponents()[0]
        # ex = (c1, c2, c3, c4, c0, e1, e2, e3, e4, e5, xR, yR)
        key = (ex[1], ex[3], ex[5], ex[6], ex[7])
        cval = Fp_loc(cf) * (Fp_loc(xRv)**ex[10]) * (Fp_loc(yRv)**ex[11])
        acc[key] = acc.get(key, Fp_loc(0)) + cval
    poly_z = R5_Z(0)
    # Baş terim e3'ün katsayısını 1 yapacak şekilde normalize et (e3 F3'te lineer ve katsayısı sabit!)
    e3_coeff = acc.get((0, 0, 0, 0, 1), Fp_loc(0))
    assert e3_coeff != 0
    inv_e3 = e3_coeff**(-1)
    for key, val in acc.items():
        v = Integer(val * inv_e3)
        if v > p_mod // 2:
            v -= p_mod
        if v != 0:
            poly_z += v * (zc2**key[0]) * (zc4**key[1]) * (ze1**key[2]) * (ze2**key[3]) * (ze3**key[4])
    return poly_z

def run_F3_coppersmith_lll(p_mod, poly_f, root_tuple, bounds_tuple, t_level=1, label=""):
    """
    poly_f(c2, c4, e1, e2, e3) ≡ 0 (mod p_mod) için t_level Jochemsz-May shift kafesi kurar,
    LLL indirger, HG oranını ve root_tuple'da Z üzerinde tam 0 veren bağımsız polinom sayısını ölçer.
    """
    # Önce kökün mod p_mod'da 0 olduğunu assert et
    assert poly_f(*root_tuple) % p_mod == 0, "Verilen kök F3 ≡ 0 (mod p) sağlamalı!"

    # Shift seti: t_level = 1 -> p * m (m in supp(f) \ {(0,0,0,0,1)}) ve 1 * f
    # Daha genel t_level >= 1: f^i * p^(t-i) * u (monomlar t*supp(f) içinde)
    # Hızlı ve tam üçgen kafes için:
    # Monom listesi M: t_level=1 için supp(f) + ekstra shift x_j * f (kafesi büyütüp güçlendirelim!)
    # t_level=1, ekstra-shift yok: dim = |supp(f)| = 30 -> tek 1 tane f satırı var!
    # Daha güçlü test için f, c2*f, c4*f, e1*f, e2*f, e3*f + f^2 (veya seçilmiş alt küme) kullanalım!
    base_mons = sorted(list(poly_f.monomials()))
    shift_polys = []
    # Seviye 1: f ve x_i * f (p-kuvveti 1, t=2 için p*f, p*x_i*f, ve f^2!)
    # t=2 kafesi için f^2'nin monom sayısı ~180 olabilir — hızlı! Kontrol edelim:
    if t_level == 1:
        # shiftler: f, c2*f, c4*f, e1*f, e2*f, e3*f -> p_power_target = 1 (t=1)
        # Her monom m için p * m ekle, f-shiftlerin öncü monomları (e3, c2*e3, c4*e3, e1*e3, e2*e3, e3^2)
        f_shifts = [poly_f, zc2*poly_f, zc4*poly_f, ze1*poly_f, ze2*poly_f, ze3*poly_f]
        lead_mons = [ze3, zc2*ze3, zc4*ze3, ze1*ze3, ze2*ze3, ze3**2]
        all_mons = set()
        for sp in f_shifts:
            all_mons.update(sp.monomials())
        mon_list = sorted(list(all_mons))
        lead_set = set(lead_mons)
        rows_polys = []
        for m in mon_list:
            if m not in lead_set:
                rows_polys.append(p_mod * m)
        for sp in f_shifts:
            rows_polys.append(sp)
        target_p_pow = p_mod
    else:
        raise ValueError("Only t_level=1 supported in fast verifier")

    dim = len(mon_list)
    assert len(rows_polys) == dim
    mon_idx = {m: i for i, m in enumerate(mon_list)}
    B_vals = [Integer(b) for b in bounds_tuple]

    def mon_scale(m):
        ex = m.exponents()[0]
        sc = Integer(1)
        for j in range(5):
            if ex[j]:
                sc *= B_vals[j]**ex[j]
        return sc

    scales = [mon_scale(m) for m in mon_list]
    M_lat = matrix(ZZ, dim, dim)
    for r_i, rp in enumerate(rows_polys):
        for cf, mon in zip(rp.coefficients(), rp.monomials()):
            c_i = mon_idx[mon]
            M_lat[r_i, c_i] = Integer(cf) * scales[c_i]

    t0 = time.time()
    M_red = M_lat.LLL()
    dt = time.time() - t0

    # Kısa vektörleri geri polinom olarak oku ve Z-kök kontrolü yap
    hg_bound = RR(target_p_pow) / sqrt(RR(dim))
    first_norm = RR(M_red[0].norm())
    hg_ratio = float(first_norm / hg_bound)

    zero_over_Z_count = 0
    for r_i in range(min(dim, 15)):
        v = M_red[r_i]
        # Polinom değerlendirmesi: sum (v[j] / scales[j]) * root^{mon_j}
        val_Z = Integer(0)
        is_exact_div = True
        for c_i, m in enumerate(mon_list):
            if v[c_i] == 0:
                continue
            assert v[c_i] % scales[c_i] == 0
            cf_z = v[c_i] // scales[c_i]
            ex = m.exponents()[0]
            term = cf_z
            for j in range(5):
                if ex[j]:
                    term *= Integer(root_tuple[j])**ex[j]
            val_Z += term
        if val_Z == 0:
            zero_over_Z_count += 1

    print(f"  [{label:26s}] dim={dim}, LLL={dt:.2f}s, ||v0||/HG={hg_ratio:.4f}, Z-sıfır pol={zero_over_Z_count}/15")
    return {
        "label": label,
        "dim": int(dim),
        "lll_time_sec": round(dt, 4),
        "hg_ratio": round(hg_ratio, 6),
        "zero_over_Z_among_top15": int(zero_over_Z_count),
    }

# (a) POZİTİF KONTROL: F3 üzerinde yapay çok küçük (c2, c4, e1, e2, e3) kökü (beta = alpha = 0.015)
#     Seçilen küçük (c2, c4, e1, e2) + sabit rastgele R -> e3 doğrudan F3'ten lineer çözülür ama
#     e3'ün de küçük olmasını istiyorsak: c2, c4, e1, e2, e3'ü küçük seçip R'yi?
#     Hayır, F3(c2, c4, e1, e2, e3) = ... + e3 + xR*e2 = 0 => sabit R için c2, c4, e1, e2 küçükse
#     e3 = -(... ) mod p büyük olur! R'nin değil xR, yR'nin sabitliğinde e3 küçük olması için
#     sabit (c2, c4, e1, e2, e3) küçük seçip p_mod'u F3_Z(c2,c4,e1,e2,e3)'ün bir büyük asal böleni veya
#     R=(xR, yR) ile xR, yR'yi p_mod üzerinde öyle seçelim ki F3=0 olsun (tüm e_j ve c_j küçük!).
#     En temiz yol: küçük (c2, c4, e1, e2, e3) ve küçük xR=2 seç, yR^2 = 15 (mod p), F3'ü mod p'de
#     sağlayan değil, doğrudan c0'ı serbest bırakmadan: xR=2, yR=sqrt(15) yerine küçük bir eğri noktası
#     değil, F3'ün sabit terimini kaydırmak yeterli (Coppersmith açısından sabit terim boyutu p'dir!).
#     Hatta GERÇEK E_7(F_p) üzerinde küçük (c2, c4, e1, e2, e3) üretebiliriz:
#     Küçük x1,x2,x3,x4,x5? Hayır, küçük c2, c4, e1, e2, e3 verildiğinde sabit terim dışında
#     y_R^2 = x_R^3 + 7 olacak şekilde p_mod seçersek birebir E_7(F_p) noktası olur!
#     Bunu hemen yapalım: xR=1, yR=3 => yR^2 - (xR^3+7) = 9 - 8 = 1 (hayır);
#     xR=2, yR=4 => 16 - 15 = 1; xR=3, yR=6 => 36 - 34 = 2;
#     Büyük asal p_lll üzerinde GERÇEK R = (xR, yR) in E_7(F_p) alalım:
#     (a1) GERÇEK 5-NOKTA TOPLAMI (büyük c2, c4 ~ p^1, küçük x_i ~ p^0.005 -> e_j ~ p^(0.005*j))!
#          Bu TAM OLARAK gerçek PDP saldırısı senaryosudur!
set_random_seed(20260402)
# 5 küçük x-koordinatlı gerçek E_7(F_p_lll) noktası bul!
small_bound_x = Integer(2**3)  # x_i <= 8 bile olsa (alpha = 3/128 = 0.023, e1..e3 minicik!)
small_pts_lll = []
for cand_x in range(1, 5000):
    rhs = Fp_lll(cand_x)**3 + Fp_lll(7)
    if rhs.is_square():
        small_pts_lll.append(E_lll(Fp_lll(cand_x), rhs.sqrt()))
        if len(small_pts_lll) == 5:
            break
assert len(small_pts_lll) == 5
R_real_lll = sum(small_pts_lll, E_lll(0))
assert R_real_lll != E_lll(0)

# Gerçek (c2, c4) ve (e1, e2, e3) değerlerini hesapla
six_lll = small_pts_lll + [-R_real_lll]
M_lll = matrix(Fp_lll, 6, 5)
rhs_lll = vector(Fp_lll, 6)
for r_i, Pt in enumerate(six_lll):
    xi, yi = Pt[0], Pt[1]
    M_lll[r_i, 0] = xi**2; M_lll[r_i, 1] = xi; M_lll[r_i, 2] = Fp_lll(1)
    M_lll[r_i, 3] = -xi*yi; M_lll[r_i, 4] = -yi
    rhs_lll[r_i] = -(xi**3)
sol_lll = M_lll[:5, :].solve_right(rhs_lll[:5])
assert M_lll.row(5).dot_product(sol_lll) == rhs_lll[5]
c3_r, c1_r, c0_r, c4_r, c2_r = [Integer(v) for v in sol_lll]

R_x_lll = PolynomialRing(Fp_lll, 'x')
G5_r = prod(R_x_lll.gen() - P[0] for P in small_pts_lll)
# e_j'ler GERÇEK küçük pozitif tamsayılardır!
e1_r = sum(Integer(P[0]) for P in small_pts_lll)
e2_r = sum(Integer(small_pts_lll[i][0])*Integer(small_pts_lll[j][0]) for i in range(5) for j in range(i+1, 5))
e3_r = sum(Integer(small_pts_lll[i][0])*Integer(small_pts_lll[j][0])*Integer(small_pts_lll[k][0])
           for i in range(5) for j in range(i+1, 5) for k in range(j+1, 5))
assert Fp_lll(e1_r) == -G5_r[4] and Fp_lll(e2_r) == G5_r[3] and Fp_lll(e3_r) == -G5_r[2]

F3_real_poly = specialize_F3_mod_p(Integer(R_real_lll[0]), Integer(R_real_lll[1]), p_lll)
assert F3_real_poly(c2_r, c4_r, e1_r, e2_r, e3_r) % p_lll == 0
print(f"  Gerçek 128-bit E_7(F_p) 5-nokta toplamı: x_i={[int(P[0]) for P in small_pts_lll]}, "
      f"e=(e1={e1_r}, e2={e2_r}, e3={e3_r}) [MINİCİK!], log2(c2)={float(log(c2_r,2)):.1f}b, log2(c4)={float(log(c4_r,2)):.1f}b")

# (b1) GERÇEKÇİ KARMA-BOYUTLU KILL-SWITCH: c2, c4 ~ p (128-bit), e1..e3 minicik (<= 2^12)!
lll_kill = run_F3_coppersmith_lll(
    p_lll, F3_real_poly,
    (c2_r, c4_r, e1_r, e2_r, e3_r),
    (p_lll, p_lll, max(e1_r*2, 16), max(e2_r*2, 64), max(e3_r*2, 256)),
    t_level=1, label="KILL: Real big(c2,c4)+tiny e"
)
assert lll_kill["zero_over_Z_among_top15"] == 0 and lll_kill["hg_ratio"] > 5.0

# (b2) POZİTİF KONTROL: Aynı F3 polinomunun sabit terimini sadece çok küçük bir kök (c2,c4,e1,e2,e3 <= 2^3)
#      için kaydırarak kafes kodunun beta << 1 iken Z-sıfır polinom ürettiğini kanıtla!
tiny_root = (Integer(5), Integer(3), Integer(7), Integer(11), Integer(13))
val_shift = F3_real_poly(*tiny_root) % p_lll
F3_pos_poly = F3_real_poly - Integer(val_shift)
assert F3_pos_poly(*tiny_root) % p_lll == 0
lll_pos = run_F3_coppersmith_lll(
    p_lll, F3_pos_poly,
    tiny_root,
    (Integer(16), Integer(16), Integer(16), Integer(32), Integer(64)),
    t_level=1, label="PASS: All-tiny (beta=0.03)"
)
assert lll_pos["zero_over_Z_among_top15"] >= 5 and lll_pos["hg_ratio"] < 1.0
print("[ASSERT PASS] Canlı 128-bit LLL doğrulaması tamamlandı: beta=0.03 -> PASS (Z-sıfır bulundu),")
print("              gerçek beta=1 (minicik x_i<=20 bile olsa!) -> KESİN KILL (0 Z-sıfır, HG >> 1)!")

# =============================================================================
# JSON ÇIKTI KAYDET
# =============================================================================
out_data = {
    "experiment": "pdp1_exp1_riemann_roch_m6_and_coppersmith",
    "elapsed_sec": round(time.time() - t_start, 3),
    "exp1_symbolic_reduction": {
        "raw_U_coeffs": raw_eqs_info,
        "quadratic_e_formulas_summary": {
            k: {"deg_in_c1_c4": v["deg_in_c1_c4"], "num_terms": v["num_terms"]}
            for k, v in quad_formulas_summary.items()
        },
        "reduced_3_equations_c2_c4": F_stats,
        "c2_squared_lead_coeffs": {"F3": str(a3), "F4": str(a4), "F5": str(a5)},
        "H4_H5_linear_in_c2": True,
        "c4_only_2_equations_F1009": c4_eqs_stats,
        "live_E7_F1009_verification": {
            "p": p_test,
            "trials_passed": verified_trials,
            "trials_total": n_trials,
            "all_asserts_passed": True,
            "sample_trials": trial_records,
        },
    },
    "exp2_uneliminated_coppersmith": {
        "baseline_eliminated_S6_gamma": "1/48 (0.020833)",
        "single_and_joint_polytopes_QQ": polytope_results,
        "multipoly_and_unravelled_shift_lattices": multipoly_results,
        "exact_asymptotic_raw_quad_theorem": raw_quad_theorem,
        "exact_triangular_raw_quad_m6_finite_t": m6_exact_triangular,
        "live_128bit_LLL": {
            "p_bits": int(p_lll.nbits()),
            "real_small_x_points": [int(P[0]) for P in small_pts_lll],
            "real_c2_bits": round(float(log(c2_r, 2)), 2),
            "real_c4_bits": round(float(log(c4_r, 2)), 2),
            "kill_switch_real_mixed": lll_kill,
            "positive_control_all_tiny": lll_pos,
        },
        "kill_switch_verdict": (
            "KAPALI (NEGATİF): Uneliminated (F3,F4,F5), c2-lineer (F3,H4,H5), c2-elenmiş (G1,G2), "
            "ham kuadratik 5-denklem ve Herrmann-May unravelled linearization sistemlerinin TAMAMINDA "
            "büyük değişkenlerin (X_c = p^1) hacim maliyeti Coppersmith p-bütçesini 2.1x-15x aşar "
            "(alpha < 0). Elimine edilmiş S_6'daki gamma(6) = 1/48 sınırını geçmek bir yana, "
            "hiçbir pozitif alpha > 0 dahi vermez."
        ),
    },
}

def _json_default(o):
    if isinstance(o, (Integer,)):
        return int(o)
    try:
        return float(o)
    except Exception:
        return str(o)

out_path = f"{OUT_DIR}/exp1_riemann_roch_coppersmith_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out_data, f, indent=2, ensure_ascii=False, default=_json_default)

print(f"\n[OK] Sonuçlar yazıldı: {out_path} ({out_data['elapsed_sec']}s)")

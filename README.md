# `ecdlp-5-conservation-laws-and-pqc-isogeny` (Repo 11 — Dalga 3)

[![CI](https://github.com/enessubass/ecdlp-5-conservation-laws-and-pqc-isogeny/actions/workflows/ci.yml/badge.svg)](https://github.com/enessubass/ecdlp-5-conservation-laws-and-pqc-isogeny/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/enessubass/ecdlp-5-conservation-laws-and-pqc-isogeny)](https://github.com/enessubass/ecdlp-5-conservation-laws-and-pqc-isogeny/releases/tag/v1.0.0) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Target Venues:** Journal of Cryptology / EUROCRYPT / PQCrypto  
**Author:** Enes Subas (`enessubass@gmail.com`)  
**Paper PDF:** [paper/paper.pdf](paper/paper.pdf)

## Overview

This self-contained cryptanalysis and post-quantum cryptography repository unifies two complementary fronts with 100% assertion-verified SageMath 10.9 and Python 3.14 certificates (including live experiments on 256-bit `secp256k1`, 128/256-bit CSIDH, and 64/128/256-bit NIST-I SQISign):
1. **Five Quantitative Conservation Laws of the Prime-Field $\sqrt{p}$ ECDLP Barrier** (`axis_b`, `break4`, `pdp1`, `pdp3`, `pdp4`, `h1`) — proving exactly why Solinas lifting, white-box Padé/$I_{\text{DLP}}$, Coppersmith–Wiedemann, uneliminated Riemann–Roch, Divisor-Lift NFS, birational factor bases, Wagner $k$-PDP, Smart $p=n+a$ continuity, real-vs-trick division, and pre-mod EDS/Theta wraparound cannot breach $\sqrt{p}$, and isolating the **exact 4 necessary-and-sufficient Escape-Hatch conditions (K1–K4)**.
2. **Constructive & Structural Post-Quantum Isogeny Bridge (`h4` PQC-1):** Proving the **Universal Supersingular $V_4$-Collapse Theorem (`AAA`)** (an honest kill-switch closing $V_4$ spectral attacks on supersingular graphs), accelerating 128/256-bit CSIDH 4-isogeny chains **`82×` / `53×`** via closed-form projective Landen $\psi_4$, and compressing 256-bit NIST-I SQISign KLPT `EquivalentPrimeIdeal` quadratic degree by **`3.09×`** (`0/100` misses vs `37/100` for `LLL99-box2`) via Exact 4D Eisenstein-Quaternion BDD + $\mu_6$ symmetry.

## Headline Results

### Part I — The Five Conservation Laws of Prime-Field ECDLP
1. **Law 1 (Solinas Norm Conservation & White-Box $\Theta(\sqrt{n})$ Lock — `axis_b`):**
   - Lifting $E_7(\mathbb{F}_p)$ via the Solinas field $L = \mathbb{Q}[T]/(T^8-T-977)$ compresses coefficients $8.23\times$ but suffers ideal norm conservation plus Archimedean root inflation $|c|^{d-1}$ ($R^2 = 0.98614$), increasing global discriminant norms on `secp256k1` by **`+402` / `+696` / `+1039` bits** over $\mathbb{Z}$-Xedni.
   - Univariate Padé/Cauchy degree stays locked at $\mu_{\min} \ge \lfloor M/2 \rfloor$ (35/35 instances) and bivariate ideal $I_{\text{DLP}}$ stays at $\delta_{\min} = \delta_{\text{sym}} = \sqrt{2n} + O(1)$ (20/20 curves); anomalous $2/3$-sparsity breaks across $\mathbb{F}_p \neq \mathbb{F}_n$.
2. **Law 2 (Coppersmith–Wiedemann Scissors & Exact `secp256k1` Factors — `break4`):**
   - Across all $m \ge 3$, $\gamma(m) = \alpha_{\text{Copp}}/\alpha_{\text{exist}} = \frac{1}{m\cdot 2^{m-3}} \to 0$ (invariant under symmetrization and Minkowski shifts; live 256-bit `secp256k1` LLL confirmed). Where Wiedemann drops below $\sqrt{p}$ ($m \ge 6$), Coppersmith collapses to $\gamma(6) = 1/48$.
   - Exact proved factorizations of `secp256k1` $p\pm 1, n\pm 1$: **$p - 1$ has `0` divisors in $[2^{20}, 2^{128}]$**; exact MOV degree $k_{\text{MOV}} = (n-1)/6 \approx 2^{253.4}$; only an oracle-leaking $k^d G$ protocol triggers Cheon's $2^{85.35}$ attack via $n-1$.
3. **Law 3 (Riemann–Roch, Divisor-Lift NFS, Birational & Wagner Locks — `pdp1`, `pdp3`):**
   - Uneliminated Riemann–Roch quadratic systems hit $\beta_{\max} = \frac{m-1}{2(m-2)} < 1$ ($\beta_{\max}=5/8$ at $m=6$, $\alpha(\beta=1) < 0$).
   - Global LLL Divisor-Lift NFS yields **`1,510/1,510` (`100%`)** $\mathbb{Z}[x]$-irreducibility and uniform $\mathbb{F}_p$ roots (small-split probability $2^{-1030.9}$ on `secp256k1`).
   - Birational coordinate maps obey $\gamma(N/D) = \gamma / \max(\deg N, \deg D)$ (and $\gamma/r^{k-1}$ for inverse covers); prime-order $E(\mathbb{F}_p)$ locks representation/Wagner $k$-PDP at $E_{\text{total}} \ge 0.5000$ (`TVD = 0.0577`, $0$ bits of homomorphic filtering).
4. **Law 4 (Two-World Orthogonality & Energy–Coverage Paradox — `pdp4`):**
   - Across 90 Bluestein-exact FFT experiments (`1,179` + `885` asserts) and live 256-bit `secp256k1`, $\min(S_{\text{field}}, S_{\text{ell}}) \le 1.0704$ for non-$\mu_3$ bases: field-structured bases (AP/GP) collapse to random elliptic energy ($E_E/E_{\text{rnd}} \approx 1.00$), while elliptic-structured bases (EAP/GLV) collapse $3\mathcal{F}$ coverage by **`79.58×`** / **`31.13×`** via Cauchy–Schwarz $|k\mathcal{F}| \ge B^{2k}/E_k$, exploding relation cost to $\ge 2^{250}$.
5. **Law 5 (Smart $p=n+a$ Discontinuity, Real Division & EDS Wraparound — `h1`):**
   - $a = p - n$: `0 -> 1` is a sharp **`1.0000 -> 0.0077`** discontinuous phase transition (lift uncertainty acts as a one-time pad).
   - Real division vs trick halving: `35,664/35,664` ($100\%$) $A_3$ Galois constancy; all 68 observables obey Weil $O(1/\sqrt{p})$ scaling (slopes `0.4906` / `0.5190`).
   - Pre-mod EDS wraparound occurs at **$k_{\text{wrap}} = 15.28$** even for minimal rank-1 generator $(2,1)$ on $E_{-7}$ (and $k=2$ for `secp256k1` $G$); post-wraparound overflows achieve `LC = 0.5000` (`512/1024`) and $p$-adic formal group convergence shrinks to $2^{-256}$.

### Part II — Constructive & Structural Post-Quantum Isogeny Bridge (`h4` PQC-1)
- **Universal Supersingular $V_4$-Collapse Theorem:** All `1,596/1,596` Twisted Edwards models across `532/532` supersingular nodes collapse to **Class A (`AAA`)** (zero $V_4$ spectral leakage — honest kill-switch!), while the $\mathbb{F}_p$-rational CSIDH spine exhibits strong spectral clustering (`z = +2.28 .. +8.15`, `p = 0.000`) and $100\%$ (`66/66`) floor vs $0\%$ (`0/23`) surface $\mathbb{F}_p$-Edwards dichotomy for $p \equiv 3 \pmod 8$.
- **Closed-Form Projective Landen 4-Isogeny $\psi_4$ (`7M + 4S`):** Runs unconditionally across all supersingular graphs, accelerating 128/256-bit CSIDH point pushing **`103.0×` / `82.0×`** and $2^{96}$-isogeny chains **`26.9×` / `52.9×`** over Sage Vélu 2+2.
- **SQISign 4D Eisenstein-Quaternion KLPT Exact BDD + $\mu_6$ (`300/300` Ideals):** Achieves exact `6.00×` sphere (`3.00×` half-space) deduplication, $V_2$-plane skipping (`0/100` misses vs `37/100` for `LLL99-box2`), and **`3.09×` quadratic KLPT degree compression** (`-0.814` bits input prime norm) at 256-bit NIST-I in `39.47 ms/ideal`.

## Repository Layout

- `paper/paper.tex`, `paper/references.bib`, `paper/paper.pdf` — Academic manuscript compiled with `tectonic`
- `src/` — Independent Python 3.14 verification & FFT/PDP analysis scripts (`8` scripts)
- `sage/` — Complete SageMath 10.9 symbolic, LLL, Coppersmith, Smart, and PQC isogeny scripts (`16` scripts)
- `data/` — All `19` raw JSON certificates plus consolidated `data/metrics.json`

# Higher-Dimensional Restricted Sparse Rulers: Exact Asymptotic Scaling, Strict Non-Tensorizability, Spectral Barriers, and Unrestricted Difference Bases

[![CI: Lean 4.36.0 & Zero-Float Verifiers](https://github.com/lluiseriksson/higher-dim-sparse-rulers/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/higher-dim-sparse-rulers/actions/workflows/ci.yml)

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden · `editor@airr.science`)  
**Licenses:** Code & Lean 4 formalization under **MIT**; manuscript under **CC-BY-4.0**.  
**AI Disclosure:** Prepared with Google Antigravity AI assistance; every mathematical proof, zero-float integer certificate, and Lean 4 kernel check is independently machine-verified.

---

## Main Results

Let $F_d(N)$ be the minimum cardinality of a $d$-dimensional restricted sparse ruler $A \subseteq \{0,\dots,N\}^d$ with $[-N,N]^d \cap \mathbb{Z}^d \subseteq A - A$, and let $c_d := \lim_{N\to\infty} F_d(N) / N^{d/2}$.

1. **$d$-Dimensional Transfer Theorem:** For every $d \ge 1$,
   $$c_d = \min\Big\{\|\mu\| : \mu \ge 0,\; \operatorname{supp}(\mu) \subseteq [0,1]^d,\; \mu * \tilde\mu \ge \operatorname{Leb}|_{[-1,1]^d}\Big\}.$$
2. **Monotone Corridor & Exact High-Dimensional Scaling Law:**
   $\alpha_d := c_d / 2^{d/2}$ is **monotone non-decreasing** in $d$ (marginal projection) and uniformly bounded above by $\sqrt{2}$ (explicit face-corner + bulk measure $\mu_d^{\mathrm{face}}$). Consequently,
   $$\alpha_\infty := \lim_{d\to\infty} \frac{c_d}{2^{d/2}} \in \left[\frac{c_1}{\sqrt{2}},\, \sqrt{2}\right] \subset (1.1032939,\, 1.4142136], \qquad \lim_{d\to\infty} c_d^{1/d} = \sqrt{2}.$$
   In particular, $c_4 \le 4\sqrt{2} < K_0^2 \le c_1^4$ in closed form, and for **every** fixed block dimension $k \ge 1$, $(c_d / c_k^{d/k})^{1/d} \to \sqrt{2} / c_k^{1/k} < 1$ exponentially.
3. **Zero-Float Certified Strict Non-Tensorizability in 2D, 3D, and 4D (Bicubic & Tricubic Bernstein):**
   - **2D:** $2.20658888 < c_2 < \mathbf{2.3523544921} < 2.43446725 < K_0 \le c_1^2$ (`cert_2d_bicubic_m128.json`, beats $c_1^2$ by $>3.37\%$ and Wichmann product $3.0$ by $21.59\%$; also Lean 4 native-kernel certified at $m=16$: $c_2 < 2.42199 < K_0 \le c_1^2$).
   - **3D (pure 4-face-corner tricubic witness):** $3.12058792 < c_3 < \mathbf{3.6707159542} < 3.672035 \approx c_2^{\mathrm{ub}} c_1^{\mathrm{ub}} < 3.798562 < c_1^3$ (`cert_3d_tricubic_m24.json`; even $m=16$ gives $c_3 < 3.6718618954 < c_2^{\mathrm{ub}} c_1^{\mathrm{ub}}$!).
   - **4D (pure 8-face-corner quadcubic witness):** $4.41317776 < c_4 < \mathbf{5.4571234398} < 5.53357166 = (c_2^{\mathrm{ub}})^2 < 4\sqrt{2} < 5.65685425 < 5.926874 < c_1^4$ (`cert_4d_quadcubic_m8.json`, beats even our best $2\mathrm{D}\times 2\mathrm{D}$ tensor product by $1.38\%$ and $c_1^4$ by $>7.93\%$, with per-axis constant $c_4^{1/4} < 1.528419 < c_2^{1/2}$!).
4. **Universal Delsarte / Cohn–Elkies Spectral Barrier & Convexification Collapse:**
   Via the explicit positive-definite distribution $T_d := 2^{d-1}(K_0 - 2)\delta_0 + \operatorname{Leb}|_{[-1,1]^d}$ ($\widehat{T_d}(\xi) = 2^d(\prod_r \operatorname{sinc}(\xi_r) - \cos\theta) \ge 0$), the entire Delsarte / Cohn–Elkies linear-programming hierarchy in $\mathbb{R}^d$ is provably capped at $2^{d-1} K_0 < 2^{d-1} c_1^2$ (formalized in Lean 4), strictly below our marginal floor. Moreover, finite-grid experiments show that doubly-nonnegative SDP ($\mathcal{DNN}$), Parrilo Level-1 copositive ($\mathcal{K}_1$), and completely-positive ($\mathcal{CP}$) relaxations collapse to $2^{d-1}\mathrm{SDP}_1$ on Lebesgue weights despite a $+15.8\%$ rank-1 gap at $n=4$.
5. **Unrestricted Difference-Basis Transfer ($d^* = 1/\mathcal{A}$) & 1D Endpoint-Atom Exclusion:**
   Resolves the continuous transfer for unrestricted difference bases (Rédei–Rényi 1949, Leech 1956, Kravitz 2021) and proves that any 1D feasible minimizer obeys $a_0 a_1 < 95/100000 = 0.00095$.

---

## Reproducing All Verifications

```bash
# 1. Lean 4.36.0 kernel verification (0 sorry, 0 native_decide, -DwarningAsError=true)
cd lean && lake env lean -DwarningAsError=true HigherDimSparseRulers.lean

# 2. AST-audited ZERO-FLOAT integer verifiers (2D piecewise-constant, 2D bicubic, 3D tricubic, 4D quadcubic)
python scripts/verify_2d_zero_float.py
python scripts/verify_2d_bicubic_zero_float.py
python scripts/verify_3d_tricubic_zero_float.py cert_3d_tricubic_m16.json
python scripts/verify_4d_quadcubic_zero_float.py cert_4d_quadcubic_m8.json
# Optional slower full 3D m=24 check (~7 min pure Python zero-float 3-prime NTT+CRT):
python scripts/verify_3d_tricubic_zero_float.py cert_3d_tricubic_m24.json

# 3. Exact SymPy + Fraction algebraic theorem checks
python scripts/verify_theorems_exact.py
```

## Certified Bounds Summary

| Certificate | Family | Grid $m$ | Certified Bound | Beats $K_0^{d/2} \le c_1^d$? | SHA-256 (prefix) |
|---|---|---:|---:|:---:|---|
| `certificates/cert_2d_m16_s100.json` | 2D bilinear (Lean 4 kernel) | 16 | $c_2 < 2.4219865420$ | YES | `69775fd5e04f0bdb` |
| `certificates/cert_2d_m256.json` | 2D piecewise-constant | 256 | $c_2 < 2.3563456668$ | YES | `2dc8a489dc07d3b1` |
| `certificates/cert_2d_bicubic_m32.json` | 2D bicubic Bernstein | 32 | $c_2 < 2.3529562891$ | YES | `5d8c29560f34cd42` |
| `certificates/cert_2d_bicubic_m64.json` | 2D bicubic Bernstein | 64 | $c_2 < 2.3524705535$ | YES | `7e6145d29b0c4bef` |
| **`certificates/cert_2d_bicubic_m128.json`** | **2D bicubic Bernstein** | **128** | **$c_2 < 2.3523544921$** | **YES (`-3.37%`)** | **`413ff5bdea8f3e5b`** |
| `certificates/cert_3d_m32.json` | 3D piecewise-constant | 32 | $c_3 < 3.7302926750$ | YES | `332a85ccc338044a` |
| `certificates/cert_3d_tricubic_m16.json` | 3D tricubic Bernstein | 16 | $c_3 < 3.6718618954$ | YES (beats $c_2^{\mathrm{ub}} c_1^{\mathrm{ub}}$) | `a9043289cef66361` |
| **`certificates/cert_3d_tricubic_m24.json`** | **3D tricubic Bernstein** | **24** | **$c_3 < 3.6707159542$** | **YES (`-3.37%`, beats $c_2^{\mathrm{ub}} c_1^{\mathrm{ub}}$)** | **`af6a5177cad2ce80`** |
| **`certificates/cert_4d_quadcubic_m8.json`** | **4D quadcubic Bernstein** | **8** | **$c_4 < 5.4571234398$** | **YES (`-7.93%` vs $c_1^4$, beats $(c_2^{\mathrm{ub}})^2$ & $4\sqrt{2}$)** | **`b3cd4e693444d2cb`** |

"""
Standalone AST-Audited ZERO-FLOAT Exact Verifier for 3D Piecewise-Trilinear / Tricubic Bernstein Certificates!
Uses ONLY Python arbitrary-precision integers (int) and fractions.Fraction + 3-prime exact 3D NTT + CRT.
NO floats anywhere in the verification path (enforced by AST self-audit!).
"""
import ast
import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

M0_INT = (
    ((6, 3), (3, 6)),
    ((3, 0), (6, 3)),
    ((0, 0), (6, 0)),
    ((0, 0), (0, 0)),
)
M1_INT = (
    ((0, 0), (0, 0)),
    ((0, 6), (0, 0)),
    ((3, 6), (0, 3)),
    ((6, 3), (3, 6)),
)
E3 = ((3, 2, 1, 0), (0, 1, 2, 3))
PRIMES = ((998244353, 3), (469762049, 3), (167772161, 3))


def ast_audit_zero_float(filepath: Path) -> None:
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
            raise AssertionError(f"Float literal found at line {node.lineno}: {node.value}")
        if isinstance(node, ast.Name) and node.id == "float":
            raise AssertionError(f"Name 'float' found at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(f"True division '/' found at line {node.lineno}")


def ntt_1d(a: list[int], p: int, g: int, invert: bool) -> list[int]:
    n = len(a)
    a = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        wlen = pow(g, (p - 1) // length, p)
        if invert:
            wlen = pow(wlen, p - 2, p)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[i + k]
                v = (a[i + k + half] * w) % p
                a[i + k] = (u + v) % p
                a[i + k + half] = (u - v) % p
                w = (w * wlen) % p
        length <<= 1
    if invert:
        inv_n = pow(n, p - 2, p)
        a = [(x * inv_n) % p for x in a]
    return a


def ntt_3d(cube: list[list[list[int]]], p: int, g: int, invert: bool) -> list[list[list[int]]]:
    S = len(cube)
    # Axis 2 (innermost)
    c1 = [[ntt_1d(cube[i][j], p, g, invert) for j in range(S)] for i in range(S)]
    # Axis 1
    c2 = [[[0] * S for _ in range(S)] for _ in range(S)]
    for i in range(S):
        for k in range(S):
            col = ntt_1d([c1[i][j][k] for j in range(S)], p, g, invert)
            for j in range(S):
                c2[i][j][k] = col[j]
    # Axis 0
    c3 = [[[0] * S for _ in range(S)] for _ in range(S)]
    for j in range(S):
        for k in range(S):
            col = ntt_1d([c2[i][j][k] for i in range(S)], p, g, invert)
            for i in range(S):
                c3[i][j][k] = col[i]
    return c3


def exact_bernstein_3d_mod(U_corner, m: int, S: int, p: int, g: int):
    """
    Compute ALL 64 tricubic Bernstein bulk-bulk integer tensors B_bulk[r1][r2][r3][d1][d2][d3] mod p
    using ONLY 8 forward 3D NTTs + 64 inverse 3D NTTs (phase-shifted in NTT domain — zero floating point)!
    WAIT: check NTT cyclic shift identity!
    In our forward NTT with root w = g^((p-1)//S) mod p:
      X[freq] = sum_{x=0}^{S-1} a[x] * w^(freq * x) mod p
      a[x] = S^{-1} * sum_{freq=0}^{S-1} X[freq] * w^(-freq * x) mod p.
    For linear cross-correlation of A (0..m-1) and B (0..m-1) with B_rev[m-1-j] = B[j]:
      conv(A, B_rev)[m - 1 + d] = sum_{j=0}^{m-1-d} A[j + d] * B[j]  (for d in 0..m-1)
      and conv(A, B_rev)[m - 1 + m] = conv(A, B_rev)[2*m - 1] = 0!
    Wait: for S >= 2*m, index (m - 1 + d + o) for d in 0..m-1, o in {0, 1} lies in {m-1 .. 2m-1} < S!
    Even better: in NTT domain, shifting output index by +1 (reading conv[idx + 1]) multiplies X[freq] by w^(+freq) mod p!
    Check: inv_ntt(X[freq] * w^freq)[x] = S^{-1} sum X[freq] * w^freq * w^(-freq * x) = S^{-1} sum X[freq] * w^(-freq * (x - 1)) = a[x - 1]!
    So to read a[x + 1], we multiply X[freq] by w^(-freq) mod p!
    Check: inv_ntt(X[freq] * w^(-freq))[x] = S^{-1} sum X[freq] * w^(-freq * (x + 1)) = a[x + 1]!! EXACT!!
    """
    w_root = pow(g, (p - 1) // S, p)
    w_inv = pow(w_root, p - 2, p)
    # ph_inv[freq] = w^(-freq) mod p -> shifts spatial output by +1!
    ph_inv = [pow(w_inv, f, p) for f in range(S)]

    # 8 forward 3D NTTs for A and 8 for B_rev
    FA = {}
    FB = {}
    for a1 in range(2):
        for a2 in range(2):
            for a3 in range(2):
                src = U_corner[(a1, a2, a3)]
                padA = [[[0] * S for _ in range(S)] for _ in range(S)]
                padB = [[[0] * S for _ in range(S)] for _ in range(S)]
                for i in range(m):
                    for j in range(m):
                        for k in range(m):
                            v = src[i][j][k] % p
                            padA[i][j][k] = v
                            padB[m - 1 - i][m - 1 - j][m - 1 - k] = v
                FA[(a1, a2, a3)] = ntt_3d(padA, p, g, False)
                FB[(a1, a2, a3)] = ntt_3d(padB, p, g, False)

    # Precompute G[r][a][b][freq] = (M0[r][a][b] + M1[r][a][b] * ph_inv[freq]) % p
    G = [
        [
            [
                [(M0_INT[r][a][b] + M1_INT[r][a][b] * ph_inv[f]) % p for f in range(S)]
                for b in range(2)
            ]
            for a in range(2)
        ]
        for r in range(4)
    ]

    # Output dict[(r1, r2, r3)] -> m x m x m array mod p
    out_all = {}
    off = m - 1
    for r1 in range(4):
        G1 = G[r1]
        for r2 in range(4):
            G2 = G[r2]
            for r3 in range(4):
                G3 = G[r3]
                # Assemble combined NTT spectrum of size S x S x S
                Spec = [[[0] * S for _ in range(S)] for _ in range(S)]
                # Contract cleanly per frequency triple (f1, f2, f3)
                for f1 in range(S):
                    g1_00, g1_01 = G1[0][0][f1], G1[0][1][f1]
                    g1_10, g1_11 = G1[1][0][f1], G1[1][1][f1]
                    for f2 in range(S):
                        g2_00, g2_01 = G2[0][0][f2], G2[0][1][f2]
                        g2_10, g2_11 = G2[1][0][f2], G2[1][1][f2]
                        # Pre-fetch the 8 FA and 8 FB rows along f3
                        fa000, fa001 = FA[(0, 0, 0)][f1][f2], FA[(0, 0, 1)][f1][f2]
                        fa010, fa011 = FA[(0, 1, 0)][f1][f2], FA[(0, 1, 1)][f1][f2]
                        fa100, fa101 = FA[(1, 0, 0)][f1][f2], FA[(1, 0, 1)][f1][f2]
                        fa110, fa111 = FA[(1, 1, 0)][f1][f2], FA[(1, 1, 1)][f1][f2]
                        fb000, fb001 = FB[(0, 0, 0)][f1][f2], FB[(0, 0, 1)][f1][f2]
                        fb010, fb011 = FB[(0, 1, 0)][f1][f2], FB[(0, 1, 1)][f1][f2]
                        fb100, fb101 = FB[(1, 0, 0)][f1][f2], FB[(1, 0, 1)][f1][f2]
                        fb110, fb111 = FB[(1, 1, 0)][f1][f2], FB[(1, 1, 1)][f1][f2]
                        g3_00_r, g3_01_r = G3[0][0], G3[0][1]
                        g3_10_r, g3_11_r = G3[1][0], G3[1][1]
                        s_row = Spec[f1][f2]
                        for f3 in range(S):
                            # Contract axis 0 (a1 -> b1):
                            t1_000 = (g1_00 * fa000[f3] + g1_10 * fa100[f3]) % p
                            t1_001 = (g1_00 * fa001[f3] + g1_10 * fa101[f3]) % p
                            t1_010 = (g1_00 * fa010[f3] + g1_10 * fa110[f3]) % p
                            t1_011 = (g1_00 * fa011[f3] + g1_10 * fa111[f3]) % p
                            t1_100 = (g1_01 * fa000[f3] + g1_11 * fa100[f3]) % p
                            t1_101 = (g1_01 * fa001[f3] + g1_11 * fa101[f3]) % p
                            t1_110 = (g1_01 * fa010[f3] + g1_11 * fa110[f3]) % p
                            t1_111 = (g1_01 * fa011[f3] + g1_11 * fa111[f3]) % p
                            # Contract axis 1 (a2 -> b2):
                            t2_000 = (g2_00 * t1_000 + g2_10 * t1_010) % p
                            t2_001 = (g2_00 * t1_001 + g2_10 * t1_011) % p
                            t2_010 = (g2_01 * t1_000 + g2_11 * t1_010) % p
                            t2_011 = (g2_01 * t1_001 + g2_11 * t1_011) % p
                            t2_100 = (g2_00 * t1_100 + g2_10 * t1_110) % p
                            t2_101 = (g2_00 * t1_101 + g2_10 * t1_111) % p
                            t2_110 = (g2_01 * t1_100 + g2_11 * t1_110) % p
                            t2_111 = (g2_01 * t1_101 + g2_11 * t1_111) % p
                            # Contract axis 2 (a3 -> b3) and dot with FB:
                            g300, g301, g310, g311 = g3_00_r[f3], g3_01_r[f3], g3_10_r[f3], g3_11_r[f3]
                            acc = (
                                ((g300 * t2_000 + g310 * t2_001) % p) * fb000[f3]
                                + ((g301 * t2_000 + g311 * t2_001) % p) * fb001[f3]
                                + ((g300 * t2_010 + g310 * t2_011) % p) * fb010[f3]
                                + ((g301 * t2_010 + g311 * t2_011) % p) * fb011[f3]
                                + ((g300 * t2_100 + g310 * t2_101) % p) * fb100[f3]
                                + ((g301 * t2_100 + g311 * t2_101) % p) * fb101[f3]
                                + ((g300 * t2_110 + g310 * t2_111) % p) * fb110[f3]
                                + ((g301 * t2_110 + g311 * t2_111) % p) * fb111[f3]
                            ) % p
                            s_row[f3] = acc
                spatial = ntt_3d(Spec, p, g, True)
                out_all[(r1, r2, r3)] = [
                    [[spatial[off + d1][off + d2][off + d3] for d3 in range(m)] for d2 in range(m)]
                    for d1 in range(m)
                ]
    return out_all


def verify_3d_tricubic_cert(path: Path) -> None:
    t0 = time.time()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    data = json.loads(raw.decode("utf-8"))
    assert data["kind"] == "3d_tricubic_bernstein_4corner_yzsymmetric"
    m = data["m"]
    scale = data["scale"]
    c_num = data["c_num"]
    c_den = data["c_den"]
    U_int = data["U_int"]

    assert isinstance(m, int) and m >= 2
    assert len(U_int) == m + 1
    max_u = 0
    for i in range(m + 1):
        for j in range(m + 1):
            for k in range(m + 1):
                v = U_int[i][j][k]
                assert isinstance(v, int) and v >= 0
                assert v == U_int[i][m - j][k]
                assert v == U_int[i][j][m - k]
                if v > max_u:
                    max_u = v

    # Max possible scaled bulk Bernstein term: 18^3 * m^3 * max_u^2 <= 5832 * 24^3 * 30000^2 ~ 7.3e16 << p1*p2*p3 ~ 7.8e25!
    P_prod = PRIMES[0][0] * PRIMES[1][0] * PRIMES[2][0]
    assert 5832 * (m ** 3) * max_u * max_u < P_prod

    U_corner = {}
    for a1 in range(2):
        for a2 in range(2):
            for a3 in range(2):
                U_corner[(a1, a2, a3)] = [
                    [[U_int[i + a1][j + a2][k + a3] for k in range(m)] for j in range(m)]
                    for i in range(m)
                ]

    S = 1
    while S < 2 * m:
        S <<= 1

    mods = [exact_bernstein_3d_mod(U_corner, m, S, p, g) for (p, g) in PRIMES]
    p1, p2, p3 = PRIMES[0][0], PRIMES[1][0], PRIMES[2][0]
    inv_p1_mod_p2 = pow(p1, p2 - 2, p2)
    p12 = p1 * p2
    inv_p12_mod_p3 = pow(p12 % p3, p3 - 2, p3)

    # Exact denominator D = 18^3 * c_den * m^3 * scale^2 = 5832 * c_den * m^3 * scale^2
    # Corner-bulk elevation: elev1*elev2*elev3 = E3*E3*E3 / 27, and 5832 / 27 = 216!
    D = 5832 * c_den * (m ** 3) * scale * scale
    corner_mult = 216 * c_num * (m ** 3) * scale

    min_B = None
    for r1 in range(4):
        for r2 in range(4):
            for r3 in range(4):
                m1 = mods[0][(r1, r2, r3)]
                m2 = mods[1][(r1, r2, r3)]
                m3 = mods[2][(r1, r2, r3)]
                # Precompute 8 corner weights
                cw = []
                for a1 in range(2):
                    for a2 in range(2):
                        for a3 in range(2):
                            w = E3[a1][r1] * E3[a2][r2] * E3[a3][r3] * corner_mult
                            if w != 0:
                                cw.append((w, a1, a2, a3))
                for d1 in range(m):
                    for d2 in range(m):
                        for d3 in range(m):
                            x1 = m1[d1][d2][d3]
                            x2 = m2[d1][d2][d3]
                            x3 = m3[d1][d2][d3]
                            t1 = ((x2 - x1) * inv_p1_mod_p2) % p2
                            x12 = x1 + p1 * t1
                            t2 = ((x3 - (x12 % p3)) * inv_p12_mod_p3) % p3
                            b_bulk = x12 + p12 * t2
                            val = c_den * b_bulk
                            for w, a1, a2, a3 in cw:
                                val += w * U_int[d1 + a1][d2 + a2][d3 + a3]
                            if min_B is None or val < min_B:
                                min_B = val

    assert min_B is not None and min_B > 0

    # Cross-verify one exact cell (r1=0, r2=0, r3=0, d1=m-1, d2=m-1, d3=m-1) by brute force!
    # At d=(m-1,m-1,m-1), o=(0,0,0), only i=0, j=0, k=0 contributes!
    bf0 = 0
    for a1 in range(2):
        for b1 in range(2):
            w1 = M0_INT[0][a1][b1]
            for a2 in range(2):
                for b2 in range(2):
                    w2 = M0_INT[0][a2][b2]
                    for a3 in range(2):
                        for b3 in range(2):
                            w3 = M0_INT[0][a3][b3]
                            bf0 += w1 * w2 * w3 * U_int[m - 1 + a1][m - 1 + a2][m - 1 + a3] * U_int[b1][b2][b3]
    x1 = mods[0][(0, 0, 0)][m - 1][m - 1][m - 1]
    x2 = mods[1][(0, 0, 0)][m - 1][m - 1][m - 1]
    x3 = mods[2][(0, 0, 0)][m - 1][m - 1][m - 1]
    t1 = ((x2 - x1) * inv_p1_mod_p2) % p2
    x12 = x1 + p1 * t1
    t2 = ((x3 - (x12 % p3)) * inv_p12_mod_p3) % p3
    assert bf0 == x12 + p12 * t2, "3D NTT brute-force spot check failed!"

    # Exact total mass: 4 * c_num/c_den + sum(W_trap * U_int) / (8 * m^3 * scale)
    trap_sum = 0
    for i in range(m + 1):
        wi = 1 if (i == 0 or i == m) else 2
        for j in range(m + 1):
            wj = 1 if (j == 0 or j == m) else 2
            wij = wi * wj
            row = U_int[i][j]
            for k in range(m + 1):
                wk = 1 if (k == 0 or k == m) else 2
                trap_sum += wij * wk * row[k]

    mass_exact = Fraction(4 * c_num, c_den) + Fraction(trap_sum, 8 * (m ** 3) * scale)
    c3_sq_bound = mass_exact * mass_exact * Fraction(D, min_B)

    # Exact integer ceiling sqrt to 10 decimals (ZERO floats!)
    TEN10 = 10 ** 10
    TEN20 = TEN10 * TEN10
    num = c3_sq_bound.numerator * TEN20
    den = c3_sq_bound.denominator
    target = (num + den - 1) // den
    lo, hi = 0, 10 * TEN10
    while lo < hi:
        mid = (lo + hi) >> 1
        if mid * mid >= target:
            hi = mid
        else:
            lo = mid + 1
    assert lo * lo * den >= c3_sq_bound.numerator * TEN20
    c3_str = f"{lo // TEN10}.{lo % TEN10:010d}"

    # Check against K0^(3/2) <= c_1^3 (K0 > 243446725 / 10^8 -> K0^3 > ...)
    K0_lb = Fraction(243446725, 10 ** 8)
    beats_K0_32 = c3_sq_bound < K0_lb * K0_lb * K0_lb
    assert beats_K0_32
    # Check against c2(bicubic m=128) * c1(upper) = 2.352334 * 1.561018 = 3.672036
    prod_ub = Fraction(3672035, 10 ** 6)
    beats_prod = c3_sq_bound < prod_ub * prod_ub

    dt_s = int(time.time() - t0)
    print(f"[ZERO-FLOAT PASS] {path.name} (m={m}, sha256={sha}) | c_3 < {c3_str} | beats_c1^3={beats_K0_32} | beats_c2*c1={beats_prod} | {dt_s}s")


if __name__ == "__main__":
    ast_audit_zero_float(Path(__file__))
    print("AST ZERO-FLOAT SELF-AUDIT: PASS")
    cert_dir = Path(__file__).resolve().parent.parent.joinpath("certificates")
    names = sys.argv[1:] if len(sys.argv) > 1 else ["cert_3d_tricubic_m16.json"]
    for name in names:
        verify_3d_tricubic_cert(cert_dir.joinpath(name))

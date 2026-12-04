"""
Standalone AST-Audited ZERO-FLOAT Exact Verifier for 4D Piecewise-Multilinear / Quadcubic Bernstein Certificates!
Uses ONLY Python arbitrary-precision integers (int) and fractions.Fraction + 3-prime exact 4D NTT + CRT.
NO floats anywhere in the verification path (enforced by AST self-audit!).
Exploits verified S_3 permutation symmetry of (x2, x3, x4) so only 4 * 20 = 80 distinct (r0, r1<=r2<=r3)
Bernstein index tuples are evaluated, covering all 4^4 = 256 coefficients identically!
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


def ntt_4d_flat(arr: list[int], S: int, p: int, g: int, invert: bool) -> list[int]:
    """4D NTT on a flat length-S^4 integer array (shape S x S x S x S)."""
    S2 = S * S
    S3 = S2 * S
    N = S3 * S
    out = list(arr)
    # Precompute twiddle factors once for this (S, p, g, invert)
    # Actually calling ntt_1d on slices is super clean and fast for S=16!
    # Axis 3 (stride 1)
    for base in range(0, N, S):
        out[base:base + S] = ntt_1d(out[base:base + S], p, g, invert)
    # Axis 2 (stride S)
    for b01 in range(0, N, S2):
        for i3 in range(S):
            vec = [out[b01 + i2 * S + i3] for i2 in range(S)]
            res = ntt_1d(vec, p, g, invert)
            for i2 in range(S):
                out[b01 + i2 * S + i3] = res[i2]
    # Axis 1 (stride S^2)
    for b0 in range(0, N, S3):
        for rem in range(S2):
            vec = [out[b0 + i1 * S2 + rem] for i1 in range(S)]
            res = ntt_1d(vec, p, g, invert)
            for i1 in range(S):
                out[b0 + i1 * S2 + rem] = res[i1]
    # Axis 0 (stride S^3)
    for rem in range(S3):
        vec = [out[i0 * S3 + rem] for i0 in range(S)]
        res = ntt_1d(vec, p, g, invert)
        for i0 in range(S):
            out[i0 * S3 + rem] = res[i0]
    return out


def exact_bernstein_4d_mod(U_int, m: int, S: int, p: int, g: int):
    """
    Compute the 80 distinct (r0, r1<=r2<=r3) quadcubic Bernstein bulk integer arrays mod p
    on all m^4 lag cells using exact 4D NTT (zero floats).
    """
    w_root = pow(g, (p - 1) // S, p)
    w_inv = pow(w_root, p - 2, p)
    ph_inv = [pow(w_inv, f, p) for f in range(S)]

    S2 = S * S
    S3 = S2 * S
    N = S3 * S

    # 16 forward 4D NTTs for A and 16 for B_rev
    FA = []
    FB = []
    for idx in range(16):
        a0 = (idx >> 3) & 1
        a1 = (idx >> 2) & 1
        a2 = (idx >> 1) & 1
        a3 = idx & 1
        padA = [0] * N
        padB = [0] * N
        for i0 in range(m):
            r0 = m - 1 - i0
            u0 = U_int[i0 + a0]
            for i1 in range(m):
                r1 = m - 1 - i1
                u1 = u0[i1 + a1]
                for i2 in range(m):
                    r2 = m - 1 - i2
                    u2 = u1[i2 + a2]
                    baseA = i0 * S3 + i1 * S2 + i2 * S
                    baseB = r0 * S3 + r1 * S2 + r2 * S
                    for i3 in range(m):
                        v = u2[i3 + a3] % p
                        padA[baseA + i3] = v
                        padB[baseB + (m - 1 - i3)] = v
        FA.append(ntt_4d_flat(padA, S, p, g, False))
        FB.append(ntt_4d_flat(padB, S, p, g, False))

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

    # Precompute frequency coordinates for flat index 0..N-1
    f0_arr = [idx // S3 for idx in range(N)]
    f1_arr = [(idx // S2) % S for idx in range(N)]
    f2_arr = [(idx // S) % S for idx in range(N)]
    f3_arr = [idx % S for idx in range(N)]

    off = m - 1
    out_all = {}
    for r0 in range(4):
        G0 = G[r0]
        # Contract axis 0 (a0 -> b0) across all N frequencies: T0[b0*8 + a1*4 + a2*2 + a3][pos]
        g0_00, g0_01 = G0[0][0], G0[0][1]
        g0_10, g0_11 = G0[1][0], G0[1][1]
        T0 = [[0] * N for _ in range(16)]
        for low in range(8):
            fa0 = FA[low]
            fa1 = FA[8 + low]
            t0_lo = T0[low]
            t0_hi = T0[8 + low]
            for pos in range(N):
                f = f0_arr[pos]
                v0 = fa0[pos]
                v1 = fa1[pos]
                t0_lo[pos] = (g0_00[f] * v0 + g0_10[f] * v1) % p
                t0_hi[pos] = (g0_01[f] * v0 + g0_11[f] * v1) % p

        for r1 in range(4):
            G1 = G[r1]
            g1_00, g1_01 = G1[0][0], G1[0][1]
            g1_10, g1_11 = G1[1][0], G1[1][1]
            T1 = [[0] * N for _ in range(16)]
            for b0 in range(2):
                base = b0 * 8
                for low in range(4):
                    src0 = T0[base + low]
                    src1 = T0[base + 4 + low]
                    dst0 = T1[base + low]
                    dst1 = T1[base + 4 + low]
                    for pos in range(N):
                        f = f1_arr[pos]
                        v0 = src0[pos]
                        v1 = src1[pos]
                        dst0[pos] = (g1_00[f] * v0 + g1_10[f] * v1) % p
                        dst1[pos] = (g1_01[f] * v0 + g1_11[f] * v1) % p

            for r2 in range(r1, 4):
                G2 = G[r2]
                g2_00, g2_01 = G2[0][0], G2[0][1]
                g2_10, g2_11 = G2[1][0], G2[1][1]
                T2 = [[0] * N for _ in range(16)]
                for hi in range(4):
                    base = hi * 4
                    for low in range(2):
                        src0 = T1[base + low]
                        src1 = T1[base + 2 + low]
                        dst0 = T2[base + low]
                        dst1 = T2[base + 2 + low]
                        for pos in range(N):
                            f = f2_arr[pos]
                            v0 = src0[pos]
                            v1 = src1[pos]
                            dst0[pos] = (g2_00[f] * v0 + g2_10[f] * v1) % p
                            dst1[pos] = (g2_01[f] * v0 + g2_11[f] * v1) % p

                for r3 in range(r2, 4):
                    G3 = G[r3]
                    g3_00, g3_01 = G3[0][0], G3[0][1]
                    g3_10, g3_11 = G3[1][0], G3[1][1]
                    Spec = [0] * N
                    for hi in range(8):
                        base = hi * 2
                        src0 = T2[base]
                        src1 = T2[base + 1]
                        fb0 = FB[base]
                        fb1 = FB[base + 1]
                        for pos in range(N):
                            f = f3_arr[pos]
                            v0 = src0[pos]
                            v1 = src1[pos]
                            c0 = (g3_00[f] * v0 + g3_10[f] * v1) % p
                            c1 = (g3_01[f] * v0 + g3_11[f] * v1) % p
                            Spec[pos] = (Spec[pos] + c0 * fb0[pos] + c1 * fb1[pos]) % p
                    spatial = ntt_4d_flat(Spec, S, p, g, True)
                    # Extract flat m^4 array for lag cells (d0, d1, d2, d3) in 0..m-1
                    cells = []
                    for d0 in range(m):
                        b0 = (off + d0) * S3
                        for d1 in range(m):
                            b1 = b0 + (off + d1) * S2
                            for d2 in range(m):
                                b2 = b1 + (off + d2) * S + off
                                cells.extend(spatial[b2:b2 + m])
                    out_all[(r0, r1, r2, r3)] = cells
    return out_all


def verify_4d_cert(path: Path) -> None:
    t0 = time.time()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    data = json.loads(raw.decode("utf-8"))
    assert data["kind"] == "4d_quadcubic_bernstein_8corner_s3symmetric"
    m = data["m"]
    scale = data["scale"]
    c_num = data["c_num"]
    c_den = data["c_den"]
    U_int = data["U_int"]

    assert isinstance(m, int) and m >= 2
    assert len(U_int) == m + 1
    max_u = 0
    # Verify nonnegativity, reflection symmetry in (x2,x3,x4), AND exact S_3 permutation symmetry!
    for i0 in range(m + 1):
        for i1 in range(m + 1):
            for i2 in range(m + 1):
                for i3 in range(m + 1):
                    v = U_int[i0][i1][i2][i3]
                    assert isinstance(v, int) and v >= 0
                    assert v == U_int[i0][m - i1][i2][i3]
                    assert v == U_int[i0][i1][m - i2][i3]
                    assert v == U_int[i0][i1][i2][m - i3]
                    assert v == U_int[i0][i2][i1][i3]
                    assert v == U_int[i0][i1][i3][i2]
                    if v > max_u:
                        max_u = v

    # Max bulk Bernstein value <= 18^4 * m^4 * max_u^2 <= 104976 * 8^4 * 40000^2 ~ 6.9e17 << p1*p2*p3 ~ 7.8e25!
    P_prod = PRIMES[0][0] * PRIMES[1][0] * PRIMES[2][0]
    assert (18 ** 4) * (m ** 4) * max_u * max_u < P_prod

    S = 1
    while S < 2 * m:
        S <<= 1

    mods = [exact_bernstein_4d_mod(U_int, m, S, p, g) for (p, g) in PRIMES]
    p1, p2, p3 = PRIMES[0][0], PRIMES[1][0], PRIMES[2][0]
    inv_p1_mod_p2 = pow(p1, p2 - 2, p2)
    p12 = p1 * p2
    inv_p12_mod_p3 = pow(p12 % p3, p3 - 2, p3)

    # Exact denominator D = 18^4 * c_den * m^4 * scale^2 = 104976 * c_den * m^4 * scale^2
    # Corner-bulk elevation: (E3/3)^4 -> 18^4 / 3^4 = 6^4 = 1296!
    D = 104976 * c_den * (m ** 4) * scale * scale
    corner_mult = 1296 * c_num * (m ** 4) * scale

    # Brute-force spot check on last lag cell (m-1, m-1, m-1, m-1) at (r0,r1,r2,r3) = (0,0,0,0)
    bf0 = 0
    for a0 in range(2):
        for b0 in range(2):
            w0 = M0_INT[0][a0][b0]
            for a1 in range(2):
                for b1 in range(2):
                    w1 = w0 * M0_INT[0][a1][b1]
                    for a2 in range(2):
                        for b2 in range(2):
                            w2 = w1 * M0_INT[0][a2][b2]
                            for a3 in range(2):
                                for b3 in range(2):
                                    w3 = w2 * M0_INT[0][a3][b3]
                                    bf0 += w3 * U_int[m - 1 + a0][m - 1 + a1][m - 1 + a2][m - 1 + a3] * U_int[b0][b1][b2][b3]
    last_idx = (m ** 4) - 1
    x1 = mods[0][(0, 0, 0, 0)][last_idx]
    x2 = mods[1][(0, 0, 0, 0)][last_idx]
    x3 = mods[2][(0, 0, 0, 0)][last_idx]
    t1 = ((x2 - x1) * inv_p1_mod_p2) % p2
    x12 = x1 + p1 * t1
    t2 = ((x3 - (x12 % p3)) * inv_p12_mod_p3) % p3
    assert bf0 == x12 + p12 * t2, "4D NTT brute-force spot check failed!"

    min_B = None
    for r0 in range(4):
        for r1 in range(4):
            for r2 in range(r1, 4):
                for r3 in range(r2, 4):
                    c1 = mods[0][(r0, r1, r2, r3)]
                    c2 = mods[1][(r0, r1, r2, r3)]
                    c3 = mods[2][(r0, r1, r2, r3)]
                    cw = []
                    for a0 in range(2):
                        w0 = E3[a0][r0] * corner_mult
                        if w0 == 0: continue
                        for a1 in range(2):
                            w1 = w0 * E3[a1][r1]
                            if w1 == 0: continue
                            for a2 in range(2):
                                w2 = w1 * E3[a2][r2]
                                if w2 == 0: continue
                                for a3 in range(2):
                                    w3 = w2 * E3[a3][r3]
                                    if w3 != 0:
                                        cw.append((w3, a0, a1, a2, a3))
                    idx = 0
                    for d0 in range(m):
                        for d1 in range(m):
                            for d2 in range(m):
                                for d3 in range(m):
                                    y1 = c1[idx]
                                    y2 = c2[idx]
                                    y3 = c3[idx]
                                    idx += 1
                                    tt1 = ((y2 - y1) * inv_p1_mod_p2) % p2
                                    xx12 = y1 + p1 * tt1
                                    tt2 = ((y3 - (xx12 % p3)) * inv_p12_mod_p3) % p3
                                    b_bulk = xx12 + p12 * tt2
                                    val = c_den * b_bulk
                                    for w, a0, a1, a2, a3 in cw:
                                        val += w * U_int[d0 + a0][d1 + a1][d2 + a2][d3 + a3]
                                    if min_B is None or val < min_B:
                                        min_B = val

    assert min_B is not None and min_B > 0

    # Exact total mass: 8 * c_num/c_den + sum(W_trap * U_int) / (16 * m^4 * scale)
    trap_sum = 0
    for i0 in range(m + 1):
        w0 = 1 if (i0 == 0 or i0 == m) else 2
        for i1 in range(m + 1):
            w01 = w0 * (1 if (i1 == 0 or i1 == m) else 2)
            for i2 in range(m + 1):
                w012 = w01 * (1 if (i2 == 0 or i2 == m) else 2)
                row = U_int[i0][i1][i2]
                for i3 in range(m + 1):
                    w3 = 1 if (i3 == 0 or i3 == m) else 2
                    trap_sum += w012 * w3 * row[i3]

    mass_exact = Fraction(8 * c_num, c_den) + Fraction(trap_sum, 16 * (m ** 4) * scale)
    c4_sq_bound = mass_exact * mass_exact * Fraction(D, min_B)

    # Exact integer ceiling sqrt to 10 decimals (ZERO floats!)
    TEN10 = 10 ** 10
    TEN20 = TEN10 * TEN10
    num = c4_sq_bound.numerator * TEN20
    den = c4_sq_bound.denominator
    target = (num + den - 1) // den
    lo, hi = 0, 10 * TEN10
    while lo < hi:
        mid = (lo + hi) >> 1
        if mid * mid >= target:
            hi = mid
        else:
            lo = mid + 1
    assert lo * lo * den >= c4_sq_bound.numerator * TEN20
    c4_str = f"{lo // TEN10}.{lo % TEN10:010d}"

    # Check against c2_ub^2 (2.3523544921^2 = 5.53357166...) AND 4*sqrt(2) (32) AND K0^2 (2.43446725^2)
    c2_ub = Fraction(23523544921, TEN10)
    beats_c2_sq = c4_sq_bound < (c2_ub ** 4)
    beats_face4 = c4_sq_bound < Fraction(32, 1)
    assert beats_face4

    dt_s = int(time.time() - t0)
    print(f"[ZERO-FLOAT PASS] {path.name} (m={m}, sha256={sha}) | c_4 < {c4_str} | beats_c2^2={beats_c2_sq} | beats_4sqrt2={beats_face4} | {dt_s}s")


if __name__ == "__main__":
    ast_audit_zero_float(Path(__file__))
    print("AST ZERO-FLOAT SELF-AUDIT: PASS")
    cert_dir = Path(__file__).resolve().parent.parent.joinpath("certificates")
    names = sys.argv[1:] if len(sys.argv) > 1 else ["cert_4d_quadcubic_m8.json"]
    for name in names:
        verify_4d_cert(cert_dir.joinpath(name))

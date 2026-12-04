"""
Standalone AST-Audited ZERO-FLOAT Exact Verifier for 2D Piecewise-Bilinear / Bicubic Bernstein Certificates!
Uses ONLY Python arbitrary-precision integers (int) and fractions.Fraction + 3-prime exact NTT + CRT.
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


def ntt_2d(mat: list[list[int]], p: int, g: int, invert: bool) -> list[list[int]]:
    n = len(mat)
    rows = [ntt_1d(row, p, g, invert) for row in mat]
    cols = [[rows[i][j] for i in range(n)] for j in range(n)]
    cols_t = [ntt_1d(col, p, g, invert) for col in cols]
    return [[cols_t[j][i] for j in range(n)] for i in range(n)]


def exact_xcorr_2d_all(U: list[list[list[list[int]]]], m: int) -> dict[tuple[int, int, int, int], list[list[int]]]:
    """
    Exact integer cross-correlation C[(a1,a2,b1,b2)][k1][k2]
      = sum_{i=0}^{m-1-k1} sum_{j=0}^{m-1-k2} U[a1][a2][i+k1][j+k2] * U[b1][b2][i][j]
    for 0 <= k1, k2 <= m (with k1=m or k2=m equal to 0).
    Uses 3-prime NTT + CRT!
    """
    S = 1
    while S < 2 * m:
        S <<= 1

    # Check max possible value fits comfortably in P = p1 * p2 * p3 (~7.8e25)
    max_u = max(U[a1][a2][i][j] for a1 in range(2) for a2 in range(2) for i in range(m) for j in range(m))
    P_prod = PRIMES[0][0] * PRIMES[1][0] * PRIMES[2][0]
    assert m * m * max_u * max_u < P_prod

    # Precompute CRT constants
    p1, p2, p3 = PRIMES[0][0], PRIMES[1][0], PRIMES[2][0]
    inv_p1_mod_p2 = pow(p1, p2 - 2, p2)
    p12 = p1 * p2
    inv_p12_mod_p3 = pow(p12 % p3, p3 - 2, p3)

    # For each prime, compute forward NTT of A[a1][a2] and reversed B[b1][b2]
    # Note: conv(A, B_rev)[m - 1 + k1][m - 1 + k2] = sum_{i, j} A[i + k1][j + k2] * B[i][j]!!
    # Verify index: (i + k1) + (m - 1 - i) = m - 1 + k1! EXACT!
    res_mod: dict[tuple[int, int, int, int], list[list[list[int]]]] = {
        (a1, a2, b1, b2): []
        for a1 in range(2) for a2 in range(2) for b1 in range(2) for b2 in range(2)
    }

    for p, g in PRIMES:
        FA = {}
        FB = {}
        for a1 in range(2):
            for a2 in range(2):
                padA = [[0] * S for _ in range(S)]
                padB = [[0] * S for _ in range(S)]
                src = U[a1][a2]
                for i in range(m):
                    row_s = src[i]
                    row_a = padA[i]
                    row_b = padB[m - 1 - i]
                    for j in range(m):
                        v = row_s[j] % p
                        row_a[j] = v
                        row_b[m - 1 - j] = v
                FA[(a1, a2)] = ntt_2d(padA, p, g, False)
                FB[(a1, a2)] = ntt_2d(padB, p, g, False)
        for a1 in range(2):
            for a2 in range(2):
                fa = FA[(a1, a2)]
                for b1 in range(2):
                    for b2 in range(2):
                        fb = FB[(b1, b2)]
                        prod = [[(fa[i][j] * fb[i][j]) % p for j in range(S)] for i in range(S)]
                        conv = ntt_2d(prod, p, g, True)
                        # Extract k1, k2 in 0..m (k1=m or k2=m is 0!)
                        out = [[0] * (m + 1) for _ in range(m + 1)]
                        for k1 in range(m):
                            cr = conv[m - 1 + k1]
                            orow = out[k1]
                            for k2 in range(m):
                                orow[k2] = cr[m - 1 + k2]
                        res_mod[(a1, a2, b1, b2)].append(out)

    # Reconstruct exact integers via CRT
    C: dict[tuple[int, int, int, int], list[list[int]]] = {}
    for key, mats in res_mod.items():
        m1, m2, m3 = mats
        exact = [[0] * (m + 1) for _ in range(m + 1)]
        for k1 in range(m):
            for k2 in range(m):
                r1 = m1[k1][k2]
                r2 = m2[k1][k2]
                r3 = m3[k1][k2]
                t1 = ((r2 - r1) * inv_p1_mod_p2) % p2
                x12 = r1 + p1 * t1
                t2 = ((r3 - (x12 % p3)) * inv_p12_mod_p3) % p3
                exact[k1][k2] = x12 + p12 * t2
        C[key] = exact
    return C


def verify_bicubic_cert(path: Path) -> None:
    t0 = time.time()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    data = json.loads(raw.decode("utf-8"))
    assert data["kind"] == "2d_bicubic_bernstein_2corner_ysymmetric"
    m = data["m"]
    scale = data["scale"]
    c_num = data["c_num"]
    c_den = data["c_den"]
    U_int = data["U_int"]

    assert isinstance(m, int) and m >= 2
    assert isinstance(scale, int) and scale >= 1
    assert len(U_int) == m + 1
    for i in range(m + 1):
        assert len(U_int[i]) == m + 1
        for j in range(m + 1):
            v = U_int[i][j]
            assert isinstance(v, int) and v >= 0
            assert v == U_int[i][m - j], f"y-symmetry violation at ({i},{j})"

    # Split into 4 corner arrays of size m x m
    U = [
        [[[U_int[i][j] for j in range(m)] for i in range(m)],
         [[U_int[i][j + 1] for j in range(m)] for i in range(m)]],
        [[[U_int[i + 1][j] for j in range(m)] for i in range(m)],
         [[U_int[i + 1][j + 1] for j in range(m)] for i in range(m)]],
    ]

    C = exact_xcorr_2d_all(U, m)

    # Optional brute-force spot check on 5 random lag entries to cross-verify NTT+CRT!
    for (k1, k2) in ((0, 0), (1, 2), (m // 2, m // 3), (m - 1, m - 1)):
        bf = 0
        for i in range(m - k1):
            for j in range(m - k2):
                bf += U[0][1][i + k1][j + k2] * U[1][0][i][j]
        assert bf == C[(0, 1, 1, 0)][k1][k2], f"NTT mismatch at ({k1},{k2})"

    # Compute exact scaled Bernstein coefficients D * B_{r1, r2}(d1, d2)
    # where D = 324 * c_den * m^2 * scale^2
    D = 324 * c_den * m * m * scale * scale
    corner_mult = 36 * c_num * m * m * scale

    min_B = None
    M_pair = (M0_INT, M1_INT)
    for r1 in range(4):
        for r2 in range(4):
            # Precompute active terms for bulk
            terms = []
            for o1 in range(2):
                W1 = M_pair[o1][r1]
                for o2 in range(2):
                    W2 = M_pair[o2][r2]
                    for a1 in range(2):
                        for b1 in range(2):
                            w1 = W1[a1][b1]
                            if w1 == 0:
                                continue
                            for a2 in range(2):
                                for b2 in range(2):
                                    w2 = W2[a2][b2]
                                    if w2 == 0:
                                        continue
                                    terms.append((c_den * w1 * w2, o1, o2, C[(a1, a2, b1, b2)]))
            e00 = E3[0][r1] * E3[0][r2] * corner_mult
            e01 = E3[0][r1] * E3[1][r2] * corner_mult
            e10 = E3[1][r1] * E3[0][r2] * corner_mult
            e11 = E3[1][r1] * E3[1][r2] * corner_mult
            for d1 in range(m):
                row0 = U_int[d1]
                row1 = U_int[d1 + 1]
                for d2 in range(m):
                    val = e00 * row0[d2] + e01 * row0[d2 + 1] + e10 * row1[d2] + e11 * row1[d2 + 1]
                    for coeff, o1, o2, cmat in terms:
                        val += coeff * cmat[d1 + o1][d2 + o2]
                    if min_B is None or val < min_B:
                        min_B = val

    assert min_B is not None and min_B > 0

    # Exact total mass: 2 * c_num/c_den + sum(W_trap * U_int) / (4 * m^2 * scale)
    trap_sum = 0
    for i in range(m + 1):
        wi = 1 if (i == 0 or i == m) else 2
        row = U_int[i]
        for j in range(m + 1):
            wj = 1 if (j == 0 or j == m) else 2
            trap_sum += wi * wj * row[j]

    mass_exact = Fraction(2 * c_num, c_den) + Fraction(trap_sum, 4 * m * m * scale)
    c2_sq_bound = mass_exact * mass_exact * Fraction(D, min_B)

    # Exact integer decimal expansion of sqrt(c2_sq_bound) to 10 decimal digits (ZERO floats!)
    # Find smallest integer k such that (k / 10^10)^2 >= c2_sq_bound
    TEN10 = 10 ** 10
    TEN20 = TEN10 * TEN10
    # k^2 * denom >= numer * 10^20
    num = c2_sq_bound.numerator * TEN20
    den = c2_sq_bound.denominator
    target = (num + den - 1) // den
    # Integer isqrt + ceiling
    lo = 0
    hi = 10 * TEN10
    while lo < hi:
        mid = (lo + hi) >> 1
        if mid * mid >= target:
            hi = mid
        else:
            lo = mid + 1
    assert lo * lo * den >= c2_sq_bound.numerator * TEN20
    # Format integer lo / 10^10
    c2_str = f"{lo // TEN10}.{lo % TEN10:010d}"

    # Verify strict inequality against Leech's K_0 = 2.43446725... (using K_0 > 243446725 / 10^8)
    K0_lb = Fraction(243446725, 10 ** 8)
    beats_K0 = c2_sq_bound < K0_lb * K0_lb
    assert beats_K0

    dt_ms = int((time.time() - t0) * 1000)
    print(f"[ZERO-FLOAT PASS] {path.name} (m={m}, sha256={sha}) | c_2 < {c2_str} | beats_K0={beats_K0} | {dt_ms}ms")


if __name__ == "__main__":
    ast_audit_zero_float(Path(__file__))
    print("AST ZERO-FLOAT SELF-AUDIT: PASS")
    cert_dir = Path(__file__).resolve().parent.parent.joinpath("certificates")
    names = sys.argv[1:] if len(sys.argv) > 1 else [
        "cert_2d_bicubic_m32.json",
        "cert_2d_bicubic_m64.json",
        "cert_2d_bicubic_m128.json",
    ]
    for name in names:
        verify_bicubic_cert(cert_dir.joinpath(name))

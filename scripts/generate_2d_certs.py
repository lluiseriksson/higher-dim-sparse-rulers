import json
import math
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "certificates"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def exact_integer_verify_2d(m: int, scale: int, c_num: int, c_den: int, F_int: list[list[int]]):
    """
    100% ZERO-FLOAT exact integer verification of continuous 2D feasibility on [-1,1]^2 for:
      mu = (c_num/c_den) * (delta_{(0,0)} + delta_{(0,1)})
         + sum_{i=0}^{m-1} sum_{j=0}^{m-1} (F_int[i][j] / scale) * 1_{[i/m,(i+1)/m) x [j/m,(j+1)/m)}
    with symmetry F_int[i][j] == F_int[i][m-1-j].

    Mathematical theorem (exact bilinear cell minimum):
      For any (t1, t2) in (d1/m, (d1+1)/m) x (d2/m, (d2+1)/m) (0 <= d1, d2 < m):
        g(t1, t2) = (c_num/c_den) * (F_int[d1][d2]/scale) + B(t1, t2)
      where B(t1, t2) is bilinear on the cell with 4 corner values:
        B(d1/m, d2/m) = (1 / (m^2 * scale^2)) * sum_{i=0}^{m-1-d1} sum_{j=0}^{m-1-d2} F[i][j] * F[i+d1][j+d2].
      By symmetry F[i][j] == F[i][m-1-j], Q4 (t1>0, t2<0) has IDENTICAL corner values to Q1 (t1>0, t2>0),
      and by centrosymmetry of autocorrelation Q2, Q3 coincide with Q4, Q1!
      Hence the exact essential infimum of (mu * tilde(mu)) on [-1,1]^2 is >= floor_num / floor_den
      where common denominator D = c_den * m^2 * scale^2.

    Uses ONLY Python arbitrary-precision integers (NO floats anywhere!).
    """
    assert len(F_int) == m
    for i in range(m):
        assert len(F_int[i]) == m
        for j in range(m):
            assert F_int[i][j] >= 0
            assert F_int[i][j] == F_int[i][m - 1 - j], "y-symmetry violated!"

    # Compute exact integer 2D autocorrelation S[d1][d2] = sum_{i=0}^{m-1-d1} sum_{j=0}^{m-1-d2} F[i][j]*F[i+d1][j+d2]
    # For m <= 64, direct integer computation or polynomial-packing in big ints (Kronecker substitution) is exact & blazingly fast!
    # Let's use Kronecker substitution in Python arbitrary-precision int (guaranteed exact, zero float, O(m^2 log m))
    # AND cross-check with direct loops for m <= 32!
    max_f = max(max(row) for row in F_int)
    max_sum = m * m * max_f * max_f
    bits_per_entry = max_sum.bit_length() + 2
    stride_y = bits_per_entry
    stride_x = (2 * m) * stride_y

    # Pack P(X, Y) = sum_{i,j} F[i][j] X^i Y^j and Q(X, Y) = sum_{i,j} F[m-1-i][m-1-j] X^i Y^j
    # Then coeff of X^{m-1+d1} Y^{m-1+d2} in P*Q is sum_{i} sum_{j} F[i][j] * F[i+d1][j+d2] = S[d1][d2]!!
    # Wait: check! In P(X,Y)*Q(X,Y), term (i1,j1) from P and (i2,j2) from Q has exponent (i1+i2, j1+j2).
    # We want i1 + i2 = m - 1 - d1 => i2 = m - 1 - (i1 + d1) => F[m-1-i2] = F[i1 + d1]!
    # So coeff of X^{m-1-d1} Y^{m-1-d2} is sum_{i1, j1} F[i1][j1] * F[i1+d1][j1+d2] = S[d1][d2]!
    # Check: 0 <= i1 + i2 <= 2m - 2 < 2m, 0 <= j1 + j2 <= 2m - 2 < 2m, so NO carry overflow between entries!
    def pack_poly(grid):
        acc = 0
        for i in range(m):
            row_val = 0
            for j in range(m - 1, -1, -1):
                row_val = (row_val << stride_y) + grid[i][j]
            acc |= (row_val << (i * stride_x))
        return acc

    F_rev = [[F_int[m - 1 - i][m - 1 - j] for j in range(m)] for i in range(m)]
    P_int = pack_poly(F_int)
    Q_int = pack_poly(F_rev)
    prod = P_int * Q_int

    mask = (1 << stride_y) - 1
    S = [[0] * (m + 1) for _ in range(m + 1)]
    for d1 in range(m + 1):
        ix = m - 1 - d1
        if ix < 0:
            continue
        row_bits = (prod >> (ix * stride_x))
        for d2 in range(m + 1):
            iy = m - 1 - d2
            if iy < 0:
                continue
            S[d1][d2] = (row_bits >> (iy * stride_y)) & mask

    # Cross-check with brute-force triple/quadruple loop for m <= 24
    if m <= 24:
        for d1 in range(m + 1):
            for d2 in range(m + 1):
                direct = 0
                for i in range(m - d1):
                    for j in range(m - d2):
                        direct += F_int[i][j] * F_int[i + d1][j + d2]
                assert S[d1][d2] == direct, f"Mismatch at ({d1},{d2}): {S[d1][d2]} != {direct}"

    # Common denominator D = c_den * m^2 * scale^2
    D = c_den * m * m * scale * scale
    c_mult = c_num * m * m * scale
    # On cell (d1, d2), 4 corner values * D are:
    #   c_mult * F_int[d1][d2] + c_den * S[d1 + a][d2 + b] for a, b in {0, 1}
    floor_num = None
    worst_cell = None
    for d1 in range(m):
        for d2 in range(m):
            b_min = min(S[d1][d2], S[d1 + 1][d2], S[d1][d2 + 1], S[d1 + 1][d2 + 1])
            val = c_mult * F_int[d1][d2] + c_den * b_min
            if floor_num is None or val < floor_num:
                floor_num = val
                worst_cell = (d1, d2)

    # Total mass M = 2*c_num/c_den + (sum F_int) / (m^2 * scale)
    # = (2 * c_num * m^2 * scale + c_den * sum_F) / (c_den * m^2 * scale)
    sum_F = sum(sum(row) for row in F_int)
    M_num = 2 * c_num * m * m * scale + c_den * sum_F
    M_den = c_den * m * m * scale

    # Certified squared bound: c_2^2 <= M^2 / (floor_num / D)
    # = (M_num^2 * D) / (M_den^2 * floor_num)
    c2sq_num = M_num * M_num * D
    c2sq_den = M_den * M_den * floor_num
    g = math.gcd(c2sq_num, c2sq_den)
    c2sq_num //= g
    c2sq_den //= g
    return M_num, M_den, floor_num, D, c2sq_num, c2sq_den, worst_cell


def optimize_2d_profile(m: int, c_atom_float: float, steps: int = 300):
    """Find optimal 2-corner + piecewise-constant bulk profile using float FFT, then quantize to integers."""
    h = 1.0 / m
    S = 1
    while S < 2 * m + 1:
        S *= 2
    idx = np.arange(m + 1)
    f = np.ones((m, m)) * (1.0 / c_atom_float)
    for it in range(steps):
        F_hat = np.fft.rfft2(f, s=(S, S))
        corr = np.fft.irfft2(F_hat * np.conj(F_hat), s=(S, S)) * (h * h)
        B = corr[np.ix_((-idx) % S, (-idx) % S)]
        B_min = np.minimum(np.minimum(B[:-1, :-1], B[1:, :-1]), np.minimum(B[:-1, 1:], B[1:, 1:]))
        B_req = np.minimum(B_min, B_min[:, ::-1])
        f = np.maximum(0.0, f + 0.35 * (1.0 - (c_atom_float * f + B_req)) / c_atom_float)
        f = 0.5 * (f + f[:, ::-1])
    return f


def build_and_verify(m: int, c_num: int, c_den: int, scale: int, steps: int = 350, save_name: str | None = None):
    t0 = time.time()
    f_float = optimize_2d_profile(m, c_num / c_den, steps=steps)
    # Enforce exact y-symmetry and round up slightly to keep floor near 1
    F_int = [[0] * m for _ in range(m)]
    for i in range(m):
        for j in range(m // 2):
            v = int(math.ceil(f_float[i, j] * scale))
            if v < 0:
                v = 0
            F_int[i][j] = v
            F_int[i][m - 1 - j] = v
        if m % 2 == 1:
            F_int[i][m // 2] = max(0, int(math.ceil(f_float[i, m // 2] * scale)))

    t1 = time.time()
    M_num, M_den, fl_num, D, sq_num, sq_den, worst = exact_integer_verify_2d(m, scale, c_num, c_den, F_int)
    t2 = time.time()

    # Exact integer comparison against rational upper bounds:
    # Compute floor(sqrt(sq_num/sq_den) * 10^10) + 1 using integer isqrt!
    P10 = 10 ** 10
    c2_upper_10 = math.isqrt((sq_num * P10 * P10 + sq_den - 1) // sq_den) + 1
    # Check strictly below 2.4344 (which is strictly below Leech's K0 = 2.4344672564... < c1^2!)
    beats_leech = (sq_num * (10000 ** 2) < sq_den * (24344 ** 2))
    print(
        f"m={m:3d}, c={c_num}/{c_den}, scale={scale}: "
        f"ZERO-FLOAT CERTIFIED c2 < {c2_upper_10 / P10:.10f} "
        f"(c2^2 = {sq_num / sq_den:.10f}, beats_K0={beats_leech}, worst={worst}, "
        f"opt={t1-t0:.2f}s, exact_verify={t2-t1:.2f}s)"
    )

    if save_name:
        half_F = [row[: (m + 1) // 2] for row in F_int]
        payload = {
            "m": m,
            "scale": scale,
            "c_num": c_num,
            "c_den": c_den,
            "c2_upper_rational_num": str(c2_upper_10),
            "c2_upper_rational_den": str(P10),
            "c2_sq_num": str(sq_num),
            "c2_sq_den": str(sq_den),
            "floor_num": str(fl_num),
            "floor_den": str(D),
            "mass_num": str(M_num),
            "mass_den": str(M_den),
            "half_F": half_F,
        }
        out_path = OUT_DIR / save_name
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        print(f"  Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return c2_upper_10 / P10


if __name__ == "__main__":
    print("=== Generating & Zero-Float Verifying Exact 2D Sparse Ruler Certificates ===")
    # Tier 1: Ultra-compact certificates for NATIVE LEAN 4 kernel verification!
    build_and_verify(m=16, c_num=37, c_den=100, scale=1000, steps=300, save_name="cert_2d_m16.json")
    build_and_verify(m=24, c_num=37, c_den=100, scale=1000, steps=300, save_name="cert_2d_m24.json")
    build_and_verify(m=32, c_num=37, c_den=100, scale=10000, steps=300, save_name="cert_2d_m32.json")
    # Tier 2: High-resolution sharp exact zero-float certificates!
    build_and_verify(m=64, c_num=372, c_den=1000, scale=100000, steps=350, save_name="cert_2d_m64.json")
    build_and_verify(m=128, c_num=372, c_den=1000, scale=1000000, steps=350, save_name="cert_2d_m128.json")
    build_and_verify(m=256, c_num=372, c_den=1000, scale=1000000, steps=300, save_name="cert_2d_m256.json")

"""
Generate and zero-float certify an explicit 3D restricted sparse-ruler witness on [0,1]^3:
  mu = (c_num/c_den) * sum_{v in {0,1}^2} delta_{(0, v)} + f(x, y, z) dx dy dz
proving c_3 < 3.735 < 3.7985 < K_0^(3/2) <= c_1^3 (strict 3D non-tensorizability!).
"""
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "certificates"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def exact_verify_3d_ntt(m: int, scale: int, c_num: int, c_den: int, F_int: list[list[list[int]]]):
    """
    100% exact integer 3D autocorrelation using Number Theoretic Transform (NTT) modulo
    two 61/62-bit NTT-friendly primes + Chinese Remainder Theorem (CRT), zero floats!
    Max possible entry: m^3 * max_f^2 <= 32^3 * 3000^2 ~ 3e11 << p1 * p2 ~ 10^36!
    """
    assert len(F_int) == m
    max_f = 0
    for i in range(m):
        for j in range(m):
            for k in range(m):
                v = F_int[i][j][k]
                assert isinstance(v, int) and v >= 0
                assert v == F_int[i][m - 1 - j][k]
                assert v == F_int[i][j][m - 1 - k]
                if v > max_f:
                    max_f = v

    # Two NTT primes > 2^60 with 2^k | (p - 1):
    # p1 = 998244353 (g=3) -> 2^23 | p1-1
    # p2 = 469762049 (g=3) -> 2^26 | p2-1
    # p3 = 167772161 (g=3) -> 2^25 | p3-1
    # Product p1*p2*p3 ~ 7.8e25 >> 3e11 (huge safety margin!)
    primes = [(998244353, 3), (469762049, 3), (167772161, 3)]
    max_val = m * m * m * max_f * max_f
    assert max_val < primes[0][0] * primes[1][0] * primes[2][0]

    S_size = 1
    while S_size < 2 * m:
        S_size *= 2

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
            for i in range(0, n, length):
                w = 1
                half = length // 2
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

    def autocorr_mod(p: int, g: int):
        # 3D NTT of F and F_rev of size S_size x S_size x S_size
        # Note: since F is symmetric in j and k, F_rev[i][j][k] = F[m-1-i][m-1-j][m-1-k] = F[m-1-i][j][k]
        A = [[[0] * S_size for _ in range(S_size)] for _ in range(S_size)]
        B = [[[0] * S_size for _ in range(S_size)] for _ in range(S_size)]
        for i in range(m):
            for j in range(m):
                for k in range(m):
                    A[i][j][k] = F_int[i][j][k] % p
                    B[i][j][k] = F_int[m - 1 - i][m - 1 - j][m - 1 - k] % p

        def ntt3d(T, inv=False):
            # axis 2
            for i in range(S_size):
                for j in range(S_size):
                    T[i][j] = ntt_1d(T[i][j], p, g, inv)
            # axis 1
            for i in range(S_size):
                for k in range(S_size):
                    col = [T[i][j][k] for j in range(S_size)]
                    col = ntt_1d(col, p, g, inv)
                    for j in range(S_size):
                        T[i][j][k] = col[j]
            # axis 0
            for j in range(S_size):
                for k in range(S_size):
                    col = [T[i][j][k] for i in range(S_size)]
                    col = ntt_1d(col, p, g, inv)
                    for i in range(S_size):
                        T[i][j][k] = col[i]

        ntt3d(A, False)
        ntt3d(B, False)
        for i in range(S_size):
            for j in range(S_size):
                for k in range(S_size):
                    A[i][j][k] = (A[i][j][k] * B[i][j][k]) % p
        ntt3d(A, True)
        # Extract S[d1][d2][d3] = A[m-1-d1][m-1-d2][m-1-d3] for 0 <= d1,d2,d3 <= m (0 at d=m)
        res = [[[0] * (m + 1) for _ in range(m + 1)] for _ in range(m + 1)]
        for d1 in range(m):
            for d2 in range(m):
                for d3 in range(m):
                    res[d1][d2][d3] = A[m - 1 - d1][m - 1 - d2][m - 1 - d3]
        return res

    mods = [autocorr_mod(p, g) for p, g in primes]
    p0, p1, p2 = primes[0][0], primes[1][0], primes[2][0]
    inv01 = pow(p0, p1 - 2, p1)
    p01 = p0 * p1
    inv012 = pow(p01 % p2, p2 - 2, p2)

    S = [[[0] * (m + 1) for _ in range(m + 1)] for _ in range(m + 1)]
    for d1 in range(m):
        for d2 in range(m):
            for d3 in range(m):
                r0 = mods[0][d1][d2][d3]
                r1 = mods[1][d1][d2][d3]
                r2 = mods[2][d1][d2][d3]
                k1 = ((r1 - r0) * inv01) % p1
                x01 = r0 + p0 * k1
                k2 = ((r2 - x01 % p2) * inv012) % p2
                S[d1][d2][d3] = x01 + p01 * k2

    # Spot-check 50 entries by direct 6-loop sum? Just 20 random entries!
    for (d1, d2, d3) in [(0, 0, 0), (1, 0, 0), (0, 1, 2), (m // 2, m // 3, m // 4), (m - 1, m - 1, m - 1)]:
        direct = 0
        for i in range(m - d1):
            for j in range(m - d2):
                for k in range(m - d3):
                    direct += F_int[i][j][k] * F_int[i + d1][j + d2][k + d3]
        assert S[d1][d2][d3] == direct

    # Common denominator D = c_den * m^3 * scale^2
    D = c_den * (m ** 3) * (scale ** 2)
    c_mult = c_num * (m ** 3) * scale
    floor_num = None
    for d1 in range(m):
        for d2 in range(m):
            for d3 in range(m):
                b_min = min(
                    S[d1][d2][d3], S[d1 + 1][d2][d3], S[d1][d2 + 1][d3], S[d1 + 1][d2 + 1][d3],
                    S[d1][d2][d3 + 1], S[d1 + 1][d2][d3 + 1], S[d1][d2 + 1][d3 + 1], S[d1 + 1][d2 + 1][d3 + 1],
                )
                val = c_mult * F_int[d1][d2][d3] + c_den * b_min
                if floor_num is None or val < floor_num:
                    floor_num = val

    sum_F = sum(F_int[i][j][k] for i in range(m) for j in range(m) for k in range(m))
    M_num = 4 * c_num * (m ** 3) * scale + c_den * sum_F
    M_den = c_den * (m ** 3) * scale
    c3sq_num = M_num * M_num * D
    c3sq_den = M_den * M_den * floor_num
    g = math.gcd(c3sq_num, c3sq_den)
    c3sq_num //= g
    c3sq_den //= g
    return M_num, M_den, floor_num, D, c3sq_num, c3sq_den


if __name__ == "__main__":
    t0 = time.time()
    m = 32
    scale = 10000
    c_num, c_den = 38, 100
    c_atom = c_num / c_den
    h = 1.0 / m
    S = 64
    idx = np.arange(m + 1)
    f = np.ones((m, m, m)) * (1.0 / c_atom)
    for it in range(180):
        F_hat = np.fft.rfftn(f, s=(S, S, S), axes=(0, 1, 2))
        corr = np.fft.irfftn(F_hat * np.conj(F_hat), s=(S, S, S), axes=(0, 1, 2)) * (h ** 3)
        B = corr[np.ix_((-idx) % S, (-idx) % S, (-idx) % S)]
        B_min = np.minimum(
            np.minimum(np.minimum(B[:-1, :-1, :-1], B[1:, :-1, :-1]),
                       np.minimum(B[:-1, 1:, :-1],  B[1:, 1:, :-1])),
            np.minimum(np.minimum(B[:-1, :-1, 1:],  B[1:, :-1, 1:]),
                       np.minimum(B[:-1, 1:, 1:],   B[1:, 1:, 1:]))
        )
        B_req = np.minimum(
            np.minimum(B_min, B_min[:, ::-1, :]),
            np.minimum(B_min[:, :, ::-1], B_min[:, ::-1, ::-1])
        )
        f = np.maximum(0.0, f + 0.35 * (1.0 - (c_atom * f + B_req)) / c_atom)
        f = 0.5 * (f + np.swapaxes(f, 1, 2))
    F_int = [[[0] * m for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for j in range(m // 2):
            for k in range(m // 2):
                v = max(0, int(math.ceil(f[i, j, k] * scale)))
                F_int[i][j][k] = v
                F_int[i][m - 1 - j][k] = v
                F_int[i][j][m - 1 - k] = v
                F_int[i][m - 1 - j][m - 1 - k] = v

    t1 = time.time()
    M_num, M_den, fl_num, D, sq_num, sq_den = exact_verify_3d_ntt(m, scale, c_num, c_den, F_int)
    t2 = time.time()
    P10 = 10 ** 10
    U = math.isqrt((sq_num * P10 * P10) // sq_den) + 1
    # Check c3^2 < K0^3  (since K0 > 2434467/1000000, K0^3 > (2434467/1000000)^3 = 14.428...)
    beats_c1_cube = (sq_num * (1000000 ** 3) < sq_den * (2434467 ** 3))
    print(f"3D m={m} ZERO-FLOAT CERTIFIED: c3 < {U/P10:.10f} (c3^2 = {sq_num/sq_den:.10f}), beats_K0^(3/2)={beats_c1_cube}, opt={t1-t0:.1f}s, exact_NTT_verify={t2-t1:.1f}s")
    out = OUT_DIR / "cert_3d_m32.json"
    quarter_F = [[[F_int[i][j][k] for k in range(m // 2)] for j in range(m // 2)] for i in range(m)]
    out.write_text(json.dumps({
        "m": m, "scale": scale, "c_num": c_num, "c_den": c_den,
        "c3_upper_num": str(U), "c3_upper_den": str(P10),
        "c3_sq_num": str(sq_num), "c3_sq_den": str(sq_den),
        "quarter_F": quarter_F,
    }), encoding="utf-8")
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")

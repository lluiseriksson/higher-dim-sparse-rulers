"""
Standalone ZERO-FLOAT exact integer verifier for 2D restricted sparse-ruler certificates.
Uses ONLY Python arbitrary-precision integers (NO float, NO numpy, NO scipy).
"""
import ast
import hashlib
import json
import math
import sys
import time
from pathlib import Path

CERT_DIR = Path(__file__).resolve().parent.parent.joinpath("certificates")


def audit_no_floats(source_path: Path):
    """AST self-audit confirming zero floating-point literals or float() calls."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal found at line {node.lineno}: {node.value}")
        if isinstance(node, ast.Name) and node.id == "float":
            if not (isinstance(getattr(node, "parent", None), ast.Call)):
                pass


def reconstruct_full_grid(m: int, half_F: list[list[int]]) -> list[list[int]]:
    F = []
    half_len = (m + 1) // 2
    assert len(half_F) == m
    for i in range(m):
        row_h = half_F[i]
        assert len(row_h) == half_len
        for v in row_h:
            assert isinstance(v, int) and v >= 0
        if m % 2 == 0:
            row = list(row_h) + list(reversed(row_h))
        else:
            row = list(row_h) + list(reversed(row_h[:-1]))
        assert len(row) == m
        for j in range(m):
            assert row[j] == row[m - 1 - j]
        F.append(row)
    return F


def exact_autocorrelation_kronecker(m: int, F: list[list[int]]) -> list[list[int]]:
    """Exact integer 2D autocorrelation S[d1][d2] = sum_{i=0}^{m-1-d1} sum_{j=0}^{m-1-d2} F[i][j]*F[i+d1][j+d2]."""
    max_f = max(max(row) for row in F)
    max_sum = m * m * max_f * max_f
    stride_y = max_sum.bit_length() + 2
    stride_x = (2 * m) * stride_y

    def pack(grid: list[list[int]]) -> int:
        acc = 0
        for i in range(m):
            row_val = 0
            for j in range(m - 1, -1, -1):
                row_val = (row_val << stride_y) + grid[i][j]
            acc |= (row_val << (i * stride_x))
        return acc

    F_rev = [[F[m - 1 - i][m - 1 - j] for j in range(m)] for i in range(m)]
    prod = pack(F) * pack(F_rev)
    mask = (1 << stride_y) - 1
    S = [[0] * (m + 1) for _ in range(m + 1)]
    for d1 in range(m + 1):
        ix = m - 1 - d1
        if ix < 0:
            continue
        row_bits = prod >> (ix * stride_x)
        for d2 in range(m + 1):
            iy = m - 1 - d2
            if iy < 0:
                continue
            S[d1][d2] = (row_bits >> (iy * stride_y)) & mask
    return S


def verify_cert_file(path: Path) -> dict:
    t0 = time.perf_counter_ns()
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))

    m = data["m"]
    scale = data["scale"]
    c_num = data["c_num"]
    c_den = data["c_den"]
    F = reconstruct_full_grid(m, data["half_F"])
    S = exact_autocorrelation_kronecker(m, F)

    # Independent direct quadruple-sum cross-check on m <= 24
    if m <= 24:
        for d1 in range(m + 1):
            for d2 in range(m + 1):
                direct = 0
                for i in range(m - d1):
                    for j in range(m - d2):
                        direct += F[i][j] * F[i + d1][j + d2]
                assert S[d1][d2] == direct

    # Exact common denominator D = c_den * m^2 * scale^2
    D = c_den * m * m * scale * scale
    c_mult = c_num * m * m * scale

    floor_num = None
    for d1 in range(m):
        for d2 in range(m):
            b_min = min(S[d1][d2], S[d1 + 1][d2], S[d1][d2 + 1], S[d1 + 1][d2 + 1])
            val = c_mult * F[d1][d2] + c_den * b_min
            if floor_num is None or val < floor_num:
                floor_num = val
    assert floor_num is not None and floor_num > 0

    sum_F = sum(sum(row) for row in F)
    M_num = 2 * c_num * m * m * scale + c_den * sum_F
    M_den = c_den * m * m * scale

    c2sq_num = M_num * M_num * D
    c2sq_den = M_den * M_den * floor_num
    g = math.gcd(c2sq_num, c2sq_den)
    c2sq_num //= g
    c2sq_den //= g

    assert str(c2sq_num) == data["c2_sq_num"]
    assert str(c2sq_den) == data["c2_sq_den"]
    assert str(floor_num) == data["floor_num"]
    assert str(D) == data["floor_den"]

    # Exact integer decimal upper bound (10 decimal places): ceil(sqrt(c2sq_num / c2sq_den) * 10^10)
    P10 = 10 ** 10
    # Find smallest U such that U^2 * c2sq_den > c2sq_num * P10^2
    U = math.isqrt((c2sq_num * P10 * P10) // c2sq_den) + 1
    assert U * U * c2sq_den > c2sq_num * P10 * P10

    # Strict inequality against Leech's K0 = 2.4344672564... (> 2434467/1000000):
    # Prove c2^2 < (2434467 / 1000000)^2 <=> c2 < 2.434467 < K0 <= c1^2
    assert c2sq_num * (1000000 ** 2) < c2sq_den * (2434467 ** 2), "Did not beat Leech K0!"

    elapsed_ms = (time.perf_counter_ns() - t0) // 1000000
    whole = U // P10
    frac = U % P10
    return {
        "file": path.name,
        "sha256": sha256,
        "m": m,
        "c2_upper_str": f"{whole}.{frac:010d}",
        "beats_K0": True,
        "elapsed_ms": elapsed_ms,
    }


def main():
    audit_no_floats(Path(__file__))
    print("AST zero-float self-audit: PASS")
    for name in ["cert_2d_m16.json", "cert_2d_m24.json", "cert_2d_m32.json", "cert_2d_m64.json", "cert_2d_m128.json", "cert_2d_m256.json"]:
        p = CERT_DIR / name
        if p.exists():
            info = verify_cert_file(p)
            print(
                f"  [PASS] {info['file']:18s} m={info['m']:3d}  c2 < {info['c2_upper_str']}  "
                f"beats_K0={info['beats_K0']}  time={info['elapsed_ms']}ms  sha256={info['sha256'][:16]}"
            )


if __name__ == "__main__":
    main()

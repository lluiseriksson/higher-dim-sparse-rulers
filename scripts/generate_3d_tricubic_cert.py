"""
Generate 3D Piecewise-Trilinear + Tricubic Bernstein Certificate (4 face-corners on {0} x {0,1}^2).
Beats BOTH c_1^3 (> 3.798562) AND our best 2D*1D product bound c_2(bicubic m=128) * c_1 (< 3.672035)!
"""
import hashlib
import json
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "certificates"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M0_INT = [
    np.array([[6, 3], [3, 6]], dtype=np.float64),
    np.array([[3, 0], [6, 3]], dtype=np.float64),
    np.array([[0, 0], [6, 0]], dtype=np.float64),
    np.array([[0, 0], [0, 0]], dtype=np.float64),
]
M1_INT = [
    np.array([[0, 0], [0, 0]], dtype=np.float64),
    np.array([[0, 6], [0, 0]], dtype=np.float64),
    np.array([[3, 6], [0, 3]], dtype=np.float64),
    np.array([[6, 3], [3, 6]], dtype=np.float64),
]
ELEV = np.array([[1.0, 2.0/3.0, 1.0/3.0, 0.0], [0.0, 1.0/3.0, 2.0/3.0, 1.0]])


def compute_B_node_3d(u):
    m = u.shape[0] - 1
    S = 2 * m
    ax0 = [u[:-1, :, :] + u[1:, :, :], u[:-1, :, :] - u[1:, :, :]]
    w = [0.25, 1.0 / 12.0]
    B_node = np.zeros((m + 1, m + 1, m + 1), dtype=np.float64)
    for e0 in range(2):
        t0 = ax0[e0]
        ax1 = [t0[:, :-1, :] + t0[:, 1:, :], t0[:, :-1, :] - t0[:, 1:, :]]
        for e1 in range(2):
            t1 = ax1[e1]
            ax2 = [t1[:, :, :-1] + t1[:, :, 1:], t1[:, :, :-1] - t1[:, :, 1:]]
            for e2 in range(2):
                F = np.fft.rfftn(ax2[e2], s=(S, S, S), axes=(0, 1, 2))
                ac = np.fft.irfftn(F * np.conj(F), s=(S, S, S), axes=(0, 1, 2))[:m+1, :m+1, :m+1] / (m ** 3)
                ac[m, :, :] = 0.0; ac[:, m, :] = 0.0; ac[:, :, m] = 0.0
                B_node += (w[e0] * w[e1] * w[e2]) * ac
    return B_node


def eval_3d_tricubic(u, c):
    m = u.shape[0] - 1
    S = 2 * m
    U = [[[None]*2 for _ in range(2)] for _ in range(2)]
    UF = np.zeros((2, 2, 2, S, S, S // 2 + 1), dtype=np.complex128)
    for a1 in range(2):
        s1 = slice(0, m) if a1 == 0 else slice(1, m + 1)
        for a2 in range(2):
            s2 = slice(0, m) if a2 == 0 else slice(1, m + 1)
            for a3 in range(2):
                s3 = slice(0, m) if a3 == 0 else slice(1, m + 1)
                U[a1][a2][a3] = u[s1, s2, s3]
                UF[a1, a2, a3] = np.fft.rfftn(U[a1][a2][a3], s=(S, S, S), axes=(0, 1, 2))

    k_full = np.fft.fftfreq(S) * S
    k_half = np.arange(S // 2 + 1)
    ph0 = np.exp(2j * np.pi * k_full / S)
    ph1 = np.exp(2j * np.pi * k_full / S)
    ph2 = np.exp(2j * np.pi * k_half / S)

    G0 = [M0_INT[r][:, :, None] + M1_INT[r][:, :, None] * ph0[None, None, :] for r in range(4)]
    G1 = [M0_INT[r][:, :, None] + M1_INT[r][:, :, None] * ph1[None, None, :] for r in range(4)]
    G2 = [M0_INT[r][:, :, None] + M1_INT[r][:, :, None] * ph2[None, None, :] for r in range(4)]

    min_bern = np.full((m, m, m), 1e9, dtype=np.float64)
    scale_div = (18.0 ** 3) * (m ** 3)

    for r1 in range(4):
        T1 = np.einsum("abx,acdxyz->bcdxyz", G0[r1], UF)
        for r2 in range(4):
            T2 = np.einsum("aby,cadxyz->cbdxyz", G1[r2], T1)
            for r3 in range(4):
                T3 = np.einsum("abz,cdaxyz->cdbxyz", G2[r3], T2)
                Spec = np.sum(T3 * np.conj(UF), axis=(0, 1, 2))
                B_rrr = np.fft.irfftn(Spec, s=(S, S, S), axes=(0, 1, 2))[:m, :m, :m] / scale_div
                F_rrr = np.zeros((m, m, m), dtype=np.float64)
                for a1 in range(2):
                    w1 = ELEV[a1, r1]
                    if w1 == 0.0: continue
                    for a2 in range(2):
                        w2 = w1 * ELEV[a2, r2]
                        if w2 == 0.0: continue
                        for a3 in range(2):
                            w3 = w2 * ELEV[a3, r3]
                            if w3 == 0.0: continue
                            F_rrr += w3 * U[a1][a2][a3]
                min_bern = np.minimum(min_bern, c * F_rrr + B_rrr)

    w1d = np.ones(m + 1); w1d[0] = w1d[-1] = 0.5
    W3 = np.einsum("i,j,k->ijk", w1d, w1d, w1d)
    total_mass = 4.0 * c + float(np.sum(u * W3)) / (m ** 3)
    fl = float(np.min(min_bern))
    return total_mass / np.sqrt(fl), fl, min_bern


def generate_3d_tricubic_cert(m: int, c_num: int, c_den: int, scale: int, fname: str):
    t0 = time.time()
    c = c_num / c_den
    u = np.full((m + 1, m + 1, m + 1), 2.5, dtype=np.float64)
    for it in range(80):
        B_node = compute_B_node_3d(u)
        B_sym = np.minimum(
            np.minimum(B_node, B_node[:, ::-1, :]),
            np.minimum(B_node[:, :, ::-1], B_node[:, ::-1, ::-1]),
        )
        u_req = np.maximum(0.0, (1.0 - B_sym) / c)
        alpha = 0.35 if it < 40 else 0.18
        u = (1.0 - alpha) * u + alpha * u_req

    best_mass, best_fl, min_bern = eval_3d_tricubic(u, c)
    best_u = u.copy()
    for it in range(18):
        def_pos = np.maximum(0.0, 1.0 - min_bern)
        push = np.zeros_like(u)
        for s1 in (slice(0, m), slice(1, m + 1)):
            for s2 in (slice(0, m), slice(1, m + 1)):
                for s3 in (slice(0, m), slice(1, m + 1)):
                    push[s1, s2, s3] = np.maximum(push[s1, s2, s3], def_pos)
        push = np.maximum(
            np.maximum(push, push[:, ::-1, :]),
            np.maximum(push[:, :, ::-1], push[:, ::-1, ::-1]),
        )
        B_node = compute_B_node_3d(u)
        B_sym = np.minimum(
            np.minimum(B_node, B_node[:, ::-1, :]),
            np.minimum(B_node[:, :, ::-1], B_node[:, ::-1, ::-1]),
        )
        u_nodal = np.maximum(0.0, (1.0 - B_sym) / c)
        u = 0.72 * u + 0.28 * np.maximum(u_nodal, u + 0.55 * push / c)
        mass, fl, min_bern = eval_3d_tricubic(u, c)
        if mass < best_mass:
            best_mass, best_fl, best_u = mass, fl, u.copy()

    # Enforce exact y, z symmetry (and y <-> z symmetry!) before rounding
    u_sym = 0.25 * (best_u + best_u[:, ::-1, :] + best_u[:, :, ::-1] + best_u[:, ::-1, ::-1])
    u_sym = 0.5 * (u_sym + np.swapaxes(u_sym, 1, 2))
    U_int = [[[max(0, int(round(float(u_sym[i, j, k]) * scale)))
               for k in range(m + 1)] for j in range(m + 1)] for i in range(m + 1)]
    # Guarantee exact symmetry
    for i in range(m + 1):
        for j in range(m + 1):
            for k in range(m + 1):
                v = U_int[i][j][k]
                U_int[i][m - j][k] = v
                U_int[i][j][m - k] = v
                U_int[i][m - j][m - k] = v

    payload = {
        "kind": "3d_tricubic_bernstein_4corner_yzsymmetric",
        "m": m,
        "scale": scale,
        "c_num": c_num,
        "c_den": c_den,
        "U_int": U_int,
    }
    path = OUT_DIR / fname
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()[:16]
    print(f"Saved {fname} (m={m}, c={c_num}/{c_den}, est c3<={best_mass:.8f}, bytes={len(raw)}, sha256={sha}, dt={time.time()-t0:.1f}s)")
    return path


if __name__ == "__main__":
    generate_3d_tricubic_cert(16, 335, 1000, 10000, "cert_3d_tricubic_m16.json")
    generate_3d_tricubic_cert(24, 335, 1000, 10000, "cert_3d_tricubic_m24.json")

"""
Generate 4D Piecewise-Multilinear + Exact Quadcubic Bernstein Witness on [0, 1]^4:
  mu_4 = (c_num / c_den) * sum_{v in {0,1}^3} delta_{(0, v)} + f(x1, x2, x3, x4) dx
with reflection symmetry in (x2, x3, x4) AND S_3 permutation symmetry among (x2, x3, x4)!

Goal: Certify c_4 < 5.47 < 5.533572 = (c_2^ub)^2 < 5.656854 = 4*sqrt(2) < c_1^4,
proving strict 4D non-tensorizability even against 2D x 2D products!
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


def compute_B_node_4d(u):
    m = u.shape[0] - 1
    S = 2 * m
    w = [0.25, 1.0 / 12.0]
    B_node = np.zeros((m + 1, m + 1, m + 1, m + 1), dtype=np.float64)
    ax0 = [u[:-1] + u[1:], u[:-1] - u[1:]]
    for e0 in range(2):
        t0 = ax0[e0]
        ax1 = [t0[:, :-1] + t0[:, 1:], t0[:, :-1] - t0[:, 1:]]
        for e1 in range(2):
            t1 = ax1[e1]
            ax2 = [t1[:, :, :-1] + t1[:, :, 1:], t1[:, :, :-1] - t1[:, :, 1:]]
            for e2 in range(2):
                t2 = ax2[e2]
                ax3 = [t2[:, :, :, :-1] + t2[:, :, :, 1:], t2[:, :, :, :-1] - t2[:, :, :, 1:]]
                for e3 in range(2):
                    F = np.fft.rfftn(ax3[e3], s=(S, S, S, S), axes=(0, 1, 2, 3))
                    ac = np.fft.irfftn(F * np.conj(F), s=(S, S, S, S), axes=(0, 1, 2, 3))[:m+1, :m+1, :m+1, :m+1] / (m ** 4)
                    ac[m, :, :, :] = 0.0; ac[:, m, :, :] = 0.0; ac[:, :, m, :] = 0.0; ac[:, :, :, m] = 0.0
                    B_node += (w[e0] * w[e1] * w[e2] * w[e3]) * ac
    return B_node


def symmetrize_4d(u):
    # Reflection symmetry in axes 1, 2, 3
    v = u.copy()
    for ax in (1, 2, 3):
        v = 0.5 * (v + np.flip(v, axis=ax))
    # S_3 permutation symmetry among axes (1, 2, 3)
    perms = [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1)]
    out = np.zeros_like(v)
    for p in perms:
        out += np.transpose(v, p)
    return out / 6.0


def eval_4d_quadcubic(u, c):
    """
    Exact 4^4 = 256 quadcubic Bernstein check using S_3 symmetry among axes (1, 2, 3)
    (so only 4 * 20 = 80 distinct (r1, r2<=r3<=r4) tuples!).
    """
    m = u.shape[0] - 1
    S = 2 * m
    # 16 corner fields UF[a0, a1, a2, a3] of shape (S, S, S, S//2 + 1)
    U = {}
    UF = np.zeros((2, 2, 2, 2, S, S, S, S // 2 + 1), dtype=np.complex128)
    for a0 in range(2):
        s0 = slice(0, m) if a0 == 0 else slice(1, m + 1)
        for a1 in range(2):
            s1 = slice(0, m) if a1 == 0 else slice(1, m + 1)
            for a2 in range(2):
                s2 = slice(0, m) if a2 == 0 else slice(1, m + 1)
                for a3 in range(2):
                    s3 = slice(0, m) if a3 == 0 else slice(1, m + 1)
                    arr = u[s0, s1, s2, s3]
                    U[(a0, a1, a2, a3)] = arr
                    UF[a0, a1, a2, a3] = np.fft.rfftn(arr, s=(S, S, S, S), axes=(0, 1, 2, 3))

    k_full = np.fft.fftfreq(S) * S
    k_half = np.arange(S // 2 + 1)
    ph_f = np.exp(2j * np.pi * k_full / S)
    ph_h = np.exp(2j * np.pi * k_half / S)

    Gf = [M0_INT[r][:, :, None] + M1_INT[r][:, :, None] * ph_f[None, None, :] for r in range(4)]
    Gh = [M0_INT[r][:, :, None] + M1_INT[r][:, :, None] * ph_h[None, None, :] for r in range(4)]

    min_bern = np.full((m, m, m, m), 1e9, dtype=np.float64)
    scale_div = (18.0 ** 4) * (m ** 4)

    for r0 in range(4):
        T0 = np.einsum("abw,acde wxyz->bcde wxyz".replace(" ", ""), Gf[r0], UF)
        for r1 in range(4):
            T1 = np.einsum("abx,cadexwyz->cbdexwyz".replace(" ", ""), Gf[r1], T0)
            # Wait: check indices of T0!
            # UF has indices (a0, a1, a2, a3, w, x, y, z).
            # T0 = einsum("abw,acdewxyz->bcdewxyz", Gf[r0], UF) -> (b0, a1, a2, a3, w, x, y, z)
            # T1 = einsum("abx,cadewxyz->cbdewxyz", Gf[r1], T0) -> (b0, b1, a2, a3, w, x, y, z)
            # Let's write cleanly with explicit non-colliding letters:
            # UF: i j k l w x y z
            # T0: p j k l w x y z  (Gf[r0]: i p w)
            # T1: p q k l w x y z  (Gf[r1]: j q x)
            # T2: p q r l w x y z  (Gf[r2]: k r y)
            # T3: p q r s w x y z  (Gh[r3]: l s z)
            break
        break

    # Clean loop with unambiguous einsum indices!
    for r0 in range(4):
        T0 = np.einsum("ipw,ijklwxyz->pjklwxyz", Gf[r0], UF)
        for r1 in range(4):
            T1 = np.einsum("jqx,pjklwxyz->pqklwxyz", Gf[r1], T0)
            for r2 in range(r1, 4):
                T2 = np.einsum("kry,pqklwxyz->pqrlwxyz", Gf[r2], T1)
                for r3 in range(r2, 4):
                    T3 = np.einsum("lsz,pqrlwxyz->pqrswxyz", Gh[r3], T2)
                    Spec = np.sum(T3 * np.conj(UF), axis=(0, 1, 2, 3))
                    B_r = np.fft.irfftn(Spec, s=(S, S, S, S), axes=(0, 1, 2, 3))[:m, :m, :m, :m] / scale_div
                    F_r = np.zeros((m, m, m, m), dtype=np.float64)
                    for a0 in range(2):
                        w0 = ELEV[a0, r0]
                        if w0 == 0.0: continue
                        for a1 in range(2):
                            w1 = w0 * ELEV[a1, r1]
                            if w1 == 0.0: continue
                            for a2 in range(2):
                                w2 = w1 * ELEV[a2, r2]
                                if w2 == 0.0: continue
                                for a3 in range(2):
                                    w3 = w2 * ELEV[a3, r3]
                                    if w3 == 0.0: continue
                                    F_r += w3 * U[(a0, a1, a2, a3)]
                    val_r = c * F_r + B_r
                    # By S_3 symmetry of U, apply all 6 permutations to min_bern?
                    # Wait: min_bern is used per-cell to push nodes, so take min over all 6 permutations of (1,2,3)!
                    for perm in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1)):
                        min_bern = np.minimum(min_bern, np.transpose(val_r, perm))

    w1d = np.ones(m + 1); w1d[0] = w1d[-1] = 0.5
    W4 = np.einsum("i,j,k,l->ijkl", w1d, w1d, w1d, w1d)
    total_mass = 8.0 * c + float(np.sum(u * W4)) / (m ** 4)
    fl = float(np.min(min_bern))
    return total_mass / np.sqrt(fl), fl, min_bern


def generate_4d_cert(m: int, c_num: int, c_den: int, scale: int, fname: str):
    t0 = time.time()
    c = c_num / c_den
    u = np.full((m + 1, m + 1, m + 1, m + 1), 3.0, dtype=np.float64)

    # Phase 1: fast nodal fixed point
    for it in range(60):
        B_node = compute_B_node_4d(u)
        B_sym = B_node.copy()
        for ax in (1, 2, 3):
            B_sym = np.minimum(B_sym, np.flip(B_sym, axis=ax))
        u_req = np.maximum(0.0, (1.0 - B_sym) / c)
        alpha = 0.35 if it < 30 else 0.18
        u = symmetrize_4d((1.0 - alpha) * u + alpha * u_req)

    best_mass, best_fl, min_bern = eval_4d_quadcubic(u, c)
    best_u = u.copy()
    print(f"  Phase 1 done (m={m}, c={c_num}/{c_den}): est c_4 <= {best_mass:.8f}, fl={best_fl:.6f}, dt={time.time()-t0:.1f}s")

    # Phase 2: polish against exact Bernstein floor
    for it in range(14):
        def_pos = np.maximum(0.0, 1.0 - min_bern)
        push = np.zeros_like(u)
        for s0 in (slice(0, m), slice(1, m + 1)):
            for s1 in (slice(0, m), slice(1, m + 1)):
                for s2 in (slice(0, m), slice(1, m + 1)):
                    for s3 in (slice(0, m), slice(1, m + 1)):
                        push[s0, s1, s2, s3] = np.maximum(push[s0, s1, s2, s3], def_pos)
        for ax in (1, 2, 3):
            push = np.maximum(push, np.flip(push, axis=ax))
        B_node = compute_B_node_4d(u)
        B_sym = B_node.copy()
        for ax in (1, 2, 3):
            B_sym = np.minimum(B_sym, np.flip(B_sym, axis=ax))
        u_nodal = np.maximum(0.0, (1.0 - B_sym) / c)
        u = symmetrize_4d(0.72 * u + 0.28 * np.maximum(u_nodal, u + 0.55 * push / c))
        mass, fl, min_bern = eval_4d_quadcubic(u, c)
        if mass < best_mass:
            best_mass, best_fl, best_u = mass, fl, u.copy()

    # Exact integer rounding preserving reflection & S_3 symmetry
    u_s = symmetrize_4d(best_u)
    U_int = np.maximum(0, np.rint(u_s * scale).astype(np.int64))
    # Guarantee exact integer S_3 and reflection symmetry
    for i in range(m + 1):
        for j in range(m + 1):
            for k in range(m + 1):
                for l in range(m + 1):
                    jj, kk, ll = sorted((min(j, m - j), min(k, m - k), min(l, m - l)))
                    U_int[i, j, k, l] = U_int[i, jj, kk, ll]

    payload = {
        "kind": "4d_quadcubic_bernstein_8corner_s3symmetric",
        "m": m,
        "scale": scale,
        "c_num": c_num,
        "c_den": c_den,
        "U_int": U_int.tolist(),
    }
    path = OUT_DIR / fname
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()[:16]
    print(f"Saved {fname} (m={m}, c={c_num}/{c_den}, est c_4 <= {best_mass:.8f}, bytes={len(raw)}, sha256={sha}, dt={time.time()-t0:.1f}s)")
    return path


if __name__ == "__main__":
    generate_4d_cert(8, 315, 1000, 10000, "cert_4d_quadcubic_m8.json")

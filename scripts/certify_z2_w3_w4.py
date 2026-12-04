# GENERATE EXACT INTEGER GRAM CERTIFICATES FOR Z_2 (= lambda(2,1)), W_3 (= lambda(3,1)), AND W_4 (SINGLE EDGE IN Q_3)!
# Uses Excess-Based Two-Tier Vertex-Count-Coupled Opposite-Face Pigeonhole Reduction on Full Q_5!
# Each PSD block Q_b is rounded to exact integer Cholesky / eigendecomposition factor R_b (rows r x dim) with denominator D_b:
#   Q_b = (R_b^T @ R_b) / D_b  (AUTOMATICALLY PSD IN EXACT INTEGER ARITHMETIC!)
# Plus exact integer uF[k] / D_u and exact rational upper bound lam_num / lam_den!
import itertools, time, json, os
from fractions import Fraction
from math import gcd, ceil
import numpy as np
import scipy.sparse as sp
import cvxpy as cp

def cube_autos(d):
    n = 1 << d
    return [tuple(sum((1 << i) for i in range(d) if (v >> p[i]) & 1) ^ m for v in range(n))
            for m in range(n) for p in itertools.permutations(range(d))]

def subcubes(d, k):
    res = []
    for cs in itertools.combinations(range(d), k):
        others = [c for c in range(d) if c not in cs]
        for fix in range(1 << (d - k)):
            base = sum((1 << others[i]) for i in range(d - k) if (fix >> i) & 1)
            res.append(tuple(base | sum((1 << cs[j]) for j in range(k) if (b >> j) & 1) for b in range(1 << k)))
    return res

def psd_to_int_gram(Q_mat, scale=10000):
    """Factor symmetric PSD matrix Q_mat into exact integer rows R (k x n) with Q_ex = (R^T R) / (scale^2)."""
    Q_sym = 0.5 * (Q_mat + Q_mat.T)
    ev, vecs = np.linalg.eigh(Q_sym)
    keep = ev > 1e-8
    if not np.any(keep):
        return [], scale * scale
    F = (vecs[:, keep] * np.sqrt(ev[keep])).T # shape (r, n)
    R = np.rint(F * scale).astype(np.int64)
    # Drop all-zero rows
    nz = np.any(R != 0, axis=1)
    R = R[nz]
    return R.tolist(), scale * scale

t0 = time.time()
autos2 = cube_autos(2); autos3 = cube_autos(3); autos4 = cube_autos(4)

q2_reps, q2_to_rep = [], [None]*16
for c in range(16):
    if q2_to_rep[c] is not None: continue
    tid = len(q2_reps); q2_reps.append(c)
    for mp in autos2:
        nc = sum((1 << mp[v]) for v in range(4) if (c >> v) & 1)
        if q2_to_rep[nc] is None: q2_to_rep[nc] = tid

q3_reps, q3_to_rep = [], [None]*256
for c in range(256):
    if q3_to_rep[c] is not None: continue
    tid = len(q3_reps); q3_reps.append(c)
    for mp in autos3:
        nc = sum((1 << mp[v]) for v in range(8) if (c >> v) & 1)
        if q3_to_rep[nc] is None:
            inv = [0]*8
            for v in range(8): inv[mp[v]] = v
            q3_to_rep[nc] = (tid, tuple(inv))
q3_stabs = [[mp for mp in autos3 if sum((1 << mp[v]) for v in range(8) if (rep >> v) & 1) == rep] for rep in q3_reps]

q4_canon = [-1]*65536; q4_reps, q4_stabs = [], []
for c in range(65536):
    if q4_canon[c] != -1: continue
    cid = len(q4_reps); q4_reps.append(c); st = []
    for mp in autos4:
        nc = 0; x = c
        while x: lsb = x & -x; nc |= 1 << mp[lsb.bit_length()-1]; x ^= lsb
        q4_canon[nc] = cid
        if nc == c: st.append(mp)
    q4_stabs.append(st)
N4 = len(q4_reps); pop_q4 = [bin(c).count("1") for c in q4_reps]

# Build 11 Q4 blocks (exact integer counts / 384)
q4_specs = [(0, 2, 0), (0, 2, 1), (1, 2, 0), (1, 2, 1), (1, 2, 3),
            (2, 3, 0), (2, 3, 1), (2, 3, 3), (2, 3, 6), (2, 3, 7), (2, 3, 15)]
q4_blocks, q4_blocks_int = [], []
for s, m, ts in [(0, 2, [0, 1]), (1, 2, [0, 1, 3]), (2, 3, [0, 1, 3, 6, 7, 15])]:
    ns, nm = 1 << s, 1 << m; nf = 1 << (nm - ns); th = []
    for v0 in range(16):
        for sc in itertools.permutations(range(4), s):
            rem = [c for c in range(4) if c not in sc]; ab = []
            for Ac in itertools.permutations(rem, m - s):
                rem2 = [c for c in rem if c not in Ac]
                for Bc in itertools.permutations(rem2, m - s):
                    cA, cB = list(sc) + list(Ac), list(sc) + list(Bc)
                    ab.append((tuple(v0 ^ sum((1 << cA[j]) for j in range(m) if (b >> j) & 1) for b in range(nm)),
                               tuple(v0 ^ sum((1 << cB[j]) for j in range(m) if (b >> j) & 1) for b in range(nm))))
            th.append((tuple(v0 ^ sum((1 << sc[j]) for j in range(s) if (b >> j) & 1) for b in range(ns)), ab))
    for t in ts:
        Ai = np.zeros((N4, nf, nf), dtype=np.int64)
        for hid, Hc in enumerate(q4_reps):
            for vs, ab in th:
                if sum((1 << j) for j, v in enumerate(vs) if (Hc >> v) & 1) != t: continue
                for vA, vB in ab:
                    fa = sum((1 << (j - ns)) for j in range(ns, nm) if (Hc >> vA[j]) & 1)
                    fb = sum((1 << (j - ns)) for j in range(ns, nm) if (Hc >> vB[j]) & 1)
                    Ai[hid, fa, fb] += 1
        q4_blocks_int.append((nf, Ai))
        q4_blocks.append((nf, Ai.astype(float) / 384.0))

# Build Q5 geometry once
q5_facets = subcubes(5, 4)
cross_facets = [([(j, v) for j, v in enumerate(vs) if v < 16], [(j, v - 16) for j, v in enumerate(vs) if v >= 16])
                for vs in q5_facets if not (all(v < 16 for v in vs) or all(v >= 16 for v in vs))]
q5_q3s = []
for cs in itertools.combinations(range(5), 3):
    rem = [c for c in range(5) if c not in cs]; c1, c2 = rem[0], rem[1]
    for b1 in (0, 1):
        for b2 in (0, 1):
            vsC = tuple(((b1<<c1)|(b2<<c2)) | sum((1<<cs[j]) for j in range(3) if (b>>j)&1) for b in range(8))
            vsA = tuple((((1-b1)<<c1)|(b2<<c2)) | sum((1<<cs[j]) for j in range(3) if (b>>j)&1) for b in range(8))
            vsB = tuple(((b1<<c1)|((1-b2)<<c2)) | sum((1<<cs[j]) for j in range(3) if (b>>j)&1) for b in range(8))
            q5_q3s.append((vsC, vsA, vsB))
def sp16(vs): return ([(j, v) for j, v in enumerate(vs) if v < 16], [(j, v - 16) for j, v in enumerate(vs) if v >= 16])
q3_splits = [(sp16(a), sp16(b), sp16(c)) for a, b, c in q5_q3s]

q2s_in_q4 = subcubes(4, 2) # 24 subcubes
q3s_in_q4 = subcubes(4, 3) # 8 subcubes

# Objective integer numerators & denominators:
# Z_2: count of Q2 subcubes with popcount == 1 (out of 24)
# W_3: count of Q3 subcubes with tid == 1 (popcount == 1, out of 8)
# W_4: count of Q3 subcubes with tid == 2 (single edge 0x03, out of 8)
targets = [
    ("Z_2", "cert_z2_q5.json",
     [sum(1 for sc in q2s_in_q4 if sum((Hc >> v) & 1 for v in sc) == 1) for Hc in q4_reps], 24, 52, 92, 12000),
    ("W_3", "cert_w3_q5.json",
     [sum(1 for sc in q3s_in_q4 if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if (Hc >> v) & 1)][0] == 1) for Hc in q4_reps], 8, 45, 85, 12000),
    ("W_4", "cert_w4_q5.json",
     [sum(1 for sc in q3s_in_q4 if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if (Hc >> v) & 1)][0] == 2) for Hc in q4_reps], 8, 45, 85, 12000),
]

os.makedirs("certs", exist_ok=True)

for name, fname, obj_int, obj_den, K_f, K_e, gram_scale in targets:
    ts = time.time()
    print(f"\n============================================================", flush=True)
    print(f"CERTIFYING {name} (K_f={K_f}, K_e={K_e}, scale={gram_scale})...", flush=True)
    obj_fl = [x / float(obj_den) for x in obj_int]

    # Step 1: Q4 SDP to rank top Q4 classes
    lam4 = cp.Variable()
    Qs4_0 = [cp.Variable((nf, nf), PSD=True) for nf, _ in q4_blocks]
    tot4 = np.array(obj_fl, dtype=float)
    for (nf, A), Q in zip(q4_blocks, Qs4_0): tot4 = tot4 + A.reshape(N4, nf*nf) @ cp.vec(Q, order='C')
    cp.Problem(cp.Minimize(lam4), [tot4 <= lam4]).solve(solver=cp.CLARABEL)
    b4_val = tot4.value
    order4 = list(np.argsort(-b4_val))
    S_flag = sorted(int(x) for x in order4[:K_f])
    S_enum = sorted(int(x) for x in order4[:K_e])
    sf_set, se_set = set(S_flag), set(S_enum)
    S_mid = [i for i in S_enum if i not in sf_set]
    Out = [i for i in range(N4) if i not in se_set]
    print(f"  Q4 baseline = {float(lam4.value):.8f}", flush=True)

    # Step 2: Active Q3->Q4 blocks
    active_q3 = []
    for tid, rep in enumerate(q3_reps):
        wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
        if len(wt) < 2: continue
        active_q3.append((tid, rep, wt, {w: i for i, w in enumerate(wt)}))
    blk_by_tid = {tid: bi for bi, (tid, _, _, _) in enumerate(active_q3)}
    b3_dims = [len(wt) for _, _, wt, _ in active_q3]
    b3_offs = np.cumsum([0] + [d*d for d in b3_dims]); tot_q3_vars = int(b3_offs[-1])

    # Enumerate Case-1 Stab(c0)-orbit reps
    se_masks = [m for m in range(65536) if q4_canon[m] in se_set]
    reps_c1 = []
    for c0_id in S_enum:
        c0 = q4_reps[c0_id]; st = q4_stabs[c0_id]; seen1 = set()
        for c1 in se_masks:
            if q4_canon[c1] < c0_id or c1 in seen1: continue
            reps_c1.append((c0_id, q4_canon[c1], c0, c1))
            for mp in st:
                nc = 0; x = c1
                while x: lsb = x & -x; nc |= 1 << mp[lsb.bit_length()-1]; x ^= lsb
                seen1.add(nc)
    n_c1 = len(reps_c1); se_idx = {m: i for i, m in enumerate(se_masks)}
    cf_lo = [[sum((1 << j) for j, v in lo if (m >> v) & 1) for m in se_masks] for lo, _ in cross_facets]
    cf_hi = [[sum((1 << j) for j, v in hi if (m >> v) & 1) for m in se_masks] for _, hi in cross_facets]
    q3_lo_C = [[sum((1 << j) for j, v in spC[0] if (m >> v) & 1) for m in se_masks] for spC, _, _ in q3_splits]
    q3_hi_C = [[sum((1 << j) for j, v in spC[1] if (m >> v) & 1) for m in se_masks] for spC, _, _ in q3_splits]
    q3_lo_A = [[sum((1 << j) for j, v in spA[0] if (m >> v) & 1) for m in se_masks] for _, spA, _ in q3_splits]
    q3_hi_A = [[sum((1 << j) for j, v in spA[1] if (m >> v) & 1) for m in se_masks] for _, spA, _ in q3_splits]
    q3_lo_B = [[sum((1 << j) for j, v in spB[0] if (m >> v) & 1) for m in se_masks] for _, _, spB in q3_splits]
    q3_hi_B = [[sum((1 << j) for j, v in spB[1] if (m >> v) & 1) for m in se_masks] for _, _, spB in q3_splits]
    m3_tbl = [None]*256
    for mC in range(256):
        tid, inv = q3_to_rep[mC]; bi = blk_by_tid.get(tid)
        if bi is None: continue
        w2i = active_q3[bi][3]; comp = [-1]*256
        for raw_w in range(256):
            nw = 0; x = raw_w
            while x: lsb = x & -x; nw |= 1 << inv[lsb.bit_length()-1]; x ^= lsb
            if nw in w2i: comp[raw_w] = w2i[nw]
        m3_tbl[mC] = (bi, comp)
    blk_stab_acts, blk_wing_cid = [], []
    for bi, (tid, rep, wt, w2i) in enumerate(active_q3):
        st = q3_stabs[tid]
        blk_stab_acts.append([[w2i[sum((1 << mp[v]) for v in range(8) if (w >> v) & 1)] for w in wt] for mp in st])
        blk_wing_cid.append([S_flag.index(q4_canon[rep | (w << 8)]) for w in wt])
    c1_f = np.zeros((n_c1, 10), dtype=np.int16); c1_q3 = []
    for ri, (c0_id, c1_id, c0, c1) in enumerate(reps_c1):
        i0, i1 = se_idx[c0], se_idx[c1]
        c1_f[ri, 0] = c0_id; c1_f[ri, 1] = c1_id
        for fi in range(8): c1_f[ri, fi + 2] = q4_canon[cf_lo[fi][i0] | cf_hi[fi][i1]]
        ql = []
        for qi in range(40):
            ent = m3_tbl[q3_lo_C[qi][i0] | q3_hi_C[qi][i1]]
            if ent is None: continue
            bi, comp = ent
            ia = comp[q3_lo_A[qi][i0] | q3_hi_A[qi][i1]]
            if ia < 0: continue
            ib = comp[q3_lo_B[qi][i0] | q3_hi_B[qi][i1]]
            if ib < 0: continue
            ql.append((bi, ia, ib))
        c1_q3.append(ql)
    print(f"  Case-1 reps = {n_c1}, active Q3 blocks = {len(active_q3)} (max dim {max(b3_dims)})", flush=True)

    out_by_p = {p: [i for i in Out if pop_q4[i] == p] for p in range(17)}
    mid_by_p = {p: [i for i in S_mid if pop_q4[i] == p] for p in range(17)}
    sf_by_p = {p: [idx for idx, cid in enumerate(S_flag) if pop_q4[cid] == p] for p in range(17)}
    out_ps = sorted(p for p, v in out_by_p.items() if v)
    mid_ps = sorted(p for p, v in mid_by_p.items() if v)
    sf_ps = sorted(p for p, v in sf_by_p.items() if v)

    # Step 3: Cutting-plane SDP
    scores = b4_val[c1_f].mean(axis=1)
    active_c1 = list(np.argsort(-scores)[:900])
    active_set = set(active_c1)
    for it in range(14):
        lam = cp.Variable()
        Qs4 = [cp.Variable((nf, nf), PSD=True) for nf, _ in q4_blocks]
        Qs3 = [cp.Variable((d, d), PSD=True) for d in b3_dims]
        uF = cp.Variable(K_f, nonneg=True)
        B4 = np.array(obj_fl, dtype=float)
        for (nf, A), Q in zip(q4_blocks, Qs4): B4 = B4 + A.reshape(N4, nf*nf) @ cp.vec(Q, order='C')
        cons = []
        for bi, Q in enumerate(Qs3):
            nf = b3_dims[bi]; wc = blk_wing_cid[bi]; iu, ju = np.triu_indices(nf)
            cons.append(2.0 * Q[iu, ju] <= uF[[wc[a] for a in iu]] + uF[[wc[b] for b in ju]])
        M_out_v = {p: cp.Variable() for p in out_ps}
        for p in out_ps: cons.append(B4[out_by_p[p]] <= M_out_v[p])
        M_mid_v = {p: cp.Variable() for p in mid_ps}
        for p in mid_ps: cons.append(B4[mid_by_p[p]] <= M_mid_v[p])
        M_flag_v = {(mf, p): cp.Variable() for mf in range(1, 6) for p in sf_ps}
        for mf in range(1, 6):
            for p in sf_ps:
                idxs = sf_by_p[p]; cids = [S_flag[k] for k in idxs]
                cons.append(B4[cids] + ((mf - 1) / 8.0) * uF[idxs] <= M_flag_v[(mf, p)])
        P_oo_v, P_mid_v, P_flag_v = {}, {}, {}
        for V in range(33):
            oo_pairs = [(p1, V - p1) for p1 in out_ps if (V - p1) in M_out_v]
            if oo_pairs:
                P_oo_v[V] = cp.Variable()
                for p1, p2 in oo_pairs: cons.append(M_out_v[p1] + M_out_v[p2] <= P_oo_v[V])
            mid_pairs = [(p1, V - p1) for p1 in mid_ps if (V - p1) in M_out_v]
            if mid_pairs:
                P_mid_v[V] = cp.Variable()
                for p1, p2 in mid_pairs: cons.append(M_mid_v[p1] + M_out_v[p2] <= P_mid_v[V])
            for mf in range(1, 6):
                fl_pairs = [(p1, V - p1) for p1 in sf_ps if (V - p1) in M_out_v]
                if fl_pairs:
                    P_flag_v[(V, mf)] = cp.Variable()
                    for p1, p2 in fl_pairs: cons.append(M_flag_v[(mf, p1)] + M_out_v[p2] <= P_flag_v[(V, mf)])
            for mf in range(6):
                for me in range(6 - mf):
                    mo = 5 - mf - me
                    if mo > 0 and V not in P_oo_v: continue
                    if me > 0 and V not in P_mid_v: continue
                    if mf > 0 and (V, mf) not in P_flag_v: continue
                    rhs = 0
                    if mo > 0: rhs = rhs + mo * P_oo_v[V]
                    if me > 0: rhs = rhs + me * P_mid_v[V]
                    if mf > 0: rhs = rhs + mf * P_flag_v[(V, mf)]
                    cons.append(rhs <= 10.0 * lam)
        n_act = len(active_c1)
        rows_b4, cols_b4, vals_b4 = [], [], []
        rows_q3, cols_q3, vals_q3 = [], [], []
        for idx_r, ri in enumerate(active_c1):
            for cid in c1_f[ri]: rows_b4.append(idx_r); cols_b4.append(int(cid)); vals_b4.append(0.1)
            for bi, ia, ib in c1_q3[ri]:
                acts = blk_stab_acts[bi]; w = 1.0 / (40.0 * len(acts)); d = b3_dims[bi]; off = int(b3_offs[bi])
                for act_p in acts:
                    rows_q3.append(idx_r); cols_q3.append(off + act_p[ia]*d + act_p[ib]); vals_q3.append(w)
        expr_c1 = sp.csc_matrix((vals_b4, (rows_b4, cols_b4)), shape=(n_act, N4)) @ B4
        if tot_q3_vars > 0 and rows_q3:
            expr_c1 = expr_c1 + sp.csc_matrix((vals_q3, (rows_q3, cols_q3)), shape=(n_act, tot_q3_vars)) @ cp.hstack([cp.vec(Q, order='C') for Q in Qs3])
        cons.append(expr_c1 <= lam)
        prob = cp.Problem(cp.Minimize(lam), cons)
        prob.solve(solver=cp.CLARABEL)
        lv = float(lam.value)
        b4_cur = B4.value
        Q3_cur = [np.mean([Q.value[np.ix_(a, a)] for a in blk_stab_acts[bi]], axis=0) for bi, Q in enumerate(Qs3)]
        sc = b4_cur[c1_f].sum(axis=1) / 10.0
        for ri, q3l in enumerate(c1_q3):
            if q3l:
                s3 = 0.0
                for bi, ia, ib in q3l: s3 += Q3_cur[bi][ia, ib]
                sc[ri] += s3 / 40.0
        viol = [int(i) for i in np.where(sc > lv + 2e-6)[0] if int(i) not in active_set]
        print(f"    it={it:2d}: lam={lv:.8f} max_sc={sc.max():.8f} viol={len(viol)} n_act={n_act}", flush=True)
        if not viol and sc.max() <= lv + 2e-6:
            break
        viol.sort(key=lambda i: -sc[i])
        for i in viol[:300]: active_c1.append(i); active_set.add(i)

    # Step 4: EXACT INTEGER GRAM ROUNDING & FULL ZERO-FLOAT VERIFICATION!
    D_g = gram_scale * gram_scale
    R4_list = []
    B4_ex = [Fraction(obj_int[hid], obj_den) for hid in range(N4)]
    for bi, Q in enumerate(Qs4):
        R, _ = psd_to_int_gram(Q.value, gram_scale)
        R4_list.append(R)
        if not R: continue
        R_np = np.array(R, dtype=np.int64)
        G_int = R_np.T @ R_np # exact integer Gram matrix (nf x nf)!
        nf, Ai = q4_blocks_int[bi]
        # Exact integer dot product with Ai[hid]
        dots = np.tensordot(Ai, G_int, axes=([1, 2], [0, 1]))
        for hid in range(N4):
            if dots[hid]: B4_ex[hid] += Fraction(int(dots[hid]), 384 * D_g)

    R3_list = []
    Q3bar_ex = []
    for bi, Q in enumerate(Qs3):
        nf = b3_dims[bi]
        R, _ = psd_to_int_gram(Q.value, gram_scale)
        R3_list.append(R)
        if not R:
            Q3bar_ex.append([[Fraction(0)] * nf for _ in range(nf)]); continue
        R_np = np.array(R, dtype=np.int64)
        G_int = R_np.T @ R_np # exact integer Gram (nf x nf)
        acts = blk_stab_acts[bi]; nst = len(acts)
        # Exact integer sum over Stab(tau_t)!
        G_sum = np.zeros((nf, nf), dtype=np.int64)
        for a in acts: G_sum += G_int[np.ix_(a, a)]
        Q3bar_ex.append([[Fraction(int(G_sum[i, j]), nst * D_g) for j in range(nf)] for i in range(nf)])

    # Exact uF[k] with denominator D_u = 1000000
    D_u = 1000000
    uF_int = [max(0, int(ceil(float(uF.value[k]) * D_u))) for k in range(K_f)]
    # Enforce 2 * Q3bar[bi][i,j] <= (uF_int[wc[i]] + uF_int[wc[j]]) / D_u EXACTLY!
    for bi, Qb in enumerate(Q3bar_ex):
        nf = b3_dims[bi]; wc = blk_wing_cid[bi]
        for i in range(nf):
            for j in range(i, nf):
                lhs = 2 * Qb[i][j] * D_u
                cur = uF_int[wc[i]] + uF_int[wc[j]]
                if lhs > cur:
                    diff = int(ceil(float(lhs - cur)))
                    # Double-check exact Fraction!
                    while Fraction(cur + diff) < lhs: diff += 1
                    uF_int[wc[i]] += (diff + 1) // 2
                    uF_int[wc[j]] += (diff + 1) // 2
    uF_ex = [Fraction(u, D_u) for u in uF_int]

    # Exact Case-2 max!
    M_out_ex = {p: max(B4_ex[i] for i in out_by_p[p]) for p in out_ps}
    M_mid_ex = {p: max(B4_ex[i] for i in mid_by_p[p]) for p in mid_ps}
    M_flag_ex = {(mf, p): max(B4_ex[S_flag[k]] + Fraction(mf - 1, 8) * uF_ex[k] for k in sf_by_p[p]) for mf in range(1, 6) for p in sf_ps}
    max_case2 = Fraction(-100)
    for V in range(33):
        P_oo = max((M_out_ex[p1] + M_out_ex[V - p1] for p1 in out_ps if (V - p1) in M_out_ex), default=None)
        P_mid = max((M_mid_ex[p1] + M_out_ex[V - p1] for p1 in mid_ps if (V - p1) in M_out_ex), default=None)
        P_fl = {mf: max((M_flag_ex[(mf, p1)] + M_out_ex[V - p1] for p1 in sf_ps if (V - p1) in M_out_ex), default=None) for mf in range(1, 6)}
        for mf in range(6):
            for me in range(6 - mf):
                mo = 5 - mf - me
                if mo > 0 and P_oo is None: continue
                if me > 0 and P_mid is None: continue
                if mf > 0 and P_fl[mf] is None: continue
                val = (mo * P_oo if mo else 0) + (me * P_mid if me else 0) + (mf * P_fl[mf] if mf else 0)
                if val / 10 > max_case2: max_case2 = val / 10

    # Exact Case-1 max (using exact common integer denominator = 48 * 384 * D_g * 40? Actually just 1920 * D_g!)
    # Check: B4_ex denom divides lcm(24, 384*D_g) = 384*D_g. Q3bar_ex denom divides 48*D_g.
    # So 40 * (384 * D_g) = 15360 * D_g clears ALL denominators of Psi(G_5) = (1/10) sum B4 + (1/40) sum Q3bar!!
    L_c = 15360 * D_g
    B4_i = [int(x * (L_c // 10)) for x in B4_ex]
    Q3_i = [[[int(x * (L_c // 40)) for x in row] for row in Qb] for Qb in Q3bar_ex]
    max_c1_i = -10**30
    for ri in range(n_c1):
        sv = sum(B4_i[int(cid)] for cid in c1_f[ri])
        for bi, ia, ib in c1_q3[ri]: sv += Q3_i[bi][ia][ib]
        if sv > max_c1_i: max_c1_i = sv
    max_c1 = Fraction(max_c1_i, L_c)
    exact_bound = max(max_c1, max_case2)
    # Also compute clean decimal ceiling with denominator 100,000,000 (10^8)
    D_clean = 100000000
    clean_num = int(ceil(float(exact_bound * D_clean)))
    while Fraction(clean_num, D_clean) < exact_bound: clean_num += 1
    g = gcd(clean_num, D_clean)
    print(f"*** CERTIFIED {name}: exact_c1={float(max_c1):.10f}, exact_c2={float(max_case2):.10f} ***")
    print(f"*** EXACT HEADLINE BOUND {name} <= {clean_num//g}/{D_clean//g} = {clean_num/D_clean:.10f} (elapsed {time.time()-ts:.1f}s) ***", flush=True)

    cert = {
        "target": name,
        "bound_num": clean_num // g,
        "bound_den": D_clean // g,
        "exact_max_c1": f"{max_c1.numerator}/{max_c1.denominator}",
        "exact_max_c2": f"{max_case2.numerator}/{max_case2.denominator}",
        "gram_scale": gram_scale,
        "gram_den": D_g,
        "uF_den": D_u,
        "S_flag": S_flag,
        "S_enum": S_enum,
        "q4_specs": [[int(a), int(b), int(c)] for a, b, c in q4_specs],
        "R4": R4_list,
        "q3_tids": [int(tid) for tid, _, _, _ in active_q3],
        "R3": R3_list,
        "uF_int": uF_int,
    }
    path = os.path.join("certs", fname)
    with open(path, "w") as f:
        json.dump(cert, f, separators=(',', ':'))
    print(f"  SAVED {path} ({os.path.getsize(path)/1024:.1f} KB)!", flush=True)

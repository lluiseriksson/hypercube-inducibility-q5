# INSTANT (2-SECOND) EXACT RATIONAL LDL^T ROUNDING FROM certs/w5_interior_sol.pkl!
import pickle, json, os, time
from fractions import Fraction
from math import lcm
import numpy as np
from scipy.linalg import qr

t0 = time.time()
d = pickle.load(open('certs/w5_interior_sol.pkl', 'rb'))
tv = d['tv']; Qt4_vals = d['Qt4_vals']; Qt3_vals = d['Qt3_vals']; uF_val = d['uF_val']
q4_P = d['q4_P']; q3_P = d['q3_P']; S_flag = d['S_flag']; S_enum = d['S_enum']
ext_q4_set = d['ext_q4_set']; ext_c1_indices = d['ext_c1_indices']
active_q3 = d['active_q3']; c1_f = d['c1_f']; c1_q3 = d['c1_q3']; sc = d['sc']
obj_w5_int = d['obj_w5_int']; q4_blocks_int = d['q4_blocks_int']
blk_stab_acts = d['blk_stab_acts']; blk_wing_cid = d['blk_wing_cid']; pop_q4 = d['pop_q4']
q4_specs = d['q4_specs']
N4 = len(obj_w5_int); n_c1 = len(c1_q3); Kf = len(S_flag)
b3_dims = [len(wt) for _, _, wt in active_q3]

print(f"Loaded interior solution: t_margin = {tv:+.6e}", flush=True)
print("Max denominator in q4_P:", max(x.denominator for P in q4_P for row in P for x in row))
print("Max denominator in q3_P:", max(x.denominator for P in q3_P for row in P for x in row))
print("Max |entry| in q4_P:", max(abs(float(x)) for P in q4_P for row in P for x in row))
print("Max |entry| in q3_P:", max(abs(float(x)) for P in q3_P for row in P for x in row))

# Build exact C_rows on all 66 extremal reps!
var_info = []
for bi, P in enumerate(q4_P):
    dim = len(P)
    for i in range(dim):
        for j in range(i, dim): var_info.append(('q4', bi, i, j))
for bi, P in enumerate(q3_P):
    dim = len(P)
    for i in range(dim):
        for j in range(i, dim): var_info.append(('q3', bi, i, j))
n_vars = len(var_info)

PA_q4 = {}
for bi, P in enumerate(q4_P):
    dim = len(P)
    if dim == 0: continue
    nf, Ai = q4_blocks_int[bi]
    for hid in ext_q4_set:
        A_h = Ai[hid]
        tmp = [[sum((P[r][k] * int(A_h[k, c]) for k in range(nf) if P[r][k] != 0 and A_h[k, c] != 0), Fraction(0)) for c in range(nf)] for r in range(dim)]
        M = [[sum((tmp[r][k] * P[c][k] for k in range(nf) if tmp[r][k] != 0 and P[c][k] != 0), Fraction(0)) * Fraction(1, 384) for c in range(dim)] for r in range(dim)]
        PA_q4[(bi, hid)] = M

C_rows, rhs_list = [], []
for ri in ext_c1_indices:
    row = [Fraction(0)] * n_vars
    obj_r = sum((Fraction(obj_w5_int[int(cid)], 8) for cid in c1_f[ri]), Fraction(0)) * Fraction(1, 10)
    rhs_list.append(Fraction(1, 3) - obj_r)
    f_cnt = {}
    for cid in c1_f[ri]: cid = int(cid); f_cnt[cid] = f_cnt.get(cid, 0) + 1
    q3_cnt = {}
    for bi, ia, ib in c1_q3[ri]:
        acts = blk_stab_acts[bi]; w = Fraction(1, 40 * len(acts))
        for act_p in acts:
            key = (bi, act_p[ia], act_p[ib])
            q3_cnt[key] = q3_cnt.get(key, Fraction(0)) + w
    for vi, (kind, bi, i, j) in enumerate(var_info):
        if kind == 'q4':
            val = Fraction(0)
            for cid, cnt in f_cnt.items():
                M = PA_q4[(bi, cid)]
                val += cnt * (M[i][i] if i == j else M[i][j] + M[j][i])
            row[vi] = val * Fraction(1, 10)
        else:
            P = q3_P[bi]; val = Fraction(0)
            for (b2, a, b), w in q3_cnt.items():
                if b2 != bi: continue
                val += w * (P[i][a] * P[i][b] if i == j else P[i][a] * P[j][b] + P[j][a] * P[i][b])
            row[vi] = val
    C_rows.append(row)

C_np = np.array([[float(x) for x in row] for row in C_rows], dtype=float)
_, s_svd, _ = np.linalg.svd(C_np)
print("ALL 66 singular values of C_np:", [f"{x:.2e}" for x in s_svd])

# Check exact C_np @ x_float vs rhs!
x_fl = np.array([Qt4_vals[bi][i, j] if kind == 'q4' else Qt3_vals[bi][i, j] for kind, bi, i, j in var_info])
rhs_fl = np.array([float(x) for x in rhs_list])
print(f"Max float residual |C_np @ x_fl - rhs_fl| = {np.max(np.abs(C_np @ x_fl - rhs_fl)):.3e}")

# NOW SOLVE USING EXACT RREF WITH PARTIAL PIVOTING ON MAGNITUDE (OR EXACT MINIMUM-NORM L2 PROJECTION!)
# Even better: pick D_r = 10^6, compute res = rhs - C x_init, and solve C @ dx = res using
# LARGEST-MAGNITUDE PIVOT SELECTION AT EVERY STEP OF EXACT RREF (not static QR pivot order!!)!
# Wait: why did static col_piv give 1e32?! Because col_piv only ranked the FIRST 27 independent columns — columns 27..61 were arbitrary near-dependent columns!!
# Wait — let's FIRST see why s_svd had 27 vs 62!
# Compute exact RREF with dynamic largest-|entry| pivoting across all columns!
D_r = 10000
x_init = [Fraction(int(round(val * D_r)), D_r) for val in x_fl]
res = [rhs_list[r] - sum(C_rows[r][j] * x_init[j] for j in range(n_vars) if C_rows[r][j] != 0) for r in range(len(ext_c1_indices))]
print(f"Max initial residual |res| = {max(abs(float(x)) for x in res):.3e}")

# Exact RREF on C_rows with COMPLETE pivoting (max |M[i][c]| over all remaining rows & cols)!
M = [list(C_rows[r]) + [res[r]] for r in range(len(ext_c1_indices))]
m_eq = len(M)
piv_cols = []
for rr in range(m_eq):
    # Find largest |entry| in M[rr:, :n_vars]
    best_val = 0.0; best_rc = None
    for i in range(rr, m_eq):
        row_i = M[i]
        for c in range(n_vars):
            v = row_i[c]
            if v != 0:
                av = abs(float(v))
                if av > best_val: best_val = av; best_rc = (i, c)
    if best_rc is None:
        print(f"Exact rank = {rr} (all remaining rows are IDENTICALLY ZERO in exact Fraction arithmetic!)")
        break
    pi, pc = best_rc
    if rr >= 24:
        print(f"  pivot {rr}: row={pi}, col={pc} ({var_info[pc]}), |piv|={best_val:.3e}")
    M[rr], M[pi] = M[pi], M[rr]
    inv = Fraction(1) / M[rr][pc]
    M[rr] = [x * inv for x in M[rr]]
    for i in range(m_eq):
        if i != rr and M[i][pc] != 0:
            f = M[i][pc]
            M[i] = [M[i][j] - f * M[rr][j] for j in range(n_vars + 1)]
    piv_cols.append(pc)
else:
    print(f"Exact rank = {m_eq}")

incons = [i for i in range(len(piv_cols), m_eq) if M[i][n_vars] != 0]
print(f"Inconsistent rows: {len(incons)}")
if len(incons) == 0:
    dxs = [M[i][n_vars] for i in range(len(piv_cols))]
    print(f"MAX |dx| WITH COMPLETE PIVOTING = {max(abs(float(x)) for x in dxs):.3e} (vs t_margin = {tv:.3e})!!")
    # Verify exact LDL^T + Case-1 + Case-2!
    def exact_ldlt(Mat):
        n = len(Mat)
        L = [[Fraction(0)] * n for _ in range(n)]
        D = [Fraction(0)] * n
        for j in range(n):
            s = Mat[j][j] - sum(L[j][k] * L[j][k] * D[k] for k in range(j))
            if s <= 0: return None, j, s
            D[j] = s; L[j][j] = Fraction(1)
            for i in range(j + 1, n):
                L[i][j] = (Mat[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))) / D[j]
        return L, D, None

    x_exact = list(x_init)
    for row_i, pc in enumerate(piv_cols):
        x_exact[pc] += M[row_i][n_vars]
    Qt4_ex = [[[Fraction(0)] * len(P) for _ in range(len(P))] if P else None for P in q4_P]
    Qt3_ex = [[[Fraction(0)] * len(P) for _ in range(len(P))] if P else None for P in q3_P]
    for vi, (kind, bi, i, j) in enumerate(var_info):
        val = x_exact[vi]
        if kind == 'q4': Qt4_ex[bi][i][j] = val; Qt4_ex[bi][j][i] = val
        else: Qt3_ex[bi][i][j] = val; Qt3_ex[bi][j][i] = val

    for bi, Mat in enumerate(Qt4_ex):
        if Mat is None: continue
        L, D, err = exact_ldlt(Mat)
        assert L is not None, f"Qt4[{bi}] failed LDL^T at {D}: {err}"
    for bi, Mat in enumerate(Qt3_ex):
        if Mat is None: continue
        L, D, err = exact_ldlt(Mat)
        assert L is not None, f"Qt3[{bi}] failed LDL^T at {D}: {err}"
    print("PASS 1: ALL 27/27 BLOCKS 100% STRICTLY POSITIVE DEFINITE (EXACT RATIONAL LDL^T, D > 0)!!", flush=True)

    B4_ex = [Fraction(obj_w5_int[hid], 8) for hid in range(N4)]
    for bi, Mat in enumerate(Qt4_ex):
        if Mat is None: continue
        P = q4_P[bi]; dim = len(P); nf, Ai = q4_blocks_int[bi]
        MP = [[sum(Mat[r][c] * P[c][j] for c in range(dim)) for j in range(nf)] for r in range(dim)]
        Q = [[sum(P[r][i] * MP[r][j] for r in range(dim)) for j in range(nf)] for i in range(nf)]
        for hid in range(N4):
            A_h = Ai[hid]; s_val = Fraction(0)
            for i in range(nf):
                for j in range(nf):
                    if A_h[i, j]: s_val += int(A_h[i, j]) * Q[i][j]
            B4_ex[hid] += s_val / 384
    Q3bar_ex = []
    for bi, Mat in enumerate(Qt3_ex):
        nf = b3_dims[bi]
        if Mat is None: Q3bar_ex.append([[Fraction(0)] * nf for _ in range(nf)]); continue
        P = q3_P[bi]; dim = len(P)
        MP = [[sum(Mat[r][c] * P[c][j] for c in range(dim)) for j in range(nf)] for r in range(dim)]
        Q = [[sum(P[r][i] * MP[r][j] for r in range(dim)) for j in range(nf)] for i in range(nf)]
        acts = blk_stab_acts[bi]; nst = len(acts)
        Q3bar_ex.append([[sum(Q[a[i]][a[j]] for a in acts) / nst for j in range(nf)] for i in range(nf)])

    sf_set, se_set = set(S_flag), set(S_enum)
    S_mid = [i for i in S_enum if i not in sf_set]; Out = [i for i in range(N4) if i not in se_set]
    out_by_p = {p: [i for i in Out if pop_q4[i] == p] for p in range(17)}
    mid_by_p = {p: [i for i in S_mid if pop_q4[i] == p] for p in range(17)}
    sf_by_p = {p: [idx for idx, cid in enumerate(S_flag) if pop_q4[cid] == p] for p in range(17)}
    out_ps = sorted(p for p, v in out_by_p.items() if v)
    mid_ps = sorted(p for p, v in mid_by_p.items() if v)
    sf_ps = sorted(p for p, v in sf_by_p.items() if v)

    uF_ex = [Fraction(int(np.ceil((float(uF_val[k]) + 5e-6) * 1000000)), 1000000) for k in range(Kf)]
    for bi, Qb in enumerate(Q3bar_ex):
        nf = b3_dims[bi]; wc = blk_wing_cid[bi]
        for i in range(nf):
            for j in range(i, nf):
                need = 2 * Qb[i][j] - uF_ex[wc[i]] - uF_ex[wc[j]]
                if need > 0:
                    half = need / 2; uF_ex[wc[i]] += half; uF_ex[wc[j]] += half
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
    assert max_case2 < Fraction(1, 3), f"Case-2 failed: {float(max_case2)}"
    print(f"PASS 2: ALL CASE-2 CONFIGS < 1/3 STRICTLY! max = {float(max_case2):.10f} (gap = {float(Fraction(1,3)-max_case2):+.4e})!", flush=True)

    L_c = 1
    for x in B4_ex: L_c = lcm(L_c, x.denominator)
    for Qb in Q3bar_ex:
        for row in Qb:
            for x in row: L_c = lcm(L_c, x.denominator)
    B4_int = [int(x * L_c) * 12 for x in B4_ex]
    Q3_int = [[[int(x * L_c) * 3 for x in row] for row in Qb] for Qb in Q3bar_ex]
    TARGET = 40 * L_c
    ext_set = set(ext_c1_indices)
    n_eq_ext, n_bad_ext, n_bad_nonext = 0, 0, 0
    max_nonext_int = -10**200
    for ri in range(n_c1):
        s_val = sum(B4_int[int(cid)] for cid in c1_f[ri])
        for bi, ia, ib in c1_q3[ri]: s_val += Q3_int[bi][ia][ib]
        if ri in ext_set:
            if s_val == TARGET: n_eq_ext += 1
            else: n_bad_ext += 1
        else:
            if s_val > max_nonext_int: max_nonext_int = s_val
            if s_val >= TARGET: n_bad_nonext += 1
    assert n_eq_ext == 66 and n_bad_ext == 0 and n_bad_nonext == 0
    print(f"======================================================================")
    print(f"*** HISTORIC 100% EXACT ZERO-EPSILON PROOF OF lambda(W_5, 3) = 1/3!! ***")
    print(f"  All 66/66 extremal super-twisted Case-1 reps == 1/3 EXACTLY!")
    print(f"  All 40,681/40,681 non-extremal Case-1 reps < 1/3 STRICTLY! (gap = {float(Fraction(TARGET - max_nonext_int, 120 * L_c)):+.4e})")
    print(f"  All Case-2 configs < 1/3 STRICTLY! (gap = {float(Fraction(1,3) - max_case2):+.4e})")
    print(f"  Max entry denominator in exact cert = {max(x.denominator for x in x_exact)}")
    print(f"  Elapsed: {time.time()-t0:.2f}s")
    print(f"======================================================================", flush=True)
    cert = {
        "target": "W_5",
        "bound_exact": "1/3",
        "S_flag": [int(x) for x in S_flag],
        "S_enum": [int(x) for x in S_enum],
        "ext_q4_set": [int(x) for x in ext_q4_set],
        "n_ext_case1": 66,
        "q4_specs": [[int(a), int(b), int(c)] for a, b, c in q4_specs],
        "q4_P": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in P] for P in q4_P],
        "Qt4": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in Mat] if Mat is not None else None for Mat in Qt4_ex],
        "q3_tids": [int(tid) for tid, _, _ in active_q3],
        "q3_P": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in P] for P in q3_P],
        "Qt3": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in Mat] if Mat is not None else None for Mat in Qt3_ex],
        "uF": [f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in uF_ex],
    }
    with open("certs/cert_w5_exact_1_3.json", "w") as f:
        json.dump(cert, f)
    print(f"SAVED certs/cert_w5_exact_1_3.json ({os.path.getsize('certs/cert_w5_exact_1_3.json')/1024:.1f} KB)!", flush=True)

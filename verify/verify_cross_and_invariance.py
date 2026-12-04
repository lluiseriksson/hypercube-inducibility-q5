"""Independent cross-check, Burnside orbit audit, Aut(Q4)/Aut(Q5) invariance check,
exact Q6 identity verification, super-twisted extremal family verification, and
Case-2 intermediate bound sampling for the Four-Crown Full-Q5 Hypercube Inducibility
& Statistics certificates (W_5, Z_2, W_3, W_4).

Zero floating-point arithmetic anywhere (enforced by AST self-audit).
"""
import ast
import itertools
import json
import os
import random
import time
from fractions import Fraction

import verify_zero_float as vzf


def ast_audit_file(path):
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
            bad.append(f"float constant {node.value} at line {node.lineno}")
        elif isinstance(node, ast.Div):
            bad.append(f"true-division operator '/' at line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id == "float":
            bad.append(f"float builtin at line {node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr == "time":
            bad.append(f"float-returning time.time() at line {node.lineno}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("numpy", "scipy", "cvxpy", "mpmath", "sympy"):
                    bad.append(f"forbidden import {alias.name} at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in ("numpy", "scipy", "cvxpy", "mpmath", "sympy"):
                bad.append(f"forbidden import {node.module} at line {node.lineno}")
    if bad:
        raise AssertionError(f"AST audit FAILED on {path}:\n  " + "\n  ".join(bad))


def verify_burnside_orbits():
    for d, expected_fix_sum, expected_orbits in [(2, 48, 6), (3, 1056, 22), (4, 154368, 402)]:
        autos = vzf.cube_autos(d)
        n_v = 1 << d
        fix_sum = 0
        for mp in autos:
            seen = [False] * n_v
            cyc = 0
            for v in range(n_v):
                if not seen[v]:
                    cyc += 1
                    cur = v
                    while not seen[cur]:
                        seen[cur] = True
                        cur = mp[cur]
            fix_sum += 1 << cyc
        assert fix_sum == expected_fix_sum, f"Q_{d} Burnside sum mismatch: {fix_sum} != {expected_fix_sum}"
        assert fix_sum % len(autos) == 0 and fix_sum // len(autos) == expected_orbits
        print(f"[PASS] Burnside Q_{d}: sum_g |Fix(g)| = {fix_sum}, |Aut(Q_{d})| = {len(autos)}, orbits = {expected_orbits}")


def verify_supertwisted_family(geo):
    q3_to_rep = geo["q3_to_rep"]
    # Verify exact W_5 density for each (nA, nB) split under i.i.d. random per-strip (m_k, c_k)!
    expected = {0: Fraction(0), 1: Fraction(4, 9), 2: Fraction(4, 9), 3: Fraction(0)}
    for nB in range(4):
        nA = 3 - nB
        b_idx = list(range(nB))
        a_idx = list(range(nB, 3))
        hits = Fraction(0)
        tot = Fraction(0)
        for b0 in range(3):
            for b_st in itertools.product((1, -1), repeat=nB):
                b_vals = [b0 + sum(b_st[k] for k in range(nB) if (v >> b_idx[k]) & 1) for v in range(8)]
                strips = sorted(set(bv // 3 for bv in b_vals if bv % 3 != 2))
                per_strip = [(a0s, ast) for a0s in range(3) for ast in itertools.product((1, -1), repeat=nA)]
                w_cfg = Fraction(1, 3 * (2 ** nB) * (len(per_strip) ** len(strips)))
                for cfg in itertools.product(per_strip, repeat=len(strips)):
                    smap = dict(zip(strips, cfg))
                    m3 = 0
                    for v in range(8):
                        bv = b_vals[v]
                        if bv % 3 == 2:
                            continue
                        a0s, ast = smap[bv // 3]
                        a = (a0s + sum(ast[k] for k in range(nA) if (v >> a_idx[k]) & 1)) % 3
                        if a in (0, 1):
                            m3 |= 1 << v
                    if q3_to_rep[m3][0] == 4:
                        hits += w_cfg
                    tot += w_cfg
        assert tot == 1 and hits == expected[nB], f"nB={nB}: got {hits}, expected {expected[nB]}"
    # Therefore for general p = |A|/n: d_W5(p) = 3 p^2 (1-p) (4/9) + 3 p (1-p)^2 (4/9) = (4/3) p (1-p),
    # which equals 1/3 at p = 1/2!
    # Also test concrete non-isomorphic realizations in Q_6 (|A|=3, |B|=3):
    q3_in_q6 = vzf.subcubes(6, 3)  # C(6,3) * 8 = 160
    counts = []
    for twist_mode in ("untwisted", "shifted_strip1", "mask_flipped_strip1"):
        S = set()
        for v in range(64):
            vA = v & 7
            vB = (v >> 3) & 7
            b = vB.bit_count()
            if b % 3 == 2:
                continue
            k = b // 3  # 0 for b in {0,1}; 1 for b == 3
            if twist_mode == "untwisted":
                a = vA.bit_count()
            elif twist_mode == "shifted_strip1":
                a = vA.bit_count() + (1 if k == 1 else 0)
            else:
                a = (vA ^ (7 if k == 1 else 0)).bit_count() + (2 if k == 1 else 0)
            if (a % 3) in (0, 1):
                S.add(v)
        w5_cnt = 0
        for sc in q3_in_q6:
            m3 = sum((1 << j) for j, v in enumerate(sc) if v in S)
            if q3_to_rep[m3][0] == 4:
                w5_cnt += 1
        counts.append((twist_mode, len(S), w5_cnt))
    print(f"[PASS] Super-twisted extremal family exact (nA,nB) densities = (0, 4/9, 4/9, 0) -> (4/3)p(1-p) = 1/3 at p=1/2.")
    print(f"       Concrete Q_6 finite realizations (out of 160 Q3s): {counts}")


def load_cert_matrices(geo, cert_path):
    cert = json.loads(open(cert_path, "r", encoding="utf-8").read())
    name = cert["target"]
    q4_specs = [tuple(x) for x in cert["q4_specs"]]
    S_flag = cert["S_flag"]
    S_enum = cert["S_enum"]
    sf_set = set(S_flag)
    q4_canon = geo["q4_canon"]
    q3_reps = geo["q3_reps"]
    q3_stabs = geo["q3_stabs"]

    obj_int, obj_den = geo["objs"][name]
    B4_ex = [Fraction(obj_int[hid], obj_den) for hid in range(402)]
    Q4_mats = []
    if name == "W_5":
        bound = Fraction(1, 3)
        for bi, spec in enumerate(q4_specs):
            nf, per_hid = geo["q4_inc"][spec]
            P = [[vzf.parse_frac(x) for x in row] for row in cert["q4_P"][bi]]
            Qt_raw = cert["Qt4"][bi]
            if Qt_raw is None:
                Q4_mats.append(None)
                continue
            Qt = [[vzf.parse_frac(x) for x in row] for row in Qt_raw]
            d = len(P)
            MP = [[sum((Qt[r][c] * P[c][j] for c in range(d)), Fraction(0)) for j in range(nf)] for r in range(d)]
            Q = [[sum((P[r][i] * MP[r][j] for r in range(d)), Fraction(0)) for j in range(nf)] for i in range(nf)]
            Q4_mats.append(Q)
            for hid in range(402):
                s_val = sum((cnt * Q[fa][fb] for (fa, fb), cnt in per_hid[hid]), Fraction(0))
                if s_val:
                    B4_ex[hid] += s_val * Fraction(1, 384)
        q3_tids = cert["q3_tids"]
        Q3bar_mats = []
        for bi, tid in enumerate(q3_tids):
            rep = q3_reps[tid]
            wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
            nf = len(wt)
            w2i = {w: i for i, w in enumerate(wt)}
            P = [[vzf.parse_frac(x) for x in row] for row in cert["q3_P"][bi]]
            Qt_raw = cert["Qt3"][bi]
            if Qt_raw is None:
                Q3bar_mats.append([[Fraction(0)] * nf for _ in range(nf)])
                continue
            Qt = [[vzf.parse_frac(x) for x in row] for row in Qt_raw]
            d = len(P)
            MP = [[sum((Qt[r][c] * P[c][j] for c in range(d)), Fraction(0)) for j in range(nf)] for r in range(d)]
            Q = [[sum((P[r][i] * MP[r][j] for r in range(d)), Fraction(0)) for j in range(nf)] for i in range(nf)]
            acts = [[w2i[sum((1 << mp[v]) for v in range(8) if (w >> v) & 1)] for w in wt] for mp in q3_stabs[tid]]
            nst = len(acts)
            Q3bar_mats.append([[sum((Q[a[i]][a[j]] for a in acts), Fraction(0)) * Fraction(1, nst) for j in range(nf)] for i in range(nf)])
        uF_ex = [vzf.parse_frac(x) for x in cert["uF"]]
    else:
        bound = Fraction(cert["bound_num"], cert["bound_den"])
        D_g = int(cert["gram_den"])
        D_u = int(cert["uF_den"])
        for bi, spec in enumerate(q4_specs):
            nf, per_hid = geo["q4_inc"][spec]
            R = cert["R4"][bi]
            if not R:
                Q4_mats.append(None)
                continue
            G_int = [[sum(row[i] * row[j] for row in R) for j in range(nf)] for i in range(nf)]
            Q4_mats.append([[Fraction(G_int[i][j], D_g) for j in range(nf)] for i in range(nf)])
            for hid in range(402):
                s_val = sum(cnt * G_int[fa][fb] for (fa, fb), cnt in per_hid[hid])
                if s_val:
                    B4_ex[hid] += Fraction(s_val, 384 * D_g)
        q3_tids = cert["q3_tids"]
        Q3bar_mats = []
        for bi, tid in enumerate(q3_tids):
            rep = q3_reps[tid]
            wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
            nf = len(wt)
            w2i = {w: i for i, w in enumerate(wt)}
            R = cert["R3"][bi]
            if not R:
                Q3bar_mats.append([[Fraction(0)] * nf for _ in range(nf)])
                continue
            G_int = [[sum(row[i] * row[j] for row in R) for j in range(nf)] for i in range(nf)]
            acts = [[w2i[sum((1 << mp[v]) for v in range(8) if (w >> v) & 1)] for w in wt] for mp in q3_stabs[tid]]
            nst = len(acts)
            Q3bar_mats.append([[Fraction(sum(G_int[a[i]][a[j]] for a in acts), nst * D_g) for j in range(nf)] for i in range(nf)])
        uF_ex = [Fraction(v, D_u) for v in cert["uF_int"]]

    return name, bound, q4_specs, Q4_mats, B4_ex, S_flag, S_enum, q3_tids, Q3bar_mats, uF_ex


def eval_psi_q5(geo, B4_ex, S_flag, q3_tids, Q3bar_mats, m5):
    q4_canon = geo["q4_canon"]
    q3_reps = geo["q3_reps"]
    q3_to_rep = geo["q3_to_rep"]
    sf_set = set(S_flag)
    # 10 Q4 facets
    q5_facets = vzf.subcubes(5, 4)
    val = Fraction(0)
    for vs in q5_facets:
        m4 = sum((1 << j) for j, v in enumerate(vs) if (m5 >> v) & 1)
        val += B4_ex[q4_canon[m4]] * Fraction(1, 10)
    # 40 Q3 pairs
    blk_by_tid = {}
    w2i_by_bi = {}
    for bi, tid in enumerate(q3_tids):
        rep = q3_reps[tid]
        wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
        blk_by_tid[tid] = bi
        w2i_by_bi[bi] = {w: i for i, w in enumerate(wt)}
    for cs in itertools.combinations(range(5), 3):
        rem = [c for c in range(5) if c not in cs]
        c1, c2 = rem[0], rem[1]
        for b1 in (0, 1):
            for b2 in (0, 1):
                mC = sum((1 << b) for b in range(8) if (m5 >> (((b1 << c1) | (b2 << c2)) | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1))) & 1)
                tid, inv = q3_to_rep[mC]
                bi = blk_by_tid.get(tid)
                if bi is None:
                    continue
                mA_raw = sum((1 << b) for b in range(8) if (m5 >> ((((1 - b1) << c1) | (b2 << c2)) | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1))) & 1)
                mB_raw = sum((1 << b) for b in range(8) if (m5 >> (((b1 << c1) | ((1 - b2) << c2)) | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1))) & 1)
                wA = sum((1 << inv[v]) for v in range(8) if (mA_raw >> v) & 1)
                wB = sum((1 << inv[v]) for v in range(8) if (mB_raw >> v) & 1)
                w2i = w2i_by_bi[bi]
                ia = w2i.get(wA)
                ib = w2i.get(wB)
                if ia is not None and ib is not None:
                    val += Q3bar_mats[bi][ia][ib] * Fraction(1, 40)
    return val


def verify_q6_identity_and_sampling(geo, cert_path):
    t0 = time.monotonic_ns()
    name, bound, q4_specs, Q4_mats, B4_ex, S_flag, S_enum, q3_tids, Q3bar_mats, uF_ex = load_cert_matrices(geo, cert_path)
    q4_canon = geo["q4_canon"]
    q3_reps = geo["q3_reps"]
    q3_to_rep = geo["q3_to_rep"]
    pop_q4 = geo["pop_q4"]
    sf_set, se_set = set(S_flag), set(S_enum)

    # 1. Exact Q_6 identity check on a rich concrete test subset A subset Q_6!
    # Use deterministic non-trivial subset A = {v in 0..63 : (v ^ (v >> 2)).bit_count() in (1, 2, 4)}
    A = {v for v in range(64) if (v ^ (v >> 2)).bit_count() in (1, 2, 4)}
    q5s_in_q6 = vzf.subcubes(6, 5)  # 12 Q5-subcubes
    lhs_psi = Fraction(0)
    for vs in q5s_in_q6:
        m5 = sum((1 << j) for j, v in enumerate(vs) if v in A)
        lhs_psi += eval_psi_q5(geo, B4_ex, S_flag, q3_tids, Q3bar_mats, m5) * Fraction(1, len(q5s_in_q6))

    # Direct density d_H(A) in Q_6
    if name == "Z_2":
        scs = vzf.subcubes(6, 2)
        d_H = Fraction(sum(1 for sc in scs if sum(1 for v in sc if v in A) == 1), len(scs))
    else:
        tid_target = {"W_5": 4, "W_3": 1, "W_4": 2}[name]
        scs = vzf.subcubes(6, 3)
        d_H = Fraction(sum(1 for sc in scs if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if v in A)][0] == tid_target), len(scs))

    # Direct off-diagonal flag-algebra terms E_02, E_12, E_23, E_34 on Q_6!
    E_fam = {(0, 2): Fraction(0), (1, 2): Fraction(0), (2, 3): Fraction(0)}
    for (s, m, t), Q in zip(q4_specs, Q4_mats):
        if Q is None:
            continue
        ns, nm = 1 << s, 1 << m
        # Average over all ordered (v0, sc, Ac, Bc) in Q_6 with sc, Ac, Bc pairwise disjoint!
        # Total tuples = 64 * P(6, 4) = 64 * 360 = 23040!
        tot_q = Fraction(0)
        n_tup = 0
        for v0 in range(64):
            for sc in itertools.permutations(range(6), s):
                rmask = 0
                for b in range(ns):
                    vv = v0 ^ sum((1 << sc[j]) for j in range(s) if (b >> j) & 1)
                    if vv in A:
                        rmask |= 1 << b
                if rmask != t:
                    continue
                rem = [c for c in range(6) if c not in sc]
                for Ac in itertools.permutations(rem, m - s):
                    rem2 = [c for c in rem if c not in Ac]
                    cA = list(sc) + list(Ac)
                    fa = 0
                    for b in range(ns, nm):
                        vv = v0 ^ sum((1 << cA[j]) for j in range(m) if (b >> j) & 1)
                        if vv in A:
                            fa |= 1 << (b - ns)
                    for Bc in itertools.permutations(rem2, m - s):
                        cB = list(sc) + list(Bc)
                        fb = 0
                        for b in range(ns, nm):
                            vv = v0 ^ sum((1 << cB[j]) for j in range(m) if (b >> j) & 1)
                            if vv in A:
                                fb |= 1 << (b - ns)
                        tot_q += Q[fa][fb]
        denom_q6 = 64 * (120 if (s, m) == (1, 2) else 360)
        E_fam[(s, m)] += tot_q * Fraction(1, denom_q6)

    # E_34 on Q_6: average over all 160 Q3-subcubes C and all 3*2=6 ordered distinct pairs (c1, c2) outside C!
    blk_by_tid = {}
    w2i_by_bi = {}
    for bi, tid in enumerate(q3_tids):
        rep = q3_reps[tid]
        wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
        blk_by_tid[tid] = bi
        w2i_by_bi[bi] = {w: i for i, w in enumerate(wt)}
    E_34 = Fraction(0)
    n_34 = 0
    for cs in itertools.combinations(range(6), 3):
        rem = [c for c in range(6) if c not in cs]
        for fix in range(8):
            base = sum((1 << rem[i]) for i in range(3) if (fix >> i) & 1)
            vsC = tuple(base | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1) for b in range(8))
            mC = sum((1 << j) for j, v in enumerate(vsC) if v in A)
            tid, inv = q3_to_rep[mC]
            bi = blk_by_tid.get(tid)
            if bi is None:
                n_34 += 6
                continue
            w2i = w2i_by_bi[bi]
            wings = []
            for c_ext in rem:
                mW_raw = sum((1 << j) for j, v in enumerate(vsC) if (v ^ (1 << c_ext)) in A)
                wW = sum((1 << inv[j]) for j in range(8) if (mW_raw >> j) & 1)
                wings.append(w2i.get(wW))
            for i1 in range(3):
                for i2 in range(3):
                    if i1 == i2:
                        continue
                    n_34 += 1
                    if wings[i1] is not None and wings[i2] is not None:
                        E_34 += Q3bar_mats[bi][wings[i1]][wings[i2]]
    assert n_34 == 160 * 6
    E_34 = E_34 * Fraction(1, n_34)

    rhs_q6 = d_H + E_fam[(0, 2)] + E_fam[(1, 2)] + E_fam[(2, 3)] + E_34
    assert lhs_psi == rhs_q6, f"{name} Q_6 exact identity FAILED: {lhs_psi} != {rhs_q6}"

    # Verify finite-n diagonal lower bounds on Q_6 (n = 6):
    # E_02 >= -(4*6-6)/((6-2)*(6-3)) * mu02 = -(18/12) * mu02 = -(3/2)*mu02
    # E_12 >= -(1/4) * mu12, E_23 >= -(1/3) * mu23, E_34 >= -(1/2) * mu34
    mu02, mu12, mu23, mu34 = vzf.compute_finite_n_constants(q4_specs, Q4_mats, q3_tids, Q3bar_mats, geo["q3_stabs"])
    assert E_fam[(0, 2)] >= -Fraction(18, 12) * mu02
    assert E_fam[(1, 2)] >= -Fraction(1, 4) * mu12
    assert E_fam[(2, 3)] >= -Fraction(1, 3) * mu23
    assert E_34 >= -Fraction(1, 2) * mu34

    # 2. Verify Aut(Q_5) invariance on 20 random Q_5 configs and 200/200 Case-2 intermediate bound checks!
    rng = random.Random(20261204 + sum(ord(c) for c in name))
    q5_facets = vzf.subcubes(5, 4)
    # Precompute Case-2 tables (M_out, M_mid, M_flag, P_oo, P_mid, P_fl) for direct intermediate bound check!
    S_mid = [i for i in S_enum if i not in sf_set]
    Out = [i for i in range(402) if i not in se_set]
    out_by_p = {p: [i for i in Out if pop_q4[i] == p] for p in range(17)}
    mid_by_p = {p: [i for i in S_mid if pop_q4[i] == p] for p in range(17)}
    sf_by_p = {p: [idx for idx, cid in enumerate(S_flag) if pop_q4[cid] == p] for p in range(17)}
    out_ps = sorted(p for p, v in out_by_p.items() if v)
    mid_ps = sorted(p for p, v in mid_by_p.items() if v)
    sf_ps = sorted(p for p, v in sf_by_p.items() if v)
    M_out = {p: max(B4_ex[i] for i in out_by_p[p]) for p in out_ps}
    M_mid = {p: max(B4_ex[i] for i in mid_by_p[p]) for p in mid_ps}
    M_flag = {(mf, p): max(B4_ex[S_flag[k]] + Fraction(mf - 1, 8) * uF_ex[k] for k in sf_by_p[p]) for mf in range(1, 6) for p in sf_ps}

    # Check Aut(Q_5) invariance on 20 random configs
    for _ in range(20):
        m5 = rng.getrandbits(32)
        p_orig = eval_psi_q5(geo, B4_ex, S_flag, q3_tids, Q3bar_mats, m5)
        perm = list(range(5))
        rng.shuffle(perm)
        xor_mask = rng.randrange(32)
        m5_t = 0
        for v in range(32):
            if (m5 >> v) & 1:
                nv = sum((1 << i) for i in range(5) if (v >> perm[i]) & 1) ^ xor_mask
                m5_t |= 1 << nv
        assert eval_psi_q5(geo, B4_ex, S_flag, q3_tids, Q3bar_mats, m5_t) == p_orig

    # Check 200 Case-2 random configs DIRECTLY against the intermediate Case-2 upper bound!
    c2_checked = 0
    while c2_checked < 200:
        m5 = rng.getrandbits(32)
        # Check if Case-2 (no opposite pair has both facets in S_enum!)
        pairs = []
        is_c2 = True
        for c in range(5):
            vs0 = tuple(v for v in range(32) if ((v >> c) & 1) == 0)
            vs1 = tuple(v for v in range(32) if ((v >> c) & 1) == 1)
            f0 = q4_canon[sum((1 << j) for j, v in enumerate(vs0) if (m5 >> v) & 1)]
            f1 = q4_canon[sum((1 << j) for j, v in enumerate(vs1) if (m5 >> v) & 1)]
            if f0 in se_set and f1 in se_set:
                is_c2 = False
                break
            pairs.append((f0, f1))
        if not is_c2:
            continue
        V = m5.bit_count()
        mf = sum(1 for a, b in pairs if (a in sf_set) or (b in sf_set))
        me = sum(1 for a, b in pairs if not ((a in sf_set) or (b in sf_set)) and ((a in se_set) or (b in se_set)))
        mo = 5 - mf - me
        P_oo = max((M_out[p1] + M_out[V - p1] for p1 in out_ps if (V - p1) in M_out), default=None)
        P_mid = max((M_mid[p1] + M_out[V - p1] for p1 in mid_ps if (V - p1) in M_out), default=None)
        P_fl = max((M_flag[(mf, p1)] + M_out[V - p1] for p1 in sf_ps if (V - p1) in M_out), default=None) if mf > 0 else None
        inter_ub = ((mo * P_oo if mo else Fraction(0)) + (me * P_mid if me else Fraction(0)) + (mf * P_fl if mf else Fraction(0))) * Fraction(1, 10)
        psi_val = eval_psi_q5(geo, B4_ex, S_flag, q3_tids, Q3bar_mats, m5)
        assert psi_val <= inter_ub <= bound, f"{name} Case-2 intermediate bound FAILED: {psi_val} <= {inter_ub} <= {bound}"
        c2_checked += 1

    print(f"[PASS] {name}: exact Q_6 identity ({vzf.frac_to_dec(lhs_psi, 8)}), all 4 finite-n bounds, 20/20 Aut(Q_5) invariance, & 200/200 Case-2 intermediate bounds ({vzf.fmt_elapsed_ns(time.monotonic_ns() - t0)})!")


def main():
    t0 = time.monotonic_ns()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ast_audit_file(os.path.join(base, "verify", "verify_zero_float.py"))
    ast_audit_file(os.path.abspath(__file__))
    print("[PASS] Dual AST zero-float audit: 0 violations across BOTH verifier scripts (no float, no '/', no time.time).")
    verify_burnside_orbits()
    geo = vzf.build_shared_geometry()
    verify_supertwisted_family(geo)
    for fname in ("cert_w5_exact_1_3.json", "cert_z2_q5.json", "cert_w3_q5.json", "cert_w4_q5.json"):
        verify_q6_identity_and_sampling(geo, os.path.join(base, "certs", fname))
    print(f"\nALL INDEPENDENT CROSS-CHECKS & INVARIANCE AUDITS PASSED ({vzf.fmt_elapsed_ns(time.monotonic_ns() - t0)} total)!")


if __name__ == "__main__":
    main()

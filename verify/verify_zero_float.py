"""Zero-float, pure-stdlib exact rational & integer verifier for the Four-Crown Full-Q5
Hypercube Inducibility & Statistics Paper:
  1. EXACT SOLVED: lambda(W_5, 3) = 1/3  (exact rational LDL^T + exact stability gaps)
  2. NEW RECORD:   lambda(Z_2, 2) = lambda(2, 1)  (exact integer Gram)
  3. NEW RECORD:   lambda(W_3, 3) = lambda(3, 1)  (exact integer Gram)
  4. NEW RECORD:   lambda(W_4, 3)                 (exact integer Gram)

Zero floating-point arithmetic anywhere (enforced by AST self-audit).
"""
import ast
import hashlib
import itertools
import json
import os
import sys
import time
from fractions import Fraction
from math import gcd, lcm


def ast_audit_self(path):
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
        raise AssertionError("AST zero-float audit FAILED:\n  " + "\n  ".join(bad))


def fmt_elapsed_ns(ns):
    ms = ns // 1_000_000
    return f"{ms // 1000}.{ms % 1000:03d}s"


def parse_frac(s):
    if isinstance(s, int):
        return Fraction(s)
    if "/" in s:
        a, b = s.split("/")
        return Fraction(int(a), int(b))
    return Fraction(int(s))


def frac_to_dec(fr, digits=10):
    """Exact decimal string truncation without float."""
    neg = fr < 0
    if neg:
        fr = -fr
    scale = 10 ** digits
    n = (fr.numerator * scale) // fr.denominator
    ip = n // scale
    fp = n % scale
    return ("-" if neg else "") + f"{ip}.{fp:0{digits}d}"


def cube_autos(d):
    n = 1 << d
    return [
        tuple(sum((1 << i) for i in range(d) if (v >> p[i]) & 1) ^ m for v in range(n))
        for m in range(n)
        for p in itertools.permutations(range(d))
    ]


def subcubes(d, k):
    res = []
    for cs in itertools.combinations(range(d), k):
        others = [c for c in range(d) if c not in cs]
        for fix in range(1 << (d - k)):
            base = sum((1 << others[i]) for i in range(d - k) if (fix >> i) & 1)
            res.append(tuple(base | sum((1 << cs[j]) for j in range(k) if (b >> j) & 1) for b in range(1 << k)))
    return res


def exact_ldlt_strict(M):
    """Verify symmetric exact Fraction matrix M is STRICTLY positive definite via exact LDL^T (all D_i > 0)."""
    n = len(M)
    for i in range(n):
        if len(M[i]) != n:
            raise AssertionError("Non-square matrix in LDL^T")
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                raise AssertionError(f"Non-symmetric entry ({i},{j}) in LDL^T")
    L = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = M[j][j]
        for k in range(j):
            s -= L[j][k] * L[j][k] * D[k]
        if s <= 0:
            raise AssertionError(f"LDL^T pivot {j} not strictly positive: {s}")
        D[j] = s
        L[j][j] = Fraction(1)
        inv_dj = Fraction(D[j].denominator, D[j].numerator)
        for i in range(j + 1, n):
            v = M[i][j]
            for k in range(j):
                v -= L[i][k] * L[j][k] * D[k]
            L[i][j] = v * inv_dj
    return min(D)


def build_shared_geometry():
    autos3 = cube_autos(3)
    autos4 = cube_autos(4)

    q3_reps, q3_to_rep = [], [None] * 256
    for c in range(256):
        if q3_to_rep[c] is not None:
            continue
        tid = len(q3_reps)
        q3_reps.append(c)
        for mp in autos3:
            nc = sum((1 << mp[v]) for v in range(8) if (c >> v) & 1)
            if q3_to_rep[nc] is None:
                inv = [0] * 8
                for v in range(8):
                    inv[mp[v]] = v
                q3_to_rep[nc] = (tid, tuple(inv))
    assert len(q3_reps) == 22, f"Expected 22 Q3 orbits, got {len(q3_reps)}"
    q3_stabs = [
        [mp for mp in autos3 if sum((1 << mp[v]) for v in range(8) if (rep >> v) & 1) == rep]
        for rep in q3_reps
    ]

    q4_canon = [-1] * 65536
    q4_reps, q4_stabs = [], []
    q4_to_rep = [None] * 65536
    for c in range(65536):
        if q4_canon[c] != -1:
            continue
        cid = len(q4_reps)
        q4_reps.append(c)
        st = []
        for mp in autos4:
            nc = 0
            x = c
            while x:
                lsb = x & -x
                nc |= 1 << mp[lsb.bit_length() - 1]
                x ^= lsb
            q4_canon[nc] = cid
            if q4_to_rep[nc] is None:
                inv = [0] * 16
                for v in range(16):
                    inv[mp[v]] = v
                q4_to_rep[nc] = (cid, tuple(inv))
            if nc == c:
                st.append(mp)
        q4_stabs.append(st)
    assert len(q4_reps) == 402, f"Expected 402 Q4 orbits, got {len(q4_reps)}"
    pop_q4 = [c.bit_count() for c in q4_reps]

    # Exact integer Q4 block incidence tables (denominator 384)
    q4_spec_order = [
        (0, 2, 0), (0, 2, 1),
        (1, 2, 0), (1, 2, 1), (1, 2, 3),
        (2, 3, 0), (2, 3, 1), (2, 3, 3), (2, 3, 6), (2, 3, 7), (2, 3, 15),
    ]
    q4_inc = {}
    for s, m, ts in [(0, 2, [0, 1]), (1, 2, [0, 1, 3]), (2, 3, [0, 1, 3, 6, 7, 15])]:
        ns, nm = 1 << s, 1 << m
        nf = 1 << (nm - ns)
        th = []
        for v0 in range(16):
            for sc in itertools.permutations(range(4), s):
                rem = [c for c in range(4) if c not in sc]
                ab = []
                for Ac in itertools.permutations(rem, m - s):
                    rem2 = [c for c in rem if c not in Ac]
                    for Bc in itertools.permutations(rem2, m - s):
                        cA = list(sc) + list(Ac)
                        cB = list(sc) + list(Bc)
                        ab.append((
                            tuple(v0 ^ sum((1 << cA[j]) for j in range(m) if (b >> j) & 1) for b in range(nm)),
                            tuple(v0 ^ sum((1 << cB[j]) for j in range(m) if (b >> j) & 1) for b in range(nm)),
                        ))
                th.append((tuple(v0 ^ sum((1 << sc[j]) for j in range(s) if (b >> j) & 1) for b in range(ns)), ab))
        for t in ts:
            # Sparse list per hid: list of (fa, fb, count)
            per_hid = []
            for Hc in q4_reps:
                cnts = {}
                for vs, ab in th:
                    if sum((1 << j) for j, v in enumerate(vs) if (Hc >> v) & 1) != t:
                        continue
                    for vA, vB in ab:
                        fa = sum((1 << (j - ns)) for j in range(ns, nm) if (Hc >> vA[j]) & 1)
                        fb = sum((1 << (j - ns)) for j in range(ns, nm) if (Hc >> vB[j]) & 1)
                        key = (fa, fb)
                        cnts[key] = cnts.get(key, 0) + 1
                per_hid.append(list(cnts.items()))
            q4_inc[(s, m, t)] = (nf, per_hid)

    # Q5 geometry
    q5_facets = subcubes(5, 4)
    cross_facets = [
        ([(j, v) for j, v in enumerate(vs) if v < 16], [(j, v - 16) for j, v in enumerate(vs) if v >= 16])
        for vs in q5_facets
        if not (all(v < 16 for v in vs) or all(v >= 16 for v in vs))
    ]
    q5_q3s = []
    for cs in itertools.combinations(range(5), 3):
        rem = [c for c in range(5) if c not in cs]
        c1, c2 = rem[0], rem[1]
        for b1 in (0, 1):
            for b2 in (0, 1):
                vsC = tuple(((b1 << c1) | (b2 << c2)) | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1) for b in range(8))
                vsA = tuple((((1 - b1) << c1) | (b2 << c2)) | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1) for b in range(8))
                vsB = tuple(((b1 << c1) | ((1 - b2) << c2)) | sum((1 << cs[j]) for j in range(3) if (b >> j) & 1) for b in range(8))
                q5_q3s.append((vsC, vsA, vsB))

    def sp16(vs):
        return ([(j, v) for j, v in enumerate(vs) if v < 16], [(j, v - 16) for j, v in enumerate(vs) if v >= 16])

    q3_splits = [(sp16(a), sp16(b), sp16(c)) for a, b, c in q5_q3s]

    q2s_in_q4 = subcubes(4, 2)
    q3s_in_q4 = subcubes(4, 3)
    objs = {
        "W_5": ([sum(1 for sc in q3s_in_q4 if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if (Hc >> v) & 1)][0] == 4) for Hc in q4_reps], 8),
        "Z_2": ([sum(1 for sc in q2s_in_q4 if sum((Hc >> v) & 1 for v in sc) == 1) for Hc in q4_reps], 24),
        "W_3": ([sum(1 for sc in q3s_in_q4 if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if (Hc >> v) & 1)][0] == 1) for Hc in q4_reps], 8),
        "W_4": ([sum(1 for sc in q3s_in_q4 if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if (Hc >> v) & 1)][0] == 2) for Hc in q4_reps], 8),
    }

    return {
        "q3_reps": q3_reps, "q3_to_rep": q3_to_rep, "q3_stabs": q3_stabs,
        "q4_canon": q4_canon, "q4_reps": q4_reps, "q4_stabs": q4_stabs, "q4_to_rep": q4_to_rep,
        "pop_q4": pop_q4, "q4_spec_order": q4_spec_order, "q4_inc": q4_inc,
        "cross_facets": cross_facets, "q3_splits": q3_splits, "objs": objs,
    }


def compute_finite_n_constants(q4_specs, Q4_mats, q3_tids, Q3bar_mats, q3_stabs):
    """Exact diagonal upper-bound constants (K02, K12, K23, K34) for the finite-n error term:
       E_02(n) <= K02 / (n - 2),  E_12(n) <= K12 / (n - 2),
       E_23(n) <= K23 / (n - 3),  E_34(n) <= K34 / (n - 4),
    valid for ALL n >= 5!
    Formula:
      For root Q_s and flag Q_m (m-s = 1):
        E_{s,m}(n) = (1 / (n - s - 1)) * E_{root tau_s} [ sum_{F} Q_{tau_s}[F, F] * p_F(tau_s) ]
                   <= (1 / (n - s - 1)) * max_{t, f} Q_t[f, f]  (scaled by root multiplicity factor 1, since sum_t 1_{root=t} <= 1)!
      For root Q_0 and flag Q_2 (m-s = 2, i.e., 2-step off-diagonal correction):
        Pr[A cap B != {v0} | A, B uniform 2-subcubes at v0] = 1 - C(n-2,2)/C(n,2) = (4n - 6) / (n(n-1)) <= 4 / (n - 1).
        Wait: exact identity on Q_n (n >= 5):
        For (0, 2): off-diag pairs have |A cap B| = 0 coords shared out of n: C(n,2)*C(n-2,2) / (C(n,2)^2) = (n-2)(n-3)/(n(n-1)),
        so overlap fraction is 1 - (n-2)(n-3)/(n(n-1)) = (4n - 6) / (n(n-1)) <= 4 / (n - 1) <= 4 / (n - 2),
        and exact diagonal-overlap bound is ((4n - 6) / (n(n-1))) * max_{t in {0,1}, f} Q_t^{(0,2)}[f, f]
        wait: in Q_n, normalizing by P(n, 4) vs C(n,2)^2:
        Specifically, let mu_{s,m}(Q) = max_{t in family (s,m)} max_{f} Q_t[f, f] (since for each ordered root embedding,
        at most ONE root type t matches, and sum_f p_f = 1!).
        Then:
          Family (0, 2):  (4n - 6) / ((n - 2)(n - 3)) * mu_{0,2}   (Wait! Check ratio: (C(n,2)^2 / (C(n,2) C(n-2,2))) - 1 = (4n - 6) / ((n-2)(n-3))!)
          Family (1, 2):  (1 / (n - 2)) * mu_{1,2}                 (Ratio: (n-1)/(n-2) - 1 = 1 / (n - 2)!)
          Family (2, 3):  (1 / (n - 3)) * mu_{2,3}                 (Ratio: (n-2)/(n-3) - 1 = 1 / (n - 3)!)
          Family (3, 4):  (1 / (n - 4)) * mu_{3,4}                 (Ratio: (n-3)/(n-4) - 1 = 1 / (n - 4)!)
    WAIT: Let's ALSO remember the exact normalization factor of our Q4 blocks (1/384) and Q3 blocks (1/40)!
    In Q_4: there are 384 ordered (v0, sc, Ac, Bc) tuples for EVERY (s, m) in {(0,2), (1,2), (2,3)}!
    - For (0,2): for fixed v0 (16 choices), there are 4*3 = 12 ordered Ac and 2*1 = 2 ordered Bc -> 16 * 12 * 2 = 384!
      So in Q_n, dividing by 2^n * P(n, 4) gives EXACTLY:
        E_{v0} [ (1 / (n(n-1)(n-2)(n-3))) * sum_{Ac != Bc disjoint} Q[f(Ac), f(Bc)] ]
      While (sum_{Ac} Q[f(Ac), f(Ac)]) / (n(n-1))^2 >= 0 has exact ratio:
        [ (n(n-1))^2 - n(n-1)(n-2)(n-3) ] / (n(n-1)(n-2)(n-3)) = (4n - 6) / ((n - 2)(n - 3))!
    - For (1,2): fixed v0 (16), sc (4), Ac (3), Bc (2) -> 16*4*3*2 = 384!
      In Q_n: fixed (v0, sc), Ac has (n-1) choices, Bc != Ac has (n-2) choices -> ratio = 1 / (n - 2)!
    - For (2,3): fixed v0 (16), sc (4*3=12), Ac (2), Bc (1) -> 16*12*2*1 = 384!
      In Q_n: fixed (v0, sc), Ac has (n-2) choices, Bc != Ac has (n-3) choices -> ratio = 1 / (n - 3)!
    - For (3,4): in Q_5, there are 40 unordered pairs {A, B} = 80 ordered (C, A, B) triples (Wait: 40 ordered (Q_3, {A, B}) pairs!
      Check: C(5, 3) = 10 choices of 3-coord set, 2^2 = 4 positions of the Q_3 -> 40 Q_3's in Q_5, EACH having 1 pair {A, B} of remaining coords!
      Wait: in our Psi(G_5), each of the 40 Q_3's contributes (1/40) * Qbar[ia, ib]!).
      In Q_n: there are C(n, 3) * 2^{n-3} Q_3-subcubes; each Q_3 has (n-3) extensions A and (n-4) disjoint extensions B != A!
      Averaging over all Q_5-subcubes averages over all C(n, 3) * 2^{n-3} Q_3's and all unordered pairs {A, B} (each weighted equally)!
      So E_{Q_5}[ (1/40) sum_{40} Qbar[ia, ib] ] = E_{Q_3}[ (1 / ((n-3)(n-4))) sum_{A != B} Qbar[f(A), f(B)] ]!
      Its diagonal correction is EXACTLY (1 / (n - 4)) * E_{Q_3}[ (1/(n-3)) sum_A Qbar[f(A), f(A)] ] <= (1 / (n - 4)) * mu_{3,4}!!
    """
    mu02 = Fraction(0)
    mu12 = Fraction(0)
    mu23 = Fraction(0)
    for (s, m, t), Q in zip(q4_specs, Q4_mats):
        if Q is None:
            continue
        md = max((Q[i][i] for i in range(len(Q))), default=Fraction(0))
        if (s, m) == (0, 2):
            if md > mu02:
                mu02 = md
        elif (s, m) == (1, 2):
            if md > mu12:
                mu12 = md
        elif (s, m) == (2, 3):
            if md > mu23:
                mu23 = md
    mu34 = Fraction(0)
    for Qb in Q3bar_mats:
        if Qb is None:
            continue
        md = max((Qb[i][i] for i in range(len(Qb))), default=Fraction(0))
        if md > mu34:
            mu34 = md
    return mu02, mu12, mu23, mu34


def verify_case1_and_case2(geo, target_name, S_flag, S_enum, B4_ex, q3_tids, Q3bar_ex, uF_ex,
                           exact_target=None, ext_q5_pairs=None):
    N4 = 402
    q4_canon = geo["q4_canon"]
    q4_reps = geo["q4_reps"]
    q4_stabs = geo["q4_stabs"]
    q3_reps = geo["q3_reps"]
    q3_to_rep = geo["q3_to_rep"]
    pop_q4 = geo["pop_q4"]
    cross_facets = geo["cross_facets"]
    q3_splits = geo["q3_splits"]

    sf_set, se_set = set(S_flag), set(S_enum)
    assert sf_set.issubset(se_set), "S_flag must be a subset of S_enum"
    assert len(S_flag) == len(sf_set) and len(S_enum) == len(se_set), "Duplicate IDs in S_flag/S_enum"
    assert len(q3_tids) == len(set(q3_tids)), "Duplicate tid keys in q3_tids!"
    S_mid = [i for i in S_enum if i not in sf_set]
    Out = [i for i in range(N4) if i not in se_set]

    # Build Q3 wing tables & verify pairwise envelope 2 * Q3bar[i,j] <= uF[wc[i]] + uF[wc[j]]!
    sf_pos = {cid: idx for idx, cid in enumerate(S_flag)}
    active_q3 = []
    blk_by_tid = {}
    for bi, tid in enumerate(q3_tids):
        rep = q3_reps[tid]
        wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
        assert len(wt) == len(Q3bar_ex[bi]), f"Q3 block {bi} (tid={tid}) dimension mismatch!"
        wc = [sf_pos[q4_canon[rep | (w << 8)]] for w in wt]
        Qb = Q3bar_ex[bi]
        nf = len(wt)
        for i in range(nf):
            for j in range(i, nf):
                assert Qb[i][j] == Qb[j][i], f"Non-symmetric Q3bar[{bi}]"
                assert 2 * Qb[i][j] <= uF_ex[wc[i]] + uF_ex[wc[j]], (
                    f"Pairwise envelope FAILED at Q3[{bi}] ({i},{j}): {2*Qb[i][j]} > {uF_ex[wc[i]] + uF_ex[wc[j]]}"
                )
        blk_by_tid[tid] = bi
        active_q3.append((tid, rep, wt, {w: i for i, w in enumerate(wt)}))
    for u in uF_ex:
        assert u >= 0, f"Negative uF entry: {u}"

    # Verify Case-2 exact upper bound!
    out_by_p = {p: [i for i in Out if pop_q4[i] == p] for p in range(17)}
    mid_by_p = {p: [i for i in S_mid if pop_q4[i] == p] for p in range(17)}
    sf_by_p = {p: [idx for idx, cid in enumerate(S_flag) if pop_q4[cid] == p] for p in range(17)}
    out_ps = sorted(p for p, v in out_by_p.items() if v)
    mid_ps = sorted(p for p, v in mid_by_p.items() if v)
    sf_ps = sorted(p for p, v in sf_by_p.items() if v)

    M_out = {p: max(B4_ex[i] for i in out_by_p[p]) for p in out_ps}
    M_mid = {p: max(B4_ex[i] for i in mid_by_p[p]) for p in mid_ps}
    M_flag = {
        (mf, p): max(B4_ex[S_flag[k]] + Fraction(mf - 1, 8) * uF_ex[k] for k in sf_by_p[p])
        for mf in range(1, 6)
        for p in sf_ps
    }
    max_case2 = Fraction(-1000)
    n_c2_tuples = 0
    for V in range(33):
        P_oo = max((M_out[p1] + M_out[V - p1] for p1 in out_ps if (V - p1) in M_out), default=None)
        P_mid = max((M_mid[p1] + M_out[V - p1] for p1 in mid_ps if (V - p1) in M_out), default=None)
        P_fl = {
            mf: max((M_flag[(mf, p1)] + M_out[V - p1] for p1 in sf_ps if (V - p1) in M_out), default=None)
            for mf in range(1, 6)
        }
        for mf in range(6):
            for me in range(6 - mf):
                mo = 5 - mf - me
                if mo > 0 and P_oo is None:
                    continue
                if me > 0 and P_mid is None:
                    continue
                if mf > 0 and P_fl[mf] is None:
                    continue
                n_c2_tuples += 1
                val = (mo * P_oo if mo else Fraction(0)) + (me * P_mid if me else Fraction(0)) + (mf * P_fl[mf] if mf else Fraction(0))
                val = val * Fraction(1, 10)
                if val > max_case2:
                    max_case2 = val

    # Verify Case-1 exact exhaustion over ALL Stab(c0)-orbit reps!
    se_masks = [m for m in range(65536) if q4_canon[m] in se_set]
    se_idx = {m: i for i, m in enumerate(se_masks)}
    cf_lo = [[sum((1 << j) for j, v in lo if (m >> v) & 1) for m in se_masks] for lo, _ in cross_facets]
    cf_hi = [[sum((1 << j) for j, v in hi if (m >> v) & 1) for m in se_masks] for _, hi in cross_facets]
    q3_lo_C = [[sum((1 << j) for j, v in spC[0] if (m >> v) & 1) for m in se_masks] for spC, _, _ in q3_splits]
    q3_hi_C = [[sum((1 << j) for j, v in spC[1] if (m >> v) & 1) for m in se_masks] for spC, _, _ in q3_splits]
    q3_lo_A = [[sum((1 << j) for j, v in spA[0] if (m >> v) & 1) for m in se_masks] for _, spA, _ in q3_splits]
    q3_hi_A = [[sum((1 << j) for j, v in spA[1] if (m >> v) & 1) for m in se_masks] for _, spA, _ in q3_splits]
    q3_lo_B = [[sum((1 << j) for j, v in spB[0] if (m >> v) & 1) for m in se_masks] for _, _, spB in q3_splits]
    q3_hi_B = [[sum((1 << j) for j, v in spB[1] if (m >> v) & 1) for m in se_masks] for _, _, spB in q3_splits]

    m3_tbl = [None] * 256
    for mC in range(256):
        tid, inv = q3_to_rep[mC]
        bi = blk_by_tid.get(tid)
        if bi is None:
            continue
        w2i = active_q3[bi][3]
        comp = [-1] * 256
        for raw_w in range(256):
            nw = 0
            x = raw_w
            while x:
                lsb = x & -x
                nw |= 1 << inv[lsb.bit_length() - 1]
                x ^= lsb
            if nw in w2i:
                comp[raw_w] = w2i[nw]
        m3_tbl[mC] = (bi, comp)

    # Clear denominators to pure Python big integers for ultra-fast exact verification!
    L_c = 1
    for x in B4_ex:
        L_c = lcm(L_c, x.denominator)
    for Qb in Q3bar_ex:
        for row in Qb:
            for x in row:
                L_c = lcm(L_c, x.denominator)
    # 40 * L_c clears both (1/10) and (1/40)
    B4_i = [int(x * L_c) * 4 for x in B4_ex]
    Q3_i = [[[int(x * L_c) for x in row] for row in Qb] for Qb in Q3bar_ex]
    denom_c1 = 40 * L_c

    max_c1_i = None
    max_nonext_i = None
    n_c1 = 0
    n_eq_ext = 0
    n_bad_ext = 0
    target_i = None
    if exact_target is not None:
        # Scale all integer sums by exact_target.denominator for exact integer equality comparison
        td = exact_target.denominator
        B4_i = [x * td for x in B4_i]
        Q3_i = [[[x * td for x in row] for row in Qb] for Qb in Q3_i]
        denom_c1 *= td
        target_i = (denom_c1 // td) * exact_target.numerator

    for c0_id in S_enum:
        c0 = q4_reps[c0_id]
        i0 = se_idx[c0]
        st = q4_stabs[c0_id]
        seen1 = set()
        for c1 in se_masks:
            c1_id = q4_canon[c1]
            if c1_id < c0_id or c1 in seen1:
                continue
            n_c1 += 1
            i1 = se_idx[c1]
            sv = B4_i[c0_id] + B4_i[c1_id]
            for fi in range(8):
                sv += B4_i[q4_canon[cf_lo[fi][i0] | cf_hi[fi][i1]]]
            for qi in range(40):
                ent = m3_tbl[q3_lo_C[qi][i0] | q3_hi_C[qi][i1]]
                if ent is None:
                    continue
                bi, comp = ent
                ia = comp[q3_lo_A[qi][i0] | q3_hi_A[qi][i1]]
                if ia < 0:
                    continue
                ib = comp[q3_lo_B[qi][i0] | q3_hi_B[qi][i1]]
                if ib < 0:
                    continue
                sv += Q3_i[bi][ia][ib]
            if max_c1_i is None or sv > max_c1_i:
                max_c1_i = sv
            if ext_q5_pairs is not None:
                c1_min = min(sum((1 << mp[v]) for v in range(16) if (c1 >> v) & 1) for mp in st)
                if (c0_id, c1_min) in ext_q5_pairs:
                    if sv == target_i:
                        n_eq_ext += 1
                    else:
                        n_bad_ext += 1
                else:
                    if max_nonext_i is None or sv > max_nonext_i:
                        max_nonext_i = sv
            for mp in st:
                nc = 0
                x = c1
                while x:
                    lsb = x & -x
                    nc |= 1 << mp[lsb.bit_length() - 1]
                    x ^= lsb
                seen1.add(nc)

    max_c1 = Fraction(max_c1_i, denom_c1)
    max_nonext = Fraction(max_nonext_i, denom_c1) if max_nonext_i is not None else None
    return {
        "n_c1": n_c1,
        "n_c2_tuples": n_c2_tuples,
        "max_c1": max_c1,
        "max_case2": max_case2,
        "n_eq_ext": n_eq_ext,
        "n_bad_ext": n_bad_ext,
        "max_nonext": max_nonext,
    }


def enumerate_supertwisted_q5_pairs(geo):
    q4_to_rep = geo["q4_to_rep"]
    q4_stabs = geo["q4_stabs"]
    ext_q4_set = set()
    ext_q5_pairs = set()
    for b0 in range(3):
        for nB in range(6):
            nA = 5 - nB
            for c4_is_B in (0, 1):
                nB4 = nB - c4_is_B
                if nB4 < 0 or nB4 > 4:
                    continue
                nA4 = 4 - nB4
                sides = [1] * nB4 + [0] * nA4 + [c4_is_B]
                b_idx = [j for j in range(5) if sides[j] == 1]
                a_idx = [j for j in range(5) if sides[j] == 0]
                for b_st in itertools.product((1, -1), repeat=nB):
                    b_vals = [b0 + sum(b_st[k] for k in range(nB) if (v >> b_idx[k]) & 1) for v in range(32)]
                    strips = sorted(set(bv // 3 for bv in b_vals if bv % 3 != 2))
                    per_strip = [(a0s, ast) for a0s in range(3) for ast in itertools.product((1, -1), repeat=nA)]
                    for cfg in itertools.product(per_strip, repeat=len(strips)):
                        smap = dict(zip(strips, cfg))
                        m5 = 0
                        for v in range(32):
                            bv = b_vals[v]
                            if bv % 3 == 2:
                                continue
                            a0s, ast = smap[bv // 3]
                            a = (a0s + sum(ast[k] for k in range(nA) if (v >> a_idx[k]) & 1)) % 3
                            if a in (0, 1):
                                m5 |= 1 << v
                        lo = m5 & 0xFFFF
                        hi = (m5 >> 16) & 0xFFFF
                        id0, inv0 = q4_to_rep[lo]
                        id1, inv1 = q4_to_rep[hi]
                        ext_q4_set.add(id0)
                        ext_q4_set.add(id1)
                        if id0 <= id1:
                            nhi = sum((1 << inv0[v]) for v in range(16) if (hi >> v) & 1)
                            ext_q5_pairs.add((id0, min(sum((1 << mp[v]) for v in range(16) if (nhi >> v) & 1) for mp in q4_stabs[id0])))
                        if id1 <= id0:
                            nlo = sum((1 << inv1[v]) for v in range(16) if (lo >> v) & 1)
                            ext_q5_pairs.add((id1, min(sum((1 << mp[v]) for v in range(16) if (nlo >> v) & 1) for mp in q4_stabs[id1])))
    return ext_q4_set, ext_q5_pairs


def verify_w5_exact(geo, cert_path):
    t0 = time.monotonic_ns()
    raw = open(cert_path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    cert = json.loads(raw.decode("utf-8"))
    assert cert["target"] == "W_5"
    assert parse_frac(cert["bound_exact"]) == Fraction(1, 3)

    q4_specs = [tuple(x) for x in cert["q4_specs"]]
    assert len(q4_specs) == len(set(q4_specs)) == 11, "Duplicate or missing Q4 block keys!"
    assert set(q4_specs) == set(geo["q4_spec_order"]), "Q4 block specs mismatch!"

    S_flag = cert["S_flag"]
    S_enum = cert["S_enum"]
    sf_set = set(S_flag)
    q4_canon = geo["q4_canon"]
    q3_reps = geo["q3_reps"]
    q3_stabs = geo["q3_stabs"]

    # 1. Verify exact rational LDL^T (strictly PD) on ALL non-null Q4 and Q3 reduced blocks!
    Q4_mats = []
    min_d4 = None
    n_pd4 = 0
    for bi, spec in enumerate(q4_specs):
        nf, _ = geo["q4_inc"][spec]
        P = [[parse_frac(x) for x in row] for row in cert["q4_P"][bi]]
        Qt_raw = cert["Qt4"][bi]
        if Qt_raw is None:
            assert len(P) == 0
            Q4_mats.append(None)
            continue
        Qt = [[parse_frac(x) for x in row] for row in Qt_raw]
        d = len(P)
        assert d == len(Qt) and all(len(row) == nf for row in P)
        md = exact_ldlt_strict(Qt)
        n_pd4 += 1
        min_d4 = md if min_d4 is None or md < min_d4 else min_d4
        MP = [[sum((Qt[r][c] * P[c][j] for c in range(d)), Fraction(0)) for j in range(nf)] for r in range(d)]
        Q = [[sum((P[r][i] * MP[r][j] for r in range(d)), Fraction(0)) for j in range(nf)] for i in range(nf)]
        Q4_mats.append(Q)

    obj_int, obj_den = geo["objs"]["W_5"]
    B4_ex = [Fraction(obj_int[hid], obj_den) for hid in range(402)]
    for spec, Q in zip(q4_specs, Q4_mats):
        if Q is None:
            continue
        _, per_hid = geo["q4_inc"][spec]
        for hid in range(402):
            s_val = Fraction(0)
            for (fa, fb), cnt in per_hid[hid]:
                s_val += cnt * Q[fa][fb]
            if s_val:
                B4_ex[hid] += s_val * Fraction(1, 384)

    q3_tids = cert["q3_tids"]
    assert len(q3_tids) == len(set(q3_tids)), "Duplicate tid keys in W_5 q3_tids!"
    Q3bar_mats = []
    min_d3 = None
    n_pd3 = 0
    for bi, tid in enumerate(q3_tids):
        rep = q3_reps[tid]
        wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
        nf = len(wt)
        w2i = {w: i for i, w in enumerate(wt)}
        P = [[parse_frac(x) for x in row] for row in cert["q3_P"][bi]]
        Qt_raw = cert["Qt3"][bi]
        if Qt_raw is None:
            assert len(P) == 0
            Q3bar_mats.append([[Fraction(0)] * nf for _ in range(nf)])
            continue
        Qt = [[parse_frac(x) for x in row] for row in Qt_raw]
        d = len(P)
        assert d == len(Qt) and all(len(row) == nf for row in P)
        md = exact_ldlt_strict(Qt)
        n_pd3 += 1
        min_d3 = md if min_d3 is None or md < min_d3 else min_d3
        MP = [[sum((Qt[r][c] * P[c][j] for c in range(d)), Fraction(0)) for j in range(nf)] for r in range(d)]
        Q = [[sum((P[r][i] * MP[r][j] for r in range(d)), Fraction(0)) for j in range(nf)] for i in range(nf)]
        st = q3_stabs[tid]
        acts = [[w2i[sum((1 << mp[v]) for v in range(8) if (w >> v) & 1)] for w in wt] for mp in st]
        nst = len(acts)
        Qb = [[sum((Q[a[i]][a[j]] for a in acts), Fraction(0)) * Fraction(1, nst) for j in range(nf)] for i in range(nf)]
        Q3bar_mats.append(Qb)

    uF_ex = [parse_frac(x) for x in cert["uF"]]
    ext_q4_set, ext_q5_pairs = enumerate_supertwisted_q5_pairs(geo)
    assert len(ext_q4_set) == 21 and len(ext_q5_pairs) == 66

    res = verify_case1_and_case2(
        geo, "W_5", S_flag, S_enum, B4_ex, q3_tids, Q3bar_mats, uF_ex,
        exact_target=Fraction(1, 3), ext_q5_pairs=ext_q5_pairs,
    )
    assert res["max_c1"] == Fraction(1, 3), f"W_5 Case-1 max != 1/3: {res['max_c1']}"
    assert res["n_eq_ext"] == 66 and res["n_bad_ext"] == 0, f"W_5 ext reps failed: {res}"
    assert res["max_nonext"] < Fraction(1, 3), f"W_5 non-ext not strictly < 1/3!"
    assert res["max_case2"] < Fraction(1, 3), f"W_5 Case-2 not strictly < 1/3!"

    mu02, mu12, mu23, mu34 = compute_finite_n_constants(q4_specs, Q4_mats, q3_tids, Q3bar_mats, q3_stabs)
    gap_c1 = Fraction(1, 3) - res["max_nonext"]
    gap_c2 = Fraction(1, 3) - res["max_case2"]
    print(f"[PASS] W_5 EXACT ZERO-EPSILON PROOF: lambda(W_5, 3) = 1/3  ({fmt_elapsed_ns(time.monotonic_ns() - t0)})")
    print(f"       Cert SHA-256 = {sha} ({len(raw)} bytes)")
    print(f"       Exact LDL^T strictly PD: {n_pd4} Q4 + {n_pd3} Q3 = {n_pd4+n_pd3}/27 blocks (min D4={frac_to_dec(min_d4, 6)}, min D3={frac_to_dec(min_d3, 6)})")
    print(f"       Case-1: {res['n_c1']} reps -> 66/66 super-twisted == 1/3 EXACTLY; {res['n_c1']-66}/{res['n_c1']-66} non-ext <= {frac_to_dec(res['max_nonext'], 10)} (gap={frac_to_dec(gap_c1, 8)})")
    print(f"       Case-2: {res['n_c2_tuples']} tuples -> max = {frac_to_dec(res['max_case2'], 10)} (gap={frac_to_dec(gap_c2, 8)})")
    print(f"       Finite-n diag constants: mu02={frac_to_dec(mu02,6)}, mu12={frac_to_dec(mu12,6)}, mu23={frac_to_dec(mu23,6)}, mu34={frac_to_dec(mu34,6)}")
    return {"sha": sha, "bytes": len(raw), "res": res, "mu": (mu02, mu12, mu23, mu34)}


def verify_int_gram_cert(geo, cert_path):
    t0 = time.monotonic_ns()
    raw = open(cert_path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    cert = json.loads(raw.decode("utf-8"))
    name = cert["target"]
    bound = Fraction(cert["bound_num"], cert["bound_den"])
    D_g = int(cert["gram_den"])
    D_u = int(cert["uF_den"])
    assert D_g > 0 and D_u > 0

    q4_specs = [tuple(x) for x in cert["q4_specs"]]
    assert len(q4_specs) == len(set(q4_specs)) == 11, f"{name}: duplicate/missing Q4 block keys!"
    assert set(q4_specs) == set(geo["q4_spec_order"]), f"{name}: Q4 block specs mismatch!"

    S_flag = cert["S_flag"]
    S_enum = cert["S_enum"]
    sf_set = set(S_flag)
    q4_canon = geo["q4_canon"]
    q3_reps = geo["q3_reps"]
    q3_stabs = geo["q3_stabs"]

    # Reconstruct exact Q4 = (R^T R) / D_g (PSD by construction!)
    Q4_mats = []
    obj_int, obj_den = geo["objs"][name]
    B4_ex = [Fraction(obj_int[hid], obj_den) for hid in range(402)]
    for bi, spec in enumerate(q4_specs):
        nf, per_hid = geo["q4_inc"][spec]
        R = cert["R4"][bi]
        if not R:
            Q4_mats.append(None)
            continue
        for row in R:
            assert len(row) == nf and all(isinstance(v, int) for v in row)
        G_int = [[sum(row[i] * row[j] for row in R) for j in range(nf)] for i in range(nf)]
        Q4_mats.append([[Fraction(G_int[i][j], D_g) for j in range(nf)] for i in range(nf)])
        for hid in range(402):
            s_val = 0
            for (fa, fb), cnt in per_hid[hid]:
                s_val += cnt * G_int[fa][fb]
            if s_val:
                B4_ex[hid] += Fraction(s_val, 384 * D_g)

    q3_tids = cert["q3_tids"]
    assert len(q3_tids) == len(set(q3_tids)), f"{name}: duplicate Q3 tid keys!"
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
        for row in R:
            assert len(row) == nf and all(isinstance(v, int) for v in row)
        G_int = [[sum(row[i] * row[j] for row in R) for j in range(nf)] for i in range(nf)]
        st = q3_stabs[tid]
        acts = [[w2i[sum((1 << mp[v]) for v in range(8) if (w >> v) & 1)] for w in wt] for mp in st]
        nst = len(acts)
        Qb = [[Fraction(sum(G_int[a[i]][a[j]] for a in acts), nst * D_g) for j in range(nf)] for i in range(nf)]
        Q3bar_mats.append(Qb)

    uF_int = cert["uF_int"]
    assert len(uF_int) == len(S_flag) and all(isinstance(v, int) and v >= 0 for v in uF_int)
    uF_ex = [Fraction(v, D_u) for v in uF_int]

    res = verify_case1_and_case2(geo, name, S_flag, S_enum, B4_ex, q3_tids, Q3bar_mats, uF_ex)
    exact_max = max(res["max_c1"], res["max_case2"])
    assert exact_max <= bound, f"{name}: certified max {exact_max} > headline {bound}!"

    mu02, mu12, mu23, mu34 = compute_finite_n_constants(q4_specs, Q4_mats, q3_tids, Q3bar_mats, q3_stabs)
    print(f"[PASS] {name} CERTIFIED RECORD: <= {bound.numerator}/{bound.denominator} = {frac_to_dec(bound, 10)}  ({fmt_elapsed_ns(time.monotonic_ns() - t0)})")
    print(f"       Cert SHA-256 = {sha} ({len(raw)} bytes)")
    print(f"       Case-1: {res['n_c1']} reps -> max = {frac_to_dec(res['max_c1'], 10)}")
    print(f"       Case-2: {res['n_c2_tuples']} tuples -> max = {frac_to_dec(res['max_case2'], 10)}")
    print(f"       Finite-n diag constants: mu02={frac_to_dec(mu02,6)}, mu12={frac_to_dec(mu12,6)}, mu23={frac_to_dec(mu23,6)}, mu34={frac_to_dec(mu34,6)}")
    return {"sha": sha, "bytes": len(raw), "bound": bound, "res": res, "mu": (mu02, mu12, mu23, mu34)}


def main():
    t_all = time.monotonic_ns()
    ast_audit_self(os.path.abspath(__file__))
    print("[PASS] AST zero-float & pure-stdlib self-audit: 0 violations (no float, no '/', no time.time).")
    geo = build_shared_geometry()
    print(f"[PASS] Shared Q3 (22 orbits) & Q4 (402 orbits) exact geometry built in {fmt_elapsed_ns(time.monotonic_ns() - t_all)}.")
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    certs_dir = os.path.join(base, "certs")
    verify_w5_exact(geo, os.path.join(certs_dir, "cert_w5_exact_1_3.json"))
    for fname in ("cert_z2_q5.json", "cert_w3_q5.json", "cert_w4_q5.json"):
        verify_int_gram_cert(geo, os.path.join(certs_dir, fname))
    print(f"\nALL FOUR CERTIFICATES 100% VERIFIED IN ZERO-FLOAT EXACT ARITHMETIC ({fmt_elapsed_ns(time.monotonic_ns() - t_all)} total)!")


if __name__ == "__main__":
    main()

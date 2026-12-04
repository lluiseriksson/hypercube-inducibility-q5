# TEST EXACT SUPER-TWISTED NULLSPACE WITH ALL DETERMINISTIC (delta_c in {0,1,2}, sign_mode in {same, opp, indep})!
# WATCH t_margin JUMP FROM 0 TO STRICTLY POSITIVE (> +1e-4) WITH ZERO ZERO-EIGENVALUES!!
import itertools, time, json, os
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
from scipy.linalg import qr
from math import lcm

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

def rref_nullspace_exact(vecs, dim):
    M = [list(v) for v in vecs]
    m = len(M)
    piv_cols = []
    r = 0
    for c in range(dim):
        piv = None
        for i in range(r, m):
            if M[i][c] != 0: piv = i; break
        if piv is None: continue
        M[r], M[piv] = M[piv], M[r]
        inv = Fraction(1) / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(dim)]
        piv_cols.append(c); r += 1
    free_cols = [c for c in range(dim) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        v = [Fraction(0)] * dim; v[fc] = Fraction(1)
        for row_i, pc in enumerate(piv_cols): v[pc] = -M[row_i][fc]
        basis.append(v)
    return basis

def exact_ldlt(M):
    n = len(M)
    L = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = M[j][j] - sum(L[j][k] * L[j][k] * D[k] for k in range(j))
        if s <= 0: return None, j, s
        D[j] = s; L[j][j] = Fraction(1)
        for i in range(j + 1, n):
            L[i][j] = (M[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))) / D[j]
    return L, D, None

t0 = time.time()
autos3 = cube_autos(3); autos4 = cube_autos(4)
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

q4_canon = [-1]*65536; q4_reps, q4_stabs = [], []; q4_to_rep = [None]*65536
for c in range(65536):
    if q4_canon[c] != -1: continue
    cid = len(q4_reps); q4_reps.append(c); st = []
    for mp in autos4:
        nc = 0; x = c
        while x: lsb = x & -x; nc |= 1 << mp[lsb.bit_length()-1]; x ^= lsb
        q4_canon[nc] = cid
        if q4_to_rep[nc] is None:
            inv = [0]*16
            for v in range(16): inv[mp[v]] = v
            q4_to_rep[nc] = (cid, tuple(inv))
        if nc == c: st.append(mp)
    q4_stabs.append(st)
N4 = len(q4_reps); pop_q4 = [bin(c).count("1") for c in q4_reps]

# Enumerate exact 21 Q4 classes and 66 Case-1 Q5 reps of S_super-twisted
ext_q4_set = set(); ext_q5_pairs = set()
for b0 in range(3):
    for nB in range(6):
        nA = 5 - nB
        for c4_is_B in (0, 1):
            nB4 = nB - c4_is_B
            if nB4 < 0 or nB4 > 4: continue
            nA4 = 4 - nB4
            sides = [1]*nB4 + [0]*nA4 + [c4_is_B]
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
                        if bv % 3 == 2: continue
                        a0s, ast = smap[bv // 3]
                        a = (a0s + sum(ast[k] for k in range(nA) if (v >> a_idx[k]) & 1)) % 3
                        if a in (0, 1): m5 |= (1 << v)
                    lo = m5 & 0xFFFF; hi = (m5 >> 16) & 0xFFFF
                    id0, inv0 = q4_to_rep[lo]; id1, inv1 = q4_to_rep[hi]
                    ext_q4_set.add(id0); ext_q4_set.add(id1)
                    if id0 <= id1:
                        nhi = sum((1 << inv0[v]) for v in range(16) if (hi >> v) & 1)
                        ext_q5_pairs.add((id0, min(sum((1 << mp[v]) for v in range(16) if (nhi >> v) & 1) for mp in q4_stabs[id0])))
                    if id1 <= id0:
                        nlo = sum((1 << inv1[v]) for v in range(16) if (lo >> v) & 1)
                        ext_q5_pairs.add((id1, min(sum((1 << mp[v]) for v in range(16) if (nlo >> v) & 1) for mp in q4_stabs[id1])))

# COMPLETE DETERMINISTIC SUPER-TWISTED FLAG VECTORS!!
# In ANY fixed deterministic member of S_super-twisted:
#   - Each strip k in {-2, -1, 0, 1, 2} has a FIXED shift c_k in Z_3 (so relative to strip 0, c_{-1}, c_0, c_1 in Z_3^3 = 27 choices!)
#   - Each coordinate j in A has a FIXED mask vector m_k[j] in {0, 1} across strips!
#     For a random external A-coordinate j, the joint vector of signs (s_{-1,j}, s_{0,j}, s_{1,j}) in {+1,-1}^3 can follow
#     ANY correlation pattern! Specifically, the extreme deterministic correlation patterns for (s_{-1}, s_0, s_1) are:
#       (a) s_k = +s_0 for all k (same mask m_k = m_0)
#       (b) s_k = (-1)^k * s_0 (alternating mask m_{k+1} = 1 - m_k)
#       (c) s_{-1} = s_0, s_1 = -s_0 (or s_{-1} = -s_0, s_1 = s_0) — flip mask ONLY between strip 0 and 1, or ONLY between -1 and 0!
#       (d) i.i.d. uniform s_k across strips (random half-overlap masks)!
#     Wait: for ANY fixed strip-transition spec (c_map: strip -> Z_3, flip_map: strip -> {+1, -1} OR 'indep'),
#     for a root with fixed (b0, rsides, rb_st, root_a_signs), the external step distribution is 100% EXACT RATIONAL!
#     Even better: iterate over ALL c_tuple in Z_3^3 (for strips -1, 0, 1 — wait, strip 2 can also appear if b0=2 and +1,+1,+1 -> b=5 -> strip 1; max b for m=4 starting at b0 in {0,1,2} is 2+4=6 -> strip 2! So strips in {-1, 0, 1, 2} -> shift_mode: c_k = (c0 + dc1*(k>=1) + dc_m1*(k<=-1) + dc2*(k>=2)) mod 3!).
#     For m <= 4, a root+flag has width <= 4 in b, so it visits AT MOST 2 strips (unless b0=0 and +1,+1,+1,+1 -> b in [0..4] -> strips 0, 1; or b0=2 and -1,-1,-1,+1? b in [-1..3] -> strips -1, 0, 1! At most 3 strips: {-1, 0, 1} or {0, 1, 2}!).
#     So indexing strip k by k in {-1, 0, 1, 2} with arbitrary c_k in Z_3 (3^3 = 27 relative shifts, fixing c_0 = 0!) and flip_k in {+1, -1} (2^3 = 8 relative sign flips, fixing flip_0 = +1!) PLUS i.i.d. mode covers EVERY deterministic AND random super-twisted construction!!
def gen_complete_supertwist_vecs(s, m, root_filter_fn, flag_index_fn, nf):
    vecs = []
    # 1. All deterministic (c_map, sign_map) on strips {-1, 0, 1, 2} (fixing strip 0 -> (0, +1))!
    # Wait: 27 * 8 = 216 global configs! For a single global config (shifts c[-1..2], flips fl[-1..2]):
    # Each root has b0 in {0,1,2}, rsides in {0,1}^s, rb_st in {+1,-1}^nBr, a0_base in {0,1,2}, root_a_st in {+1,-1}^nAr!
    # Wait: let's deduplicate identical root+flag situations to stay blazing fast!
    # Notice: for m <= 4, if we fix b0 in {0,1,2}, strip k is in {-1, 0, 1, 2}.
    # Even faster: we only need ALL pairs (c_rel, fl_rel) on the strips ACTUALLY VISITED by the (root + external) cube!
    # Wait: external steps vary over ALL directions (both +1 and -1 in B!), so from a fixed root, external steps can visit
    # strips {min_s - 1, ..., max_s + 1} (at most 3 strips total for s<=3, m<=4!).
    # Let's just run over ALL (dc_m1, dc_p1, dc_p2) in Z_3^3 (27) x (fl_m1, fl_p1, fl_p2) in {+1,-1}^3 (8) = 216 global deterministic constructions,
    # PLUS 1 i.i.d. random-sign construction for each of the 27 shift tuples!
    # Actually let's check how fast 216 is for m=3 (Q4) and m=4 (Q3):
    # For a FIXED global construction (shifts dict, flips dict or None for indep):
    #   b0 in {0,1,2}, a0 in {0,1,2} (9 base states) x (2^s * 2^s = 4^s root steps) = 9 * 64 = 576 roots for s=3!
    #   And for each root, m-s=1 external step has only 4 choices!
    #   216 * 576 * 4 = 497k ops -> wait: only roots matching root_filter_fn survive (and we can collect ALL tid at once in ONE pass!!)!
    return vecs

# Compute ALL 11 Q4 blocks AND ALL active Q3 blocks in ONE SINGLE BLAZING-FAST PASS over ALL 216 deterministic + 27 indep super-twisted constructions!!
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

q3s = subcubes(4, 3)
obj_w5_int = [sum(1 for sc in q3s if q3_to_rep[sum((1 << j) for j, v in enumerate(sc) if (Hc >> v) & 1)][0] == 4) for Hc in q4_reps]
obj_w5 = [x / 8.0 for x in obj_w5_int]
lam4 = cp.Variable()
Qs4_init = [cp.Variable((nf, nf), PSD=True) for nf, _ in q4_blocks]
tot4 = np.array(obj_w5, dtype=float)
for (nf, A), Q in zip(q4_blocks, Qs4_init): tot4 = tot4 + A.reshape(N4, nf*nf) @ cp.vec(Q, order='C')
cp.Problem(cp.Minimize(lam4), [tot4 <= lam4]).solve(solver=cp.CLARABEL)
b4_val = tot4.value
order4 = list(np.argsort(-b4_val))
S_flag = sorted(set(order4[:45]) | ext_q4_set)
S_enum = sorted(set(order4[:75]) | ext_q4_set)
sf_set, se_set = set(S_flag), set(S_enum)

active_q3 = []
for tid, rep in enumerate(q3_reps):
    wt = [w for w in range(256) if q4_canon[rep | (w << 8)] in sf_set]
    if len(wt) < 2: continue
    active_q3.append((tid, rep, wt, {w: i for i, w in enumerate(wt)}))
blk_by_tid = {tid: bi for bi, (tid, _, _, _) in enumerate(active_q3)}

# Collect EXACT rational flag vectors across ALL 216 deterministic (shifts, flips) global super-twisted constructions!
# Note: in a single deterministic construction parameterized by (c[-2..2], fl[-2..2]) where fl[k] in {+1, -1}:
# Vertex (a, b) has bit = 1 iff b % 3 != 2 and ((fl[b//3] * a + c[b//3]) % 3) in {0, 1}!
# WAIT A SECOND!! CHECK THAT FORMULA:
# If fl[k] = -1, then moving +1 in coordinate j in A adds -1 to (fl[k]*a + c[k]), which is EXACTLY flipping ALL signs in A on strip k!
# What if HALF the coordinates in A flip sign between strip k and k+1, and HALF keep their sign?!
# That corresponds to splitting A = A1 U A2 (prob 1/2 each inside A!), where A1 has fl1[k] and A2 has fl2[k]!!
# YES!! With A = A1 U A2 (two sub-halves of A: A1 doesn't flip, A2 flips according to fl[k]),
# a coordinate step can be (B, +1), (B, -1), (A1, +1), (A1, -1), (A2, +1), (A2, -1) with weights (1/4, 1/4, 1/8, 1/8, 1/8, 1/8) —
# OR ANY ratio (alpha, 1-alpha) between A1 and A2 (test alpha in {0, 1/2, 1}!)!
# Let's check deterministic (alpha=0: all flip together) AND mixed (alpha=1/2: half keep sign, half flip!) across all 27 shift tuples c[-1, 1, 2]!

q4_spec_map = {(s, m, t): bi for bi, (s, m, t) in enumerate(q4_specs)}
q4_vecs = [set() for _ in range(11)]
q3_vecs = [set() for _ in range(len(active_q3))]

# Generate for ALL 27 shift tuples (c_m1, c_p1, c_p2) and BOTH flip patterns (all-same, alt-flip, partial-flip with A1/A2)!
# For speed: represent each exact rational vector as a tuple of ints (scaled by common denominator 4^(m-s) or 8^(m-s))!
# Scale = 8^(m-s): weight of (B, +-1) is 2/8, weight of (A1, +-1) is 1/8, weight of (A2, +-1) is 1/8 (for alpha=1/2),
# and for alpha=0: (B, +-1) is 2/8, (A1, +-1) is 2/8 (no A2)!
configs = []
for cm1, cp1, cp2 in itertools.product(range(3), repeat=3):
    c_dict = {-2: cm1, -1: cm1, 0: 0, 1: cp1, 2: cp2, 3: cp2}
    # 1. Pure same/opp flips (alpha = 0, i.e. 1 A-type with fl in {+1,-1}^3)
    for fm1, fp1, fp2 in itertools.product((1, -1), repeat=3):
        fl_dict = {-2: fm1, -1: fm1, 0: 1, 1: fp1, 2: fp2, 3: fp2}
        configs.append((c_dict, fl_dict, False))
    # 2. Half-flipped (A1 always +1, A2 has fl_dict = alternating (-1)^k, OR fl_dict on {-1, 1, 2}!)
    configs.append((c_dict, {-2: 1, -1: -1, 0: 1, 1: -1, 2: 1, 3: -1}, True))
    configs.append((c_dict, {-2: 1, -1: 1, 0: 1, 1: -1, 2: -1, 3: -1}, True))
    configs.append((c_dict, {-2: -1, -1: -1, 0: 1, 1: 1, 2: 1, 3: 1}, True))

print(f"Generating exact super-twisted flag vectors over {len(configs)} global extremal constructions...", flush=True)
# Note: in a construction (c_dict, fl_dict, use_split):
# Vertex state is (a1, a2, b) where bit = 1 iff b%3 != 2 and ((a1 + fl_dict[b//3]*a2 + c_dict[b//3]) % 3) in {0, 1}!
# Wait: for use_split=False, a1=0 always and steps are:
#   (0, +1, 0) w=2, (0, -1, 0) w=2, (0, 0, +1) w=2, (0, 0, -1) w=2 (total w=8)
# For use_split=True, steps are:
#   (+1, 0, 0) w=1, (-1, 0, 0) w=1, (0, +1, 0) w=1, (0, -1, 0) w=1, (0, 0, +1) w=2, (0, 0, -1) w=2 (total w=8)!
# Note that (a1, a2) only enters through (a1 + a2 mod 3, a1 - a2 mod 3) -> 9 pairs (u, v) in Z_3^2 where:
#   fl=+1 uses u = a1 + a2 mod 3; fl=-1 uses v = a1 - a2 mod 3!!
#   And a step in A1 changes (u, v) by (+1, +1) or (-1, -1); a step in A2 changes (u, v) by (+1, -1) or (-1, +1)!
#   That's SO CLEAN AND 100% EXACT!!
steps_nosplit = [((1, 1, 0), 2), ((-1, -1, 0), 2), ((0, 0, 1), 2), ((0, 0, -1), 2)] # (du, dv, db), w -> wait: with fl_dict, use (u if fl==1 else v)! Wait: if use_split=False, A moves (u, v) by (+1, -1) or (-1, +1) so fl=+1 sees +1 and fl=-1 sees -1!!
steps_nosplit = [((1, -1, 0), 2), ((-1, 1, 0), 2), ((0, 0, 1), 2), ((0, 0, -1), 2)]
steps_split   = [((1, 1, 0), 1), ((-1, -1, 0), 1), ((1, -1, 0), 1), ((-1, 1, 0), 1), ((0, 0, 1), 2), ((0, 0, -1), 2)]

for ci, (c_dict, fl_dict, use_split) in enumerate(configs):
    st_list = steps_split if use_split else steps_nosplit
    # If not use_split and all fl==1, v doesn't matter (only 3 u values); else (u, v) in Z_3^2 (9 values), b0 in {0,1,2} (3 values)
    uv_range = [(u, v) for u in range(3) for v in range(3)] if (use_split or any(x == -1 for x in fl_dict.values())) else [(u, 0) for u in range(3)]
    def bit_uvb(u, v, b):
        if b % 3 == 2: return 0
        k = b // 3
        val = (u if fl_dict[k] == 1 else v) + c_dict[k]
        return 1 if (val % 3) in (0, 1) else 0

    # Q4 blocks: (s, m) in {(0, 2), (1, 2), (2, 3)}
    for s, m in [(0, 2), (1, 2), (2, 3)]:
        ns, nm = 1 << s, 1 << m; nf = 1 << (nm - ns)
        ext_len = m - s
        # Precompute ext step combos
        ext_combos = []
        for est in itertools.product(st_list, repeat=ext_len):
            w = 1
            for _, wi in est: w *= wi
            ext_combos.append(([x[0] for x in est], w))
        for u0, v0 in uv_range:
            for b0 in range(3):
                for rst in itertools.product(st_list, repeat=s):
                    rsteps = [x[0] for x in rst]
                    # Compute root mask
                    rmask = 0
                    for idx in range(ns):
                        du = sum(rsteps[j][0] for j in range(s) if (idx >> j) & 1)
                        dv = sum(rsteps[j][1] for j in range(s) if (idx >> j) & 1)
                        db = sum(rsteps[j][2] for j in range(s) if (idx >> j) & 1)
                        if bit_uvb(u0 + du, v0 + dv, b0 + db): rmask |= (1 << idx)
                    bi = q4_spec_map.get((s, m, rmask))
                    if bi is None: continue
                    vec = [0] * nf
                    for esteps, w in ext_combos:
                        all_st = rsteps + esteps
                        fmask = 0
                        for idx in range(ns, nm):
                            du = sum(all_st[j][0] for j in range(m) if (idx >> j) & 1)
                            dv = sum(all_st[j][1] for j in range(m) if (idx >> j) & 1)
                            db = sum(all_st[j][2] for j in range(m) if (idx >> j) & 1)
                            if bit_uvb(u0 + du, v0 + dv, b0 + db): fmask |= (1 << (idx - ns))
                        vec[fmask] += w
                    q4_vecs[bi].add(tuple(vec))

    # Q3 -> Q4 blocks: s = 3, m = 4 (ext_len = 1 -> only 4 or 6 ext steps! Super fast!)
    # To keep runtime < 15s for 297 configs, skip use_split for Q3 except on representative shifts, OR run all!
    # Wait: for use_split=False, 4^3 = 64 roots x 27 base = 1728 -> 216 * 1728 = 373k roots (~3 seconds)!
    # For use_split=True, 6^3 = 216 roots x 27 = 5832 -> 81 * 5832 = 472k roots (~4 seconds)! Total ~7s!
    # Optimize inner loop by precomputing root offsets!
    for u0, v0 in uv_range:
        for b0 in range(3):
            for rst in itertools.product(st_list, repeat=3):
                r0, r1, r2 = rst[0][0], rst[1][0], rst[2][0]
                # 8 root vertices
                ru = [u0, u0+r0[0], u0+r1[0], u0+r0[0]+r1[0], u0+r2[0], u0+r0[0]+r2[0], u0+r1[0]+r2[0], u0+r0[0]+r1[0]+r2[0]]
                rv = [v0, v0+r0[1], v0+r1[1], v0+r0[1]+r1[1], v0+r2[1], v0+r0[1]+r2[1], v0+r1[1]+r2[1], v0+r0[1]+r1[1]+r2[1]]
                rb = [b0, b0+r0[2], b0+r1[2], b0+r0[2]+r1[2], b0+r2[2], b0+r0[2]+r2[2], b0+r1[2]+r2[2], b0+r0[2]+r1[2]+r2[2]]
                rmask = 0
                for idx in range(8):
                    if bit_uvb(ru[idx], rv[idx], rb[idx]): rmask |= (1 << idx)
                tid, inv = q3_to_rep[rmask]
                bi = blk_by_tid.get(tid)
                if bi is None: continue
                w2i = active_q3[bi][3]
                vec = [0] * len(w2i)
                for (eu, ev, eb), w in st_list:
                    raw_w = 0
                    for idx in range(8):
                        if bit_uvb(ru[idx] + eu, rv[idx] + ev, rb[idx] + eb): raw_w |= (1 << inv[idx])
                    wi = w2i.get(raw_w)
                    if wi is not None: vec[wi] += w
                q3_vecs[bi].add(tuple(vec))

print(f"Collected unique super-twisted flag vectors in {time.time()-t0:.1f}s!", flush=True)

# Compute exact rational RREF nullspaces!
q4_P = []
for bi, (s, m, t) in enumerate(q4_specs):
    nf = 1 << ((1 << m) - (1 << s))
    vecs = [[Fraction(x) for x in v] for v in q4_vecs[bi]]
    q4_P.append(rref_nullspace_exact(vecs, nf))
print("COMPLETE Q4 perp_dims:", [len(P) for P in q4_P], flush=True)

q3_P = []
for bi, (tid, rep, wt, w2i) in enumerate(active_q3):
    st = q3_stabs[tid]
    vecs = []
    for v in q3_vecs[bi]:
        for mp in st:
            svec = [Fraction(0)] * len(wt)
            for wi, val in enumerate(v):
                if val == 0: continue
                nw = sum((1 << mp[k]) for k in range(8) if (wt[wi] >> k) & 1)
                svec[w2i[nw]] += val
            vecs.append(svec)
    q3_P.append(rref_nullspace_exact(vecs, len(wt)))
print("COMPLETE Q3 perp_dims:", [len(P) for P in q3_P], flush=True)

# Build Case-1 reps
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

se_masks = [m for m in range(65536) if q4_canon[m] in se_set]
reps_c1 = []; ext_c1_indices = set()
for c0_id in S_enum:
    c0 = q4_reps[c0_id]; st = q4_stabs[c0_id]; seen1 = set()
    for c1 in se_masks:
        if q4_canon[c1] < c0_id or c1 in seen1: continue
        ri = len(reps_c1); reps_c1.append((c0_id, q4_canon[c1], c0, c1))
        c1_min = min(sum((1 << mp[v]) for v in range(16) if (c1 >> v) & 1) for mp in st)
        if (c0_id, c1_min) in ext_q5_pairs: ext_c1_indices.add(ri)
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

S_mid = [i for i in S_enum if i not in sf_set]; Out = [i for i in range(N4) if i not in se_set]; Kf = len(S_flag)
out_by_p = {p: [i for i in Out if pop_q4[i] == p] for p in range(17)}
mid_by_p = {p: [i for i in S_mid if pop_q4[i] == p] for p in range(17)}
sf_by_p = {p: [idx for idx, cid in enumerate(S_flag) if pop_q4[cid] == p] for p in range(17)}
out_ps = sorted(p for p, v in out_by_p.items() if v)
mid_ps = sorted(p for p, v in mid_by_p.items() if v)
sf_ps = sorted(p for p, v in sf_by_p.items() if v)
b3_dims = [len(wt) for _, _, wt, _ in active_q3]
b3_offs = np.cumsum([0] + [d*d for d in b3_dims]); tot_q3_vars = int(b3_offs[-1])
P4_np = [np.array([[float(x) for x in row] for row in P], dtype=float) if P else None for P in q4_P]
P3_np = [np.array([[float(x) for x in row] for row in P], dtype=float) if P else None for P in q3_P]

ONE_THIRD = 1.0 / 3.0
nonext_mask_all = np.ones(n_c1, dtype=bool)
for ri in ext_c1_indices: nonext_mask_all[ri] = False

scores = b4_val[c1_f].mean(axis=1)
active_c1 = sorted(set(list(np.argsort(-scores)[:900])) | ext_c1_indices)
active_set = set(active_c1)

print("\n=== SOLVING STRICTLY INTERIOR SDP WITH COMPLETE SUPER-TWISTED NULLSPACE ===", flush=True)
for it in range(10):
    t_margin = cp.Variable()
    Qs4, Qts4 = [], []
    for (nf, _), P in zip(q4_blocks, P4_np):
        if P is None: Qs4.append(np.zeros((nf, nf))); Qts4.append(None)
        else:
            d = P.shape[0]; Qt = cp.Variable((d, d), symmetric=True); Qts4.append(Qt); Qs4.append(P.T @ Qt @ P)
    Qs3, Qts3 = [], []
    for d, P in zip(b3_dims, P3_np):
        if P is None: Qs3.append(np.zeros((d, d))); Qts3.append(None)
        else:
            dp = P.shape[0]; Qt = cp.Variable((dp, dp), symmetric=True); Qts3.append(Qt); Qs3.append(P.T @ Qt @ P)
    uF = cp.Variable(Kf, nonneg=True)
    B4 = np.array(obj_w5, dtype=float)
    for (nf, A), Q in zip(q4_blocks, Qs4):
        if isinstance(Q, np.ndarray): continue
        B4 = B4 + A.reshape(N4, nf*nf) @ cp.vec(Q, order='C')
    cons = [t_margin <= 0.01]
    for Qt in Qts4 + Qts3:
        if Qt is not None:
            cons.append(Qt - t_margin * np.eye(Qt.shape[0]) >> 0)
            cons.append(cp.trace(Qt) <= 50.0)
    for bi, Q in enumerate(Qs3):
        if isinstance(Q, np.ndarray): continue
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
                cons.append(rhs <= 10.0 * ONE_THIRD - 10.0 * t_margin)
    n_act = len(active_c1)
    rows_b4, cols_b4, vals_b4 = [], [], []
    rows_q3, cols_q3, vals_q3 = [], [], []
    is_ext_mask = np.array([ri in ext_c1_indices for ri in active_c1], dtype=bool)
    for idx_r, ri in enumerate(active_c1):
        for cid in c1_f[ri]: rows_b4.append(idx_r); cols_b4.append(int(cid)); vals_b4.append(0.1)
        for bi, ia, ib in c1_q3[ri]:
            acts = blk_stab_acts[bi]; w = 1.0 / (40.0 * len(acts)); d = b3_dims[bi]; off = int(b3_offs[bi])
            for act_p in acts:
                rows_q3.append(idx_r); cols_q3.append(off + act_p[ia]*d + act_p[ib]); vals_q3.append(w)
    expr_c1 = sp.csc_matrix((vals_b4, (rows_b4, cols_b4)), shape=(n_act, N4)) @ B4
    if tot_q3_vars > 0 and rows_q3:
        q3_vecs_cp = [cp.vec(Q, order='C') if not isinstance(Q, np.ndarray) else np.zeros(d*d) for Q, d in zip(Qs3, b3_dims)]
        expr_c1 = expr_c1 + sp.csc_matrix((vals_q3, (rows_q3, cols_q3)), shape=(n_act, tot_q3_vars)) @ cp.hstack(q3_vecs_cp)
    ext_loc = np.where(is_ext_mask)[0]; ne_loc = np.where(~is_ext_mask)[0]
    cons.append(expr_c1[ext_loc] <= ONE_THIRD)
    cons.append(expr_c1[ne_loc] <= ONE_THIRD - t_margin)
    prob = cp.Problem(cp.Maximize(t_margin), cons)
    prob.solve(solver=cp.CLARABEL)
    tv = float(t_margin.value) if t_margin.value is not None else -1.0
    b4_cur = B4.value
    Q3_cur = [np.mean([(Q.value if not isinstance(Q, np.ndarray) else Q)[np.ix_(a, a)] for a in blk_stab_acts[bi]], axis=0) for bi, Q in enumerate(Qs3)]
    sc = b4_cur[c1_f].sum(axis=1) / 10.0
    for ri, q3l in enumerate(c1_q3):
        if q3l:
            s3 = 0.0
            for bi, ia, ib in q3l: s3 += Q3_cur[bi][ia, ib]
            sc[ri] += s3 / 40.0
    max_nonext = float(sc[nonext_mask_all].max())
    viol_idx = [int(i) for i in np.where((sc > ONE_THIRD - max(tv, 0.0) + 1e-6) & nonext_mask_all)[0] if int(i) not in active_set]
    print(f"  it={it}: status={prob.status:10s} t_margin={tv:+.6e} max_nonext={max_nonext:.10f} viol={len(viol_idx)}", flush=True)
    if not viol_idx and max_nonext <= ONE_THIRD - max(tv, 0.0) + 1e-6:
        Qt4_vals = [Qt.value if Qt is not None else None for Qt in Qts4]
        Qt3_vals = [Qt.value if Qt is not None else None for Qt in Qts3]
        uF_val = uF.value
        break
    viol_idx.sort(key=lambda i: -sc[i])
    for i in viol_idx[:300]: active_c1.append(i); active_set.add(i)

print(f"\n*** FINAL t_margin = {tv:+.8e} ***", flush=True)
for bi, Qt in enumerate(Qt4_vals):
    if Qt is not None:
        ev = np.linalg.eigvalsh(Qt)
        if ev.min() < 1e-5: print(f"  Zero left Qt4[{bi}] dim={Qt.shape[0]} min_ev={ev.min():.2e} n_zero={int((ev<1e-5).sum())}")
for bi, Qt in enumerate(Qt3_vals):
    if Qt is not None:
        ev = np.linalg.eigvalsh(Qt)
        if ev.min() < 1e-5: print(f"  Zero left Qt3[{bi}] tid={active_q3[bi][0]} dim={Qt.shape[0]} min_ev={ev.min():.2e} n_zero={int((ev<1e-5).sum())}")

if tv > 1e-5:
    print("\n============================================================")
    print("*** STRICT INTERIORITY ACHIEVED!! EXECUTING EXACT RATIONAL LDL^T ROUNDING!! ***")
    print("============================================================", flush=True)
    # Only enforce EXACT equality == 1/3 on extremal reps that are ACTUALLY tight in the SDP (> 1/3 - 1e-4)!
    # (Any ext rep strictly below 1/3 - 1e-4 already has huge slack and stays strictly < 1/3 after rounding!)
    tight_ext_list = [ri for ri in sorted(ext_c1_indices) if sc[ri] > ONE_THIRD - 1e-4]
    slack_ext_list = [ri for ri in sorted(ext_c1_indices) if sc[ri] <= ONE_THIRD - 1e-4]
    print(f"Extremal reps breakdown: {len(tight_ext_list)} tight (== 1/3), {len(slack_ext_list)} strictly slack (< 1/3)!", flush=True)
    var_info = []
    for bi, P in enumerate(q4_P):
        d = len(P)
        for i in range(d):
            for j in range(i, d): var_info.append(('q4', bi, i, j))
    for bi, P in enumerate(q3_P):
        d = len(P)
        for i in range(d):
            for j in range(i, d): var_info.append(('q3', bi, i, j))
    n_vars = len(var_info); ext_list = tight_ext_list
    D_r = 1000000
    x_init = [Fraction(int(round((Qt4_vals[bi][i, j] if kind == 'q4' else Qt3_vals[bi][i, j]) * D_r)), D_r) for kind, bi, i, j in var_info]

    ext_q4_list = sorted(ext_q4_set)
    PA_q4 = {}
    for bi, P in enumerate(q4_P):
        d = len(P)
        if d == 0: continue
        nf, Ai = q4_blocks_int[bi]
        for hid in ext_q4_list:
            A_h = Ai[hid]
            tmp = [[sum(P[r][k] * int(A_h[k, c]) for k in range(nf) if P[r][k] != 0 and A_h[k, c] != 0) for c in range(nf)] for r in range(d)]
            M = [[sum(tmp[r][k] * P[c][k] for k in range(nf) if tmp[r][k] != 0 and P[c][k] != 0) / 384 for c in range(d)] for r in range(d)]
            PA_q4[(bi, hid)] = M

    C_rows, rhs_list = [], []
    for ri in ext_list:
        row = [Fraction(0)] * n_vars
        obj_r = sum(Fraction(obj_w5_int[int(cid)], 8) for cid in c1_f[ri]) / 10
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
                row[vi] = val / 10
            else:
                P = q3_P[bi]; val = Fraction(0)
                for (b2, a, b), w in q3_cnt.items():
                    if b2 != bi: continue
                    val += w * (P[i][a] * P[i][b] if i == j else P[i][a] * P[j][b] + P[j][a] * P[i][b])
                row[vi] = val
        C_rows.append(row)

    res = [rhs_list[r] - sum(C_rows[r][j] * x_init[j] for j in range(n_vars) if C_rows[r][j] != 0) for r in range(len(ext_list))]
    print(f"Max initial rounding residual on {len(ext_list)} tight reps: {max(abs(float(x)) for x in res):.3e}", flush=True)
    C_np = np.array([[float(x) for x in row] for row in C_rows], dtype=float)
    _, s_svd, _ = np.linalg.svd(C_np)
    print(f"Singular values > 1e-12: {int((s_svd > 1e-12).sum())}, smallest = {s_svd[s_svd > 1e-12][-1]:.3e}", flush=True)
    _, _, col_piv = qr(C_np, pivoting=True)
    piv_order = list(col_piv)
    M_eq = [[C_rows[r][c] for c in piv_order] + [res[r]] for r in range(len(ext_list))]
    m_eq = len(M_eq); piv_cols_ord = []; rr = 0
    for c in range(n_vars):
        if rr >= m_eq: break
        piv = next((i for i in range(rr, m_eq) if M_eq[i][c] != 0), None)
        if piv is None: continue
        M_eq[rr], M_eq[piv] = M_eq[piv], M_eq[rr]
        inv = Fraction(1) / M_eq[rr][c]
        M_eq[rr] = [x * inv for x in M_eq[rr]]
        for i in range(m_eq):
            if i != rr and M_eq[i][c] != 0:
                f = M_eq[i][c]
                M_eq[i] = [M_eq[i][j] - f * M_eq[rr][j] for j in range(n_vars + 1)]
        piv_cols_ord.append(c); rr += 1
    incons = [i for i in range(rr, m_eq) if M_eq[i][n_vars] != 0]
    print(f"Exact RREF rank={len(piv_cols_ord)}, inconsistent={len(incons)}", flush=True)
    assert len(incons) == 0, f"Inconsistent extremal equalities: {incons}"
    x_exact = list(x_init); max_dx = 0.0
    for row_i, pc in enumerate(piv_cols_ord):
        dx = M_eq[row_i][n_vars]; x_exact[piv_order[pc]] += dx
        max_dx = max(max_dx, abs(float(dx)))
    print(f"Exact RREF rank={len(piv_cols_ord)}, max |dx| = {max_dx:.3e} (vs t_margin = {tv:.3e})", flush=True)

    Qt4_ex = [[[Fraction(0)] * len(P) for _ in range(len(P))] if P else None for P in q4_P]
    Qt3_ex = [[[Fraction(0)] * len(P) for _ in range(len(P))] if P else None for P in q3_P]
    for vi, (kind, bi, i, j) in enumerate(var_info):
        val = x_exact[vi]
        if kind == 'q4': Qt4_ex[bi][i][j] = val; Qt4_ex[bi][j][i] = val
        else: Qt3_ex[bi][i][j] = val; Qt3_ex[bi][j][i] = val

    # 1. Exact LDL^T check!
    for bi, M in enumerate(Qt4_ex):
        if M is None: continue
        L, D, err = exact_ldlt(M)
        assert L is not None, f"Qt4[{bi}] failed LDL^T at {D}: {err}"
    for bi, M in enumerate(Qt3_ex):
        if M is None: continue
        L, D, err = exact_ldlt(M)
        assert L is not None, f"Qt3[{bi}] failed LDL^T at {D}: {err}"
    print("PASS 1: ALL REDUCED BLOCKS 100% STRICTLY POSITIVE DEFINITE (EXACT RATIONAL LDL^T, D > 0)!!", flush=True)

    # 2. Exact B4 and Q3bar
    B4_ex = [Fraction(obj_w5_int[hid], 8) for hid in range(N4)]
    for bi, M in enumerate(Qt4_ex):
        if M is None: continue
        P = q4_P[bi]; d = len(P); nf, Ai = q4_blocks_int[bi]
        MP = [[sum(M[r][c] * P[c][j] for c in range(d)) for j in range(nf)] for r in range(d)]
        Q = [[sum(P[r][i] * MP[r][j] for r in range(d)) for j in range(nf)] for i in range(nf)]
        for hid in range(N4):
            A_h = Ai[hid]; s_val = Fraction(0)
            for i in range(nf):
                for j in range(nf):
                    if A_h[i, j]: s_val += int(A_h[i, j]) * Q[i][j]
            B4_ex[hid] += s_val / 384
    Q3bar_ex = []
    for bi, M in enumerate(Qt3_ex):
        nf = b3_dims[bi]
        if M is None: Q3bar_ex.append([[Fraction(0)] * nf for _ in range(nf)]); continue
        P = q3_P[bi]; d = len(P)
        MP = [[sum(M[r][c] * P[c][j] for c in range(d)) for j in range(nf)] for r in range(d)]
        Q = [[sum(P[r][i] * MP[r][j] for r in range(d)) for j in range(nf)] for i in range(nf)]
        acts = blk_stab_acts[bi]; nst = len(acts)
        Q3bar_ex.append([[sum(Q[a[i]][a[j]] for a in acts) / nst for j in range(nf)] for i in range(nf)])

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
    tight_set = set(tight_ext_list)
    n_eq_ext, n_bad_ext, n_bad_nonext = 0, 0, 0
    max_nonext_int = -10**200
    for ri in range(n_c1):
        s_val = sum(B4_int[int(cid)] for cid in c1_f[ri])
        for bi, ia, ib in c1_q3[ri]: s_val += Q3_int[bi][ia][ib]
        if ri in tight_set:
            if s_val == TARGET: n_eq_ext += 1
            else: n_bad_ext += 1
        else:
            if s_val > max_nonext_int: max_nonext_int = s_val
            if s_val >= TARGET: n_bad_nonext += 1
    assert n_eq_ext == len(tight_set) and n_bad_ext == 0 and n_bad_nonext == 0
    print(f"======================================================================")
    print(f"*** HISTORIC EXACT ZERO-EPSILON PROOF OF lambda(W_5, 3) = 1/3 VERIFIED!! ***")
    print(f"  All {n_eq_ext}/{len(tight_set)} tight super-twisted Case-1 reps == 1/3 EXACTLY!")
    print(f"  All {n_c1 - len(tight_set)}/{n_c1 - len(tight_set)} remaining Case-1 reps < 1/3 STRICTLY! (gap = {float(Fraction(TARGET - max_nonext_int, 120 * L_c)):+.4e})")
    print(f"  All Case-2 configs < 1/3 STRICTLY! (gap = {float(Fraction(1,3) - max_case2):+.4e})")
    print(f"======================================================================", flush=True)
    os.makedirs("certs", exist_ok=True)
    cert = {
        "target": "W_5",
        "bound_exact": "1/3",
        "S_flag": S_flag,
        "S_enum": S_enum,
        "ext_q4_set": sorted(ext_q4_set),
        "n_ext_case1": 66,
        "q4_specs": q4_specs,
        "q4_P": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in P] for P in q4_P],
        "Qt4": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in M] if M is not None else None for M in Qt4_ex],
        "q3_tids": [tid for tid, _, _, _ in active_q3],
        "q3_P": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in P] for P in q3_P],
        "Qt3": [[[f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in row] for row in M] if M is not None else None for M in Qt3_ex],
        "uF": [f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator) for x in uF_ex],
    }
    with open("certs/cert_w5_exact_1_3.json", "w") as f:
        json.dump(cert, f)
    print(f"SAVED certs/cert_w5_exact_1_3.json ({os.path.getsize('certs/cert_w5_exact_1_3.json')/1024:.1f} KB)!", flush=True)

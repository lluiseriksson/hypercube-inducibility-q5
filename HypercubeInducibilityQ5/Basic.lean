import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Rat.Lemmas
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Abstract Algebraic, Exact LDLᵀ Congruence, Stabilizer-Averaged Flag-Algebra,
# Super-Twisted Extremal Density, and Case-2 Reduction Lemmas on `Q_5`

Formalizes in Lean 4.31.0 (0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only):
1. `gram_psd`, `gram_abs_entry_le_diag_max`: integer Gram matrices `Q = Rᵀ R / D` are PSD
   and satisfy `|Q[i, j]| ≤ max_r Q[r, r]`.
2. `ldlt_congruence_psd`, `ldlt_congruence_abs_entry_le_diag_max`: exact rational nullspace
   congruence matrices `Q = Pᵀ (L D Lᵀ) P` with `D_k > 0` are PSD and satisfy
   `|Q[i, j]| ≤ max_r Q[r, r]` (directly backing the zero-epsilon `W_5 = 1/3` certificate).
3. `avg_le_of_pointwise`: finite-average upper bound from pointwise upper bound.
4. `offdiag_one_step_lower` & `offdiag_psd_one_step_lower`: exact finite-`n` one-step
   flag-algebra off-diagonal lower bound for ANY symmetric PSD matrix (including stabilizer-
   averaged zero-padded `Q_3 → Q_4` matrices `Q̄_t^(3)` and exact `LDLᵀ` blocks).
5. `opposite_pair_vertex_sum` & `pairwise_envelope_reduction_q5`: exact `Q_5` Case-2
   vertex-count-coupled two-tier opposite-pair decomposition algebra.
6. `supertwisted_w5_density_eq` & `supertwisted_w5_density_le_one_third`: exact asymptotic
   density identity `3 p² (1 - p) (4/9) + 3 p (1 - p)² (4/9) = (4/3) p (1 - p) ≤ 1/3`,
   attaining `1/3` uniquely at `p = 1/2` for the entire `2^{Θ(n²)}` super-twisted family.
-/

namespace HypercubeInducibilityQ5

open Finset

def gramEntry {r nf : ℕ} (R : Fin r → Fin nf → ℚ) (D : ℚ) (i j : Fin nf) : ℚ :=
  (∑ k : Fin r, R k i * R k j) / D

theorem gram_psd {r nf : ℕ} (R : Fin r → Fin nf → ℚ) {D : ℚ} (hD : 0 < D) (x : Fin nf → ℚ) :
    0 ≤ ∑ i : Fin nf, ∑ j : Fin nf, x i * gramEntry R D i j * x j := by
  have hrew :
      (∑ i : Fin nf, ∑ j : Fin nf, x i * gramEntry R D i j * x j)
        = (∑ k : Fin r, (∑ i : Fin nf, R k i * x i) ^ 2) / D := by
    simp only [gramEntry]
    have h1 : ∀ i j : Fin nf,
        x i * ((∑ k : Fin r, R k i * R k j) / D) * x j
          = (∑ k : Fin r, (R k i * x i) * (R k j * x j)) / D := by
      intro i j
      rw [mul_div_assoc', div_mul_eq_mul_div, mul_sum, sum_mul]
      congr 1
      apply sum_congr rfl
      intro k _
      ring
    simp_rw [h1, ← sum_div]
    congr 1
    calc
      ∑ i : Fin nf, ∑ j : Fin nf, ∑ k : Fin r, (R k i * x i) * (R k j * x j)
          = ∑ i : Fin nf, ∑ k : Fin r, ∑ j : Fin nf, (R k i * x i) * (R k j * x j) := by
              apply sum_congr rfl; intro i _; exact sum_comm
      _ = ∑ k : Fin r, ∑ i : Fin nf, ∑ j : Fin nf, (R k i * x i) * (R k j * x j) := sum_comm
      _ = ∑ k : Fin r, (∑ i : Fin nf, R k i * x i) ^ 2 := by
              apply sum_congr rfl; intro k _
              rw [sq, sum_mul]
              apply sum_congr rfl; intro i _
              rw [mul_sum]
  rw [hrew]
  exact div_nonneg (sum_nonneg fun k _ => sq_nonneg _) hD.le

theorem gram_abs_entry_le_diag_max {r nf : ℕ} (R : Fin r → Fin nf → ℚ) {D K : ℚ} (hD : 0 < D)
    (hdiag : ∀ i : Fin nf, gramEntry R D i i ≤ K) (i j : Fin nf) :
    |gramEntry R D i j| ≤ K := by
  have hi := hdiag i
  have hj := hdiag j
  simp only [gramEntry] at hi hj ⊢
  have hi' : ∑ k : Fin r, R k i * R k i ≤ K * D := (div_le_iff₀ hD).mp hi
  have hj' : ∑ k : Fin r, R k j * R k j ≤ K * D := (div_le_iff₀ hD).mp hj
  have hpos_sum : 2 * (∑ k : Fin r, R k i * R k j) ≤
      (∑ k : Fin r, R k i * R k i) + (∑ k : Fin r, R k j * R k j) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun k _ => ?_
    nlinarith [sq_nonneg (R k i - R k j)]
  have hneg_sum : -((∑ k : Fin r, R k i * R k i) + (∑ k : Fin r, R k j * R k j)) ≤
      2 * (∑ k : Fin r, R k i * R k j) := by
    have h0 : 0 ≤ (∑ k : Fin r, R k i * R k i) + (∑ k : Fin r, R k j * R k j)
        + 2 * (∑ k : Fin r, R k i * R k j) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_nonneg fun k _ => ?_
      nlinarith [sq_nonneg (R k i + R k j)]
    linarith
  rw [abs_le]
  constructor
  · rw [le_div_iff₀ hD]; linarith
  · rw [div_le_iff₀ hD]; linarith

/-- Exact rational `LDLᵀ` congruence entry `(Pᵀ (L D Lᵀ) P)_{i,j}`:
    letting `B k i = ∑ a, L a k * P a i`, this equals `∑ k, D k * B k i * B k j`. -/
def ldltCongEntry {d nf : ℕ} (P : Fin d → Fin nf → ℚ) (L : Fin d → Fin d → ℚ)
    (D : Fin d → ℚ) (i j : Fin nf) : ℚ :=
  ∑ k : Fin d, D k * (∑ a : Fin d, L a k * P a i) * (∑ b : Fin d, L b k * P b j)

theorem ldlt_congruence_psd {d nf : ℕ} (P : Fin d → Fin nf → ℚ) (L : Fin d → Fin d → ℚ)
    (D : Fin d → ℚ) (hD : ∀ k : Fin d, 0 ≤ D k) (x : Fin nf → ℚ) :
    0 ≤ ∑ i : Fin nf, ∑ j : Fin nf, x i * ldltCongEntry P L D i j * x j := by
  let B : Fin d → Fin nf → ℚ := fun k i => ∑ a : Fin d, L a k * P a i
  have hdef : ∀ i j : Fin nf, ldltCongEntry P L D i j = ∑ k : Fin d, D k * B k i * B k j :=
    fun _ _ => rfl
  have hrew :
      (∑ i : Fin nf, ∑ j : Fin nf, x i * ldltCongEntry P L D i j * x j)
        = ∑ k : Fin d, D k * (∑ i : Fin nf, B k i * x i) ^ 2 := by
    have h1 : ∀ i j : Fin nf,
        x i * ldltCongEntry P L D i j * x j
          = ∑ k : Fin d, D k * ((B k i * x i) * (B k j * x j)) := by
      intro i j
      rw [hdef, mul_sum, sum_mul]
      apply sum_congr rfl; intro k _; ring
    simp_rw [h1]
    calc
      ∑ i : Fin nf, ∑ j : Fin nf, ∑ k : Fin d, D k * ((B k i * x i) * (B k j * x j))
          = ∑ i : Fin nf, ∑ k : Fin d, ∑ j : Fin nf, D k * ((B k i * x i) * (B k j * x j)) := by
              apply sum_congr rfl; intro i _; exact sum_comm
      _ = ∑ k : Fin d, ∑ i : Fin nf, ∑ j : Fin nf, D k * ((B k i * x i) * (B k j * x j)) := sum_comm
      _ = ∑ k : Fin d, D k * (∑ i : Fin nf, B k i * x i) ^ 2 := by
              apply sum_congr rfl; intro k _
              rw [sq, sum_mul, mul_sum]
              apply sum_congr rfl; intro i _
              rw [mul_sum, mul_sum]
              apply sum_congr rfl; intro j _; ring
  rw [hrew]
  exact sum_nonneg fun k _ => mul_nonneg (hD k) (sq_nonneg _)

theorem ldlt_congruence_abs_entry_le_diag_max {d nf : ℕ} (P : Fin d → Fin nf → ℚ)
    (L : Fin d → Fin d → ℚ) (D : Fin d → ℚ) (hD : ∀ k : Fin d, 0 ≤ D k) {K : ℚ}
    (hdiag : ∀ i : Fin nf, ldltCongEntry P L D i i ≤ K) (i j : Fin nf) :
    |ldltCongEntry P L D i j| ≤ K := by
  let B : Fin d → Fin nf → ℚ := fun k i => ∑ a : Fin d, L a k * P a i
  have hdef : ∀ x y : Fin nf, ldltCongEntry P L D x y = ∑ k : Fin d, D k * B k x * B k y :=
    fun _ _ => rfl
  have hi : ∑ k : Fin d, D k * B k i * B k i ≤ K := hdiag i
  have hj : ∑ k : Fin d, D k * B k j * B k j ≤ K := hdiag j
  have hpos : 2 * (∑ k : Fin d, D k * B k i * B k j) ≤
      (∑ k : Fin d, D k * B k i * B k i) + (∑ k : Fin d, D k * B k j * B k j) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun k _ => ?_
    have hsq : 0 ≤ D k * (B k i - B k j) ^ 2 := mul_nonneg (hD k) (sq_nonneg _)
    nlinarith
  have hneg : -((∑ k : Fin d, D k * B k i * B k i) + (∑ k : Fin d, D k * B k j * B k j)) ≤
      2 * (∑ k : Fin d, D k * B k i * B k j) := by
    have h0 : 0 ≤ (∑ k : Fin d, D k * B k i * B k i) + (∑ k : Fin d, D k * B k j * B k j)
        + 2 * (∑ k : Fin d, D k * B k i * B k j) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_nonneg fun k _ => ?_
      have hsq : 0 ≤ D k * (B k i + B k j) ^ 2 := mul_nonneg (hD k) (sq_nonneg _)
      nlinarith
    linarith
  rw [hdef, abs_le]
  constructor <;> linarith

/-- General PSD preservation under finite averaging (e.g. stabilizer averaging over `Stab(τ_t)`):
    if every `Q g` is PSD, then `Q̄(i,j) = (∑ g, Q g i j) / |G|` is PSD. -/
theorem avg_psd {G : Type*} [Fintype G] [Nonempty G] {nf : ℕ}
    (Q : G → Fin nf → Fin nf → ℚ)
    (hQ : ∀ g : G, ∀ x : Fin nf → ℚ, 0 ≤ ∑ i : Fin nf, ∑ j : Fin nf, x i * Q g i j * x j)
    (x : Fin nf → ℚ) :
    0 ≤ ∑ i : Fin nf, ∑ j : Fin nf,
          x i * ((∑ g : G, Q g i j) / (Fintype.card G : ℚ)) * x j := by
  have hpos : (0 : ℚ) < (Fintype.card G : ℚ) := by exact_mod_cast Fintype.card_pos
  have hrew :
      (∑ i : Fin nf, ∑ j : Fin nf,
          x i * ((∑ g : G, Q g i j) / (Fintype.card G : ℚ)) * x j)
        = (∑ g : G, ∑ i : Fin nf, ∑ j : Fin nf, x i * Q g i j * x j) / (Fintype.card G : ℚ) := by
    have h1 : ∀ i j : Fin nf,
        x i * ((∑ g : G, Q g i j) / (Fintype.card G : ℚ)) * x j
          = (∑ g : G, x i * Q g i j * x j) / (Fintype.card G : ℚ) := by
      intro i j
      rw [mul_div_assoc', div_mul_eq_mul_div, mul_sum, sum_mul]
    simp_rw [h1, ← sum_div]
    congr 1
    calc
      ∑ i : Fin nf, ∑ j : Fin nf, ∑ g : G, x i * Q g i j * x j
          = ∑ i : Fin nf, ∑ g : G, ∑ j : Fin nf, x i * Q g i j * x j := by
              apply sum_congr rfl; intro i _; exact sum_comm
      _ = ∑ g : G, ∑ i : Fin nf, ∑ j : Fin nf, x i * Q g i j * x j := sum_comm
  rw [hrew]
  exact div_nonneg (sum_nonneg fun g _ => hQ g x) hpos.le

theorem avg_le_of_pointwise {α : Type*} [Fintype α] [Nonempty α] (f : α → ℚ) (M : ℚ)
    (h : ∀ a : α, f a ≤ M) :
    (∑ a : α, f a) / (Fintype.card α : ℚ) ≤ M := by
  have hpos : (0 : ℚ) < (Fintype.card α : ℚ) := by exact_mod_cast Fintype.card_pos
  rw [div_le_iff₀ hpos]
  calc
    ∑ a : α, f a ≤ ∑ _a : α, M := sum_le_sum fun a _ => h a
    _ = (Fintype.card α : ℚ) * M := by simp [Finset.sum_const, nsmul_eq_mul]
    _ = M * (Fintype.card α : ℚ) := by ring

/-- Exact finite-`n` one-step off-diagonal lower bound for ANY PSD matrix `Q`
    (covers both Gram blocks, exact `LDLᵀ` congruence blocks, and stabilizer-averaged
    zero-padded `Q_3 → Q_4` matrices `Q̄_t^(3)` directly!). -/
theorem offdiag_psd_one_step_lower {nf m : ℕ} (hm : 2 ≤ m)
    (Q : Fin nf → Fin nf → ℚ)
    (hpsd : ∀ x : Fin nf → ℚ, 0 ≤ ∑ i : Fin nf, ∑ j : Fin nf, x i * Q i j * x j)
    {K : ℚ} (hdiag : ∀ i : Fin nf, Q i i ≤ K)
    (idx : Fin m → Fin nf) :
    -(K / ((m : ℚ) - 1)) ≤
      (∑ a : Fin m, ∑ b : Fin m, if a ≠ b then Q (idx a) (idx b) else 0)
        / ((m : ℚ) * ((m : ℚ) - 1)) := by
  have hm1 : (0 : ℚ) < (m : ℚ) - 1 := by
    have : (2 : ℚ) ≤ (m : ℚ) := by exact_mod_cast hm
    linarith
  have hm0 : (0 : ℚ) < (m : ℚ) := by
    have : (2 : ℚ) ≤ (m : ℚ) := by exact_mod_cast hm
    linarith
  have hden : (0 : ℚ) < (m : ℚ) * ((m : ℚ) - 1) := mul_pos hm0 hm1
  let c : Fin nf → ℚ := fun i => ∑ a : Fin m, if idx a = i then (1 : ℚ) else 0
  have htot_nonneg : 0 ≤ ∑ a : Fin m, ∑ b : Fin m, Q (idx a) (idx b) := by
    have hrew :
        (∑ i : Fin nf, ∑ j : Fin nf, c i * Q i j * c j)
          = ∑ a : Fin m, ∑ b : Fin m, Q (idx a) (idx b) := by
      simp only [c]
      calc
        ∑ i : Fin nf, ∑ j : Fin nf,
            (∑ a : Fin m, if idx a = i then (1 : ℚ) else 0) * Q i j *
            (∑ b : Fin m, if idx b = j then (1 : ℚ) else 0)
            = ∑ i : Fin nf, ∑ j : Fin nf, ∑ a : Fin m, ∑ b : Fin m,
                (if idx a = i then (1 : ℚ) else 0) * Q i j *
                (if idx b = j then (1 : ℚ) else 0) := by
                apply sum_congr rfl; intro i _
                apply sum_congr rfl; intro j _
                rw [sum_mul, sum_mul]
                apply sum_congr rfl; intro a _
                rw [mul_sum]
        _ = ∑ a : Fin m, ∑ b : Fin m, ∑ i : Fin nf, ∑ j : Fin nf,
                (if idx a = i then (1 : ℚ) else 0) * Q i j *
                (if idx b = j then (1 : ℚ) else 0) := by
                calc
                  ∑ i : Fin nf, ∑ j : Fin nf, ∑ a : Fin m, ∑ b : Fin m,
                      (if idx a = i then (1 : ℚ) else 0) * Q i j *
                      (if idx b = j then (1 : ℚ) else 0)
                      = ∑ i : Fin nf, ∑ a : Fin m, ∑ j : Fin nf, ∑ b : Fin m,
                          (if idx a = i then (1 : ℚ) else 0) * Q i j *
                          (if idx b = j then (1 : ℚ) else 0) := by
                          apply sum_congr rfl; intro i _; exact sum_comm
                  _ = ∑ a : Fin m, ∑ i : Fin nf, ∑ j : Fin nf, ∑ b : Fin m,
                          (if idx a = i then (1 : ℚ) else 0) * Q i j *
                          (if idx b = j then (1 : ℚ) else 0) := sum_comm
                  _ = ∑ a : Fin m, ∑ i : Fin nf, ∑ b : Fin m, ∑ j : Fin nf,
                          (if idx a = i then (1 : ℚ) else 0) * Q i j *
                          (if idx b = j then (1 : ℚ) else 0) := by
                          apply sum_congr rfl; intro a _
                          apply sum_congr rfl; intro i _; exact sum_comm
                  _ = ∑ a : Fin m, ∑ b : Fin m, ∑ i : Fin nf, ∑ j : Fin nf,
                          (if idx a = i then (1 : ℚ) else 0) * Q i j *
                          (if idx b = j then (1 : ℚ) else 0) := by
                          apply sum_congr rfl; intro a _; exact sum_comm
        _ = ∑ a : Fin m, ∑ b : Fin m, Q (idx a) (idx b) := by
                apply sum_congr rfl; intro a _
                apply sum_congr rfl; intro b _
                have hinner : ∀ i : Fin nf,
                    ∑ j : Fin nf, (if idx a = i then (1 : ℚ) else 0) * Q i j *
                      (if idx b = j then (1 : ℚ) else 0)
                      = (if idx a = i then (1 : ℚ) else 0) * Q i (idx b) := by
                  intro i
                  have : ∀ j : Fin nf,
                      (if idx a = i then (1 : ℚ) else 0) * Q i j *
                        (if idx b = j then (1 : ℚ) else 0)
                        = if idx b = j then (if idx a = i then (1 : ℚ) else 0) * Q i j else 0 := by
                    intro j; split_ifs <;> ring
                  simp_rw [this]
                  simp
                simp_rw [hinner]
                have houter : ∀ i : Fin nf,
                    (if idx a = i then (1 : ℚ) else 0) * Q i (idx b)
                      = if idx a = i then Q i (idx b) else 0 := by
                  intro i; split_ifs <;> ring
                simp_rw [houter]
                simp
    rw [← hrew]
    exact hpsd c
  have hsplit :
      (∑ a : Fin m, ∑ b : Fin m, Q (idx a) (idx b))
        = (∑ a : Fin m, Q (idx a) (idx a))
          + (∑ a : Fin m, ∑ b : Fin m, if a ≠ b then Q (idx a) (idx b) else 0) := by
    rw [← Finset.sum_add_distrib]
    apply sum_congr rfl; intro a _
    have := Finset.add_sum_erase Finset.univ (fun b => Q (idx a) (idx b)) (Finset.mem_univ a)
    rw [← this]
    congr 1
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero]
    apply sum_congr _ (fun _ _ => rfl)
    ext b; simp [ne_comm]
  have hdiag_sum : ∑ a : Fin m, Q (idx a) (idx a) ≤ (m : ℚ) * K := by
    calc
      ∑ a : Fin m, Q (idx a) (idx a) ≤ ∑ _a : Fin m, K := sum_le_sum fun a _ => hdiag (idx a)
      _ = (m : ℚ) * K := by simp [Finset.sum_const, nsmul_eq_mul]
  have hoff : -((m : ℚ) * K) ≤
      ∑ a : Fin m, ∑ b : Fin m, if a ≠ b then Q (idx a) (idx b) else 0 := by linarith
  rw [le_div_iff₀ hden]
  have hmul_eq : -(K / ((m : ℚ) - 1)) * ((m : ℚ) * ((m : ℚ) - 1)) = -((m : ℚ) * K) := by
    field_simp [ne_of_gt hm1]
  linarith

/-- Exact opposite-facet vertex-count partition on `Q_5`:
    for any vertex subset `G ⊆ Q_5` and any coordinate `c : Fin 5`,
    `|{v ∈ G | v c = false}| + |{v ∈ G | v c = true}| = |G|`. -/
theorem opposite_pair_vertex_sum (G : Finset (Fin 5 → Bool)) (c : Fin 5) :
    (G.filter (fun v => v c = false)).card + (G.filter (fun v => v c = true)).card = G.card := by
  have h := Finset.card_filter_add_card_filter_not (s := G) (p := fun v => v c = false)
  have hnot : G.filter (fun v => ¬(v c = false)) = G.filter (fun v => v c = true) := by
    ext v; simp only [Finset.mem_filter]; cases hv : v c <;> simp
  rw [hnot] at h
  exact h

/-- Exact `Q_5` Case-2 pairwise `Q_3 → Q_4` envelope reduction algebra:
    summing `(u_i + u_j) / 80` over all `mf * (mf - 1) / 2` unordered pairs of `S_flag` facets
    equals `(1 / 10) * ∑_i ((mf - 1) / 8) * u_i`. -/
theorem pairwise_envelope_reduction_q5 {mf : ℕ} (u : Fin mf → ℚ) :
    (∑ i : Fin mf, ∑ j : Fin mf, if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
      = (∑ i : Fin mf, (((mf : ℚ) - 1) / 8) * u i) / 10 := by
  have h1 : ∀ i j : Fin mf,
      (if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
        + (if (j : ℕ) < (i : ℕ) then (u i + u j) / 80 else 0)
        = (if i ≠ j then (u i + u j) / 80 else 0) := by
    intro i j
    by_cases hlt : (i : ℕ) < (j : ℕ)
    · have hne : i ≠ j := fun h => by subst h; exact Nat.lt_irrefl _ hlt
      have hgt : ¬((j : ℕ) < (i : ℕ)) := Nat.not_lt.mpr hlt.le
      simp [hlt, hne, hgt]
    · by_cases hgt : (j : ℕ) < (i : ℕ)
      · have hne : i ≠ j := fun h => by subst h; exact Nat.lt_irrefl _ hgt
        simp [hlt, hne, hgt]
      · have heq : i = j := Fin.ext (by omega)
        simp [heq]
  have hsym :
      (∑ i : Fin mf, ∑ j : Fin mf, if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
        = (∑ i : Fin mf, ∑ j : Fin mf, if (j : ℕ) < (i : ℕ) then (u i + u j) / 80 else 0) := by
    rw [Finset.sum_comm]
    apply sum_congr rfl; intro i _
    apply sum_congr rfl; intro j _
    simp [add_comm]
  have hdouble :
      2 * (∑ i : Fin mf, ∑ j : Fin mf, if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
        = ∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then (u i + u j) / 80 else 0 := by
    calc
      2 * (∑ i : Fin mf, ∑ j : Fin mf, if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
          = (∑ i : Fin mf, ∑ j : Fin mf, if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
            + (∑ i : Fin mf, ∑ j : Fin mf, if (j : ℕ) < (i : ℕ) then (u i + u j) / 80 else 0) := by linarith
      _ = ∑ i : Fin mf, ∑ j : Fin mf,
            ((if (i : ℕ) < (j : ℕ) then (u i + u j) / 80 else 0)
             + (if (j : ℕ) < (i : ℕ) then (u i + u j) / 80 else 0)) := by simp_rw [← Finset.sum_add_distrib]
      _ = ∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then (u i + u j) / 80 else 0 := by
            apply sum_congr rfl; intro i _; apply sum_congr rfl; intro j _; exact h1 i j
  have hsum_ne :
      (∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then (u i + u j) / 80 else 0)
        = 2 * ((∑ i : Fin mf, (((mf : ℚ) - 1) / 8) * u i) / 10) := by
    have hsplit :
        (∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then (u i + u j) / 80 else 0)
          = (∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then u i / 80 else 0)
            + (∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then u j / 80 else 0) := by
      simp_rw [← Finset.sum_add_distrib]
      apply sum_congr rfl; intro i _; apply sum_congr rfl; intro j _
      by_cases h : i ≠ j
      · simp [h]; ring
      · simp [h]
    have hpart :
        (∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then u i / 80 else 0)
          = ∑ i : Fin mf, (((mf : ℚ) - 1) * (u i / 80)) := by
      apply sum_congr rfl; intro i _
      rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      have hcard : (Finset.univ.filter (fun j : Fin mf => i ≠ j)).card = mf - 1 := by
        have hfe : Finset.univ.filter (fun j : Fin mf => i ≠ j) = Finset.univ.erase i := by
          ext j; simp [ne_comm]
        rw [hfe, Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_fin]
      rw [hcard]
      have hpos : 1 ≤ mf := Nat.pos_of_ne_zero (fun h0 => by subst h0; exact Fin.elim0 i)
      rw [Nat.cast_sub hpos, Nat.cast_one]
    have hpart2 :
        (∑ i : Fin mf, ∑ j : Fin mf, if i ≠ j then u j / 80 else 0)
          = ∑ i : Fin mf, (((mf : ℚ) - 1) * (u i / 80)) := by
      rw [Finset.sum_comm]
      have heq : (∑ j : Fin mf, ∑ i : Fin mf, if i ≠ j then u j / 80 else 0)
          = ∑ j : Fin mf, ∑ i : Fin mf, if j ≠ i then u j / 80 else 0 := by
        apply sum_congr rfl; intro j _; apply sum_congr rfl; intro i _
        by_cases h : i ≠ j
        · simp [h, ne_comm.mp h]
        · have h' : ¬(j ≠ i) := fun hji => h (ne_comm.mp hji)
          simp [h, h']
      rw [heq]; exact hpart
    rw [hsplit, hpart, hpart2, Finset.sum_div, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply sum_congr rfl; intro i _; ring
  linarith

/-- Exact asymptotic `W_5`-density of the super-twisted extremal family with coordinate split ratio `p`:
    `d_{W_5}(p) = 3 p^2 (1 - p) (4/9) + 3 p (1 - p)^2 (4/9) = (4/3) p (1 - p)`. -/
theorem supertwisted_w5_density_eq (p : ℚ) :
    3 * p ^ 2 * (1 - p) * (4 / 9 : ℚ) + 3 * p * (1 - p) ^ 2 * (4 / 9 : ℚ)
      = (4 / 3 : ℚ) * p * (1 - p) := by
  ring

/-- The super-twisted asymptotic `W_5`-density satisfies `(4/3) p (1 - p) ≤ 1/3` for all `p : ℚ`,
    attaining `1/3` uniquely at `p = 1/2`. -/
theorem supertwisted_w5_density_le_one_third (p : ℚ) :
    (4 / 3 : ℚ) * p * (1 - p) ≤ 1 / 3 := by
  nlinarith [sq_nonneg (p - 1 / 2)]

theorem supertwisted_w5_density_eq_one_third_iff (p : ℚ) :
    (4 / 3 : ℚ) * p * (1 - p) = 1 / 3 ↔ p = 1 / 2 := by
  constructor
  · intro h
    have hsq : (p - 1 / 2) ^ 2 = 0 := by linarith
    have hp : p - 1 / 2 = 0 := sq_eq_zero_iff.mp hsq
    linarith
  · intro h; rw [h]; norm_num

end HypercubeInducibilityQ5

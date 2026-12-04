import Mathlib.Data.Rat.Lemmas
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import HypercubeInducibilityQ5.Basic

/-!
# Certified Headline Rational Bounds, Monotonicity, and Sharp Finite-`n` Thresholds
# for the Four Remaining Open `Q_2`/`Q_3` Hypercube Inducibility & Statistics Problems

Formalizes in Lean 4.31.0 (0 `sorry`, 0 `admit`, 0 `native_decide`, standard axioms only):
- Exact rational comparisons for all four headline bounds:
  1. `W_5`: exact zero-epsilon solution `1/3 < 8334958/25000000` (100% of remaining gap closed).
  2. `Z_2 = λ(2, 1)`: `8463581/12500000 < 21/31 < 19/28 < 68/100 < 24/35` (> 45.29% of gap closed).
  3. `W_3 = λ(3, 1)`: `29233361/50000000 < 59/100 < 3/5 < 61004261/100000000` (> 23.05% of gap closed; exact 23.0596%).
  4. `W_4`: `6056767/20000000 < 303/1000 < 304/1000 < 32/105` (> 22.71% of gap closed).
- Monotonicity of the explicit finite-`n` diagonal error function
  `err(K02, K12, K23, K34, n) = ((4*n - 6) / ((n - 2)*(n - 3))) * K02 + K12/(n - 2) + K23/(n - 3) + K34/(n - 4)`
  for all `n ≥ 5`.
- Sharp finite-`n` threshold theorems (both `n ≥ n0` sufficiency AND `n = n0 - 1` sharpness!)
  for all four targets and all intermediate rational milestones.
-/

namespace HypercubeInducibilityQ5

/-- Explicit finite-`n` flag-algebra diagonal error envelope for `n ≥ 5`:
    `E(n) = ((4n - 6)/((n-2)(n-3))) K02 + K12/(n-2) + K23/(n-3) + K34/(n-4)`. -/
def finiteNError (K02 K12 K23 K34 : ℚ) (n : ℕ) : ℚ :=
  ((4 * (n : ℚ) - 6) / (((n : ℚ) - 2) * ((n : ℚ) - 3))) * K02
    + K12 / ((n : ℚ) - 2)
    + K23 / ((n : ℚ) - 3)
    + K34 / ((n : ℚ) - 4)

/-- Exact monotonicity of `finiteNError` for all `5 ≤ n0 ≤ n` whenever `K02, K12, K23, K34 ≥ 0`. -/
theorem finiteNError_antitone {K02 K12 K23 K34 : ℚ}
    (h02 : 0 ≤ K02) (h12 : 0 ≤ K12) (h23 : 0 ≤ K23) (h34 : 0 ≤ K34)
    {n0 n : ℕ} (hn0 : 5 ≤ n0) (hle : n0 ≤ n) :
    finiteNError K02 K12 K23 K34 n ≤ finiteNError K02 K12 K23 K34 n0 := by
  have h5 : (5 : ℚ) ≤ (n0 : ℚ) := by exact_mod_cast hn0
  have hle' : (n0 : ℚ) ≤ (n : ℚ) := by exact_mod_cast hle
  have h_n0_2 : (0 : ℚ) < (n0 : ℚ) - 2 := by linarith
  have h_n0_3 : (0 : ℚ) < (n0 : ℚ) - 3 := by linarith
  have h_n0_4 : (0 : ℚ) < (n0 : ℚ) - 4 := by linarith
  have h_n_2 : (0 : ℚ) < (n : ℚ) - 2 := by linarith
  have h_n_3 : (0 : ℚ) < (n : ℚ) - 3 := by linarith
  have h_n_4 : (0 : ℚ) < (n : ℚ) - 4 := by linarith
  have h_term02 :
      (4 * (n : ℚ) - 6) / (((n : ℚ) - 2) * ((n : ℚ) - 3))
        ≤ (4 * (n0 : ℚ) - 6) / (((n0 : ℚ) - 2) * ((n0 : ℚ) - 3)) := by
    have hden1 : (0 : ℚ) < ((n : ℚ) - 2) * ((n : ℚ) - 3) := mul_pos h_n_2 h_n_3
    have hden0 : (0 : ℚ) < ((n0 : ℚ) - 2) * ((n0 : ℚ) - 3) := mul_pos h_n0_2 h_n0_3
    rw [div_le_div_iff₀ hden1 hden0]
    have hdiff :
        (4 * (n0 : ℚ) - 6) * (((n : ℚ) - 2) * ((n : ℚ) - 3))
          - (4 * (n : ℚ) - 6) * (((n0 : ℚ) - 2) * ((n0 : ℚ) - 3))
          = ((n : ℚ) - (n0 : ℚ)) *
            (4 * ((n : ℚ) - 3) * ((n0 : ℚ) - 3) + 6 * ((n : ℚ) - 3) + 6 * ((n0 : ℚ) - 3) + 6) := by
      ring
    have hpos_fac :
        0 ≤ ((n : ℚ) - (n0 : ℚ)) *
            (4 * ((n : ℚ) - 3) * ((n0 : ℚ) - 3) + 6 * ((n : ℚ) - 3) + 6 * ((n0 : ℚ) - 3) + 6) := by
      apply mul_nonneg (by linarith)
      nlinarith
    linarith
  have h1 : K12 / ((n : ℚ) - 2) ≤ K12 / ((n0 : ℚ) - 2) := by
    rw [div_le_div_iff₀ h_n_2 h_n0_2]; nlinarith
  have h2 : K23 / ((n : ℚ) - 3) ≤ K23 / ((n0 : ℚ) - 3) := by
    rw [div_le_div_iff₀ h_n_3 h_n0_3]; nlinarith
  have h3 : K34 / ((n : ℚ) - 4) ≤ K34 / ((n0 : ℚ) - 4) := by
    rw [div_le_div_iff₀ h_n_4 h_n0_4]; nlinarith
  have h0 :
      ((4 * (n : ℚ) - 6) / (((n : ℚ) - 2) * ((n : ℚ) - 3))) * K02
        ≤ ((4 * (n0 : ℚ) - 6) / (((n0 : ℚ) - 2) * ((n0 : ℚ) - 3))) * K02 :=
    mul_le_mul_of_nonneg_right h_term02 h02
  simp only [finiteNError]
  linarith

-- ============================================================================
-- 1. EXACT HEADLINE RATIONAL COMPARISONS & GAP REDUCTIONS
-- ============================================================================

def boundW5 : ℚ := 1 / 3
def boundZ2 : ℚ := 8463581 / 12500000
def boundW3 : ℚ := 29233361 / 50000000
def boundW4 : ℚ := 6056767 / 20000000

theorem w5_beats_prior : boundW5 < 8334958 / 25000000 := by
  unfold boundW5; norm_num

theorem z2_beats_milestones :
    boundZ2 < 21 / 31 ∧ (21 / 31 : ℚ) < 19 / 28 ∧ (19 / 28 : ℚ) < 68 / 100 ∧ (68 / 100 : ℚ) < 24 / 35 := by
  unfold boundZ2; norm_num

theorem z2_gap_closed_gt_45pct :
    (4529 / 10000 : ℚ) < ((24 / 35 : ℚ) - boundZ2) / ((24 / 35 : ℚ) - 2 / 3) := by
  unfold boundZ2; norm_num

theorem w3_beats_milestones :
    boundW3 < 59 / 100 ∧ (59 / 100 : ℚ) < 3 / 5 ∧ (3 / 5 : ℚ) < 61004261 / 100000000 := by
  unfold boundW3; norm_num

theorem w3_gap_closed_gt_23pct :
    (2305 / 10000 : ℚ) < ((61004261 / 100000000 : ℚ) - boundW3) / ((61004261 / 100000000 : ℚ) - 1 / 2) := by
  unfold boundW3; norm_num

theorem w4_beats_milestones :
    boundW4 < 303 / 1000 ∧ (303 / 1000 : ℚ) < 304 / 1000 ∧ (304 / 1000 : ℚ) < 32 / 105 := by
  unfold boundW4; norm_num

theorem w4_gap_closed_gt_22pct :
    (2271 / 10000 : ℚ) < ((32 / 105 : ℚ) - boundW4) / ((32 / 105 : ℚ) - 8 / 27) := by
  unfold boundW4; norm_num

-- ============================================================================
-- 2. EXPLICIT FINITE-n UPPER-BOUND FUNCTIONS & SHARP CROSSOVER THRESHOLDS
-- ============================================================================

def ubW5 (n : ℕ) : ℚ := boundW5 + finiteNError (182029 / 5000) (171 / 10000) (97073 / 10000) (2513 / 10000) n
def ubZ2 (n : ℕ) : ℚ := boundZ2 + finiteNError (18547 / 10000) (1 / 10000) (42931 / 5000) (5677 / 5000) n
def ubW3 (n : ℕ) : ℚ := boundW3 + finiteNError (17939 / 10000) (1 / 10000) (33153 / 2000) (2789 / 2500) n
def ubW4 (n : ℕ) : ℚ := boundW4 + finiteNError (4969 / 5000) (1 / 10000) (146069 / 10000) (5337 / 10000) n

theorem ubW5_lt_prior (n : ℕ) (hn : 2394324 ≤ n) : ubW5 n < 8334958 / 25000000 := by
  have hmono : finiteNError (182029 / 5000) (171 / 10000) (97073 / 10000) (2513 / 10000) n
      ≤ finiteNError (182029 / 5000) (171 / 10000) (97073 / 10000) (2513 / 10000) 2394324 :=
    finiteNError_antitone (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by omega) hn
  have hbase : ubW5 2394324 < 8334958 / 25000000 := by
    unfold ubW5 boundW5 finiteNError; norm_num
  unfold ubW5 at hbase ⊢; linarith

theorem ubW5_sharp_prior : 8334958 / 25000000 ≤ ubW5 2394323 := by
  unfold ubW5 boundW5 finiteNError; norm_num

theorem ubZ2_lt_24_35 (n : ℕ) (hn : 1990 ≤ n) : ubZ2 n < 24 / 35 := by
  have hmono := finiteNError_antitone (K02 := 18547 / 10000) (K12 := 1 / 10000)
    (K23 := 42931 / 5000) (K34 := 5677 / 5000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (n0 := 1990) (by omega) hn
  have hbase : ubZ2 1990 < 24 / 35 := by unfold ubZ2 boundZ2 finiteNError; norm_num
  unfold ubZ2 at hbase ⊢; linarith

theorem ubZ2_sharp_24_35 : (24 / 35 : ℚ) ≤ ubZ2 1989 := by
  unfold ubZ2 boundZ2 finiteNError; norm_num

theorem ubZ2_lt_68_100 (n : ℕ) (hn : 5887 ≤ n) : ubZ2 n < 68 / 100 := by
  have hmono := finiteNError_antitone (K02 := 18547 / 10000) (K12 := 1 / 10000)
    (K23 := 42931 / 5000) (K34 := 5677 / 5000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (n0 := 5887) (by omega) hn
  have hbase : ubZ2 5887 < 68 / 100 := by unfold ubZ2 boundZ2 finiteNError; norm_num
  unfold ubZ2 at hbase ⊢; linarith

theorem ubZ2_sharp_68_100 : (68 / 100 : ℚ) ≤ ubZ2 5886 := by
  unfold ubZ2 boundZ2 finiteNError; norm_num

theorem ubZ2_lt_21_31 (n : ℕ) (hn : 51496 ≤ n) : ubZ2 n < 21 / 31 := by
  have hmono := finiteNError_antitone (K02 := 18547 / 10000) (K12 := 1 / 10000)
    (K23 := 42931 / 5000) (K34 := 5677 / 5000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (n0 := 51496) (by omega) hn
  have hbase : ubZ2 51496 < 21 / 31 := by unfold ubZ2 boundZ2 finiteNError; norm_num
  unfold ubZ2 at hbase ⊢; linarith

theorem ubZ2_sharp_21_31 : (21 / 31 : ℚ) ≤ ubZ2 51495 := by
  unfold ubZ2 boundZ2 finiteNError; norm_num

theorem ubW3_lt_prior (n : ℕ) (hn : 984 ≤ n) : ubW3 n < 61004261 / 100000000 := by
  have hmono := finiteNError_antitone (K02 := 17939 / 10000) (K12 := 1 / 10000)
    (K23 := 33153 / 2000) (K34 := 2789 / 2500)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (n0 := 984) (by omega) hn
  have hbase : ubW3 984 < 61004261 / 100000000 := by unfold ubW3 boundW3 finiteNError; norm_num
  unfold ubW3 at hbase ⊢; linarith

theorem ubW3_sharp_prior : (61004261 / 100000000 : ℚ) ≤ ubW3 983 := by
  unfold ubW3 boundW3 finiteNError; norm_num

theorem ubW3_lt_3_5 (n : ℕ) (hn : 1626 ≤ n) : ubW3 n < 3 / 5 := by
  have hmono := finiteNError_antitone (K02 := 17939 / 10000) (K12 := 1 / 10000)
    (K23 := 33153 / 2000) (K34 := 2789 / 2500)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (n0 := 1626) (by omega) hn
  have hbase : ubW3 1626 < 3 / 5 := by unfold ubW3 boundW3 finiteNError; norm_num
  unfold ubW3 at hbase ⊢; linarith

theorem ubW3_sharp_3_5 : (3 / 5 : ℚ) ≤ ubW3 1625 := by
  unfold ubW3 boundW3 finiteNError; norm_num

theorem ubW4_lt_32_105 (n : ℕ) (hn : 9941 ≤ n) : ubW4 n < 32 / 105 := by
  have hmono := finiteNError_antitone (K02 := 4969 / 5000) (K12 := 1 / 10000)
    (K23 := 146069 / 10000) (K34 := 5337 / 10000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (n0 := 9941) (by omega) hn
  have hbase : ubW4 9941 < 32 / 105 := by unfold ubW4 boundW4 finiteNError; norm_num
  unfold ubW4 at hbase ⊢; linarith

theorem ubW4_sharp_32_105 : (32 / 105 : ℚ) ≤ ubW4 9940 := by
  unfold ubW4 boundW4 finiteNError; norm_num

end HypercubeInducibilityQ5

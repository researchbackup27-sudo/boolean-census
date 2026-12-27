import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Basic.Real.Basic
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Data.Int.Order.Units
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.BigOperators.Fin
/-! Formal proofs for the census of Boolean functions.
`half`: every learner averages exactly one half over all functions.
`all_or_nothing`: for a dot-product kernel, a function on one Fourier level has the same leave-one-out margin on every row.
`blind_spot`: unless all eigenvalues agree, some parity is wrong on every row and some parity is right on every row.
`sorted_identity`: the explicit formula for "sorted". -/
open Finset BigOperators
namespace Census

/-! ### Every learner averages one half -/
section half
set_option linter.unusedSectionVars false
variable {ι : Type*} [Fintype ι] [DecidableEq ι]
/-- `a v` is the probability that the learner answers `true` after seeing the labels `v` of all rows except `r`. -/
def accuracy (r : ι) (a : ({x // x ≠ r} → Bool) → ℝ) (f : ι → Bool) : ℝ :=
  if f r then a (fun x => f x) else 1 - a (fun x => f x)
/-- the rival: the same function with row `r` flipped -/
def rival (r : ι) (f : ι → Bool) : ι → Bool := Function.update f r (!f r)
lemma rival_rival (r : ι) : Function.Involutive (rival r) := by
  intro f; funext x; by_cases h : x = r
  · subst h; simp [rival]
  · simp [rival, h]
lemma accuracy_add_rival (r : ι) (a) (f : ι → Bool) : accuracy r a f + accuracy r a (rival r f) = 1 := by
  have h : (fun x : {x // x ≠ r} => rival r f x) = fun x : {x // x ≠ r} => f x := by
    funext x; simp [rival, x.2]
  unfold accuracy; rw [h]; cases hf : f r <;> simp [rival, hf]
theorem half (r : ι) (a : ({x // x ≠ r} → Bool) → ℝ) :
    (∑ f : ι → Bool, accuracy r a f) / (Fintype.card (ι → Bool) : ℝ) = 1 / 2 := by
  have h1 : ∑ f, accuracy r a (rival r f) = ∑ f, accuracy r a f :=
    Equiv.sum_comp (rival_rival r).toPerm (accuracy r a)
  have h2 : ∑ f, accuracy r a f + ∑ f, accuracy r a (rival r f) = (Fintype.card (ι → Bool) : ℝ) := by
    rw [← sum_add_distrib]; simp [accuracy_add_rival]
  have h3 : (0 : ℝ) < Fintype.card (ι → Bool) := by exact_mod_cast Fintype.card_pos
  rw [h1] at h2; rw [div_eq_div_iff h3.ne' two_ne_zero]; linarith

/-- Several hidden rows: the learner sees only the rows outside `H`, and `a r` is its probability of answering `true` at `r`.
The share of correct answers on `H` averages one half. -/
theorem half_many (H : Finset ι) (hH : H.Nonempty) (a : ι → ({x // x ∉ H} → Bool) → ℝ) :
    (∑ f : ι → Bool, (∑ r ∈ H, if f r then a r (fun x => f x) else 1 - a r (fun x => f x)) / H.card) /
      (Fintype.card (ι → Bool) : ℝ) = 1 / 2 := by
  have h3 : (0 : ℝ) < Fintype.card (ι → Bool) := by exact_mod_cast Fintype.card_pos
  have hc : (0 : ℝ) < H.card := by exact_mod_cast hH.card_pos
  have h1 : ∀ r ∈ H, ∑ f : ι → Bool, (if f r then a r (fun x => f x) else 1 - a r (fun x => f x)) = (Fintype.card (ι → Bool) : ℝ) / 2 := by
    intro r hr
    have := half r fun g => a r fun x => g ⟨x, fun h => x.2 (h ▸ hr)⟩
    simp only [accuracy] at this
    rw [div_eq_iff h3.ne'] at this; rw [this]; ring
  have h2 : ∑ f : ι → Bool, (∑ r ∈ H, if f r then a r (fun x => f x) else 1 - a r (fun x => f x)) / (H.card : ℝ)
      = (Fintype.card (ι → Bool) : ℝ) / 2 := by
    simp only [div_eq_mul_inv]; rw [← sum_mul, sum_comm, sum_congr rfl h1, sum_const, nsmul_eq_mul]; field_simp
  rw [h2]; field_simp

/-- One function per type is enough: if the accuracy `F` is constant on types, the average over all functions is the
average over representatives weighted by the size of the type. -/
theorem one_per_type {A T : Type*} [Fintype A] [Fintype T] [DecidableEq T] (type : A → T) (rep : T → A) (F : A → ℝ)
    (hF : ∀ f, F f = F (rep (type f))) :
    ∑ f, F f = ∑ t, ((univ.filter fun f => type f = t).card : ℝ) * F (rep t) := by
  rw [← sum_fiberwise univ type F]
  refine sum_congr rfl fun t _ => ?_
  rw [sum_congr rfl (g := fun _ => F (rep t)) (fun f hf => by rw [hF f, (mem_filter.1 hf).2]), sum_const, nsmul_eq_mul]

/-- first sentence of Corollary 1, for any permutation `g` of the rows and output flip `s` -/
theorem equivariant_const {ι : Type*} [Fintype ι] [DecidableEq ι] (a : (r : ι) → ({x // x ≠ r} → Bool) → ℝ) (g : Equiv.Perm ι) (s : Bool)
    (h : ∀ r (w : {x // x ≠ g r} → Bool), a r (fun x => xor s (w ⟨g x, fun k => x.2 (g.injective k)⟩)) = if s then 1 - a (g r) w else a (g r) w)
    (f : ι → Bool) : ∑ r, accuracy r (a r) (fun x => xor s (f (g x))) = ∑ r, accuracy r (a r) f := by
  rw [← Equiv.sum_comp g (fun r => accuracy r (a r) f)]
  refine sum_congr rfl fun r _ => ?_
  have := h r fun x => f x
  unfold accuracy; rw [this]; cases s <;> cases hf : f (g r) <;> simp [hf]

/-- renaming inputs by `σ` and negating them by `e`, as a permutation of the rows -/
def rowPerm {n : ℕ} (σ : Equiv.Perm (Fin n)) (e : Fin n → ℤˣ) : Equiv.Perm (Fin n → ℤˣ) where
  toFun x := fun i => e i * x (σ i)
  invFun y := fun j => e (σ.symm j) * y (σ.symm j)
  left_inv x := by funext j; simp [← mul_assoc, Int.units_mul_self]
  right_inv y := by funext i; simp [← mul_assoc, Int.units_mul_self]

/-- Corollary 1 for the actual types: `a` is a learner that does not care about renaming, negating inputs or negating the output,
`rep t` is one function per type, and every function comes from the representative of its type. The average weighted by type size is one half. -/
theorem types_half {n : ℕ} {T : Type*} [Fintype T] [DecidableEq T]
    (a : (r : Fin n → ℤˣ) → ({x // x ≠ r} → Bool) → ℝ)
    (h : ∀ σ e s r (w : {x // x ≠ rowPerm σ e r} → Bool),
      a r (fun x => xor s (w ⟨rowPerm σ e x, fun k => x.2 ((rowPerm σ e).injective k)⟩)) = if s then 1 - a (rowPerm σ e r) w else a (rowPerm σ e r) w)
    (type : ((Fin n → ℤˣ) → Bool) → T) (rep : T → ((Fin n → ℤˣ) → Bool))
    (hrep : ∀ f, ∃ σ e s, f = fun x => xor s (rep (type f) (rowPerm σ e x))) :
    (∑ t, ((univ.filter fun f => type f = t).card : ℝ) * ((∑ r, accuracy r (a r) (rep t)) / (Fintype.card (Fin n → ℤˣ) : ℝ))) /
      (Fintype.card ((Fin n → ℤˣ) → Bool) : ℝ) = 1 / 2 := by
  have hc : (0 : ℝ) < Fintype.card (Fin n → ℤˣ) := by exact_mod_cast Fintype.card_pos
  have hF : ∀ f, (∑ r, accuracy r (a r) f) / (Fintype.card (Fin n → ℤˣ) : ℝ) = (∑ r, accuracy r (a r) (rep (type f))) / (Fintype.card (Fin n → ℤˣ) : ℝ) := by
    intro f
    obtain ⟨σ, e, s, hf⟩ := hrep f
    have := equivariant_const a (rowPerm σ e) s (h σ e s) (rep (type f))
    rw [← hf] at this; rw [this]
  have h3 : (0 : ℝ) < Fintype.card ((Fin n → ℤˣ) → Bool) := by exact_mod_cast Fintype.card_pos
  have hs : ∀ r, ∑ f, accuracy r (a r) f = (Fintype.card ((Fin n → ℤˣ) → Bool) : ℝ) / 2 := fun r => by
    have := half r (a r); rw [div_eq_iff h3.ne'] at this; rw [this]; ring
  have ht := one_per_type type rep (fun f => (∑ r, accuracy r (a r) f) / (Fintype.card (Fin n → ℤˣ) : ℝ)) hF
  beta_reduce at ht
  have hd : ∑ f, (∑ r, accuracy r (a r) f) / (Fintype.card (Fin n → ℤˣ) : ℝ) = (∑ f, ∑ r, accuracy r (a r) f) / (Fintype.card (Fin n → ℤˣ) : ℝ) := by
    simp only [div_eq_mul_inv]; rw [sum_mul]
  rw [← ht, hd, sum_comm, sum_congr rfl fun r _ => hs r, sum_const, nsmul_eq_mul, card_univ]
  field_simp

end half

/-! ### Leave-one-out for any matrix whose labels are an eigenvector -/
section loo
variable {ι : Type*} [Fintype ι] [DecidableEq ι]
/-- `α` is the ridge solution without row `r`; `p` its prediction at `r`. `B` is the inverse of `K + lam`. -/
theorem loo_margin (K B : Matrix ι ι ℝ) (lam μ : ℝ) (f α : ι → ℝ) (r : ι)
    (hB : B * (K + lam • (1 : Matrix ι ι ℝ)) = 1) (hμ : μ ≠ 0)
    (hf : (K + lam • (1 : Matrix ι ι ℝ)).mulVec f = μ • f) (hr : α r = 0)
    (hα : ∀ x, x ≠ r → (K + lam • (1 : Matrix ι ι ℝ)).mulVec α x = f x)
    (hsq : f r * f r = 1) (hM : B r r ≠ 0) :
    f r * K.mulVec α r = 1 - 1 / (B r r * μ) := by
  set L := K + lam • (1 : Matrix ι ι ℝ) with hL
  have hp : L.mulVec α r = K.mulVec α r := by simp [hL, Matrix.add_mulVec, Matrix.smul_mulVec, hr]
  have hg : L.mulVec α = f - (f r - K.mulVec α r) • Pi.single r (1 : ℝ) := by
    funext x; by_cases h : x = r
    · subst h; simp [hp]
    · simp [hα x h, h]
  have hBf : B.mulVec f = μ⁻¹ • f := by
    have : B.mulVec (L.mulVec f) = f := by rw [Matrix.mulVec_mulVec, hB, Matrix.one_mulVec]
    rw [hf, Matrix.mulVec_smul] at this
    rw [← this, smul_smul]; simp [inv_mul_cancel₀ hμ, this]
  have h0 : B.mulVec (L.mulVec α) r = 0 := by rw [Matrix.mulVec_mulVec, hB, Matrix.one_mulVec, hr]
  rw [hg, Matrix.mulVec_sub, Matrix.mulVec_smul, hBf] at h0
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec_single_one, Matrix.col_apply] at h0
  have h1 : f r - K.mulVec α r = f r / (B r r * μ) := by field_simp at h0 ⊢; linarith
  have h2 : f r * (f r - K.mulVec α r) = 1 / (B r r * μ) := by rw [h1, ← mul_div_assoc, hsq]
  nlinarith [h2, hsq]
end loo

/-! ### Dot-product kernels on the cube -/
section cube
variable {n : ℕ}
/-- the cube, as the group of sign vectors -/
abbrev Q (n : ℕ) := Fin n → ℤˣ
/-- value of a sign as a real number -/
def v (u : ℤˣ) : ℝ := ((u : ℤ) : ℝ)
lemma v_mul (a b : ℤˣ) : v (a * b) = v a * v b := by simp [v]
lemma v_sq (a : ℤˣ) : v a * v a = 1 := by rcases Int.units_eq_one_or a with h | h <;> simp [v, h]
/-- the parity of the inputs in `T` -/
def χ (T : Finset (Fin n)) (x : Q n) : ℝ := ∏ i ∈ T, v (x i)
lemma χ_mul (T) (x y : Q n) : χ T (x * y) = χ T x * χ T y := by simp [χ, v_mul, prod_mul_distrib]
lemma χ_sq (T) (x : Q n) : χ T x * χ T x = 1 := by rw [χ, ← prod_mul_distrib]; simp [v_sq]
/-- the kernel: any function of the inner product -/
def kernel (κ : ℝ → ℝ) : Matrix (Q n) (Q n) ℝ := fun x y => κ (∑ i, v (x i) * v (y i))
/-- its eigenvalue on `χ T`, ridge included -/
def eig (κ : ℝ → ℝ) (lam : ℝ) (T : Finset (Fin n)) : ℝ := ∑ z : Q n, κ (∑ i, v (z i)) * χ T z + lam

lemma mulVec_χ (κ : ℝ → ℝ) (lam : ℝ) (T : Finset (Fin n)) :
    (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec (χ T) = eig κ lam T • χ T := by
  funext x
  have h : ∑ y : Q n, kernel κ x y * χ T y = ∑ z : Q n, κ (∑ i, v (z i)) * χ T z * χ T x := by
    rw [← Equiv.sum_comp (Equiv.mulLeft x)]
    refine sum_congr rfl fun z _ => ?_
    have h1 : ∀ i, v (x i) * v ((x * z) i) = v (z i) := fun i => by
      rw [Pi.mul_apply, v_mul, ← mul_assoc, v_sq, one_mul]
    simp only [kernel, Equiv.coe_mulLeft, h1, χ_mul]; ring
  rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, h, ← sum_mul, eig]; ring

/-- the eigenvalue depends only on the number of inputs in the parity -/
theorem eig_card (κ : ℝ → ℝ) (lam : ℝ) {T U : Finset (Fin n)} (h : T.card = U.card) : eig κ lam T = eig κ lam U := by
  obtain ⟨σ, hσ⟩ : ∃ σ : Equiv.Perm (Fin n), T.map σ.toEmbedding = U := by
    obtain ⟨e⟩ : Nonempty ({x // x ∈ T} ≃ {x // x ∈ U}) := ⟨Finset.equivOfCardEq h⟩
    refine ⟨e.extendSubtype, ?_⟩
    refine Finset.eq_of_subset_of_card_le (fun y hy => ?_) (by simp [h])
    obtain ⟨x, hx, rfl⟩ := Finset.mem_map.1 hy
    exact e.extendSubtype_mem x hx
  unfold eig; congr 1; symm
  rw [← Equiv.sum_comp (Equiv.arrowCongr σ (Equiv.refl ℤˣ))]
  refine sum_congr rfl fun z _ => ?_
  have h1 : ∑ i, v ((Equiv.arrowCongr σ (Equiv.refl ℤˣ)) z i) = ∑ i, v (z i) := by
    simpa [Equiv.arrowCongr] using Equiv.sum_comp σ.symm fun i => v (z i)
  have h2 : χ U ((Equiv.arrowCongr σ (Equiv.refl ℤˣ)) z) = χ T z := by
    rw [← hσ]; simp [χ, Equiv.arrowCongr]
  rw [h1, h2]

lemma complete (x y : Q n) : ∑ T : Finset (Fin n), χ T x * χ T y = if x = y then (2 : ℝ) ^ n else 0 := by
  have h : ∑ T : Finset (Fin n), χ T x * χ T y = ∏ i, (1 + v (x i) * v (y i)) := by
    rw [prod_one_add, powerset_univ]; exact sum_congr rfl fun T _ => by simp [χ, prod_mul_distrib]
  rw [h]; split_ifs with hxy
  · subst hxy; simp [v_sq]; norm_num
  · obtain ⟨i, hi⟩ := Function.ne_iff.1 hxy
    refine prod_eq_zero (mem_univ i) ?_
    rcases Int.units_eq_one_or (x i) with a | a <;> rcases Int.units_eq_one_or (y i) with b | b <;> simp_all [v]

/-- mean of the reciprocal eigenvalues; the harmonic mean is its reciprocal -/
noncomputable def M (κ : ℝ → ℝ) (lam : ℝ) (n : ℕ) : ℝ := (∑ T : Finset (Fin n), (eig κ lam T)⁻¹) / 2 ^ n
noncomputable def inv (κ : ℝ → ℝ) (lam : ℝ) : Matrix (Q n) (Q n) ℝ := fun x y => (∑ T : Finset (Fin n), (eig κ lam T)⁻¹ * (χ T x * χ T y)) / 2 ^ n
lemma inv_diag (κ : ℝ → ℝ) (lam : ℝ) (x : Q n) : inv κ lam x x = M κ lam n := by simp [inv, M, χ_sq]
lemma inv_mul (κ : ℝ → ℝ) (lam : ℝ) (h : ∀ T : Finset (Fin n), eig κ lam T ≠ 0) :
    inv κ lam * (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)) = 1 := by
  rw [mul_eq_one_comm]; ext x z
  have e : ∀ T : Finset (Fin n), ∑ y, (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ) : Matrix (Q n) (Q n) ℝ) x y * χ T y = eig κ lam T * χ T x :=
    fun T => congrFun (mulVec_χ κ lam T) x
  rw [Matrix.mul_apply]
  calc ∑ y, (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ) : Matrix (Q n) (Q n) ℝ) x y * inv κ lam y z
      = (∑ T : Finset (Fin n), (eig κ lam T)⁻¹ * χ T z *
          ∑ y, (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ) : Matrix (Q n) (Q n) ℝ) x y * χ T y) / 2 ^ n := by
        simp only [inv, div_eq_mul_inv, mul_sum, sum_mul]; rw [sum_comm]
        exact sum_congr rfl fun T _ => sum_congr rfl fun y _ => by ring
    _ = (∑ T : Finset (Fin n), χ T x * χ T z) / 2 ^ n := by
        congr 1; refine sum_congr rfl fun T _ => ?_
        rw [e, mul_comm (χ T x), ← mul_assoc, mul_right_comm _ (χ T z), inv_mul_cancel₀ (h T), one_mul]
    _ = (1 : Matrix (Q n) (Q n) ℝ) x z := by
        rw [complete, Matrix.one_apply]; split_ifs <;> simp

/-- **All or nothing.** `f` takes values ±1 and lives on level `d`; `α` solves kernel ridge regression without row `r`. -/
theorem all_or_nothing (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (d : ℕ) (c : Finset (Fin n) → ℝ)
    (hc : ∀ T, T.card ≠ d → c T = 0) (f : Q n → ℝ) (hf : f = ∑ T, c T • χ T) (hsq : ∀ x, f x * f x = 1)
    (D : Finset (Fin n)) (hD : D.card = d) (r : Q n) (α : Q n → ℝ) (hr : α r = 0)
    (hα : ∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = f x) :
    f r * (kernel κ).mulVec α r = 1 - (M κ lam n)⁻¹ / eig κ lam D := by
  have hM : 0 < M κ lam n := div_pos (sum_pos (fun T _ => inv_pos.2 (hpos T)) univ_nonempty) (by positivity)
  have he : (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec f = eig κ lam D • f := by
    rw [hf, Matrix.mulVec_sum, smul_sum]
    refine sum_congr rfl fun T _ => ?_
    rw [Matrix.mulVec_smul, mulVec_χ]; by_cases h : T.card = d
    · rw [eig_card κ lam (h.trans hD.symm), smul_comm]
    · simp [hc T h]
  have := loo_margin (kernel κ) (inv κ lam) lam _ f α r (inv_mul κ lam fun T => (hpos T).ne') (hpos D).ne' he hr hα (hsq r)
    (by rw [inv_diag]; exact hM.ne')
  rw [this, inv_diag]; field_simp

/-- the leave-one-out formula for any labels -/
theorem loo_formula (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (f : Q n → ℝ) (r : Q n)
    (α : Q n → ℝ) (hr : α r = 0)
    (hα : ∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = f x) :
    (kernel κ).mulVec α r = f r - (inv κ lam).mulVec f r / M κ lam n := by
  have hM : 0 < M κ lam n := div_pos (sum_pos (fun T _ => inv_pos.2 (hpos T)) univ_nonempty) (by positivity)
  have hB := inv_mul κ lam fun T => (hpos T).ne'
  set L := kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ) with hL
  have hp : L.mulVec α r = (kernel κ).mulVec α r := by simp [hL, Matrix.add_mulVec, Matrix.smul_mulVec, hr]
  have hg : L.mulVec α = f - (f r - (kernel κ).mulVec α r) • Pi.single r (1 : ℝ) := by
    funext x; by_cases h : x = r
    · subst h; simp [hp]
    · simp [hα x h, h]
  have h0 : (inv κ lam).mulVec (L.mulVec α) r = 0 := by rw [Matrix.mulVec_mulVec, hB, Matrix.one_mulVec, hr]
  rw [hg, Matrix.mulVec_sub, Matrix.mulVec_smul] at h0
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec_single_one, Matrix.col_apply, inv_diag] at h0
  rw [eq_sub_iff_add_eq, ← eq_sub_iff_add_eq', div_eq_iff hM.ne']; linarith

/-- the weight of `f` on the parity `T` -/
noncomputable def coef (f : Q n → ℝ) (T : Finset (Fin n)) : ℝ := (∑ x, f x * χ T x) / 2 ^ n

/-- **Mean margin** for an arbitrary Boolean function; `α r` is the solution without row `r`. -/
theorem mean_margin (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (f : Q n → ℝ)
    (hsq : ∀ x, f x * f x = 1) (α : Q n → Q n → ℝ) (hr : ∀ r, α r r = 0)
    (hα : ∀ r x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec (α r) x = f x) :
    (∑ r, f r * (kernel κ).mulVec (α r) r) / 2 ^ n = 1 - (M κ lam n)⁻¹ * ∑ T, coef f T ^ 2 / eig κ lam T := by
  have h2 : (0 : ℝ) < 2 ^ n := by positivity
  have hcard : (∑ _x : Q n, (1 : ℝ)) = 2 ^ n := by simp
  have hq : ∑ r, f r * (inv κ lam).mulVec f r = 2 ^ n * ∑ T, coef f T ^ 2 / eig κ lam T := by
    have e : ∀ T : Finset (Fin n), coef f T ^ 2 / eig κ lam T * 2 ^ n
        = ∑ r, ∑ y, f r * ((eig κ lam T)⁻¹ * (χ T r * χ T y) / 2 ^ n * f y) := by
      intro T
      have : (∑ x, f x * χ T x) ^ 2 = ∑ r, ∑ y, (f r * χ T r) * (f y * χ T y) := by rw [sq, sum_mul_sum]
      have hT := (hpos T).ne'
      calc coef f T ^ 2 / eig κ lam T * 2 ^ n = (∑ x, f x * χ T x) ^ 2 * ((eig κ lam T)⁻¹ / 2 ^ n) := by
            unfold coef; field_simp
        _ = _ := by
            rw [this, sum_mul]; refine sum_congr rfl fun r _ => ?_
            rw [sum_mul]; exact sum_congr rfl fun y _ => by ring
    rw [mul_comm, sum_mul, sum_congr rfl fun T _ => e T, sum_comm]
    refine sum_congr rfl fun r _ => ?_
    rw [sum_comm]; simp only [Matrix.mulVec, dotProduct, inv, mul_sum, div_eq_mul_inv, sum_mul]
  have : ∀ r, f r * (kernel κ).mulVec (α r) r = 1 - (M κ lam n)⁻¹ * (f r * (inv κ lam).mulVec f r) := fun r => by
    rw [loo_formula κ lam hpos f r (α r) (hr r) (hα r), mul_sub, hsq]; ring
  rw [sum_congr rfl fun r _ => this r, sum_sub_distrib, hcard, ← mul_sum, hq]; field_simp

/-- If all eigenvalues agree the learner predicts 0 everywhere. -/
theorem no_prediction (κ : ℝ → ℝ) (lam μ : ℝ) (hμ : 0 < μ) (he : ∀ T : Finset (Fin n), eig κ lam T = μ) (f : Q n → ℝ) (r : Q n)
    (α : Q n → ℝ) (hr : α r = 0)
    (hα : ∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = f x) : (kernel κ).mulVec α r = 0 := by
  have hM : M κ lam n = μ⁻¹ := by simp [M, he]
  have hi : inv κ lam = μ⁻¹ • (1 : Matrix (Q n) (Q n) ℝ) := by
    ext x y; simp only [inv, he, ← mul_sum, complete, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
    split_ifs <;> simp
  rw [loo_formula κ lam (fun T => he T ▸ hμ) f r α hr hα, hM, hi, Matrix.smul_mulVec, Matrix.one_mulVec]
  simp only [Pi.smul_apply, smul_eq_mul]; field_simp; simp

/-- A positive definite kernel and a ridge `lam ≥ 0` give positive eigenvalues, which is what the theorems assume. -/
theorem eig_pos (κ : ℝ → ℝ) (lam : ℝ) (hl : 0 ≤ lam)
    (hK : ∀ g : Q n → ℝ, g ≠ 0 → 0 < ∑ x, g x * (kernel κ).mulVec g x) (T : Finset (Fin n)) : 0 < eig κ lam T := by
  have h0 : χ T ≠ (0 : Q n → ℝ) := fun h => by have := χ_sq T (1 : Q n); rw [h] at this; simp at this
  have h1 := hK _ h0
  have h2 : (kernel κ).mulVec (χ T) = eig κ 0 T • (χ T : Q n → ℝ) := by simpa using mulVec_χ κ 0 T
  have h3 : ∑ x : Q n, χ T x * (eig κ 0 T * χ T x) = eig κ 0 T * 2 ^ n := by
    rw [sum_congr rfl fun x _ => show χ T x * (eig κ 0 T * χ T x) = eig κ 0 T by rw [mul_left_comm, χ_sq, mul_one]]; simp [mul_comm]
  rw [h2] at h1; simp only [Pi.smul_apply, smul_eq_mul, h3] at h1
  have h4 : 0 < eig κ 0 T := (mul_pos_iff_of_pos_right (by positivity)).1 h1
  have h5 : eig κ lam T = eig κ 0 T + lam := by simp [eig]
  rw [h5]; linarith

theorem right_everywhere_iff (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (D : Finset (Fin n)) :
    (0 < 1 - (M κ lam n)⁻¹ / eig κ lam D ↔ (M κ lam n)⁻¹ < eig κ lam D) ∧
    (1 - (M κ lam n)⁻¹ / eig κ lam D < 0 ↔ eig κ lam D < (M κ lam n)⁻¹) := by
  constructor
  · rw [sub_pos, div_lt_one (hpos D)]
  · rw [sub_neg, one_lt_div (hpos D)]

/-- **Blind spot.** If two eigenvalues differ, one parity has a negative margin on every row and one a positive margin on every row. -/
theorem blind_spot (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (A B : Finset (Fin n))
    (hAB : eig κ lam A ≠ eig κ lam B) :
    ∃ T U : Finset (Fin n), ∀ (r : Q n) (α : Q n → ℝ), α r = 0 →
      ((∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = χ T x) → χ T r * (kernel κ).mulVec α r < 0) ∧
      ((∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = χ U x) → 0 < χ U r * (kernel κ).mulVec α r) := by
  obtain ⟨T, -, hT⟩ := exists_min_image univ (eig κ lam : Finset (Fin n) → ℝ) univ_nonempty
  obtain ⟨U, -, hU⟩ := exists_max_image univ (eig κ lam : Finset (Fin n) → ℝ) univ_nonempty
  have hcard : (∑ _S : Finset (Fin n), (1 : ℝ)) = 2 ^ n := by simp
  have hM : 0 < M κ lam n := div_pos (sum_pos (fun T _ => inv_pos.2 (hpos T)) univ_nonempty) (by positivity)
  have hlt : ∃ S : Finset (Fin n), eig κ lam T < eig κ lam S := by
    by_contra h; push Not at h
    exact hAB (le_antisymm ((h A).trans (hT B (mem_univ _))) ((h B).trans (hT A (mem_univ _))))
  have hgt : ∃ S : Finset (Fin n), eig κ lam S < eig κ lam U := by
    by_contra h; push Not at h
    exact hAB (le_antisymm ((hU A (mem_univ _)).trans (h B)) ((hU B (mem_univ _)).trans (h A)))
  have h1 : eig κ lam T < (M κ lam n)⁻¹ := by
    rw [lt_inv_comm₀ (hpos T) hM, M, div_lt_iff₀ (by positivity), ← hcard, mul_sum]
    obtain ⟨S, hS⟩ := hlt
    exact sum_lt_sum (fun X _ => by simpa using inv_anti₀ (hpos T) (hT X (mem_univ _))) ⟨S, mem_univ _, by simpa using inv_strictAnti₀ (hpos T) hS⟩
  have h2 : (M κ lam n)⁻¹ < eig κ lam U := by
    rw [inv_lt_comm₀ hM (hpos U), M, lt_div_iff₀ (by positivity), ← hcard, mul_sum]
    obtain ⟨S, hS⟩ := hgt
    exact sum_lt_sum (fun X _ => by simpa using inv_anti₀ (hpos X) (hU X (mem_univ _))) ⟨S, mem_univ _, by simpa using inv_strictAnti₀ (hpos S) hS⟩
  have key : ∀ (D : Finset (Fin n)) (r : Q n) (α : Q n → ℝ), α r = 0 →
      (∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = χ D x) →
      χ D r * (kernel κ).mulVec α r = 1 - (M κ lam n)⁻¹ / eig κ lam D := fun D r α hr hα =>
    all_or_nothing κ lam hpos D.card (Pi.single D 1) (fun S hS => by rw [Pi.single_eq_of_ne]; rintro rfl; exact hS rfl) (χ D)
      (by simp [Pi.single_apply, ite_smul]) (χ_sq D) D rfl r α hr hα
  refine ⟨T, U, fun r α hr => ⟨fun h => ?_, fun h => ?_⟩⟩
  · rw [key T r α hr h]; exact ((right_everywhere_iff κ lam hpos T).2).2 h1
  · rw [key U r α hr h]; exact ((right_everywhere_iff κ lam hpos U).1).2 h2

/-- the leave-one-out system always has a solution -/
theorem exists_alpha (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (f : Q n → ℝ) (r : Q n) :
    ∃ α : Q n → ℝ, α r = 0 ∧ ∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = f x := by
  have hM : 0 < M κ lam n := div_pos (sum_pos (fun T _ => inv_pos.2 (hpos T)) univ_nonempty) (by positivity)
  have hB := mul_eq_one_comm.1 (inv_mul κ lam fun T => (hpos T).ne')
  refine ⟨(inv κ lam).mulVec (f - ((inv κ lam).mulVec f r / M κ lam n) • Pi.single r (1 : ℝ)), ?_, fun x hx => ?_⟩
  · rw [Matrix.mulVec_sub, Matrix.mulVec_smul]
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec_single_one, Matrix.col_apply, inv_diag]
    field_simp; simp
  · rw [Matrix.mulVec_mulVec, hB, Matrix.one_mulVec]; simp [hx]

/-- Theorem 3, first part, for whole levels -/
theorem blind_levels (κ : ℝ → ℝ) (lam : ℝ) (hpos : ∀ T : Finset (Fin n), 0 < eig κ lam T) (A B : Finset (Fin n))
    (hAB : eig κ lam A ≠ eig κ lam B) :
    ∃ d d' : ℕ, d ≤ n ∧ d' ≤ n ∧ ∀ (S : Finset (Fin n)) (r : Q n) (α : Q n → ℝ), α r = 0 →
      (∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = χ S x) →
      (S.card = d → χ S r * (kernel κ).mulVec α r < 0) ∧ (S.card = d' → 0 < χ S r * (kernel κ).mulVec α r) := by
  obtain ⟨T, U, h⟩ := blind_spot κ lam hpos A B hAB
  have key : ∀ (D S : Finset (Fin n)) (r : Q n) (α : Q n → ℝ), S.card = D.card → α r = 0 →
      (∀ x, x ≠ r → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = χ S x) →
      χ S r * (kernel κ).mulVec α r = 1 - (M κ lam n)⁻¹ / eig κ lam D := fun D S r α hc hr hα =>
    all_or_nothing κ lam hpos D.card (Pi.single S 1) (fun X hX => by rw [Pi.single_eq_of_ne]; rintro rfl; exact hX hc) (χ S)
      (by simp [Pi.single_apply, ite_smul]) (χ_sq S) D rfl r α hr hα
  have e : ∀ D : Finset (Fin n), ∃ α : Q n → ℝ, α 1 = 0 ∧ ∀ x, x ≠ 1 → (kernel κ + lam • (1 : Matrix (Q n) (Q n) ℝ)).mulVec α x = χ D x :=
    fun D => exists_alpha κ lam hpos (χ D) 1
  refine ⟨T.card, U.card, by simpa using card_le_univ T, by simpa using card_le_univ U, fun S r α hr hα => ⟨fun hc => ?_, fun hc => ?_⟩⟩
  · obtain ⟨β, b0, b1⟩ := e T
    have := (h 1 β b0).1 b1; rw [key T T 1 β rfl b0 b1] at this; rwa [key T S r α hc hr hα]
  · obtain ⟨β, b0, b1⟩ := e U
    have := (h 1 β b0).2 b1; rw [key U U 1 β rfl b0 b1] at this; rwa [key U S r α hc hr hα]

/-- the binomial form of Lemma 2 -/
theorem M_binom (κ : ℝ → ℝ) (lam : ℝ) (μ : ℕ → ℝ) (h : ∀ T : Finset (Fin n), eig κ lam T = μ T.card) :
    M κ lam n = (∑ k ∈ range (n + 1), (n.choose k : ℝ) * (μ k)⁻¹) / 2 ^ n := by
  unfold M; congr 1
  have := Finset.sum_powerset_apply_card (x := (univ : Finset (Fin n))) (fun k => (μ k)⁻¹)
  simp only [powerset_univ, card_univ, Fintype.card_fin, nsmul_eq_mul] at this
  rw [← this]; exact sum_congr rfl fun T _ => by rw [h]

/-- Fourier inversion: links `coef` with the hypothesis of `all_or_nothing` -/
theorem fourier (f : Q n → ℝ) : f = ∑ T, coef f T • χ T := by
  funext x
  have h : ∀ T : Finset (Fin n), coef f T * χ T x = ∑ y, f y * (χ T y * χ T x) * ((2 : ℝ) ^ n)⁻¹ := fun T => by
    rw [coef, div_eq_mul_inv, mul_right_comm, sum_mul, sum_mul]; exact sum_congr rfl fun y _ => by ring
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, h]
  rw [sum_comm]
  have h2 : ∀ y : Q n, ∑ T, f y * (χ T y * χ T x) * ((2 : ℝ) ^ n)⁻¹ = if y = x then f y else 0 := fun y => by
    rw [← sum_mul, ← mul_sum, complete]; split_ifs <;> simp
  simp [h2]

end cube


/-! ### The price of a table -/
section price
variable {n m : ℕ}
/-- a net with one hidden layer of `m` units -/
structure Net (n m : ℕ) where
  a : Fin m → ℝ
  w : Fin m → Fin n → ℝ
  b : Fin m → ℝ
  c : ℝ
namespace Net
/-- input of unit `j` -/
def pre (N : Net n m) (j : Fin m) (x : Q n) : ℝ := ∑ i, N.w j i * v (x i) + N.b j
def out (φ : ℝ → ℝ) (N : Net n m) (x : Q n) : ℝ := N.c + ∑ j, N.a j * φ (N.pre j x)
def sq (N : Net n m) (j : Fin m) : ℝ := ∑ i, N.w j i ^ 2 + N.b j ^ 2
/-- length of the weights of unit `j`, shift included -/
noncomputable def len (N : Net n m) (j : Fin m) : ℝ := √(N.sq j)
noncomputable def price (N : Net n m) : ℝ := ∑ j, 2 * |N.a j| * N.len j
def cost (N : Net n m) : ℝ := ∑ j, (N.a j ^ 2 + N.sq j)
/-- margin 1 on every row -/
def Sep (φ : ℝ → ℝ) (f : Q n → ℝ) (N : Net n m) : Prop := ∀ x, 1 ≤ f x * N.out φ x
lemma sq_nonneg' (N : Net n m) (j) : 0 ≤ N.sq j := add_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)
lemma len_nonneg (N : Net n m) (j) : 0 ≤ N.len j := Real.sqrt_nonneg _
lemma len_sq (N : Net n m) (j) : N.len j ^ 2 = N.sq j := Real.sq_sqrt (N.sq_nonneg' j)
end Net
/-- all prices, and all costs, of nets of any width that separate `f` -/
def prices (φ : ℝ → ℝ) (f : Q n → ℝ) : Set ℝ := {p | ∃ m, ∃ N : Net n m, N.Sep φ f ∧ N.price = p}
def costs (φ : ℝ → ℝ) (f : Q n → ℝ) : Set ℝ := {p | ∃ m, ∃ N : Net n m, N.Sep φ f ∧ N.cost = p}

/-- the price is never above the cost, for any activation -/
theorem price_le_cost (N : Net n m) : N.price ≤ N.cost :=
  sum_le_sum fun j _ => by rw [← N.len_sq j]; nlinarith [sq_nonneg (|N.a j| - N.len j), sq_abs (N.a j)]

/-- for a positively homogeneous activation every net can be rescaled so that its cost equals its price -/
theorem rescale (φ : ℝ → ℝ) (hφ : ∀ t z, 0 < t → φ (t * z) = t * φ z) (N : Net n m) :
    ∃ N' : Net n m, (∀ x, N'.out φ x = N.out φ x) ∧ N'.cost = N.price := by
  have h0 : φ 0 = 0 := by have := hφ 2 0 two_pos; rw [mul_zero] at this; linarith
  set t : Fin m → ℝ := fun j => if N.a j = 0 ∨ N.len j = 0 then 0 else √(|N.a j| / N.len j) with ht
  refine ⟨⟨fun j => N.a j / t j, fun j i => t j * N.w j i, fun j => t j * N.b j, N.c⟩, fun x => ?_, ?_⟩
  · unfold Net.out; congr 1; refine sum_congr rfl fun j _ => ?_
    have hp : Net.pre ⟨fun j => N.a j / t j, fun j i => t j * N.w j i, fun j => t j * N.b j, N.c⟩ j x = t j * N.pre j x := by
      simp only [Net.pre, mul_add, mul_sum, mul_assoc]
    rw [hp]; by_cases h : N.a j = 0 ∨ N.len j = 0
    · have htj : t j = 0 := by simp [ht, h]
      rcases h with h | h
      · simp [h]
      · have hs : N.sq j = 0 := by rw [← N.len_sq j, h]; norm_num
        have hw : (∑ i, N.w j i ^ 2) = 0 ∧ N.b j ^ 2 = 0 := (add_eq_zero_iff_of_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)).1 hs
        have hw' : ∀ i, N.w j i = 0 := fun i => by
          have := (sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (N.w j i)).1 hw.1 i (mem_univ i); exact pow_eq_zero_iff two_ne_zero |>.1 this
        have : N.pre j x = 0 := by simp [Net.pre, hw', pow_eq_zero_iff two_ne_zero |>.1 hw.2]
        simp [this, h0]
    · push Not at h
      have htj : 0 < t j := by
        simp only [ht, h.1, h.2, or_self, ite_false]; exact Real.sqrt_pos.2 (div_pos (abs_pos.2 h.1) (lt_of_le_of_ne (N.len_nonneg j) (Ne.symm h.2)))
      rw [hφ _ _ htj]; field_simp
  · unfold Net.cost Net.price; refine sum_congr rfl fun j _ => ?_
    have hs : Net.sq ⟨fun j => N.a j / t j, fun j i => t j * N.w j i, fun j => t j * N.b j, N.c⟩ j = t j ^ 2 * N.len j ^ 2 := by
      rw [N.len_sq]; simp only [Net.sq, mul_add, mul_sum, mul_pow]
    rw [hs]; by_cases h : N.a j = 0 ∨ N.len j = 0
    · have htj : t j = 0 := by simp [ht, h]
      rcases h with h | h <;> simp [htj, h]
    · push Not at h
      have hl : 0 < N.len j := lt_of_le_of_ne (N.len_nonneg j) (Ne.symm h.2)
      have hA : 0 < |N.a j| := abs_pos.2 h.1
      have h2 : t j ^ 2 = |N.a j| / N.len j := by simp only [ht, h.1, h.2, or_self, ite_false]; exact Real.sq_sqrt (div_pos hA hl).le
      have h3 : (N.a j / t j) ^ 2 = |N.a j| * N.len j := by rw [div_pow, h2, ← sq_abs (N.a j)]; field_simp
      change (N.a j / t j) ^ 2 + _ = _
      rw [h3, h2]; field_simp; ring

/-- so for such an activation (ReLU) the lowest cost and the lowest price are the same number -/
theorem inf_cost_eq_inf_price (φ : ℝ → ℝ) (hφ : ∀ t z, 0 < t → φ (t * z) = t * φ z) (f : Q n → ℝ) :
    sInf (costs φ f) = sInf (prices φ f) := by
  have hpb : BddBelow (prices φ f) := ⟨0, by rintro _ ⟨m, N, -, rfl⟩; exact sum_nonneg fun j _ => mul_nonneg (by positivity) (N.len_nonneg j)⟩
  have hcb : BddBelow (costs φ f) := ⟨0, by rintro _ ⟨m, N, -, rfl⟩; exact sum_nonneg fun j _ => add_nonneg (sq_nonneg _) (N.sq_nonneg' j)⟩
  by_cases hne : (prices φ f).Nonempty
  · have hne' : (costs φ f).Nonempty := by obtain ⟨_, m, N, hN, -⟩ := hne; exact ⟨_, m, N, hN, rfl⟩
    apply le_antisymm
    · refine le_csInf hne ?_; rintro _ ⟨m, N, hN, rfl⟩
      obtain ⟨N', h1, h2⟩ := rescale φ hφ N
      exact csInf_le hcb ⟨m, N', fun x => by rw [h1]; exact hN x, h2⟩
    · refine le_csInf hne' ?_; rintro _ ⟨m, N, hN, rfl⟩
      exact (csInf_le hpb ⟨m, N, hN, rfl⟩).trans (price_le_cost N)
  · have hne' : ¬ (costs φ f).Nonempty := fun ⟨_, m, N, hN, _⟩ => hne ⟨_, m, N, hN, rfl⟩
    rw [Set.not_nonempty_iff_eq_empty.1 hne, Set.not_nonempty_iff_eq_empty.1 hne']

/-- the function obtained by renaming inputs (`σ`), negating inputs (`e`) and possibly negating the output (`z`) -/
def act (σ : Equiv.Perm (Fin n)) (e : Q n) (z : ℤˣ) (f : Q n → ℝ) : Q n → ℝ := fun x => v z * f fun i => e i * x (σ i)
lemma prices_act_sub (φ : ℝ → ℝ) (σ : Equiv.Perm (Fin n)) (e : Q n) (z : ℤˣ) (f : Q n → ℝ) : prices φ f ⊆ prices φ (act σ e z f) := by
  rintro _ ⟨m, N, hN, rfl⟩
  refine ⟨m, ⟨fun j => v z * N.a j, fun j k => N.w j (σ.symm k) * v (e (σ.symm k)), N.b, v z * N.c⟩, fun x => ?_, ?_⟩
  · have hp : ∀ j, Net.pre ⟨fun j => v z * N.a j, fun j k => N.w j (σ.symm k) * v (e (σ.symm k)), N.b, v z * N.c⟩ j x = N.pre j fun i => e i * x (σ i) := by
      intro j; simp only [Net.pre]; congr 1; rw [← Equiv.sum_comp σ]
      exact sum_congr rfl fun i _ => by simp [v_mul, mul_assoc]
    have ho : Net.out φ ⟨fun j => v z * N.a j, fun j k => N.w j (σ.symm k) * v (e (σ.symm k)), N.b, v z * N.c⟩ x = v z * N.out φ fun i => e i * x (σ i) := by
      simp only [Net.out, hp, mul_add, mul_sum, mul_assoc]
    rw [ho, act, mul_mul_mul_comm, v_sq, one_mul]; exact hN _
  · unfold Net.price; refine sum_congr rfl fun j _ => ?_
    have hs : Net.sq ⟨fun j => v z * N.a j, fun j k => N.w j (σ.symm k) * v (e (σ.symm k)), N.b, v z * N.c⟩ j = N.sq j := by
      simp only [Net.sq]; congr 1; rw [← Equiv.sum_comp σ]
      exact sum_congr rfl fun i _ => by simp only [Equiv.symm_apply_apply, mul_pow, pow_two (v _), v_sq, mul_one]
    have hz : |v z| = 1 := by rcases Int.units_eq_one_or z with h | h <;> simp [v, h]
    simp only [Net.len, hs, abs_mul, hz, one_mul]
/-- **All functions of one type have the same price.** -/
theorem prices_type (φ : ℝ → ℝ) (σ : Equiv.Perm (Fin n)) (e : Q n) (z : ℤˣ) (f : Q n → ℝ) : prices φ (act σ e z f) = prices φ f := by
  refine Set.Subset.antisymm ?_ (prices_act_sub φ σ e z f)
  have h := prices_act_sub φ σ.symm (fun k => e (σ.symm k)) z (act σ e z f)
  have : act σ.symm (fun k => e (σ.symm k)) z (act σ e z f) = f := by
    funext x; simp only [act, ← mul_assoc, v_sq, one_mul, Equiv.symm_apply_apply]
    congr 1; funext i; rw [Int.units_mul_self, one_mul]
  rwa [this] at h

/-- **Certificate.** Weights `u ≥ 0` on the rows that no single unit can beat give a lower bound for the price. -/
theorem certificate (φ : ℝ → ℝ) (f u : Q n → ℝ) (hu : ∀ x, 0 ≤ u x) (h0 : ∑ x, u x * f x = 0)
    (h1 : ∀ (w : Fin n → ℝ) (b : ℝ), |∑ x, u x * f x * φ (∑ i, w i * v (x i) + b)| ≤ 2 * √(∑ i, w i ^ 2 + b ^ 2))
    (N : Net n m) (hN : N.Sep φ f) : ∑ x, u x ≤ N.price := by
  calc ∑ x, u x ≤ ∑ x, u x * (f x * N.out φ x) := sum_le_sum fun x _ => le_mul_of_one_le_right (hu x) (hN x)
    _ = N.c * ∑ x, u x * f x + ∑ j, N.a j * ∑ x, u x * f x * φ (N.pre j x) := by
        simp only [Net.out, mul_add, sum_add_distrib, mul_sum]; congr 1
        · exact sum_congr rfl fun x _ => by ring
        · rw [sum_comm]; exact sum_congr rfl fun j _ => sum_congr rfl fun x _ => by ring
    _ ≤ N.price := by
        rw [h0, mul_zero, zero_add]; refine sum_le_sum fun j _ => ?_
        calc _ ≤ |N.a j * ∑ x, u x * f x * φ (N.pre j x)| := le_abs_self _
          _ ≤ |N.a j| * (2 * N.len j) := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h1 (N.w j) (N.b j)) (abs_nonneg _)
          _ = _ := by ring

/-- composition of two renamings/negations is again one -/
theorem act_act (σ τ : Equiv.Perm (Fin n)) (e e' : Q n) (z z' : ℤˣ) (f : Q n → ℝ) :
    act τ e' z' (act σ e z f) = act (σ.trans τ) (fun i => e i * e' (σ i)) (z' * z) f := by
  funext x; simp [act, v_mul, mul_assoc]

end price


/-! ### The exact ReLU price of "sorted" -/
section sorted
/-- 1 if the four signs are in rising or falling order, -1 otherwise -/
def sorted4 (x : Q 4) : ℝ :=
  if ((x 0 : ℤ) ≤ x 1 ∧ (x 1 : ℤ) ≤ x 2 ∧ (x 2 : ℤ) ≤ x 3) ∨ ((x 0 : ℤ) ≥ x 1 ∧ (x 1 : ℤ) ≥ x 2 ∧ (x 2 : ℤ) ≥ x 3) then 1 else -1
def relu (t : ℝ) : ℝ := max t 0
lemma relu_hom (t z : ℝ) (ht : 0 < t) : relu (t * z) = t * relu z := by
  unfold relu; rw [mul_max_of_nonneg _ _ ht.le, mul_zero]
lemma two_relu (t : ℝ) : 2 * relu t = t + |t| := by
  unfold relu; rcases le_total t 0 with h | h
  · rw [max_eq_right h, abs_of_nonpos h]; ring
  · rw [max_eq_left h, abs_of_nonneg h]; ring
/-- the eight rows in order, and the eight others -/
def ptP : Fin 8 → Q 4 := ![![-1, -1, -1, -1], ![-1, -1, -1, 1], ![-1, -1, 1, 1], ![-1, 1, 1, 1], ![1, -1, -1, -1], ![1, 1, -1, -1], ![1, 1, 1, -1], ![1, 1, 1, 1]]
def ptM : Fin 8 → Q 4 := ![![-1, -1, 1, -1], ![-1, 1, -1, -1], ![-1, 1, -1, 1], ![-1, 1, 1, -1], ![1, -1, -1, 1], ![1, -1, 1, -1], ![1, -1, 1, 1], ![1, 1, -1, 1]]
/-- the same rows as whole numbers, with a last entry 1 for the shift -/
def zP : Fin 8 → Fin 5 → ℤ := ![![-1, -1, -1, -1, 1], ![-1, -1, -1, 1, 1], ![-1, -1, 1, 1, 1], ![-1, 1, 1, 1, 1], ![1, -1, -1, -1, 1], ![1, 1, -1, -1, 1], ![1, 1, 1, -1, 1], ![1, 1, 1, 1, 1]]
def zM : Fin 8 → Fin 5 → ℤ := ![![-1, -1, 1, -1, 1], ![-1, 1, -1, -1, 1], ![-1, 1, -1, 1, 1], ![-1, 1, 1, -1, 1], ![1, -1, -1, 1, 1], ![1, -1, 1, -1, 1], ![1, -1, 1, 1, 1], ![1, 1, -1, 1, 1]]
/-- multipliers for the 256 sign patterns, found numerically and checked below: 8 * 256 digits in base 7, each digit minus 3, to be divided by 3 in the proof -/
def tblP : ℕ := 48997632926204247826823456870766248955186423878874960512488993032277775427667008781759836114769258689473513827056698483785374595831686110951939154487254906516146185872372214008738370625591592995730287443029452622989160615882192987698054743531001794635356543061646693414357853813190125411597213831116440238630307380964261039969943961239958099309251833502450943940322180750508586330222230314936858841184952497394880444909788313525229136811237480218908905978862943301094924621080870407447006839699505954437675267410483178299899838484446341645983838257084727141187891448323121845856232267739276786347361396097671411141751150058397933695720823083244221887088344549670934441528990582128220715823388809908258879411091518086083238710810049318335654879688636065042988256769324075486932509587290088604664196878320268353202745512057282485348508046785974790616922654447545871172176501216618267152410033518700837323593338671232118395160982558816399089251347540067646255643413576655548638529661646011825362547179434955198506298351527961712469704102616044842843458459707720912957040373271460881121626512457377594978082622362886226970807906535820762175804857128683444208903526111508897600873017197050477236003598927015467616014895641431069414074141548319147571157578153349486720542262612084649338016353311436265644556417921727575023807468462269752403737244851182784092362895138382257349665049705974980547842826726989124896249198055534858885239980725310408923875513869467569582870096566450440247556066062730937057712737905354962829870516667649260061263330963202470168412645972819793389427768133299404205453275703553585562956479261892824086479186978761026289653918754551687910333716714100990629861856701193571043281249889098963706965481257600
def tblM : ℕ := 43732314205926344414984553183244574687108910952330101293742349790375842288469652053699384775757248081893286945187680611135543832793994958726710359271833685630267100115789780551871254047329801339876846369791809788575021375204800812040469179224177290835014832224046708617236603636474681045715021754588281601521959212440648097705212749962712122940050301552824624965090318769737925390006064162338310892100310579905046732114548830190338644356483247448719789729878741451301469295214589059844304456025559008644053089538572504473394248722091868511309264968897641658229382463765778796253672772116830433077578142688445317920453844970318637836310621502524343298528953602139493330103329829412233663500943123574604229035189216527001889120077433619218768158506930816297348211194669684592428895319597146852550562566250485756396526879345236489682409466767870002457194764337920064350697154640033926268533692857617909023716197820703807354612654801393396046852503111099745686274063900360389738576459646155507681712929847452888256773937508655584188190439104756381010057196019243374872801152448129413104366713168130329837131022313794719004434257246145901224757912500845909711384205059262216421535993625097565394252252041887078851603134313630184295758301493196844288371421326191341012813129497241741340231035140775701519295710323718064832815620028308283146792346764056389032584711889488894196397201812688797968079425927729736867018657943254934355546498669305395644000256934098999937973855241862551819173908695617838670160492700250398370999657363028192127011008623847624738667175220194463770470587586417578197590428353579629198574522154657115938725299666068567129773758477968781768647475037034949750476202012131946738225174187709186670750059152000
def sg (b : Bool) : ℤ := if b then -1 else 1
def idx (s : Fin 8 → Bool) : ℕ := ∑ i, if s i then 2 ^ (7 - (i : ℕ)) else 0
def mult (tbl : ℕ) (s : Fin 8 → Bool) (i : Fin 8) : ℤ := ((tbl / 7 ^ (8 * idx s + i) % 7 : ℕ) : ℤ) - 3
def diffv (A B : Fin 8 → Fin 5 → ℤ) (tbl : ℕ) (s : Fin 8 → Bool) (k : Fin 5) : ℤ :=
  3 * ∑ i, sg (s i) * A i k - ∑ i, mult tbl s i * B i k
def Good (A B : Fin 8 → Fin 5 → ℤ) (tbl : ℕ) (s : Fin 8 → Bool) : Prop :=
  (∀ i, |mult tbl s i| ≤ 3) ∧ ∑ k, diffv A B tbl s k ^ 2 ≤ 384
instance (A B tbl s) : Decidable (Good A B tbl s) := by unfold Good; infer_instance
lemma good_P : ∀ a b c d e f g h : Bool, Good zP zM tblP ![a, b, c, d, e, f, g, h] := by decide +kernel
lemma good_M : ∀ a b c d e f g h : Bool, Good zM zP tblM ![a, b, c, d, e, f, g, h] := by decide +kernel
lemma vec8 (s : Fin 8 → Bool) : s = ![s 0, s 1, s 2, s 3, s 4, s 5, s 6, s 7] := by funext i; fin_cases i <;> rfl

lemma gap_bound (A B : Fin 8 → Fin 5 → ℤ) (tbl : ℕ) (h : ∀ s, Good A B tbl s) (y : Fin 5 → ℝ) :
    3 * (∑ i, |∑ k, (A i k : ℝ) * y k| - ∑ i, |∑ k, (B i k : ℝ) * y k|) ≤ √(384 * ∑ k, y k ^ 2) := by
  set s : Fin 8 → Bool := fun i => decide (∑ k, (A i k : ℝ) * y k < 0) with hs
  obtain ⟨h1, h2⟩ := h s
  have hA : ∀ i, |∑ k, (A i k : ℝ) * y k| = (sg (s i) : ℝ) * ∑ k, (A i k : ℝ) * y k := fun i => by
    by_cases c : ∑ k, (A i k : ℝ) * y k < 0
    · simp [hs, sg, c, abs_of_neg c]
    · simp [hs, sg, c, abs_of_nonneg (not_lt.1 c)]
  have hB : ∀ i, (mult tbl s i : ℝ) * ∑ k, (B i k : ℝ) * y k ≤ 3 * |∑ k, (B i k : ℝ) * y k| := fun i => by
    have h3 : |(mult tbl s i : ℝ)| ≤ 3 := by exact_mod_cast h1 i
    calc _ ≤ |(mult tbl s i : ℝ) * ∑ k, (B i k : ℝ) * y k| := le_abs_self _
      _ ≤ _ := by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h3 (abs_nonneg _)
  have hD : 3 * ∑ i, (sg (s i) : ℝ) * ∑ k, (A i k : ℝ) * y k - ∑ i, (mult tbl s i : ℝ) * ∑ k, (B i k : ℝ) * y k
      = ∑ k, (diffv A B tbl s k : ℝ) * y k := by
    simp only [diffv, Int.cast_sub, Int.cast_mul, Int.cast_sum, Int.cast_ofNat, sub_mul, sum_sub_distrib, mul_sum, sum_mul]
    congr 1
    · rw [sum_comm]; exact sum_congr rfl fun k _ => sum_congr rfl fun i _ => by ring
    · rw [sum_comm]; exact sum_congr rfl fun k _ => sum_congr rfl fun i _ => by ring
  have hE : (∑ k, (diffv A B tbl s k : ℝ) ^ 2) ≤ 384 := by exact_mod_cast h2
  calc _ = 3 * ∑ i, (sg (s i) : ℝ) * ∑ k, (A i k : ℝ) * y k - ∑ i, 3 * |∑ k, (B i k : ℝ) * y k| := by
        rw [mul_sub, sum_congr rfl fun i _ => hA i, mul_sum (f := fun i => |∑ k, (B i k : ℝ) * y k|)]
    _ ≤ ∑ k, (diffv A B tbl s k : ℝ) * y k := by rw [← hD]; exact sub_le_sub_left (sum_le_sum fun i _ => hB i) _
    _ ≤ √(384 * ∑ k, y k ^ 2) := by
        refine Real.le_sqrt_of_sq_le ((sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_)
        exact mul_le_mul_of_nonneg_right hE (sum_nonneg fun _ _ => sq_nonneg _)

/-- the weights of a unit with its shift as fifth entry -/
def ext5 (w : Fin 4 → ℝ) (b : ℝ) : Fin 5 → ℝ := ![w 0, w 1, w 2, w 3, b]
lemma pre_P (w : Fin 4 → ℝ) (b : ℝ) (i : Fin 8) : ∑ k, w k * v (ptP i k) + b = ∑ k, (zP i k : ℝ) * ext5 w b k := by
  fin_cases i <;> simp [ptP, zP, ext5, Fin.sum_univ_succ, v] <;> ring
lemma pre_M (w : Fin 4 → ℝ) (b : ℝ) (i : Fin 8) : ∑ k, w k * v (ptM i k) + b = ∑ k, (zM i k : ℝ) * ext5 w b k := by
  fin_cases i <;> simp [ptM, zM, ext5, Fin.sum_univ_succ, v] <;> ring
lemma balanced (y : Fin 5 → ℝ) : ∑ i, ∑ k, (zP i k : ℝ) * y k = ∑ i, ∑ k, (zM i k : ℝ) * y k := by
  have h : ∀ k, ∑ i, zP i k = ∑ i, zM i k := by decide
  rw [sum_comm, sum_comm (f := fun i k => (zM i k : ℝ) * y k)]
  refine sum_congr rfl fun k _ => ?_
  rw [← sum_mul, ← sum_mul]; congr 1; exact_mod_cast h k

/-- no unit separates the two groups of rows by more than this -/
lemma unit_bound (w : Fin 4 → ℝ) (b : ℝ) :
    |∑ i, relu (∑ k, w k * v (ptP i k) + b) - ∑ i, relu (∑ k, w k * v (ptM i k) + b)| ≤ 4 / 3 * √6 * √(∑ k, w k ^ 2 + b ^ 2) := by
  set y := ext5 w b with hy
  have hn : ∑ k, y k ^ 2 = ∑ k, w k ^ 2 + b ^ 2 := by simp [hy, ext5, Fin.sum_univ_succ]; ring
  have h384 : √(384 * ∑ k, y k ^ 2) = 8 * √6 * √(∑ k, w k ^ 2 + b ^ 2) := by
    rw [hn, show (384 : ℝ) = 8 ^ 2 * 6 by norm_num, mul_assoc, Real.sqrt_mul (by norm_num), Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]; ring
  have g1 := gap_bound zP zM tblP (fun s => by rw [vec8 s]; exact good_P _ _ _ _ _ _ _ _) y
  have g2 := gap_bound zM zP tblM (fun s => by rw [vec8 s]; exact good_M _ _ _ _ _ _ _ _) y
  rw [h384] at g1 g2
  have e : 2 * (∑ i, relu (∑ k, w k * v (ptP i k) + b) - ∑ i, relu (∑ k, w k * v (ptM i k) + b))
      = ∑ i, |∑ k, (zP i k : ℝ) * y k| - ∑ i, |∑ k, (zM i k : ℝ) * y k| := by
    simp only [pre_P, pre_M, mul_sub, mul_sum, two_relu, ← hy]
    simp only [sum_add_distrib]; have := balanced y; linarith
  rw [abs_le]; constructor <;> linarith

/-- lower bound: no ReLU net of any width does it for less -/
theorem sorted_lower {m : ℕ} (N : Net 4 m) (hN : N.Sep relu sorted4) : 4 * √6 ≤ N.price := by
  have hP : ∀ i, 1 ≤ N.out relu (ptP i) := fun i => by
    have h := hN (ptP i); have : sorted4 (ptP i) = 1 := by fin_cases i <;> simp [sorted4, ptP]
    rwa [this, one_mul] at h
  have hM : ∀ i, 1 ≤ - N.out relu (ptM i) := fun i => by
    have h := hN (ptM i); have : sorted4 (ptM i) = -1 := by fin_cases i <;> simp [sorted4, ptM]
    rwa [this, neg_one_mul] at h
  have h16 : (16 : ℝ) ≤ ∑ i, N.out relu (ptP i) - ∑ i, N.out relu (ptM i) := by
    have a1 := sum_le_sum fun i (_ : i ∈ univ) => hP i
    have a2 := sum_le_sum fun i (_ : i ∈ univ) => hM i
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_neg_distrib] at a1 a2; norm_num at a1 a2; linarith
  have hs : ∑ i, N.out relu (ptP i) - ∑ i, N.out relu (ptM i)
      = ∑ j, N.a j * (∑ i, relu (N.pre j (ptP i)) - ∑ i, relu (N.pre j (ptM i))) := by
    simp only [Net.out, sum_add_distrib, mul_sub, sum_sub_distrib, mul_sum]
    rw [sum_comm, sum_comm (f := fun i j => N.a j * relu (N.pre j (ptM i)))]; ring
  have hb : ∑ j, N.a j * (∑ i, relu (N.pre j (ptP i)) - ∑ i, relu (N.pre j (ptM i))) ≤ 2 / 3 * √6 * N.price := by
    unfold Net.price; rw [mul_sum]; refine sum_le_sum fun j _ => ?_
    calc _ ≤ |N.a j| * |∑ i, relu (N.pre j (ptP i)) - ∑ i, relu (N.pre j (ptM i))| := by rw [← abs_mul]; exact le_abs_self _
      _ ≤ |N.a j| * (4 / 3 * √6 * N.len j) := mul_le_mul_of_nonneg_left (unit_bound (N.w j) (N.b j)) (abs_nonneg _)
      _ = _ := by ring
  have h6 : √6 * √6 = 6 := Real.mul_self_sqrt (by norm_num)
  have hs6 : 0 < √6 := Real.sqrt_pos.2 (by norm_num)
  have : √6 * (4 * √6) ≤ √6 * N.price := by rw [hs] at h16; nlinarith
  exact le_of_mul_le_mul_left this hs6

/-- the net made of two V shapes -/
noncomputable def twoV : Net 4 4 := ⟨![1/2, 1/2, -1/2, -1/2], ![![0, 1, 2, 1], ![0, -1, -2, -1], ![2, -1, 0, 1], ![-2, 1, 0, -1]], 0, 0⟩
lemma twoV_sep : twoV.Sep relu sorted4 := by
  intro x
  rcases Int.units_eq_one_or (x 0) with h0 | h0 <;> rcases Int.units_eq_one_or (x 1) with h1 | h1 <;>
    rcases Int.units_eq_one_or (x 2) with h2 | h2 <;> rcases Int.units_eq_one_or (x 3) with h3 | h3 <;>
    simp [sorted4, Net.out, Net.pre, twoV, relu, v, Fin.sum_univ_succ, h0, h1, h2, h3] <;> norm_num
lemma twoV_price : twoV.price = 4 * √6 := by
  have h : ∀ j, twoV.len j = √6 := fun j => by
    unfold Net.len; congr 1; fin_cases j <;> simp [Net.sq, twoV, Fin.sum_univ_succ] <;> norm_num
  simp only [Net.price, h]; simp [twoV, Fin.sum_univ_succ, abs_of_pos]; ring

/-- **The ReLU price of "sorted" is exactly `4 √6`, and so is its lowest cost.** -/
theorem sorted_price : IsLeast (prices relu sorted4) (4 * √6) :=
  ⟨⟨4, twoV, twoV_sep, twoV_price⟩, by rintro _ ⟨m, N, hN, rfl⟩; exact sorted_lower N hN⟩
theorem sorted_cost : IsLeast (costs relu sorted4) (4 * √6) := by
  constructor
  · obtain ⟨N, h1, h2⟩ := rescale relu relu_hom twoV
    exact ⟨4, N, fun x => by rw [h1]; exact twoV_sep x, h2.trans twoV_price⟩
  · rintro _ ⟨m, N, hN, rfl⟩; exact (sorted_lower N hN).trans (price_le_cost N)
/-- the price as one number -/
theorem gamma_sorted : sInf (prices relu sorted4) = 4 * √6 := sorted_price.csInf_eq
theorem gamma_sorted_cost : sInf (costs relu sorted4) = 4 * √6 := sorted_cost.csInf_eq

end sorted

/-! ### The formula for "sorted" -/
theorem sorted_identity : ∀ a ∈ ({-1, 1} : Finset ℤ), ∀ b ∈ ({-1, 1} : Finset ℤ), ∀ c ∈ ({-1, 1} : Finset ℤ), ∀ d ∈ ({-1, 1} : Finset ℤ),
    2 * (if (a ≤ b ∧ b ≤ c ∧ c ≤ d) ∨ (a ≥ b ∧ b ≥ c ∧ c ≥ d) then (1 : ℤ) else -1) = |b + 2 * c + d| - |2 * a - b + d| := by decide

end Census
#print axioms Census.half
#print axioms Census.half_many
#print axioms Census.one_per_type
#print axioms Census.all_or_nothing
#print axioms Census.blind_spot
#print axioms Census.no_prediction
#print axioms Census.mean_margin
#print axioms Census.eig_pos
#print axioms Census.price_le_cost
#print axioms Census.rescale
#print axioms Census.inf_cost_eq_inf_price
#print axioms Census.prices_type
#print axioms Census.certificate
#print axioms Census.sorted_identity
#print axioms Census.sorted_price
#print axioms Census.sorted_cost
#print axioms Census.equivariant_const
#print axioms Census.types_half
#print axioms Census.exists_alpha
#print axioms Census.blind_levels
#print axioms Census.M_binom
#print axioms Census.fourier
#print axioms Census.act_act
#print axioms Census.gamma_sorted
#print axioms Census.gamma_sorted_cost
#print axioms Census.loo_formula
#print axioms Census.inv_mul
#print axioms Census.eig_card

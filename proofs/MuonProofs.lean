import Mathlib

/-! Partial Lean 4 formalization of scalar algebraic steps of the report.
    No custom axioms or sorry. Not compiled in the report environment.
    Requires a compatible Mathlib installation. Matrix/SVD/Ky Fan reduction
    and rational interval certificates are proved separately in the report. -/
namespace MuonProofs

/-- Endpoint chord after multiplication by the positive eigenvalue. -/
theorem chord_numerator (mu L x : ℝ) (hl : mu ≤ x) (hu : x ≤ L) :
    L * mu ≤ x * (L + mu - x) := by
  have h := mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr hu)
  nlinarith

/-- Core monotonicity inequality in the sharp rank-r polar bound. -/
theorem endpoint_product (mu L S c : ℝ) (hm : 0 < mu)
    (hs : L ≤ S) (hc : mu ≤ c) :
    (c + S) * (L + mu - c) ≤ (mu + S) * L := by
  have h₁ : 0 ≤ c - mu := sub_nonneg.mpr hc
  have h₂ : 0 ≤ c + S - L := by linarith
  have h := mul_nonneg h₁ h₂
  nlinarith

/-- Scalar Kantorovich numerator, from a completed square. -/
theorem kantorovich_numerator (mu L c : ℝ) :
    4 * c * (L + mu - c) ≤ (L + mu)^2 := by
  nlinarith [sq_nonneg (2*c - L - mu)]

/-- Scalar direction-gap algebra. -/
theorem directional_identity (c b : ℝ) (hc : c ≠ 0) :
    (c^2*b - c)/c^2 = b - 1/c := by
  field_simp [hc]
  <;> ring

/-- Quadratic line search: completion of the square, without differentiation. -/
theorem line_search_identity (a b t : ℝ) (hb : b ≠ 0) :
    a*t - b*t^2/2 = a^2/(2*b) - b*(t-a/b)^2/2 := by
  field_simp [hb]
  <;> ring

/-- The endpoint reduction gives a bound on C*b from c and S. -/
theorem polar_denominator (mu L S c C b : ℝ)
    (hm : 0 < mu) (hL : 0 < L) (hs : L ≤ S) (hc : mu ≤ c)
    (hb : 0 ≤ b) (hC : C ≤ c+S) (hcs : 0 ≤ c+S)
    (hchord : L*mu*b ≤ L+mu-c) :
    mu*(C*b) ≤ mu+S := by
  have h₁ : C*b ≤ (c+S)*b := mul_le_mul_of_nonneg_right hC hb
  have h₂ : L*mu*(C*b) ≤ L*mu*((c+S)*b) :=
    mul_le_mul_of_nonneg_left h₁ (mul_nonneg hL.le hm.le)
  have h₃ := mul_le_mul_of_nonneg_left hchord hcs
  have h₄ := endpoint_product mu L S c hm hs hc
  have h₅ : L*(mu*(C*b)) ≤ L*(mu+S) := by
    calc
      L*(mu*(C*b)) = L*mu*(C*b) := by ring
      _ ≤ L*mu*((c+S)*b) := h₂
      _ = (c+S)*(L*mu*b) := by ring
      _ ≤ (c+S)*(L+mu-c) := h₃
      _ ≤ (mu+S)*L := h₄
      _ = L*(mu+S) := by ring
  exact le_of_mul_le_mul_left h₅ hL

/-- Stereographic parametrization used for the exact rational NS witness. -/
theorem unit_spectrum (t : ℝ) (h : 1+15*t^2 ≠ 0) :
    ((1-15*t^2)/(1+15*t^2))^2 + 15*(2*t/(1+15*t^2))^2 = 1 := by
  field_simp [h]
  <;> ring

end MuonProofs

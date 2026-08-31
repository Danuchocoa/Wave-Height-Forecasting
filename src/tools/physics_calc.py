"""
HydrodynamicValidator — External Physics Compliance Calculator.

Responsible for:
  1. Validating predicted WHTH against fundamental fluid dynamic limits
  2. Five constraint checks: steepness, depth-breaking, period bounds,
     delta_H range, temporal smoothness
  3. Computing physics-constrained corrections when violations occur
  4. Feeding correction constraints back to the agent for re-inference

All arithmetic and exact physical compliance are handled here, NOT in
the LLM weights. The model proposes; physics disposes.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum


# ---------------------------------------------------------------------------
# Physical constants & empirical bounds
# ---------------------------------------------------------------------------
G = 9.81                         # gravitational acceleration (m/s²)

# Stokes theoretical wave steepness limit (H/L ≤ 1/7 ≈ 0.1429)
MAX_STEEPNESS_STOKES = 1.0 / 7.0
MAX_STEEPNESS_WARN   = 0.10

# McCowan depth-induced breaking criterion (H/d ≤ 0.78)
MAX_DEPTH_RATIO = 0.78

# Sensor artifact period bounds (seconds)
MIN_PERIOD = 0.5
MAX_PERIOD = 30.0

# Wave-spread differential ΔH_t empirical bounds (1-99th percentile)
DELTA_H_MIN = 0.05
DELTA_H_MAX = 0.50

# Temporal smoothness: max WHTH change in 2 hours
# 3σ of ΔWHTH from clean data ≈ 1.5 m
MAX_DELTA_WHTH_2H = 1.5


class ViolationSeverity(Enum):
    """Severity level of a physics constraint violation."""
    WARNING = "warning"     # close to limit but not exceeded
    VIOLATION = "violation" # physically implausible
    CRITICAL = "critical"   # fundamental law broken


@dataclass
class ValidationResult:
    """Output of HydrodynamicValidator.validate()."""
    is_valid: bool
    violations: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[Dict[str, str]] = field(default_factory=list)
    correction: Optional[float] = None
    correction_reason: str = ""
    details: Dict[str, float] = field(default_factory=dict)


class HydrodynamicValidator:
    """
    Analytical physics validator for wave height predictions.

    Usage:
        validator = HydrodynamicValidator()
        result = validator.validate(
            whth_pred=2.5,          # model's raw prediction (m)
            peak_period=8.0,        # WPTH at forecast time (s)
            depth=28.0,             # DEPTH at forecast time (m)
            whth_current=2.3,       # WHTH at time t (m)
            delta_H=0.31,           # ΔH_t at forecast time
        )
        if not result.is_valid:
            whth_corrected = result.correction  # physics-constrained value
    """

    def validate(
        self,
        whth_pred: float,
        peak_period: Optional[float] = None,
        depth: Optional[float] = None,
        whth_current: Optional[float] = None,
        delta_H: Optional[float] = None,
        mean_period: Optional[float] = None,
    ) -> ValidationResult:
        """
        Run all five physics constraint checks.

        Args:
            whth_pred: Raw WHTH prediction from model (m).
            peak_period: Wave peak period WPTH (s), for steepness check.
            depth: Water depth (m), for breaking check.
            whth_current: WHTH at preceding timestep (m), for smoothness.
            delta_H: Wave-spread differential ΔH_t, for range check.
            mean_period: Wave mean period WPMH (s), alternative for steepness.

        Returns:
            ValidationResult with validity, violations, and correction.
        """
        violations = []
        warnings = []
        details = {}

        # ---- Check 1: Basic sanity ----
        if whth_pred < 0:
            violations.append({
                "check": "non_negative",
                "severity": ViolationSeverity.CRITICAL.value,
                "detail": f"WHTH = {whth_pred:.3f} m < 0",
            })

        if whth_pred > 20:
            violations.append({
                "check": "upper_bound",
                "severity": ViolationSeverity.CRITICAL.value,
                "detail": f"WHTH = {whth_pred:.3f} m > 20 m (extreme)",
            })

        # ---- Check 2: Wave Steepness ----
        if peak_period is not None and peak_period > EPS:
            steepness = self._compute_steepness(whth_pred, peak_period)
            details["steepness"] = steepness

            if steepness > MAX_STEEPNESS_STOKES:
                violations.append({
                    "check": "steepness",
                    "severity": ViolationSeverity.VIOLATION.value,
                    "detail": (f"H/L = {steepness:.4f} > {MAX_STEEPNESS_STOKES:.4f} "
                               f"(Stokes limit). WHTH={whth_pred:.2f}m, T={peak_period:.1f}s"),
                })
            elif steepness > MAX_STEEPNESS_WARN:
                warnings.append({
                    "check": "steepness",
                    "severity": ViolationSeverity.WARNING.value,
                    "detail": f"H/L = {steepness:.4f} > {MAX_STEEPNESS_WARN:.2f} (near-breaking)",
                })

        # ---- Check 3: Depth-Induced Breaking ----
        if depth is not None and depth > EPS:
            h_over_d = whth_pred / depth
            details["H_over_d"] = h_over_d

            if h_over_d > MAX_DEPTH_RATIO:
                violations.append({
                    "check": "depth_breaking",
                    "severity": ViolationSeverity.VIOLATION.value,
                    "detail": (f"H/d = {h_over_d:.3f} > {MAX_DEPTH_RATIO}. "
                               f"WHTH={whth_pred:.2f}m, depth={depth:.2f}m"),
                })

        # ---- Check 4: Period Sanity ----
        # (only flag if period is clearly a sensor error)
        if peak_period is not None:
            if peak_period < MIN_PERIOD:
                violations.append({
                    "check": "period_min",
                    "severity": ViolationSeverity.VIOLATION.value,
                    "detail": f"T = {peak_period:.2f}s < {MIN_PERIOD}s (sensor artifact)",
                })
            elif peak_period > MAX_PERIOD:
                violations.append({
                    "check": "period_max",
                    "severity": ViolationSeverity.WARNING.value,
                    "detail": f"T = {peak_period:.1f}s > {MAX_PERIOD}s (unusual)",
                })

        if mean_period is not None:
            details["mean_period"] = mean_period
            if mean_period < MIN_PERIOD:
                violations.append({
                    "check": "mean_period_min",
                    "severity": ViolationSeverity.VIOLATION.value,
                    "detail": f"Tm = {mean_period:.2f}s < {MIN_PERIOD}s",
                })

        # ---- Check 5: Delta_H Range ----
        if delta_H is not None:
            details["delta_H"] = delta_H
            if delta_H < DELTA_H_MIN:
                violations.append({
                    "check": "delta_H_low",
                    "severity": ViolationSeverity.WARNING.value,
                    "detail": (f"ΔH = {delta_H:.4f} < {DELTA_H_MIN} "
                               f"(narrow-banded, may indicate sensor issue)"),
                })
            elif delta_H > DELTA_H_MAX:
                violations.append({
                    "check": "delta_H_high",
                    "severity": ViolationSeverity.WARNING.value,
                    "detail": (f"ΔH = {delta_H:.4f} > {DELTA_H_MAX} "
                               f"(broad-banded, possible outlier)"),
                })

        # ---- Check 6: Temporal Smoothness ----
        if whth_current is not None:
            delta_whth = abs(whth_pred - whth_current)
            details["delta_WHTH"] = delta_whth

            if delta_whth > MAX_DELTA_WHTH_2H:
                violations.append({
                    "check": "temporal_smoothness",
                    "severity": ViolationSeverity.VIOLATION.value,
                    "detail": (f"|ΔWHTH| = {delta_whth:.3f} m > {MAX_DELTA_WHTH_2H} m "
                               f"in 2h. From {whth_current:.3f} to {whth_pred:.3f}"),
                })

        # ---- Compute correction if violations exist ----
        is_valid = len(violations) == 0
        correction = None
        reason = ""

        if not is_valid:
            correction, reason = self._compute_correction(
                whth_pred, peak_period, depth, whth_current, violations
            )

        return ValidationResult(
            is_valid=is_valid,
            violations=violations,
            warnings=warnings,
            correction=correction,
            correction_reason=reason,
            details=details,
        )

    # ------------------------------------------------------------------
    # Constraint computations
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_steepness(whth: float, period: float) -> float:
        """
        Wave steepness ε = H / L.

        Deep-water wavelength: L = g·T² / (2π)
        """
        wavelength = G * period**2 / (2 * np.pi)
        if wavelength < EPS:
            return float("inf")
        return whth / wavelength

    def _compute_correction(
        self,
        whth_pred: float,
        peak_period: Optional[float],
        depth: Optional[float],
        whth_current: Optional[float],
        violations: List[Dict],
    ) -> Tuple[float, str]:
        """
        Physics-constrained projection of the raw prediction.

        Strategy:
          1. Start from raw prediction
          2. Apply each violated constraint as a bound
          3. Project onto the feasible region
        """
        upper_bounds = [float("inf")]
        lower_bounds = [0.0]
        reasons = []

        # Steepness bound: H ≤ 0.1429 * g * T² / (2π)
        if peak_period is not None and peak_period > EPS:
            max_H_steepness = MAX_STEEPNESS_STOKES * G * peak_period**2 / (2 * np.pi)
            upper_bounds.append(max_H_steepness)
            if whth_pred > max_H_steepness:
                reasons.append(f"steepness cap ({max_H_steepness:.2f}m)")

        # Depth breaking bound: H ≤ 0.78 * d
        if depth is not None and depth > EPS:
            max_H_depth = MAX_DEPTH_RATIO * depth
            upper_bounds.append(max_H_depth)
            if whth_pred > max_H_depth:
                reasons.append(f"depth cap ({max_H_depth:.2f}m)")

        # Temporal smoothness: H ∈ [current - 1.5, current + 1.5]
        if whth_current is not None:
            lower_bounds.append(whth_current - MAX_DELTA_WHTH_2H)
            upper_bounds.append(whth_current + MAX_DELTA_WHTH_2H)
            if abs(whth_pred - whth_current) > MAX_DELTA_WHTH_2H:
                reasons.append(f"smoothness bound ({whth_current-MAX_DELTA_WHTH_2H:.2f} to "
                               f"{whth_current+MAX_DELTA_WHTH_2H:.2f}m)")

        # Project
        lower = max(lower_bounds)
        upper = min(upper_bounds)
        corrected = np.clip(whth_pred, lower, upper)

        reason_str = " + ".join(reasons) if reasons else "bounds applied"
        return corrected, reason_str

    # ------------------------------------------------------------------
    # Batch validation
    # ------------------------------------------------------------------

    def validate_batch(
        self,
        whth_preds: np.ndarray,
        peak_periods: Optional[np.ndarray] = None,
        depths: Optional[np.ndarray] = None,
        whth_currents: Optional[np.ndarray] = None,
        delta_Hs: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Validate and correct a batch of predictions.

        Returns:
            corrected: Physics-constrained predictions.
            flags: 0 = valid, 1 = corrected.
            n_violations: Total number of violations found.
        """
        n = len(whth_preds)
        corrected = whth_preds.copy()
        flags = np.zeros(n, dtype=np.int32)
        n_violations = 0

        for i in range(n):
            result = self.validate(
                whth_pred=float(whth_preds[i]),
                peak_period=float(peak_periods[i]) if peak_periods is not None else None,
                depth=float(depths[i]) if depths is not None else None,
                whth_current=float(whth_currents[i]) if whth_currents is not None else None,
                delta_H=float(delta_Hs[i]) if delta_Hs is not None else None,
            )
            if not result.is_valid:
                n_violations += 1
                if result.correction is not None:
                    corrected[i] = result.correction
                    flags[i] = 1

        return corrected, flags, n_violations


# ---------------------------------------------------------------------------
# Module-level constants for external reference
# ---------------------------------------------------------------------------
EPS = 1e-8  # re-export for convenience

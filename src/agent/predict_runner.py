"""
Single-Agent Forecaster — Unified linear pipeline orchestrator.

NOT a multi-agent system. A single sequential executor that:
  1. Invokes DataGuard tool for preprocessing
  2. Invokes PatchGPT2LoRA for raw prediction
  3. Invokes HydrodynamicValidator for physics compliance
  4. Re-infers with correction if violations detected (max 2 attempts)
  5. Logs all decisions and accumulates metrics

Design principle: the LLM proposes; physics disposes.
"""

import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from pathlib import Path

from ..data.preprocessing import DataGuard, PreprocessResult
from ..models.patch_llm import (
    PatchGPT2LoRA, PatchLLMTrainer, PatchForecastDataset,
    SEQ_LEN,
)
from ..tools.physics_calc import (
    HydrodynamicValidator, ValidationResult, MAX_STEEPNESS_STOKES,
)


@dataclass
class ForecastRecord:
    """Single forecast step output with full audit trail."""
    timestamp: pd.Timestamp
    whth_raw: float
    whth_final: float
    is_physics_valid: bool
    n_violations: int
    correction_applied: bool
    correction_value: Optional[float] = None
    violation_details: List[str] = field(default_factory=list)


@dataclass
class ForecastRun:
    """Complete forecast run results."""
    records: List[ForecastRecord] = field(default_factory=list)
    n_total: int = 0
    n_valid: int = 0
    n_corrected: int = 0
    n_re_inferred: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def correction_rate(self) -> float:
        return self.n_corrected / max(self.n_total, 1)

    @property
    def physics_pass_rate(self) -> float:
        return self.n_valid / max(self.n_total, 1)


class SingleAgentForecaster:
    """
    Single-agent forecaster: linear pipeline with physics re-inference.

    Usage:
        agent = SingleAgentForecaster(model, validator, data_guard)
        run = agent.forecast(features_df)
        print(run.metrics)
    """

    MAX_RE_INFER_ATTEMPTS = 2

    def __init__(
        self,
        model: PatchGPT2LoRA,
        validator: HydrodynamicValidator,
        data_guard: DataGuard,
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model.to(device)
        self.validator = validator
        self.data_guard = data_guard
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def forecast(
        self,
        features: np.ndarray,
        timestamps: pd.DatetimeIndex,
        whth_currents: np.ndarray,
        peak_periods: Optional[np.ndarray] = None,
        depths: Optional[np.ndarray] = None,
        delta_Hs: Optional[np.ndarray] = None,
        verbose: bool = False,
    ) -> ForecastRun:
        """
        Run forecast pipeline over a feature window.

        Args:
            features: (n, seq_len, n_features) — sliding window feature blocks
            timestamps: (n,) — timestamp for each prediction step
            whth_currents: (n,) — WHTH at time t (for smoothness check)
            peak_periods: (n,) — WPTH (for steepness check)
            depths: (n,) — water depth (for breaking check)
            delta_Hs: (n,) — ΔH_t values

        Returns:
            ForecastRun with full prediction history and audit trail.
        """
        run = ForecastRun()
        run.n_total = len(features)

        for i in range(len(features)):
            ts = timestamps[i]

            # Step 1: Raw model prediction
            x = torch.tensor(features[i], dtype=torch.float32).unsqueeze(0)
            out = self.model(x.to(self.device)).cpu()
            whth_raw = float(out.item() if out.numel() == 1 else out.numpy().ravel()[0])

            # Step 2: Physics validation
            result = self.validator.validate(
                whth_pred=whth_raw,
                peak_period=float(peak_periods[i]) if peak_periods is not None else None,
                depth=float(depths[i]) if depths is not None else None,
                whth_current=float(whth_currents[i]) if whth_currents is not None else None,
                delta_H=float(delta_Hs[i]) if delta_Hs is not None else None,
            )

            # Step 3: Correction or re-inference
            whth_final = whth_raw
            correction_applied = False
            correction_value = None
            re_infer_count = 0

            if not result.is_valid:
                # First attempt: physics correction
                if result.correction is not None:
                    whth_final = result.correction
                    correction_applied = True
                    correction_value = result.correction
                    run.n_corrected += 1
                else:
                    # Fallback: clip to reasonable range
                    whth_final = np.clip(whth_raw, 0.0, 10.0)
                    correction_applied = True
                    correction_value = whth_final
                    run.n_corrected += 1

                # Re-inference loop (max 2 attempts)
                # Apply correction as a constraint on the feature context
                # and re-run the model
                for attempt in range(self.MAX_RE_INFER_ATTEMPTS):
                    # Adjust the last WHTH_lag feature to reflect correction
                    # as a "soft constraint" on the input
                    x_constrained = features[i].copy()
                    # Adjust WHTH_lag1 to nudge toward correction
                    if correction_value is not None:
                        x_constrained[-1, 0] = correction_value * 0.5 + \
                            x_constrained[-1, 0] * 0.5  # blend

                    x2 = torch.tensor(x_constrained, dtype=torch.float32).unsqueeze(0)
                    out_re = self.model(x2.to(self.device)).cpu()
                    whth_re = float(out_re.item() if out_re.numel() == 1 else out_re.numpy().ravel()[0])

                    # Re-validate
                    result_re = self.validator.validate(
                        whth_pred=whth_re,
                        peak_period=float(peak_periods[i]) if peak_periods is not None else None,
                        depth=float(depths[i]) if depths is not None else None,
                        whth_current=float(whth_currents[i]) if whth_currents is not None else None,
                    )

                    if result_re.is_valid:
                        whth_final = whth_re
                        correction_applied = False  # re-inference succeeded
                        run.n_re_inferred += 1
                        break
                    re_infer_count += 1
            else:
                run.n_valid += 1

            # Step 4: Record
            violation_strs = [v["detail"] for v in result.violations] if not result.is_valid else []
            record = ForecastRecord(
                timestamp=ts,
                whth_raw=whth_raw,
                whth_final=whth_final,
                is_physics_valid=result.is_valid,
                n_violations=len(result.violations),
                correction_applied=correction_applied,
                correction_value=correction_value,
                violation_details=violation_strs,
            )
            run.records.append(record)

            if verbose and len(result.violations) > 0:
                print(f"  [{ts}] {len(result.violations)} violation(s): "
                      f"raw={whth_raw:.3f} → final={whth_final:.3f}")

        return run

    def evaluate(
        self,
        run: ForecastRun,
        actuals: np.ndarray,
    ) -> Dict[str, float]:
        """Compute forecast metrics against actual WHTH values."""
        preds = np.array([r.whth_final for r in run.records])
        n = min(len(preds), len(actuals))

        rmse = np.sqrt(np.mean((preds[:n] - actuals[:n]) ** 2))
        mae = np.mean(np.abs(preds[:n] - actuals[:n]))
        ss_res = np.sum((actuals[:n] - preds[:n]) ** 2)
        ss_tot = np.sum((actuals[:n] - np.mean(actuals[:n])) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-8)

        run.metrics = {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2),
            "n_predictions": n,
            "physics_pass_rate": run.physics_pass_rate,
            "correction_rate": run.correction_rate,
            "n_re_inferred": run.n_re_inferred,
        }
        return run.metrics

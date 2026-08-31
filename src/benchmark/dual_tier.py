"""
Dual-Tier Benchmarking: Open-Weights Patch-LLM vs Classical Models.

Compares:
  1. Open tier:  GPT-2 + LoRA with patch embeddings (local, trainable)
  2. Classical:   GradientBoostingRegressor (sklearn, best from Step 2)
  3. Persistence: WHTH(t+1) = WHTH(t) (naive baseline)

Generates comparison table, bar charts, and scatter plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


@dataclass
class ModelResult:
    """Single model evaluation result."""
    name: str
    rmse: float
    mae: float
    r2: float
    predictions: np.ndarray
    actuals: np.ndarray


class DualTierBenchmark:
    """
    Compare multiple forecasting models on the same test data.

    Usage:
        bench = DualTierBenchmark(fig_dir="figures")
        results = bench.run(all_model_predictions, y_test)
        bench.plot(results)
        bench.report(results)
    """

    def __init__(self, fig_dir: str = "figures_benchmark"):
        self.fig_dir = Path(fig_dir)
        self.fig_dir.mkdir(exist_ok=True)

    def evaluate(
        self,
        name: str,
        predictions: np.ndarray,
        actuals: np.ndarray,
    ) -> ModelResult:
        """Compute metrics for one model."""
        n = min(len(predictions), len(actuals))
        p, a = predictions[:n], actuals[:n]

        return ModelResult(
            name=name,
            rmse=float(np.sqrt(mean_squared_error(a, p))),
            mae=float(mean_absolute_error(a, p)),
            r2=float(r2_score(a, p)),
            predictions=p,
            actuals=a,
        )

    def comparison_table(
        self, results: Dict[str, ModelResult]
    ) -> pd.DataFrame:
        """Build sorted comparison DataFrame."""
        rows = []
        for name, r in results.items():
            rows.append({
                "Model": name,
                "RMSE (m)": round(r.rmse, 4),
                "MAE (m)": round(r.mae, 4),
                "R²": round(r.r2, 4),
            })
        df = pd.DataFrame(rows).sort_values("RMSE (m)")
        return df

    def plot(self, results: Dict[str, ModelResult]) -> None:
        """Generate comparison visualizations."""
        # --- Bar chart: RMSE comparison ---
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        names = list(results.keys())
        rmse_vals = [r.rmse for r in results.values()]
        mae_vals  = [r.mae for r in results.values()]
        r2_vals   = [r.r2 for r in results.values()]

        colors = ["#2c7bb6"] * len(names)
        best_idx = np.argmin(rmse_vals)
        colors[best_idx] = "#d7191c"

        axes[0].bar(names, rmse_vals, color=colors, edgecolor="white")
        axes[0].set_title("RMSE (m) — lower is better")
        axes[0].tick_params(axis="x", rotation=15, labelsize=8)
        for i, v in enumerate(rmse_vals):
            axes[0].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=7)

        colors2 = ["#2c7bb6"] * len(names)
        colors2[np.argmin(mae_vals)] = "#d7191c"
        axes[1].bar(names, mae_vals, color=colors2, edgecolor="white")
        axes[1].set_title("MAE (m) — lower is better")
        axes[1].tick_params(axis="x", rotation=15, labelsize=8)
        for i, v in enumerate(mae_vals):
            axes[1].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=7)

        colors3 = ["#2c7bb6"] * len(names)
        colors3[np.argmax(r2_vals)] = "#d7191c"
        axes[2].bar(names, r2_vals, color=colors3, edgecolor="white")
        axes[2].set_title("R² — higher is better")
        axes[2].tick_params(axis="x", rotation=15, labelsize=8)
        for i, v in enumerate(r2_vals):
            axes[2].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=7)

        for ax in axes:
            ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        fig.savefig(self.fig_dir / "benchmark_comparison.png",
                    dpi=200, bbox_inches="tight")
        plt.close(fig)

        # --- Scatter: best model ---
        best_name = names[np.argmin(rmse_vals)]
        best = results[best_name]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(best.actuals, best.predictions, s=5, alpha=0.4,
                   color="steelblue", edgecolor="none")
        lims = [min(best.actuals.min(), best.predictions.min()),
                max(best.actuals.max(), best.predictions.max())]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect")
        ax.set_xlabel("Actual WHTH (m)")
        ax.set_ylabel("Predicted WHTH (m)")
        ax.set_title(f"{best_name}\nRMSE={best.rmse:.4f}  MAE={best.mae:.4f}  "
                     f"R²={best.r2:.4f}")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(self.fig_dir / "benchmark_best_scatter.png",
                    dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"Benchmark figures saved to {self.fig_dir}/")

    def report(self, results: Dict[str, ModelResult]) -> str:
        """Generate a formatted text report."""
        df = self.comparison_table(results)
        lines = [
            "=" * 60,
            "DUAL-TIER BENCHMARKING REPORT",
            "=" * 60,
            "",
            df.to_string(index=False),
            "",
            f"Best model: {df.iloc[0]['Model']} "
            f"(RMSE={df.iloc[0]['RMSE (m)']:.4f} m, "
            f"R²={df.iloc[0]['R²']:.4f})",
            "=" * 60,
        ]
        report_str = "\n".join(lines)
        print(report_str)
        return report_str


def compare_models(
    predictions: Dict[str, np.ndarray],
    actuals: np.ndarray,
    fig_dir: str = "figures_benchmark",
) -> pd.DataFrame:
    """Convenience function: compare and return results table."""
    bench = DualTierBenchmark(fig_dir)
    results = {}
    for name, preds in predictions.items():
        results[name] = bench.evaluate(name, preds, actuals)
    bench.plot(results)
    bench.report(results)
    return bench.comparison_table(results)

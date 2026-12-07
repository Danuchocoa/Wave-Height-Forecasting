#!/usr/bin/env python3
"""models package — one trainer per model family, keyed by the `family` field
of config/experiments.yaml. Every trainer has the signature

    train(spec, data, device, recorder, log) -> dict | None

where spec is the run's RunSpec, data the shared DataBundle, recorder the
RunRecorder for outputs/runs/{model}/{hp}/, and the returned dict is the
results.json payload (or None on failure — the recorder already recorded it).
"""
import importlib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from run_pipeline import physics_correct, _per_station_metrics

MODEL_REGISTRY = {
    "decoder_llm": ("models.decoder_llm", "train_decoder_llm"),
    "timesfm":     ("models.timesfm_model", "train_timesfm"),
    "chronos":     ("models.chronos_model", "train_chronos"),
    "moirai":      ("models.moirai_model", "train_moirai"),
}


def get_trainer(family):
    if family not in MODEL_REGISTRY:
        raise KeyError(f"unknown family '{family}' (have: {sorted(MODEL_REGISTRY)})")
    mod_name, fn_name = MODEL_REGISTRY[family]
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def evaluate_window_predictions(preds_raw, acts, te_meta, recorder, log,
                                model_label, val_rmse_best=None):
    """Shared final evaluation: physics-corrected RMSE/R2/per-station on the
    window test set + test_predictions.csv. Returns the results.json payload."""
    preds_raw = np.asarray(preds_raw, dtype=float)
    acts = np.asarray(acts, dtype=float)
    # raw (pre-physics) metrics — reported for the frozen configs
    rmse_raw = float(np.sqrt(mean_squared_error(acts, preds_raw)))
    r2_raw = float(r2_score(acts, preds_raw))
    acc_raw = float((np.abs(acts - preds_raw) <= 0.25).mean() * 100.0)
    preds_c, viol = physics_correct(preds_raw,
                                    peak_period=te_meta["wppe"],
                                    depth=te_meta["depth"],
                                    whth_current=te_meta["whth_current"])
    n_viol = int(np.asarray(viol).sum())
    rmse = float(np.sqrt(mean_squared_error(acts, preds_c)))
    r2 = float(r2_score(acts, preds_c))
    per_station = _per_station_metrics(te_meta["station"], acts, preds_c)
    tol_acc = float((np.abs(acts - preds_c) <= 0.25).mean() * 100.0)
    log._log(f"{model_label}: RMSE={rmse:.4f}m R2={r2:.4f} acc±0.25={tol_acc:.1f}% "
             f"({n_viol} physics corrections / {len(preds_raw)} windows)")
    recorder.save_predictions("test", -1, te_meta["time"], te_meta["station"],
                              preds_raw, preds_c, acts, np.asarray(viol))
    return {
        "rmse": rmse, "r2": r2, "acc_pm025": tol_acc,
        "rmse_raw": rmse_raw, "r2_raw": r2_raw, "acc_pm025_raw": acc_raw,
        "n_physics_corrections": n_viol,
        "n_test_windows": int(len(preds_raw)),
        "val_rmse_best": val_rmse_best,
        "per_station": per_station,
        "config": None,  # filled by the driver with the run spec
    }

"""
TRUVI-EV — Error Analysis (Phase 16)
======================================
Analyzes model errors to understand failure patterns.

Outputs:
  - error_analysis.json           (summary statistics)
  - error_analysis_candidates.csv (detailed error records per master prompt Section 31)
"""

import sys
import json
import csv
import argparse
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# Import the TRUVI-EV model architecture and training/prediction helpers
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fusion.train import (
    train_truvi_ev,
    predict_truvi_ev,
    augment_features,
    compute_dampened_class_weights,
    tune_class_multipliers,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

SEED = 42
LABEL_NAMES = ["SUPPORTED", "CONTRADICTED", "UNVERIFIED"]


def main():
    parser = argparse.ArgumentParser(description="TRUVI-EV Error Analysis (Test Set)")
    parser.add_argument("--mode", choices=["improved", "paper"], default="improved")
    args = parser.parse_args()
    improved = args.mode == "improved"

    print("=" * 70)
    print(f"TRUVI-EV — Phase 16: Error Analysis (Test Set, mode={args.mode})")
    print("=" * 70)

    X_train = np.load(DATA_PREDICTIONS_DIR / "X_train.npy")
    y_train = np.load(DATA_PREDICTIONS_DIR / "y_train.npy")
    X_val = np.load(DATA_PREDICTIONS_DIR / "X_val.npy")
    y_val = np.load(DATA_PREDICTIONS_DIR / "y_val.npy")
    X_test = np.load(DATA_PREDICTIONS_DIR / "X_test.npy")
    y_test = np.load(DATA_PREDICTIONS_DIR / "y_test.npy")

    with open(DATA_PREDICTIONS_DIR / "meta_test.json") as f:
        meta_test = json.load(f)
    with open(DATA_PREDICTIONS_DIR / "feature_names.json") as f:
        finfo = json.load(f)
    feature_names = finfo["features"]

    # Load signals data for richer error records
    signals_path = DATA_PREDICTIONS_DIR / "signals_test.jsonl"
    signals_data = {}
    if signals_path.exists():
        with open(signals_path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    signals_data[rec["claim_id"]] = rec

    # Train TRUVI-EV model (same as train.py, selecting checkpoint on val)
    print("\n[1/3] Training TRUVI-EV for test-set error analysis...")
    X_tr_in = augment_features(X_train) if improved else X_train
    X_va_in = augment_features(X_val) if improved else X_val
    X_te_in = augment_features(X_test) if improved else X_test

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_in)
    X_v = scaler.transform(X_va_in)
    X_te = scaler.transform(X_te_in)

    cw = compute_dampened_class_weights(y_train, power=0.45).tolist() if improved else None
    model, _, device = train_truvi_ev(
        X_tr, y_train, X_v, y_val,
        class_weights=cw,
        hidden_dims=(256, 128, 64) if improved else (128, 64, 32),
        lr=0.001, epochs=60 if improved else 30, batch_size=64, patience=15, dropout=0.3,
        use_focal=improved, focal_gamma=1.5, residual_gate=improved,
    )
    _, probs_val, _ = predict_truvi_ev(model, X_v, device)
    mult = tune_class_multipliers(probs_val, y_val) if improved else None
    y_pred, probs, _ = predict_truvi_ev(model, X_te, device, class_multipliers=mult)

    # [2/3] Classification report
    print("\n[2/3] Analysis (Test Set)...")
    report = classification_report(y_test, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    print("Confusion Matrix:")
    print(f"  {'':>15s} {'Pred_S':>8s} {'Pred_C':>8s} {'Pred_U':>8s}")
    for i, label in enumerate(LABEL_NAMES):
        print(f"  {'True_'+label:>15s} {cm[i][0]:>8d} {cm[i][1]:>8d} {cm[i][2]:>8d}")

    # Error analysis
    errors = []
    for i in range(len(y_test)):
        if y_test[i] != y_pred[i]:
            claim_id = meta_test[i]["claim_id"] if i < len(meta_test) else ""
            sig = signals_data.get(claim_id, {})
            evidence = sig.get("retrieved_evidence", [])

            err = {
                "claim_id": claim_id,
                "claim_text": sig.get("claim_text", ""),
                "evidence_text": evidence[0]["chunk_text"][:300] if evidence else "",
                "ground_truth": LABEL_NAMES[y_test[i]],
                "prediction": LABEL_NAMES[y_pred[i]],
                "confidence": round(float(probs[i].max()), 4),
                "nli_entailment": round(float(X_test[i, 2]), 4),
                "nli_contradiction": round(float(X_test[i, 3]), 4),
                "similarity": round(float(X_test[i, 6]), 4),
                "retrieval_score": round(float(X_test[i, 9]), 4),
                "reliability": round(float(X_test[i, 11]), 4),
                "agreement": round(float(X_test[i, 13]), 4),
                # Blank columns for manual annotation
                "error_category": "",  # To be filled: retrieval_failure, nli_error, etc.
            }
            errors.append(err)

    error_types = Counter((e["ground_truth"], e["prediction"]) for e in errors)
    print(f"\nTotal errors: {len(errors)} / {len(y_test)} ({len(errors)/len(y_test)*100:.1f}%)")
    print("\nError Type Distribution:")
    for (true_l, pred_l), count in error_types.most_common():
        print(f"  {true_l} -> {pred_l}: {count} ({count/len(errors)*100:.1f}%)")

    # Feature analysis
    print("\nFeature Analysis (mean values — correct vs error):")
    correct_mask = y_test == y_pred
    error_mask = ~correct_mask
    print(f"  {'Feature':<30s} {'Correct':>10s} {'Error':>10s} {'Diff':>10s}")
    print("  " + "-" * 60)
    for j, fname in enumerate(feature_names):
        corr_mean = np.mean(X_test[correct_mask, j])
        err_mean = np.mean(X_test[error_mask, j]) if error_mask.sum() > 0 else 0
        diff = err_mean - corr_mean
        print(f"  {fname:<30s} {corr_mean:>10.4f} {err_mean:>10.4f} {diff:>+10.4f}")

    # [3/3] Save
    print("\n[3/3] Saving error analysis...")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Error analysis candidates CSV (per master prompt Section 31)
    csv_path = TABLES_DIR / "error_analysis_candidates.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "claim_id", "claim_text", "evidence_text",
            "ground_truth", "prediction", "confidence",
            "nli_entailment", "nli_contradiction", "similarity",
            "retrieval_score", "reliability", "agreement",
            "error_category",
        ])
        writer.writeheader()
        for e in errors[:500]:  # Top 500 errors for review
            writer.writerow(e)
    print(f"  Saved: {csv_path} ({min(len(errors), 500)} candidates)")

    # Error type summary CSV
    csv_path2 = TABLES_DIR / "error_analysis.csv"
    with open(csv_path2, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Error_Type", "Count", "Percentage"])
        for (t, p), c in error_types.most_common():
            writer.writerow([f"{t}->{p}", c, round(c/len(errors)*100, 1)])

    # JSON summary
    error_summary = {
        "phase": "Phase 16 - Error Analysis (Test Set)",
        "split": "test",
        "timestamp": datetime.now().isoformat(),
        "total_samples": len(y_test),
        "total_errors": len(errors),
        "error_rate": round(len(errors) / len(y_test) * 100, 2),
        "error_types": {f"{t}->{p}": c for (t, p), c in error_types.most_common()},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    with open(REPORTS_DIR / "error_analysis.json", "w") as f:
        json.dump(error_summary, f, indent=2)

    print(f"  Saved: {REPORTS_DIR / 'error_analysis.json'}")
    print(f"  Saved: {csv_path2}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())

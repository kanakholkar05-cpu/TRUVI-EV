"""
TRUVI-EV — Ablation Study (Phase 15)
======================================
Systematic removal of each signal group to measure contribution.

Ablation experiments (per master prompt Section 30):
  A1: Full TRUVI-EV (all 17 features with gate)
  A2: Without Evidence Reliability (remove 4 features)
  A3: Without Evidence Agreement (remove 4 features)
  A4: Without Semantic Similarity (remove 4 features)
  A5: Without NLI (remove 5 features)
  A6: Without Reliability Gate (all features, plain MLP — no gate)

All ablations use: same data, same test set, same evaluation metrics.
Only the specified component changes.
"""

import sys
import json
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fusion.train import (
    ReliabilityGatedMLP,
    FocalLoss,
    augment_features,
    compute_dampened_class_weights,
    tune_class_multipliers,
    evaluate_model,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

SEED = 42
LABEL_NAMES = ["SUPPORTED", "CONTRADICTED", "UNVERIFIED"]

# Feature indices
NLI_IDX = [0, 1, 2, 3, 4]
SIM_IDX = [5, 6, 7, 8]
REL_IDX = [9, 10, 11, 12]
AGR_IDX = [13, 14, 15, 16]
ALL_IDX = list(range(17))


class PlainMLP(nn.Module):
    """Same MLP but WITHOUT the reliability gate — for A6 ablation."""
    def __init__(self, input_dim, hidden_dims=(128, 64, 32), num_classes=3, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        logits = self.classifier(x)
        return logits, None


def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test,
                       feature_indices, model_class, name,
                       epochs=30, batch_size=64, patience=15,
                       improved=False, class_weights=None):
    """Train a model on selected features, select best checkpoint on val, evaluate on test."""
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = X_train[:, feature_indices]
    X_v = X_val[:, feature_indices]
    X_te = X_test[:, feature_indices]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_v = scaler.transform(X_v)
    X_te = scaler.transform(X_te)

    X_tr_t = torch.FloatTensor(X_tr).to(device)
    y_tr_t = torch.LongTensor(y_train).to(device)
    X_v_t = torch.FloatTensor(X_v).to(device)
    y_v_t = torch.LongTensor(y_val).to(device)
    X_te_t = torch.FloatTensor(X_te).to(device)

    weight_tensor = torch.FloatTensor(class_weights).to(device) if class_weights is not None else None
    criterion = (
        FocalLoss(weight=weight_tensor, gamma=1.5, label_smoothing=0.02).to(device)
        if improved else nn.CrossEntropyLoss()
    )

    input_dim = len(feature_indices)
    hidden_dims = (256, 128, 64) if improved else (128, 64, 32)
    kwargs = {"residual_gate": True} if (improved and model_class is ReliabilityGatedMLP) else {}
    model = model_class(input_dim, hidden_dims, 3, 0.3, **kwargs).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3 if improved else 1e-4)
    scheduler = (
        optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        if improved else optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    )

    best_val_f1 = -1
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr_t))
        for i in range(0, len(X_tr_t), batch_size):
            idx = perm[i:i+batch_size]
            logits, _ = model(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(X_v_t)
            val_loss = criterion(val_logits, y_v_t).item()
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
            val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

        if improved:
            scheduler.step()
        else:
            scheduler.step(val_loss)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.softmax(model(X_v_t)[0], dim=1).cpu().numpy()
        test_probs = torch.softmax(model(X_te_t)[0], dim=1).cpu().numpy()

    if improved:
        mult = tune_class_multipliers(val_probs, y_val)
        y_pred = np.argmax(test_probs * mult, axis=1)
    else:
        y_pred = test_probs.argmax(axis=1)

    m = evaluate_model(y_test, y_pred, name)
    return {
        "name": name,
        "num_features": len(feature_indices),
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "precision_macro": m["precision_macro"],
        "recall_macro": m["recall_macro"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "f1_per_class": [m["f1_supported"], m["f1_contradicted"], m["f1_unverified"]],
    }


def main():
    parser = argparse.ArgumentParser(description="TRUVI-EV Ablation Study (Test Set)")
    parser.add_argument("--mode", choices=["improved", "paper"], default="improved")
    args = parser.parse_args()
    improved = args.mode == "improved"

    print("=" * 70)
    print(f"TRUVI-EV — Phase 15: Ablation Study (Test Set, mode={args.mode})")
    print("=" * 70)
    print(f"Time: {datetime.now().isoformat()}")
    print("=" * 70)

    X_train = np.load(DATA_PREDICTIONS_DIR / "X_train.npy")
    y_train = np.load(DATA_PREDICTIONS_DIR / "y_train.npy")
    X_val = np.load(DATA_PREDICTIONS_DIR / "X_val.npy")
    y_val = np.load(DATA_PREDICTIONS_DIR / "y_val.npy")
    X_test = np.load(DATA_PREDICTIONS_DIR / "X_test.npy")
    y_test = np.load(DATA_PREDICTIONS_DIR / "y_test.npy")

    print(f"  Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    cw = compute_dampened_class_weights(y_train, power=0.45).tolist() if improved else None
    epochs = 60 if improved else 30

    ablations = [
        ("A1: Full TRUVI-EV",        ALL_IDX, ReliabilityGatedMLP),
        ("A2: w/o Reliability",       [i for i in ALL_IDX if i not in REL_IDX], ReliabilityGatedMLP),
        ("A3: w/o Agreement",         [i for i in ALL_IDX if i not in AGR_IDX], ReliabilityGatedMLP),
        ("A4: w/o Similarity",        [i for i in ALL_IDX if i not in SIM_IDX], ReliabilityGatedMLP),
        ("A5: w/o NLI",               [i for i in ALL_IDX if i not in NLI_IDX], ReliabilityGatedMLP),
        ("A6: w/o Gate (Plain MLP)",   ALL_IDX, PlainMLP),
    ]

    results = []
    for name, features, model_cls in ablations:
        print(f"\n  {name} ({len(features)} features, {model_cls.__name__})...")
        metrics = train_and_evaluate(
            X_train, y_train, X_val, y_val, X_test, y_test,
            features, model_cls, name,
            epochs=epochs, improved=improved, class_weights=cw,
        )
        results.append(metrics)
        fc = metrics["f1_per_class"]
        print(f"    Acc={metrics['accuracy']:.4f} F1_mac={metrics['f1_macro']:.4f} "
              f"F1_w={metrics['f1_weighted']:.4f}")
        print(f"    Per-class: S={fc[0]:.4f} C={fc[1]:.4f} U={fc[2]:.4f}")

    # Save CSV
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "ablation_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Experiment", "Features", "Accuracy", "Balanced_Accuracy",
                         "Precision_Macro", "Recall_Macro", "F1_Macro", "F1_Weighted",
                         "F1_Supported", "F1_Contradicted", "F1_Unverified"])
        for r in results:
            fc = r["f1_per_class"]
            writer.writerow([r["name"], r["num_features"], r["accuracy"], r["balanced_accuracy"],
                            r["precision_macro"], r["recall_macro"],
                            r["f1_macro"], r["f1_weighted"],
                            fc[0], fc[1], fc[2]])
    print(f"\n  Saved: {csv_path}")

    # Save JSON
    with open(REPORTS_DIR / "ablation_results.json", "w") as f:
        json.dump({"phase": "Phase 15 - Ablation (Test Set)", "timestamp": datetime.now().isoformat(),
                   "split": "test", "results": results}, f, indent=2)

    # Print table
    print("\n" + "=" * 100)
    print("ABLATION RESULTS (Test Set)")
    print("=" * 100)
    print(f"{'Experiment':<30s} {'Feat':>4s} {'Acc':>6s} {'P_mac':>6s} {'R_mac':>6s} "
          f"{'F1_mac':>7s} {'F1_w':>6s} {'F1_S':>5s} {'F1_C':>5s} {'F1_U':>5s}")
    print("-" * 100)
    for r in results:
        fc = r["f1_per_class"]
        print(f"{r['name']:<30s} {r['num_features']:>4d} {r['accuracy']:>6.4f} "
              f"{r['precision_macro']:>6.4f} {r['recall_macro']:>6.4f} "
              f"{r['f1_macro']:>7.4f} {r['f1_weighted']:>6.4f} "
              f"{fc[0]:>5.4f} {fc[1] if len(fc)>1 else 0:>5.4f} {fc[2] if len(fc)>2 else 0:>5.4f}")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())

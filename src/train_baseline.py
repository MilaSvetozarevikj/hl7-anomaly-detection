"""
First results: rule-based validator vs. Random Forest, on the same test split.

Steps:
    1. load data/hl7_dataset.csv
    2. rule validator  -> predictions on the test split (no training needed)
    3. features        -> Random Forest trained on train, checked on val, scored on test
    4. metrics         -> precision, recall, F1, PR-AUC + recall per error type
    5. save            -> results/baseline_results.md and results/baseline_metrics.json

Run:
    python src/train_baseline.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from error_injector import ERROR_TYPES
from features import message_features
from rule_validator import predict as rule_predict

SEED = 42
RESULTS_DIR = Path("results")


def detection_metrics(true_labels, predicted_labels, scores):
    tn, fp, fn, tp = confusion_matrix(true_labels, predicted_labels, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(true_labels, predicted_labels, zero_division=0),
        "recall": recall_score(true_labels, predicted_labels, zero_division=0),
        "f1": f1_score(true_labels, predicted_labels, zero_division=0),
        "pr_auc": average_precision_score(true_labels, scores),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def recall_per_error_type(frame, predicted_column):
    result = {}
    for error_type in ERROR_TYPES:
        group = frame[frame.error_type == error_type]
        result[error_type] = float(group[predicted_column].mean()) if len(group) else None
    return result


def main():
    data = pd.read_csv("data/hl7_dataset.csv", keep_default_na=False)
    train = data[data.split == "train"]
    val = data[data.split == "val"]
    test = data[data.split == "test"].copy()
    print(f"train {len(train)}, val {len(val)}, test {len(test)}")

    # --- 1. Rule-based validator (baseline) ------------------------------------
    rule_labels, rule_locations = rule_predict(test.message)
    test["rules_predicted"] = rule_labels
    rules = detection_metrics(test.label, test.rules_predicted, test.rules_predicted)
    found = test[(test.label == 1) & (test.rules_predicted == 1)]
    rules["localization_accuracy"] = float(
        (pd.Series(rule_locations, index=test.index)[found.index] == found.error_field).mean())

    # --- 2. Random Forest on generic features -----------------------------------
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform([message_features(m) for m in train.message])
    x_val = vectorizer.transform([message_features(m) for m in val.message])
    x_test = vectorizer.transform([message_features(m) for m in test.message])
    print(f"features: {x_train.shape[1]}")

    model = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    model.fit(x_train, train.label)

    val_scores = model.predict_proba(x_val)[:, 1]
    val_metrics = detection_metrics(val.label, (val_scores >= 0.5).astype(int), val_scores)
    test_scores = model.predict_proba(x_test)[:, 1]
    test["rf_predicted"] = (test_scores >= 0.5).astype(int)
    forest = detection_metrics(test.label, test.rf_predicted, test_scores)

    # --- 3. Report ----------------------------------------------------------------
    per_type = pd.DataFrame({
        "rules": recall_per_error_type(test, "rules_predicted"),
        "random_forest": recall_per_error_type(test, "rf_predicted"),
    })
    per_type["test_messages"] = [int((test.error_type == e).sum()) for e in per_type.index]
    importances = pd.Series(model.feature_importances_, index=vectorizer.get_feature_names_out())
    top_features = importances.sort_values(ascending=False).head(15)

    summary = pd.DataFrame({"rules": rules, "random_forest": forest}).T
    lines = [
        "# Baseline results (test split)",
        "",
        "## Message-level detection",
        "",
        summary[["precision", "recall", "f1", "pr_auc", "tp", "fp", "fn", "tn"]]
        .to_markdown(floatfmt=".3f"),
        "",
        f"Random Forest on the validation split: F1 = {val_metrics['f1']:.3f}, "
        f"PR-AUC = {val_metrics['pr_auc']:.3f}",
        f"Rule validator: correct location for {rules['localization_accuracy']:.1%} "
        "of the errors it detected",
        "",
        "## Recall per error type",
        "",
        per_type.to_markdown(floatfmt=".2f"),
        "",
        "## Top 15 Random Forest features",
        "",
        top_features.to_frame("importance").to_markdown(floatfmt=".3f"),
    ]
    report = "\n".join(lines)
    print(report)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "baseline_results.md").write_text(report + "\n", encoding="utf-8")
    (RESULTS_DIR / "baseline_metrics.json").write_text(json.dumps({
        "rules": rules, "random_forest_test": forest, "random_forest_val": val_metrics,
        "recall_per_error_type": per_type.drop(columns="test_messages").to_dict(),
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULTS_DIR / 'baseline_results.md'}")


if __name__ == "__main__":
    main()

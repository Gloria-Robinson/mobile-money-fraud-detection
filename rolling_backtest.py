"""Measure model and review-workload stability across later PaySim periods."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

REPOSITORY = Path(__file__).resolve().parent
sys.path.insert(0, str(REPOSITORY / "src"))

from mobile_money_fraud.core import (  # noqa: E402
    RULE_COLUMN,
    TARGET_COLUMN,
    add_model_features,
    binary_metrics,
    build_preprocessor,
    load_paysim,
    rolling_time_folds,
    select_training_sample,
    threshold_for_review_capacity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPOSITORY / "PS_20174392719_1491204439457_log.csv",
    )
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--initial-train-fraction", type=float, default=0.40)
    parser.add_argument("--validation-steps", type=int, default=48)
    parser.add_argument("--test-steps", type=int, default=48)
    parser.add_argument("--max-train-rows", type=int, default=100_000)
    parser.add_argument("--review-budget-per-10000", type=int, default=100)
    parser.add_argument("--xgb-estimators", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "results/backtests",
    )
    return parser.parse_args()


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak / (1024 * 1024 if sys.platform == "darwin" else 1024))


def model_set(args: argparse.Namespace, y_train: pd.Series) -> dict[str, object]:
    positives = int(y_train.sum())
    if positives == 0:
        raise ValueError("A fold's training sample contains no fraud rows.")
    scale_pos_weight = float((len(y_train) - positives) / positives)
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=args.seed,
            solver="lbfgs",
        ),
        "xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_estimators=args.xgb_estimators,
            max_depth=6,
            learning_rate=0.08,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            random_state=args.seed,
            n_jobs=args.threads,
        ),
    }


def flatten_result(
    *,
    fold_index: int,
    model_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    training_rows_used: int,
    threshold: float,
    validation_metrics: dict,
    test_metrics: dict,
    runtime_seconds: float,
) -> dict[str, object]:
    requested = validation_metrics["alerts_per_10000"]
    actual = test_metrics["alerts_per_10000"]
    return {
        "fold": fold_index,
        "model": model_name,
        "train_step_min": int(train["step"].min()),
        "train_step_max": int(train["step"].max()),
        "validation_step_min": int(validation["step"].min()),
        "validation_step_max": int(validation["step"].max()),
        "test_step_min": int(test["step"].min()),
        "test_step_max": int(test["step"].max()),
        "training_source_rows": int(len(train)),
        "training_rows_used": int(training_rows_used),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "test_fraud_rows": int(test[TARGET_COLUMN].sum()),
        "threshold": float(threshold),
        "validation_alerts_per_10000": float(requested),
        "test_alerts_per_10000": float(actual),
        "workload_ratio_test_to_validation": float(actual / requested) if requested else None,
        "test_average_precision": test_metrics["average_precision"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_false_positives": test_metrics["false_positives"],
        "test_missed_fraud": test_metrics["missed_fraud"],
        "runtime_seconds": runtime_seconds,
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    data = load_paysim(args.csv)
    definitions = rolling_time_folds(
        data,
        folds=args.folds,
        initial_train_fraction=args.initial_train_fraction,
        validation_step_count=args.validation_steps,
        test_step_count=args.test_steps,
    )
    rows: list[dict[str, object]] = []

    for definition in definitions:
        train_source = data.loc[data["step"].isin(definition.train_steps)]
        validation = data.loc[data["step"].isin(definition.validation_steps)]
        test = data.loc[data["step"].isin(definition.test_steps)]
        train, sampling = select_training_sample(
            train_source,
            max_rows=args.max_train_rows,
            seed=args.seed + definition.index,
        )

        print(
            f"Fold {definition.index}: train through step "
            f"{definition.train_steps[-1]}, validate "
            f"{definition.validation_steps[0]}-{definition.validation_steps[-1]}, "
            f"test {definition.test_steps[0]}-{definition.test_steps[-1]}"
        )
        preprocessor = build_preprocessor()
        x_train = preprocessor.fit_transform(add_model_features(train))
        x_validation = preprocessor.transform(add_model_features(validation))
        x_test = preprocessor.transform(add_model_features(test))
        y_train = train[TARGET_COLUMN]
        y_validation = validation[TARGET_COLUMN]
        y_test = test[TARGET_COLUMN]

        for model_name, model in model_set(args, y_train).items():
            model_started = time.perf_counter()
            model.fit(x_train, y_train)
            validation_scores = model.predict_proba(x_validation)[:, 1]
            threshold = threshold_for_review_capacity(
                validation_scores,
                alerts_per_10000=args.review_budget_per_10000,
            )
            validation_metrics = binary_metrics(
                y_validation,
                validation_scores,
                threshold=threshold,
            )
            test_scores = model.predict_proba(x_test)[:, 1]
            test_metrics = binary_metrics(y_test, test_scores, threshold=threshold)
            rows.append(
                flatten_result(
                    fold_index=definition.index,
                    model_name=model_name,
                    train=train_source,
                    validation=validation,
                    test=test,
                    training_rows_used=sampling["sample_rows"],
                    threshold=threshold,
                    validation_metrics=validation_metrics,
                    test_metrics=test_metrics,
                    runtime_seconds=time.perf_counter() - model_started,
                )
            )

        validation_rule_metrics = binary_metrics(
            y_validation,
            validation[RULE_COLUMN].to_numpy(dtype=float),
            threshold=0.5,
        )
        test_rule_metrics = binary_metrics(
            y_test,
            test[RULE_COLUMN].to_numpy(dtype=float),
            threshold=0.5,
        )
        rows.append(
            flatten_result(
                fold_index=definition.index,
                model_name="existing_rule",
                train=train_source,
                validation=validation,
                test=test,
                training_rows_used=0,
                threshold=0.5,
                validation_metrics=validation_rule_metrics,
                test_metrics=test_rule_metrics,
                runtime_seconds=0.0,
            )
        )

    results = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "rolling_metrics.csv"
    results.to_csv(csv_path, index=False)

    numeric = [
        "test_average_precision",
        "test_precision",
        "test_recall",
        "test_alerts_per_10000",
        "workload_ratio_test_to_validation",
    ]
    summary_frame = results.groupby("model")[numeric].agg(["mean", "min", "max"])
    summary = {
        "status": "completed",
        "purpose": "secondary_temporal_stability_analysis",
        "warning": "This rolling analysis does not replace the original held-out test result.",
        "configuration": {
            "folds": args.folds,
            "initial_train_fraction": args.initial_train_fraction,
            "validation_steps": args.validation_steps,
            "test_steps": args.test_steps,
            "max_train_rows_per_fold": args.max_train_rows,
            "review_budget_per_10000": args.review_budget_per_10000,
            "training_fraud_enrichment": False,
        },
        "runtime_seconds": time.perf_counter() - started,
        "peak_process_memory_mb": peak_memory_mb(),
        "summary": {
            str(model): {
                f"{metric}_{stat}": float(summary_frame.loc[model, (metric, stat)])
                for metric in numeric
                for stat in ("mean", "min", "max")
            }
            for model in summary_frame.index
        },
    }
    json_path = args.output_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nTemporal stability summary")
    print(summary_frame.to_string())
    print(f"\nSaved {csv_path}")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()


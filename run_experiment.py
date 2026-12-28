"""Run the selected pre-call model and baselines on public UCI bank-full.csv."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SEED = 1
THRESHOLD = 0.5
NUMERICAL = ("age", "balance", "pdays", "previous")
CATEGORICAL = ("job", "marital", "education", "default", "housing", "loan", "poutcome")


def load_public_data(path):
    """Keep only features available before a call and validate target labels."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        required = set(NUMERICAL + CATEGORICAL + ("y",))
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        rows = []
        for number, row in enumerate(reader, start=2):
            target = row["y"]
            if target not in {"yes", "no"}:
                raise ValueError(f"Invalid target at CSV line {number}: {target!r}")
            if row["housing"] not in {"yes", "no"}:
                raise ValueError(f"Invalid housing value at CSV line {number}")
            if any(not row[name] for name in CATEGORICAL):
                raise ValueError(f"Missing category at CSV line {number}")
            values = {name: float(row[name]) for name in NUMERICAL}
            values.update({name: row[name] for name in CATEGORICAL})
            rows.append((values, int(target == "yes")))
    if len({target for _, target in rows}) != 2:
        raise ValueError("The dataset must contain both target classes.")
    return rows


def describe_dataset(rows):
    labels = Counter(target for _, target in rows)
    return {
        "records": len(rows),
        "pre_call_features": len(NUMERICAL) + len(CATEGORICAL),
        "negative": labels[0],
        "positive": labels[1],
        "positive_prevalence": labels[1] / len(rows),
    }


def run_models(rows, epochs):
    # Imports are deferred so that --inspect-data works without ML dependencies.
    import numpy as np
    import tensorflow as tf
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    tf.keras.utils.set_random_seed(SEED)
    features, targets = zip(*rows)
    y = np.asarray(targets)
    all_indices = np.arange(len(y))
    train, holdout = train_test_split(all_indices, test_size=0.33, random_state=SEED, stratify=y)
    validation, test = train_test_split(holdout, test_size=0.5, random_state=SEED, stratify=y[holdout])

    scaler = StandardScaler()
    encoder = DictVectorizer(sparse=False)

    def numerical(indices):
        return np.asarray([[features[i][name] for name in NUMERICAL] for i in indices])

    def categorical(indices):
        return [{name: features[i][name] for name in CATEGORICAL} for i in indices]

    scaler.fit(numerical(train))
    encoder.fit(categorical(train))

    def transform(indices):
        return np.column_stack((scaler.transform(numerical(indices)), encoder.transform(categorical(indices))))

    x_train, x_val, x_test = map(transform, (train, validation, test))
    logistic = LogisticRegression(max_iter=1000, random_state=SEED)
    logistic.fit(x_train, y[train])

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(16, activation="relu", kernel_initializer="glorot_uniform"),
        tf.keras.layers.Dense(1, activation="sigmoid", kernel_initializer="glorot_uniform"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        x_train, y[train], validation_data=(x_val, y[validation]),
        epochs=epochs, batch_size=8, verbose=2,
    )

    def metrics(actual, scores):
        predictions = (scores >= THRESHOLD).astype(int)
        tn, fp, fn, tp = map(int, confusion_matrix(actual, predictions, labels=[0, 1]).ravel())
        return {
            "records": len(actual), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tn + tp) / len(actual),
            "positive_precision": tp / (tp + fp) if tp + fp else 0.0,
            "positive_recall": tp / (tp + fn) if tp + fn else None,
            "negative_recall": tn / (tn + fp) if tn + fp else None,
            "binary_crossentropy": float(log_loss(actual, scores, labels=[0, 1])),
        }

    def evaluate(indices, scores):
        actual = y[indices]
        housing = np.asarray([features[i]["housing"] for i in indices])
        report = metrics(actual, scores)
        report["housing_groups"] = {
            group: metrics(actual[housing == group], scores[housing == group])
            for group in ("no", "yes") if (housing == group).any()
        }
        return report

    # A majority classifier always predicts the class most frequent in training.
    majority = int(y[train].mean() >= 0.5)
    result = {
        "dataset": "Public UCI bank-full.csv (separate from assessment)",
        "data": describe_dataset(rows),
        "seed": SEED,
        "threshold": THRESHOLD,
        "epochs": epochs,
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "encoded_input_width": x_train.shape[1],
        "validation": {
            "majority": evaluate(validation, np.full(len(validation), majority, dtype=float)),
            "logistic_regression": evaluate(validation, logistic.predict_proba(x_val)[:, 1]),
            "neural_network": evaluate(validation, model.predict(x_val, verbose=0).ravel()),
        },
        "test": {
            "majority": evaluate(test, np.full(len(test), majority, dtype=float)),
            "logistic_regression": evaluate(test, logistic.predict_proba(x_test)[:, 1]),
            "neural_network": evaluate(test, model.predict(x_test, verbose=0).ravel()),
        },
        "training_history": {name: [float(value) for value in values] for name, values in history.history.items()},
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to UCI bank-full.csv")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--inspect-data", action="store_true", help="Validate and summarise the CSV without training")
    parser.add_argument("--output", type=Path, default=Path("outputs/public_experiment.json"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    rows = load_public_data(args.data)
    if args.inspect_data:
        print(json.dumps(describe_dataset(rows), indent=2))
        return
    result = run_models(rows, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["test"], indent=2))
    print(f"Saved public-data results to {args.output}")


if __name__ == "__main__":
    main()

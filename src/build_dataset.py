"""
Builds the labelled HL7 dataset used for training and evaluating the models.

For every message:
    1. build a valid message (message_builder.py)
    2. with probability --invalid-ratio, inject exactly one error (error_injector.py)
    3. store the message together with its label

Then the dataset is split into train / validation / test (70 / 15 / 15),
stratified by error type, so every split has the same share of each error type.

Run:
    python src/build_dataset.py
    python src/build_dataset.py --n 20000 --invalid-ratio 0.25 --seed 42 --out data
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from error_injector import ERROR_TYPES, ErrorInjector
from message_builder import MESSAGE_TYPES, MessageBuilder, serialize

MESSAGE_TYPE_WEIGHTS = [0.35, 0.25, 0.40]   # ADT^A01, ADT^A08, ORU^R01
SPLIT_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
COLUMNS = ["message_id", "message_type", "label", "error_type",
           "error_segment", "error_field", "split", "message"]


def generate_messages(n, invalid_ratio, seed):
    rng = random.Random(seed)                 # decides type, valid/invalid and error type
    builder = MessageBuilder(seed=seed)       # builds the valid messages
    injector = ErrorInjector(seed=seed + 1)   # breaks them

    rows = []
    for number in range(n):
        row = {"message_id": f"M{number:06d}", "label": 0, "error_type": "none",
               "error_segment": "", "error_field": ""}

        if rng.random() < invalid_ratio:
            error_type = rng.choice(ERROR_TYPES)
            if error_type == "out_of_range":
                message_type = "ORU^R01"
            else:
                message_type = rng.choices(MESSAGE_TYPES, MESSAGE_TYPE_WEIGHTS)[0]
            segments, error_label = injector.inject(builder.build(message_type),
                                                   message_type, error_type)
            row.update(label=1, **error_label)
        else:
            message_type = rng.choices(MESSAGE_TYPES, MESSAGE_TYPE_WEIGHTS)[0]
            segments = builder.build(message_type)

        row["message_type"] = message_type
        row["message"] = serialize(segments)
        rows.append(row)
    return rows


def assign_splits(rows, seed):
    """Stratified split: inside every error type (and 'none'), 70% train, 15% val, 15% test."""
    rng = random.Random(seed + 2)
    groups = {}
    for row in rows:
        groups.setdefault(row["error_type"], []).append(row)
    for group in groups.values():
        rng.shuffle(group)
        n_val = round(len(group) * SPLIT_SHARES["val"])
        n_test = round(len(group) * SPLIT_SHARES["test"])
        for position, row in enumerate(group):
            if position < n_test:
                row["split"] = "test"
            elif position < n_test + n_val:
                row["split"] = "val"
            else:
                row["split"] = "train"


def summary_text(rows):
    lines = []
    total = len(rows)
    invalid = sum(row["label"] for row in rows)
    lines.append(f"Messages: {total}")
    lines.append(f"Valid:    {total - invalid} ({(total - invalid) / total:.1%})")
    lines.append(f"Invalid:  {invalid} ({invalid / total:.1%})")

    lines.append("\nBy message type:")
    for message_type, count in sorted(Counter(r["message_type"] for r in rows).items()):
        lines.append(f"  {message_type:<10} {count:>6}")

    lines.append("\nBy error type (count per split):")
    lines.append(f"  {'error_type':<18} {'train':>6} {'val':>6} {'test':>6} {'total':>6}")
    for error_type in ["none"] + ERROR_TYPES:
        per_split = Counter(r["split"] for r in rows if r["error_type"] == error_type)
        lines.append(f"  {error_type:<18} {per_split['train']:>6} {per_split['val']:>6} "
                     f"{per_split['test']:>6} {sum(per_split.values()):>6}")
    split_counts = Counter(r["split"] for r in rows)
    lines.append(f"  {'TOTAL':<18} {split_counts['train']:>6} {split_counts['val']:>6} "
                 f"{split_counts['test']:>6} {total:>6}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Build the labelled HL7 dataset.")
    parser.add_argument("--n", type=int, default=20000, help="number of messages")
    parser.add_argument("--invalid-ratio", type=float, default=0.25, help="share of invalid messages")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data", help="output folder")
    args = parser.parse_args()

    rows = generate_messages(args.n, args.invalid_ratio, args.seed)
    assign_splits(rows, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hl7_dataset.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = summary_text(rows)
    (out / "dataset_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"\nSaved {out / 'hl7_dataset.csv'} and {out / 'dataset_summary.txt'}")


if __name__ == "__main__":
    main()

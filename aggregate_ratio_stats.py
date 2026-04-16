#!/usr/bin/env python3
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, median

RATIO_PATTERN = re.compile(r"ratio[_-]?([0-9]+(?:\.[0-9]+)?)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate evaluation statistics from ratio detail JSONL files."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Path(s) to ratio detail JSONL files or directories containing them.",
    )
    parser.add_argument(
        "--out-csv",
        help="Optional CSV output file path.",
        default=None,
    )
    return parser.parse_args()


def find_files(paths):
    result = []
    for path in paths:
        p = Path(path)
        if p.is_dir():
            result.extend(sorted(p.glob("**/*ratio_*_details.jsonl")))
            result.extend(sorted(p.glob("**/*ratio_*details.jsonl")))
        elif p.is_file():
            result.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {path}")
    return sorted(set(result))


def parse_ratio(path):
    match = RATIO_PATTERN.search(path.name)
    if match:
        return float(match.group(1))
    if "ratio_" in path.name:
        raw = path.name.split("ratio_")[-1].split("_")[0]
        try:
            return float(raw)
        except ValueError:
            pass
    return None


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def summarize(records):
    if not records:
        return None
    values = {
        "standard_ppl": [],
        "correct": [],
        "sample_sec": [],
        "generation_sec": [],
        "scoring_sec": [],
    }
    for record in records:
        if record.get("standard_ppl") is not None:
            values["standard_ppl"].append(record["standard_ppl"])
        values["correct"].append(1 if record.get("correct") else 0)
        timing = record.get("timing", {})
        for key in ["sample_sec", "generation_sec", "scoring_sec"]:
            if timing.get(key) is not None:
                values[key].append(timing[key])

    summary = {
        "count": len(records),
        "correct": sum(values["correct"]),
        "acc": sum(values["correct"]) / len(records) if records else None,
        "mean_standard_ppl": mean(values["standard_ppl"]) if values["standard_ppl"] else None,
        "median_standard_ppl": median(values["standard_ppl"]) if values["standard_ppl"] else None,
        "mean_sample_sec": mean(values["sample_sec"]) if values["sample_sec"] else None,
        "median_sample_sec": median(values["sample_sec"]) if values["sample_sec"] else None,
        "mean_generation_sec": mean(values["generation_sec"]) if values["generation_sec"] else None,
        "median_generation_sec": median(values["generation_sec"]) if values["generation_sec"] else None,
        "mean_scoring_sec": mean(values["scoring_sec"]) if values["scoring_sec"] else None,
        "median_scoring_sec": median(values["scoring_sec"]) if values["scoring_sec"] else None,
    }
    return summary


def format_value(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main():
    args = parse_args()
    files = find_files(args.paths)
    if not files:
        raise SystemExit("No ratio detail JSONL files found.")

    results = []
    for path in files:
        ratio = parse_ratio(path)
        records = list(load_jsonl(path))
        summary = summarize(records)
        results.append({
            "path": str(path),
            "ratio": ratio,
            **summary,
        })

    results.sort(key=lambda item: (item["ratio"] is None, item["ratio"]))

    header = [
        "ratio",
        "count",
        "correct",
        "acc",
        "mean_standard_ppl",
        "median_standard_ppl",
        "mean_sample_sec",
        "median_sample_sec",
        "mean_generation_sec",
        "median_generation_sec",
        "mean_scoring_sec",
        "median_scoring_sec",
        "path",
    ]
    print("\t".join(header))
    for row in results:
        print(
            "\t".join(
                format_value(row[col]) if col != "path" else row[col] for col in header
            )
        )

    if args.out_csv:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            for row in results:
                writer.writerow(row)
        print(f"\nCSV output written to: {args.out_csv}")


if __name__ == "__main__":
    main()

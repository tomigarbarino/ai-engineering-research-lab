"""Reproduce the synthetic selective-evaluation study with Python 3.10+."""
import csv
import json
import math
import platform
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = {"calibration": (4101, 600), "tuning": (4102, 600), "test": (4103, 1200)}
TEMPERATURES = tuple(i / 10 for i in range(5, 61))
LOW = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
HIGH = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
FP_COST, FN_COST, REVIEW_COST = 5, 2, 0.5


def generate(split):
    seed, count = SPLITS[split]
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        truth = int(rng.random() < 0.55)
        ambiguous = rng.random() < 0.30
        direction = 1 if truth else -1
        # Noisy evidence channel conditional on the synthetic reference label.
        signal = rng.gauss(direction * (0.45 if ambiguous else 1.65), 1.0)
        rows.append({"case_id": f"{split}-{i:04}", "split": split,
                     "ambiguous": int(ambiguous), "gold": truth,
                     "logit": round(3.6 * signal + 0.3, 8)})
    return rows


def score(logit, temperature):
    return 1 / (1 + math.exp(-logit / temperature))


def calibration(rows, temperature):
    bins = [[] for _ in range(10)]
    brier = 0
    for row in rows:
        p = score(row["logit"], temperature)
        bins[min(int(10 * p), 9)].append((p, row["gold"]))
        brier += (p - row["gold"]) ** 2
    ece = sum(abs(sum(p - y for p, y in bucket)) for bucket in bins) / len(rows)
    return {"brier": brier / len(rows), "ece_10_bins": ece}


def decide(p, low, high):
    if p >= high:
        return "accept"
    if p <= low:
        return "reject"
    return "review"


def evaluate(rows, temperature, low, high):
    counts = {"fp": 0, "fn": 0, "tp": 0, "tn": 0, "review": 0}
    for row in rows:
        action = decide(score(row["logit"], temperature), low, high)
        if action == "review":
            counts["review"] += 1
        elif action == "accept":
            counts["tp" if row["gold"] else "fp"] += 1
        else:
            counts["fn" if row["gold"] else "tn"] += 1
    n = len(rows)
    automated = n - counts["review"]
    accepts = counts["tp"] + counts["fp"]
    loss = FP_COST * counts["fp"] + FN_COST * counts["fn"] + REVIEW_COST * counts["review"]
    return dict(counts, n=n, coverage=automated / n,
                selective_risk=(counts["fp"] + counts["fn"]) / automated if automated else None,
                accept_precision=counts["tp"] / accepts if accepts else None,
                review_hours_at_3min=counts["review"] * 3 / 60, loss_per_case=loss / n)


def fit(cal_rows, tuning_rows):
    temperature = min(TEMPERATURES, key=lambda t: calibration(cal_rows, t)["brier"])
    grid = []
    for low in LOW:
        for high in HIGH:
            metrics = evaluate(tuning_rows, temperature, low, high)
            grid.append((metrics["loss_per_case"], metrics["review"], low, high))
    _, _, low, high = min(grid)
    return temperature, low, high


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(results):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 285" role="img" aria-labelledby="t d">',
             '<title id="t">What happens to 1,200 held-out cases?</title>',
             '<desc id="d">Stacked bars show correct automated decisions, automated errors and queued reviews. Counts are printed below each bar.</desc>',
             '<rect width="740" height="285" fill="#111613"/>',
             '<g font-family="system-ui,sans-serif" fill="#f7f5eb">',
             '<text x="24" y="36" font-size="22">Disposition of 1,200 held-out synthetic cases</text>']
    for i, (name, key) in enumerate([("Automatic", "automatic"), ("Tuned policy", "selected"), ("Review all", "review_all")]):
        m = results[key]
        y = 63 + 72 * i
        parts.append(f'<text x="24" y="{y+16}" font-size="17">{name}</text>')
        x = 151
        values = [m["tp"] + m["tn"], m["fp"] + m["fn"], m["review"]]
        for value, color in zip(values, ["#7fe1b1", "#ff9a92", "#a9b7ef"]):
            width = value * 555 / m["n"]
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="20" fill="{color}"/>')
            x += width
        parts.append(f'<text x="151" y="{y+41}" font-size="14">{values[0]} correct automated · {values[1]} automated errors · {values[2]} for review</text>')
    (ROOT / "figure.svg").write_text("\n".join(parts + ["</g></svg>"]) + "\n", encoding="utf-8")


def main():
    groups = {split: generate(split) for split in SPLITS}
    dump_csv(ROOT / "cases.csv", sum(groups.values(), []))
    temp, low, high = fit(groups["calibration"], groups["tuning"])
    test = groups["test"]
    policies = {"automatic": (0.5, 0.5), "review_all": (0, 1),
                "fixed_band": (0.2, 0.8), "selected": (low, high)}
    results = {name: evaluate(test, temp, *bounds) for name, bounds in policies.items()}
    sensitivity = []
    for low_probe in LOW:
        for high_probe in HIGH:
            sensitivity.append(dict(low=low_probe, high=high_probe,
                                    **evaluate(test, temp, low_probe, high_probe)))
    dump_csv(ROOT / "sensitivity.csv", sensitivity)
    dump_csv(ROOT / "test-decisions.csv", [
        dict(case_id=row["case_id"], gold=row["gold"], ambiguous=row["ambiguous"],
             probability=round(score(row["logit"], temp), 8),
             decision=decide(score(row["logit"], temp), low, high)) for row in test])
    results.update({"python": platform.python_version(), "splits": SPLITS,
                    "temperature": temp, "thresholds": [low, high],
                    "calibration_before": calibration(test, 1),
                    "calibration_after": calibration(test, temp),
                    "difficulty": {label: evaluate([r for r in test if r["ambiguous"] == value], temp, low, high)
                                   for value, label in [(0, "clear"), (1, "ambiguous")]}})
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draw(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

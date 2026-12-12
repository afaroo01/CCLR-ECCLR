"""Early-stopping diagnostic: how much does the stopping epoch matter for PlantDoc?

Reads history.csv of runs trained for the full epoch budget with
`train.early_stopping.patience=0 train.track_target=true` (see README, Reproducing the paper),
re-applies several stopping rules that use the PlantVillage validation split only, and reports
the PlantDoc accuracy and macro F1 at the epoch each rule picks.

The "oracle" row picks the epoch with the best PlantDoc accuracy. It uses the target domain, so it
is NOT a valid rule for domain generalisation; it only shows the most any rule could gain.

Usage
  python scripts/es_diagnostic_summary.py outputs_esdiag
Writes <root>/comparison/es_diagnostic.md, es_diagnostic_per_seed.csv and one PNG per experiment.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

# Monitor used by the current recipe of each backbone (configs/models/*.yaml)
MONITOR = {"efficientnet": ("val_loss", "min"), "vit": ("val_acc", "max")}
PATIENCE = 5


def read_history(path: Path) -> list[dict[str, float]]:
    with open(path, newline="") as f:
        rows = [{k: float(v) for k, v in r.items() if v not in ("", None)}
                for r in csv.DictReader(f)]
    if not rows or "target_acc" not in rows[0]:
        raise SystemExit(f"{path} has no target_acc column: run with train.track_target=true")
    return rows


def better(a: float, b: float, mode: str) -> bool:
    return a < b if mode == "min" else a > b


def rule_current(rows, key, mode, patience=PATIENCE):
    """Rule used in the paper: first strict improvement, stop after `patience` epochs without."""
    best, best_ep, counter = (math.inf if mode == "min" else -math.inf), None, 0
    for r in rows:
        if better(r[key], best, mode):
            best, best_ep, counter = r[key], int(r["epoch"]), 0
        else:
            counter += 1
            if counter >= patience:
                break
    return best_ep


def rule_best_no_patience(rows, key, mode):
    """Best monitored value over the full budget; first epoch on ties."""
    vals = [r[key] for r in rows]
    target = min(vals) if mode == "min" else max(vals)
    return next(int(r["epoch"]) for r in rows if r[key] == target)


def rule_last_of_ties(rows, key, mode):
    """Best monitored value over the full budget; LAST epoch on ties."""
    vals = [r[key] for r in rows]
    target = min(vals) if mode == "min" else max(vals)
    return [int(r["epoch"]) for r in rows if r[key] == target][-1]


def rule_acc_then_loss(rows):
    """Highest PV val accuracy; ties broken by lowest PV val loss."""
    return int(min(rows, key=lambda r: (-r["val_acc"], r["val_loss"]))["epoch"])


def rule_min_val_loss(rows):
    return int(min(rows, key=lambda r: r["val_loss"])["epoch"])


def rule_final(rows):
    return int(rows[-1]["epoch"])


def rule_oracle(rows):
    return int(max(rows, key=lambda r: r["target_acc"])["epoch"])


def mean_std(xs):
    if not xs:
        return "n/a"
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.mean(xs):.3f} ± {sd:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="output_dir of the diagnostic runs (outputs_esdiag)")
    args = ap.parse_args()

    out_dir = args.root / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Early-stopping diagnostic (PD = PlantDoc set given in the run)", ""]
    per_seed_rows = []

    for exp_dir in sorted(p for p in args.root.iterdir() if p.is_dir() and p.name != "comparison"):
        histories = {}
        for seed_dir in sorted(exp_dir.glob("seed_*")):
            h = seed_dir / "history.csv"
            if h.is_file():
                histories[seed_dir.name] = read_history(h)
        if not histories:
            continue
        backbone = "vit" if "vit" in exp_dir.name else "efficientnet"
        key, mode = MONITOR[backbone]

        rules = {
            f"Current rule ({key}, patience {PATIENCE})":
                lambda r, k=key, m=mode: rule_current(r, k, m),
            f"Best {key}, no patience (first of ties)":
                lambda r, k=key, m=mode: rule_best_no_patience(r, k, m),
            f"Best {key}, no patience (last of ties)":
                lambda r, k=key, m=mode: rule_last_of_ties(r, k, m),
            "Best val acc, ties by val loss": rule_acc_then_loss,
            "Lowest val loss": rule_min_val_loss,
            "Final epoch (fixed budget)": rule_final,
            "Oracle: best PD epoch (NOT valid, reference only)": rule_oracle,
        }

        lines += [f"## {exp_dir.name}", "",
                  "| Rule (PV only unless stated) | Epoch per seed | PD accuracy | PD macro F1 |",
                  "|---|---|---|---|"]
        for name, rule in rules.items():
            eps, accs, f1s = [], [], []
            for seed, rows in histories.items():
                ep = rule(rows)
                row = rows[ep - 1]
                eps.append(ep)
                accs.append(row["target_acc"])
                f1s.append(row["target_macro_f1"])
                per_seed_rows.append({"experiment": exp_dir.name, "seed": seed, "rule": name,
                                      "epoch": ep, "pd_acc": row["target_acc"],
                                      "pd_macro_f1": row["target_macro_f1"]})
            lines.append(
                f"| {name} | {', '.join(map(str, eps))} | {mean_std(accs)} | {mean_std(f1s)} |"
            )

        # Spread of PD accuracy across epochs after the first five, per seed
        spreads = []
        for rows in histories.values():
            later = [r["target_acc"] for r in rows if r["epoch"] > 5]
            if later:
                spreads.append(max(later) - min(later))
        lines += ["", f"PD accuracy range over epochs 6 to end, per seed: "
                      f"{', '.join(f'{s:.3f}' for s in spreads)}", ""]

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
            for seed, rows in histories.items():
                ep = [r["epoch"] for r in rows]
                axes[0].plot(ep, [r["target_acc"] for r in rows], marker=".", label=seed)
                axes[1].plot(ep, [r[key] for r in rows], marker=".", label=seed)
                chosen = rule_current(rows, key, mode)
                axes[0].plot(chosen, rows[chosen - 1]["target_acc"], "kx", ms=9)
            axes[0].set_ylabel("PlantDoc accuracy")
            axes[1].set_ylabel(f"PlantVillage {key}")
            for ax in axes:
                ax.set_xlabel("Epoch")
            axes[0].set_title("x = epoch picked by the current rule", fontsize=9)
            axes[1].legend(fontsize=7, frameon=False)
            fig.suptitle(exp_dir.name, fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / f"es_diagnostic_{exp_dir.name}.png", dpi=200)
            plt.close(fig)
        except ImportError:
            pass

    (out_dir / "es_diagnostic.md").write_text("\n".join(lines) + "\n")
    if per_seed_rows:
        with open(out_dir / "es_diagnostic_per_seed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0]))
            w.writeheader()
            w.writerows(per_seed_rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Анализ результатов Top-1 vs Top-2 routing.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {1: "#1f77b4", 2: "#d62728"}
LABELS = {1: "Top-1", 2: "Top-2"}


# ---------------------------------------------------------------- загрузка
def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def load_runs(results_dir):
    """-> {top_k: {seed: {"history": [...], "summary": {...}}}}"""
    runs = defaultdict(dict)
    for summary_path in sorted(Path(results_dir).glob("top*_seed*_summary.csv")):
        stem = summary_path.name[: -len("_summary.csv")]
        history_path = summary_path.with_name(f"{stem}_history.csv")
        if not history_path.exists():
            print(f"[warn] нет {history_path.name}, прогон {stem} пропущен")
            continue
        summary = read_csv(summary_path)[0]
        k, seed = int(summary["top_k"]), int(summary["seed"])
        runs[k][seed] = {"history": read_csv(history_path), "summary": summary,
                         "config": summary_path.with_name(f"{stem}_config.json")}
    return runs


# ------------------------------------------------------------- статистика
def mean_std(values):
    v = np.asarray(values, dtype=float)
    std = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    return float(v.mean()), std


def rel_change(new, base):
    return (new - base) / base * 100.0


def fmt(mean, std, digits=4):
    return f"{mean:.{digits}f}" if np.isnan(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


METRICS = [  # (ключ в summary, название, знаков после запятой)
    ("val_loss", "Validation loss", 4),
    ("step_time_ms", "Step time, мс (mean)", 2),
    ("step_time_median_ms", "Step time, мс (median)", 2),
    ("train_time_s", "Training time, с", 1),
    ("active_params", "Active params", 0),
    ("total_params", "Total params", 0),
]


def aggregate(runs):
    table = {}
    for k, by_seed in runs.items():
        table[k] = {"seeds": sorted(by_seed)}
        for key, _, _ in METRICS:
            table[k][key] = mean_std([by_seed[s]["summary"][key] for s in by_seed])
    return table


# ------------------------------------------------------------------ таблицы
def write_tables(runs, table, out):
    lines = []
    ks = sorted(table)
    header = ["Метрика"] + [f"{LABELS[k]} (n={len(table[k]['seeds'])})" for k in ks]
    if 1 in table and 2 in table:
        header.append("Δ Top-2 vs Top-1, %")
    rows = []
    for key, name, d in METRICS:
        row = [name] + [fmt(*table[k][key], digits=d) for k in ks]
        if 1 in table and 2 in table:
            row.append(f"{rel_change(table[2][key][0], table[1][key][0]):+.2f}")
        rows.append(row)

    with (out / "comparison_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    def tex_cell(c):
        return (c.replace("±", "$\\pm$").replace("Δ", "$\\Delta$")
                 .replace("%", "\\%").replace("#", "\\#"))

    tex = ["\\begin{tabular}{l" + "r" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(tex_cell(h) for h in header) + " \\\\", "\\midrule"]
    tex += [" & ".join(tex_cell(c) for c in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "comparison_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    lines.append("== Сводная таблица (mean ± std по seed; std -- выборочное, ddof=1) ==")
    lines.append(" | ".join(header))
    lines += [" | ".join(r) for r in rows]
    return lines


def paired_report(runs, out):
    """Парное сравнение по общим seed (одинаковые батчи у Top-1 и Top-2)."""
    lines = []
    if 1 not in runs or 2 not in runs:
        return ["[info] нет обоих режимов (Top-1 и Top-2) -- парное сравнение пропущено"]
    common = sorted(set(runs[1]) & set(runs[2]))
    if not common:
        return ["[info] нет общих seed у Top-1 и Top-2 -- парное сравнение пропущено"]

    lines.append(f"\n== Парное сравнение по общим seed: {common} ==")
    rows = []
    for key, name, d in METRICS[:4]:
        a = np.array([runs[1][s]["summary"][key] for s in common])
        b = np.array([runs[2][s]["summary"][key] for s in common])
        diff, pct = b - a, (b - a) / a * 100
        m, sd = mean_std(diff)
        pm, psd = mean_std(pct)
        rows.append({"metric": key, "n_seeds": len(common),
                     "mean_diff": m, "std_diff": sd,
                     "mean_rel_change_pct": pm, "std_rel_change_pct": psd,
                     "top2_better_in_seeds": int((diff < 0).sum()) if key == "val_loss" else ""})
        lines.append(f"{name}: Δ = {fmt(m, sd, d + 1)}  ({fmt(pm, psd, 2)} %)")
    with (out / "paired_diff.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    if len(common) < 3:
        lines.append("[warn] seed меньше 3 -- разброс оценён грубо, значимость не проверяется")
    return lines


def cost_of_quality(runs, table):
    """Сколько дополнительных затрат приходится на единицу улучшения val loss."""
    if 1 not in table or 2 not in table:
        return []
    dl = table[1]["val_loss"][0] - table[2]["val_loss"][0]  # >0 => Top-2 лучше
    lines = ["\n== Качество vs стоимость (по средним) =="]
    lines.append(f"Улучшение val loss: {dl:+.4f} ({-rel_change(table[2]['val_loss'][0], table[1]['val_loss'][0]):+.2f} %)")
    for key, name in (("step_time_ms", "step time"), ("train_time_s", "training time"),
                      ("active_params", "active params")):
        lines.append(f"Рост {name}: {rel_change(table[2][key][0], table[1][key][0]):+.2f} %")

    # Время до достижения финального val loss Top-1 (по первой точке eval, без интерполяции)
    target = table[1]["val_loss"][0]
    lines.append(f"Время обучения до val_loss <= {target:.4f} (финальное среднее Top-1), по seed:")
    for k in sorted(runs):
        reached = []
        for s, r in sorted(runs[k].items()):
            hit = next((h for h in r["history"] if h["val_loss"] <= target), None)
            reached.append(f"seed {s}: " + (f"{hit['train_time_s']:.1f} с (шаг {int(hit['step'])})"
                                              if hit else "не достигнут"))
        lines.append(f"  {LABELS[k]}: " + "; ".join(reached))
    lines.append("  (разрешение ограничено частотой eval --eval_every)")
    return lines


# ------------------------------------------------------------------ графики
def stack_history(by_seed, key):
    seeds = sorted(by_seed)
    steps = [tuple(h["step"] for h in by_seed[s]["history"]) for s in seeds]
    if len(set(steps)) != 1:
        print("[warn] у seed разные наборы шагов eval -- берётся пересечение")
        common = sorted(set.intersection(*[set(x) for x in steps]))
    else:
        common = list(steps[0])
    arr = np.array([[h[key] for h in by_seed[s]["history"] if h["step"] in common] for s in seeds])
    return np.array(common), arr


def plot_curves(runs, out, x_key, xlabel, fname, title):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for k in sorted(runs):
        steps, y = stack_history(runs[k], "val_loss")
        _, x = stack_history(runs[k], x_key) if x_key != "step" else (steps, np.tile(steps, (len(y), 1)))
        xm, ym = x.mean(0), y.mean(0)
        n = len(y)
        ax.plot(xm, ym, marker="o", ms=3, color=COLORS[k], label=f"{LABELS[k]} (n={n})")
        if n > 1:
            ys = y.std(0, ddof=1)
            ax.fill_between(xm, ym - ys, ym + ys, color=COLORS[k], alpha=0.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Validation loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / fname, dpi=200)
    plt.close(fig)


def plot_step_time(runs, table, out):
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ks = sorted(runs)
    for i, k in enumerate(ks):
        m, s = table[k]["step_time_ms"]
        ax.bar(i, m, yerr=None if np.isnan(s) else s, capsize=5, color=COLORS[k], alpha=0.8)
        pts = [runs[k][sd]["summary"]["step_time_ms"] for sd in sorted(runs[k])]
        ax.scatter([i] * len(pts), pts, color="black", s=14, zorder=3)
        ax.text(i, m, f"{m:.1f}", ha="center", va="bottom")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([LABELS[k] for k in ks])
    ax.set_ylabel("Step time, мс")
    ax.set_title("Среднее время шага (точки -- отдельные seed)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "step_time.png", dpi=200)
    plt.close(fig)


def load_expert_loads(runs):
    """-> {top_k: {seed: array[layer, expert]}} из *_config.json."""
    data = {}
    for k in sorted(runs):
        for seed, r in sorted(runs[k].items()):
            if r["config"].exists():
                arr = np.array(json.loads(r["config"].read_text())["expert_load"])
                data.setdefault(k, {})[seed] = arr
    return data


def expert_load_report(loads):
    """Доля выборов по seed и «эффективное число экспертов» 1/sum(p^2).

    Доля p -- доля всех выборов эксперта в слое (сумма по экспертам = 1).
    Равномерная нагрузка -- 1/n_experts; эффективное число = n_experts.
    Эффективное число 1 -- один эксперт делает почти всю работу.
    """
    lines = ["\n== Нагрузка экспертов по seed (последний eval, validation) =="]
    rows = []
    for k in sorted(loads):
        for seed, arr in sorted(loads[k].items()):
            for layer, p in enumerate(arr):
                p = p / p.sum()
                eff = 1.0 / float((p ** 2).sum())
                rows.append({"top_k": k, "seed": seed, "layer": layer,
                             "max_share": float(p.max()), "argmax_expert": int(p.argmax()),
                             "effective_experts": eff,
                             **{f"expert_{i}": float(v) for i, v in enumerate(p)}})
                lines.append(f"{LABELS[k]} seed {seed} слой {layer}: "
                             + " ".join(f"{v:.3f}" for v in p)
                             + f" | эфф. число экспертов = {eff:.2f} (из {len(p)})")
    return rows, lines


def plot_expert_load(runs, out):
    """Нагрузка экспертов: одна панель на пару (режим, seed), без усреднения по seed."""
    loads = load_expert_loads(runs)
    if not loads:
        return []
    rows, lines = expert_load_report(loads)
    with (out / "expert_load.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    ks = sorted(loads)
    n_seeds = max(len(v) for v in loads.values())
    fig, axes = plt.subplots(len(ks), n_seeds, figsize=(3.6 * n_seeds, 3.0 * len(ks)),
                             squeeze=False, sharey=True)
    for i, k in enumerate(ks):
        for j, (seed, arr) in enumerate(sorted(loads[k].items())):
            ax = axes[i][j]
            n_layers, n_exp = arr.shape
            width = 0.8 / n_layers
            for l in range(n_layers):
                ax.bar(np.arange(n_exp) + l * width, arr[l], width, label=f"слой {l}")
            ax.axhline(1.0 / n_exp, color="gray", ls="--", lw=0.8)
            ax.set_title(f"{LABELS[k]}, seed {seed}", fontsize=10)
            ax.set_xticks(np.arange(n_exp) + 0.4 - width / 2)
            ax.set_xticklabels(range(n_exp))
            if i == len(ks) - 1:
                ax.set_xlabel("Эксперт")
            if j == 0:
                ax.set_ylabel("Доля выборов")
                ax.legend(fontsize=8)
    fig.suptitle("Нагрузка экспертов по seed (пунктир -- равномерная нагрузка)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "expert_load.png", dpi=200)
    plt.close(fig)
    return lines


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out_dir", default="analysis/output")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"В {args.results_dir} не найдено файлов top*_seed*_summary.csv")
    for k in sorted(runs):
        print(f"{LABELS.get(k, k)}: seed {sorted(runs[k])}")

    table = aggregate(runs)
    report = write_tables(runs, table, out) + paired_report(runs, out) + cost_of_quality(runs, table)

    plot_curves(runs, out, "step", "Шаг обучения", "val_loss_vs_steps.png",
                "Validation loss по шагам")
    plot_curves(runs, out, "train_time_s", "Время обучения, с (без учёта eval)",
                "val_loss_vs_time.png", "Validation loss по времени обучения")
    plot_step_time(runs, table, out)
    report += plot_expert_load(runs, out)

    (out / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nФайлы сохранены в {out}/")


if __name__ == "__main__":
    main()
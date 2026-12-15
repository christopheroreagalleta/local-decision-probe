"""Runner unificado para benchmarking multi-modelo × multi-benchmark público.

Lee `models.yaml` y `benchmarks.yaml`, reutiliza cachés `.npz` si ya existen
(o invoca al extractor pluggable del modelo), evalúa con `seed=42`, mismas cabezas
y calibración, y genera:
- `results/comparison/LEADERBOARD.md`
- `results/comparison/summary.json`
- `results/comparison/depth_curves.png`

Uso:
    python experiments/run_benchmark.py --report-only
    python experiments/run_benchmark.py --tasks ag_news,sst2
    python experiments/run_benchmark.py --models qwen35_9b,gemma4_e4b --tasks all
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from heads import DualRidgeHead, SoftmaxLinearHead, fit_temperature, softmax
from metrics import accuracy, auroc_ood, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data"
INTERNAL_DIR = DATA_DIR / "internal"
CONFIGS_DIR = ROOT / "configs"
COMP_DIR = ROOT / "results" / "comparison"
COMP_DIR.mkdir(parents=True, exist_ok=True)

CORE_SPECS = [
    ("routing", "routing_benchmark.jsonl", ["chat_simple", "lectura_codigo", "edicion_codigo", "debug_complejo"]),
    ("domain_hard_ood", "domain_hard_ood.jsonl", ["python_code", "spanish_dialog", "math_stats"]),
    ("risk_binary", "risk_binary.jsonl", ["safe", "needs_confirm"]),
]

PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#f97316", "#f43f5e", "#facc15"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_extractor(spec: str):
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def resolve_cache_path(model_cfg: dict, key: str) -> Path:
    explicit = model_cfg.get("cache_files", {}).get(key)
    if explicit:
        return ROOT / explicit
    return ROOT / model_cfg["results_dir"] / f"{key}_states.npz"


def load_or_extract(model_cfg: dict, key: str, texts: list[str], report_only: bool) -> tuple[np.ndarray, dict] | None:
    cache_path = resolve_cache_path(model_cfg, key)
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        meta = dict(cached["meta"].item()) if "meta" in cached else {"backend": "cached"}
        return cached["states"], meta
    if report_only:
        return None
    fn = load_extractor(model_cfg["extractor"])
    print(f"\n>>> Extracting [{model_cfg['display_name']}] × [{key}] ({len(texts)} texts)...", flush=True)
    states, _, meta = fn(
        texts,
        cache_path=cache_path,
        repo_name=model_cfg["ollama_repo"],
        tag=model_cfg["ollama_tag"],
        chunk_size=model_cfg.get("chunk_size", 160),
    )
    return states, meta


def eval_generic_public(bid: str, bcfg: dict, states: np.ndarray, layers: list[int], num_layers: int) -> dict | None:
    bdir = DATA_DIR / "benchmarks" / bid
    tr_path, te_path = bdir / "train.jsonl", bdir / "test.jsonl"
    if not (tr_path.exists() and te_path.exists()):
        return None

    tr_rows = load_jsonl(tr_path)
    te_rows = load_jsonl(te_path)
    tr_labels = np.array([int(r["label"]) for r in tr_rows], dtype=int)
    te_labels = np.array([int(r["label"]) for r in te_rows], dtype=int)
    n_classes = max(len(bcfg.get("classes", [])), int(max(tr_labels.max(), te_labels.max())) + 1)
    n_tr = len(tr_labels)

    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    cut = int(0.85 * n_tr)
    fit_idx, val_idx = perm[:cut], perm[cut:]

    reg_lambda = float(bcfg.get("reg_lambda", 1.5))
    sm_lr = float(bcfg.get("softmax_lr", 0.4))

    rows = []
    for slot, layer in enumerate(layers):
        X_tr_all = states[slot, :n_tr]
        X_te = states[slot, n_tr : n_tr + len(te_labels)]

        rg = DualRidgeHead(reg_lambda=reg_lambda).fit(X_tr_all[fit_idx], tr_labels[fit_idx], n_classes)
        rg_t = fit_temperature(rg.logits(X_tr_all[val_idx]), tr_labels[val_idx])
        rg_probs = softmax(rg.logits(X_te), temperature=rg_t)
        rg_pred = np.argmax(rg_probs, axis=1)

        sm = SoftmaxLinearHead(l2_reg=0.05, lr=sm_lr, epochs=350).fit(X_tr_all[fit_idx], tr_labels[fit_idx], n_classes)
        sm_t = fit_temperature(sm.logits(X_tr_all[val_idx]), tr_labels[val_idx])
        sm_probs = softmax(sm.logits(X_te), temperature=sm_t)
        sm_pred = np.argmax(sm_probs, axis=1)

        auc = None
        if n_classes == 2:
            auc = round(float(auroc_ood(rg_probs[te_labels == 1, 1], rg_probs[te_labels == 0, 1])), 4)

        rows.append({
            "layer": layer,
            "depth_pct": round(layer / num_layers * 100.0, 1),
            "ridge_f1": round(float(macro_f1(te_labels, rg_pred, n_classes)), 4),
            "ridge_acc": round(float(accuracy(te_labels, rg_pred)), 4),
            "ridge_auroc": auc,
            "softmax_f1": round(float(macro_f1(te_labels, sm_pred, n_classes)), 4),
            "softmax_acc": round(float(accuracy(te_labels, sm_pred)), 4),
            "ece_cal": round(float(expected_calibration_error(sm_probs, te_labels)), 4),
            "ood_auroc": None,
        })

    return {
        "task": bid,
        "display_name": bcfg.get("display_name", bid),
        "kind": "public",
        "n_classes": n_classes,
        "train_size": n_tr,
        "test_size": len(te_labels),
        "metric_primary": bcfg.get("primary_metric", "ridge_f1"),
        "layers": rows,
    }


def eval_core_task(task_name: str, rows_data: list[dict], states: np.ndarray, offset: int, classes: list[str], layers: list[int], num_layers: int) -> dict:
    n_classes = len(classes)
    cls2id = {c: i for i, c in enumerate(classes)}
    tr_idx = [i for i, r in enumerate(rows_data) if r["split"] == "train"]
    va_idx = [i for i, r in enumerate(rows_data) if r["split"] == "val"]
    te_idx = [i for i, r in enumerate(rows_data) if r["split"] == "test"]
    ood_idx = [i for i, r in enumerate(rows_data) if r["split"] == "ood"]

    y_tr = np.array([cls2id[rows_data[i]["label"]] for i in tr_idx], dtype=int)
    y_va = np.array([cls2id[rows_data[i]["label"]] for i in va_idx], dtype=int)
    y_te = np.array([cls2id[rows_data[i]["label"]] for i in te_idx], dtype=int)

    rows = []
    for slot, layer in enumerate(layers):
        X_all = states[slot, offset : offset + len(rows_data)]
        X_tr, X_va, X_te = X_all[tr_idx], X_all[va_idx], X_all[te_idx]

        rg = DualRidgeHead(reg_lambda=1.0).fit(X_tr, y_tr, n_classes)
        rg_t = fit_temperature(rg.logits(X_va), y_va)
        rg_probs = softmax(rg.logits(X_te), temperature=rg_t)
        rg_pred = np.argmax(rg_probs, axis=1)

        sm = SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350).fit(X_tr, y_tr, n_classes)
        sm_t = fit_temperature(sm.logits(X_va), y_va)
        sm_probs = softmax(sm.logits(X_te), temperature=sm_t)
        sm_pred = np.argmax(sm_probs, axis=1)

        ood_auc = None
        if ood_idx:
            ood_probs = softmax(sm.logits(X_all[ood_idx]), temperature=sm_t)
            ood_auc = round(float(auroc_ood(sm_probs.max(axis=1), ood_probs.max(axis=1))), 4)

        rows.append({
            "layer": layer,
            "depth_pct": round(layer / num_layers * 100.0, 1),
            "ridge_f1": round(float(macro_f1(y_te, rg_pred, n_classes)), 4),
            "ridge_acc": round(float(accuracy(y_te, rg_pred)), 4),
            "softmax_f1": round(float(macro_f1(y_te, sm_pred, n_classes)), 4),
            "softmax_acc": round(float(accuracy(y_te, sm_pred)), 4),
            "ece_cal": round(float(expected_calibration_error(sm_probs, y_te)), 4),
            "ood_auroc": ood_auc,
        })
    primary = "softmax_f1" if task_name == "risk_binary" else "ridge_f1"
    return {
        "task": task_name,
        "display_name": task_name,
        "kind": "internal",
        "n_classes": n_classes,
        "metric_primary": primary,
        "layers": rows,
    }


def make_comparison_plot(summary: dict, task_order: list[tuple[str, str]], out_path: Path) -> None:
    n_tasks = len(task_order)
    if n_tasks == 0:
        return
    cols = 3 if n_tasks >= 5 else 2
    rows = math.ceil(n_tasks / cols)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 4.0), dpi=160, squeeze=False)
    fig.patch.set_facecolor("#0b0f19")

    flat_axes = list(axes.flat)
    for ax, (tname, label) in zip(flat_axes, task_order):
        ax.set_facecolor("#111827")
        ax.grid(alpha=0.18, linestyle="--")
        ax.axvspan(45, 65, color="#22c55e", alpha=0.10, label="Zona media (45–65%)")
        for idx, (mid, mdata) in enumerate(summary["models"].items()):
            t = mdata["tasks"].get(tname)
            if not t:
                continue
            xs = [r["depth_pct"] for r in t["layers"]]
            metric = t["metric_primary"]
            ys = [r[metric] * 100.0 for r in t["layers"]]
            ax.plot(
                xs, ys, f"-{MARKERS[idx % len(MARKERS)]}",
                color=PALETTE[idx % len(PALETTE)], lw=2.2, ms=6.0,
                label=f"{mdata['display_name']} ({mdata['num_layers']}L)",
            )
        ax.set_title(label, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Profundidad relativa (%)", fontsize=9)
        ax.set_ylabel("Score (%)", fontsize=9)
        ax.set_xlim(-3, 105)
        ax.set_ylim(25, 105)
        ax.legend(fontsize=7.5, loc="lower left")

    for ax in flat_axes[n_tasks:]:
        ax.set_visible(False)

    fig.suptitle("Cross-Architecture Benchmark — Public + Internal Tasks (0–100% Depth)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_leaderboard(summary: dict, task_order: list[tuple[str, str]], out_path: Path) -> None:
    lines = [
        "# Multi-Model × Multi-Benchmark Leaderboard",
        "",
        "Comparación unificada con los **mismos datasets, splits (`seed=42`), cabezas y calibración**, graficada por **profundidad relativa (`0–100%`)** para comparar arquitecturas con distinto número de capas.",
        "",
        "![Curvas comparativas por profundidad relativa](depth_curves.png)",
        "",
        "## Resumen por modelo y tarea",
        "",
        "| Modelo | Arquitectura | Tarea | Tipo | Mejor capa | Profundidad | Pico | Última capa | Δ Final | Ahorro cómputo |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, mdata in summary["models"].items():
        for tname, _ in task_order:
            t = mdata["tasks"].get(tname)
            if not t:
                continue
            metric = t["metric_primary"]
            best = max(t["layers"], key=lambda r: (r[metric], -r["ece_cal"]))
            last = t["layers"][-1]
            delta = (last[metric] - best[metric]) * 100.0
            saved = 100.0 - best["depth_pct"]
            kind = "público" if t.get("kind") == "public" else "interno"
            lines.append(
                f"| **{mdata['display_name']}** | `{mdata['architecture']}` | `{tname}` | {kind} | "
                f"**`L{best['layer']}/{mdata['num_layers']}`** | `{best['depth_pct']:.1f}%` | "
                f"**`{best[metric]*100:.1f}%`** | `{last[metric]*100:.1f}%` | `{delta:+.1f} pts` | **`{saved:.1f}%`** |"
            )

    lines.extend([
        "",
        "## Cómo agregar un benchmark público nuevo",
        "",
        "1. Agrégalo en `configs/benchmarks.yaml` con `enabled: true`.",
        "2. Descárgalo (sin `pyarrow`): `uv run python data/fetch_benchmark.py --benchmark <id>`.",
        "3. Corre: `uv run python scripts/run_benchmark.py --tasks <id>` (reutiliza cachés previos).",
        "",
        "## Cómo agregar un modelo nuevo (ej. `llama3_8b` o `deepseek_moe`)",
        "",
        "1. Implementa `src/extractors/<modelo>.py` con `extract_<modelo>_sweep_states(...)`.",
        "2. Activa `enabled: true` en `configs/models.yaml`.",
        "3. Corre: `uv run python scripts/run_benchmark.py --models <modelo>`.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="", help="Lista separada por comas (default: todos enabled: true)")
    parser.add_argument("--tasks", default="all", help="Lista separada por comas o 'all'")
    parser.add_argument("--report-only", action="store_true", help="Solo evalúa cachés .npz existentes sin usar GPU")
    args = parser.parse_args()

    model_reg = yaml.safe_load((CONFIGS_DIR / "models.yaml").read_text(encoding="utf-8"))["models"]
    bench_reg = yaml.safe_load((CONFIGS_DIR / "benchmarks.yaml").read_text(encoding="utf-8"))["benchmarks"]

    selected_models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else [k for k, v in model_reg.items() if v.get("enabled", False)]
    )
    enabled_public = [k for k, v in bench_reg.items() if v.get("enabled", False)]
    if args.tasks == "all":
        selected_public = enabled_public
        run_core = True
    else:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        selected_public = [b for b in enabled_public if b in wanted]
        run_core = any(t in wanted for t in ("core_3", "routing", "domain_hard_ood", "risk_binary"))

    core_rows = []
    core_texts = []
    core_offsets = {}
    for tname, fname, _ in CORE_SPECS:
        rows = load_jsonl(INTERNAL_DIR / fname)
        core_offsets[tname] = len(core_texts)
        core_rows.append((tname, rows))
        core_texts.extend([r["text"] for r in rows])

    public_texts: dict[str, list[str]] = {}
    for bid in selected_public:
        bdir = DATA_DIR / "benchmarks" / bid
        if (bdir / "train.jsonl").exists() and (bdir / "test.jsonl").exists():
            max_c = int(bench_reg[bid].get("max_chars", 700))
            tr = [r["text"][:max_c] for r in load_jsonl(bdir / "train.jsonl")]
            te = [r["text"][:max_c] for r in load_jsonl(bdir / "test.jsonl")]
            public_texts[bid] = tr + te

    summary = {"models": {}}
    for mid in selected_models:
        mcfg = model_reg[mid]
        layers = mcfg["sweep_layers"]
        num_layers = mcfg["num_layers"]
        tasks_out = {}

        for bid in selected_public:
            if bid not in public_texts:
                continue
            res = load_or_extract(mcfg, bid, public_texts[bid], args.report_only)
            if res is not None:
                states, _ = res
                ev = eval_generic_public(bid, bench_reg[bid], states, layers, num_layers)
                if ev:
                    tasks_out[bid] = ev

        if run_core or args.report_only:
            core_res = load_or_extract(mcfg, "core_3", core_texts, args.report_only)
            if core_res is not None:
                states, _ = core_res
                for (tname, rows), (_, _, classes) in zip(core_rows, CORE_SPECS):
                    tasks_out[tname] = eval_core_task(tname, rows, states, core_offsets[tname], classes, layers, num_layers)

        if tasks_out:
            summary["models"][mid] = {
                "display_name": mcfg["display_name"],
                "architecture": mcfg["architecture"],
                "family": mcfg["family"],
                "num_layers": num_layers,
                "hidden_dim": mcfg["hidden_dim"],
                "tasks": tasks_out,
            }
            print(f"[OK] {mcfg['display_name']}: {list(tasks_out.keys())}")
        else:
            print(f"[SKIP] {mcfg['display_name']}: sin caché .npz disponible")

    task_order = []
    for bid in enabled_public:
        if any(bid in m["tasks"] for m in summary["models"].values()):
            b = bench_reg[bid]
            lbl = f"{b.get('display_name', bid)} ({'Acc' if b.get('primary_metric') == 'ridge_acc' else 'F1'} %)"
            task_order.append((bid, lbl))
    for tname, lbl in [
        ("routing", "Routing 4 clases (F1 %)"),
        ("domain_hard_ood", "Domain Hard OOD 3 clases (F1 %)"),
        ("risk_binary", "Risk Binary (Softmax F1 %)"),
    ]:
        if any(tname in m["tasks"] for m in summary["models"].values()):
            task_order.append((tname, lbl))

    (COMP_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_leaderboard(summary, task_order, COMP_DIR / "LEADERBOARD.md")
    make_comparison_plot(summary, task_order, COMP_DIR / "depth_curves.png")
    print(f"\nGenerated ({len(task_order)} tasks):\n  {COMP_DIR / 'LEADERBOARD.md'}\n  {COMP_DIR / 'summary.json'}\n  {COMP_DIR / 'depth_curves.png'}")


if __name__ == "__main__":
    main()

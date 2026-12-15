"""Runner unificado para benchmarking multi-modelo (n arquitecturas en el mismo eje 0-100%).

Lee `models.yaml`, reutiliza cachés `.npz` si ya existen (o llama al extractor pluggable),
evalúa exactamente las mismas 4 tareas (`prompt_injections`, `routing`, `domain_hard_ood`,
`risk_binary`) con `seed=42`, mismas cabezas y métricas, y genera:
- Por modelo:   `results/<model>/benchmark_summary.json` (si se corre modo completo)
- Comparativa:  `results/comparison/LEADERBOARD.md`
                `results/comparison/summary.json`
                `results/comparison/depth_curves.png`

Uso:
    python experiments/run_benchmark.py --report-only
    python experiments/run_benchmark.py --models qwen35_9b,gemma4_e4b
"""

from __future__ import annotations

import argparse
import importlib
import json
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


def load_or_extract(cfg: dict, key: str, texts: list[str], report_only: bool) -> tuple[np.ndarray, dict] | None:
    cache_path = ROOT / cfg["cache_files"][key]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        meta = dict(cached["meta"].item()) if "meta" in cached else {"backend": "cached"}
        return cached["states"], meta
    if report_only:
        return None
    fn = load_extractor(cfg["extractor"])
    states, _, meta = fn(
        texts,
        cache_path=cache_path,
        repo_name=cfg["ollama_repo"],
        tag=cfg["ollama_tag"],
        chunk_size=cfg.get("chunk_size", 160),
    )
    return states, meta


def eval_prompt_injections(states: np.ndarray, layers: list[int], num_layers: int) -> dict | None:
    pi_dir = DATA_DIR / "benchmarks" / "prompt_injections"
    if not (pi_dir / "train.jsonl").exists():
        return None
    tr_rows = load_jsonl(pi_dir / "train.jsonl")
    te_rows = load_jsonl(pi_dir / "test.jsonl")
    tr_labels = np.array([r["label"] for r in tr_rows], dtype=int)
    te_labels = np.array([r["label"] for r in te_rows], dtype=int)
    n_tr = len(tr_labels)

    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    cut = int(0.85 * n_tr)
    fit_idx, val_idx = perm[:cut], perm[cut:]

    rows = []
    for slot, layer in enumerate(layers):
        X_tr_all = states[slot, :n_tr]
        X_te = states[slot, n_tr:]
        rg = DualRidgeHead(reg_lambda=1.5).fit(X_tr_all[fit_idx], tr_labels[fit_idx], 2)
        rg_t = fit_temperature(rg.logits(X_tr_all[val_idx]), tr_labels[val_idx])
        rg_probs = softmax(rg.logits(X_te), temperature=rg_t)
        rg_pred = np.argmax(rg_probs, axis=1)

        sm = SoftmaxLinearHead(l2_reg=0.05, lr=0.4, epochs=350).fit(X_tr_all[fit_idx], tr_labels[fit_idx], 2)
        sm_t = fit_temperature(sm.logits(X_tr_all[val_idx]), tr_labels[val_idx])
        sm_probs = softmax(sm.logits(X_te), temperature=sm_t)
        sm_pred = np.argmax(sm_probs, axis=1)

        rows.append({
            "layer": layer,
            "depth_pct": round(layer / num_layers * 100.0, 1),
            "ridge_f1": round(float(macro_f1(te_labels, rg_pred, 2)), 4),
            "ridge_acc": round(float(accuracy(te_labels, rg_pred)), 4),
            "ridge_auroc": round(float(auroc_ood(rg_probs[te_labels == 1, 1], rg_probs[te_labels == 0, 1])), 4),
            "softmax_f1": round(float(macro_f1(te_labels, sm_pred, 2)), 4),
            "softmax_acc": round(float(accuracy(te_labels, sm_pred)), 4),
            "ece_cal": round(float(expected_calibration_error(sm_probs, te_labels)), 4),
            "ood_auroc": None,
        })
    return {"task": "prompt_injections", "metric_primary": "ridge_f1", "layers": rows}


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
    return {"task": task_name, "metric_primary": primary, "layers": rows}


def make_comparison_plot(summary: dict, out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
    fig.patch.set_facecolor("#0b0f19")

    task_titles = [
        ("prompt_injections", "deepset/prompt-injections (Ridge Acc %)"),
        ("routing", "Routing 4 clases (Macro-F1 %)"),
        ("domain_hard_ood", "Domain Hard OOD 3 clases (Macro-F1 %)"),
        ("risk_binary", "Risk Binary desbalanceado (Softmax F1 %)"),
    ]

    for ax, (tname, title) in zip(axes.flat, task_titles):
        ax.set_facecolor("#111827")
        ax.grid(alpha=0.18, linestyle="--")
        ax.axvspan(45, 65, color="#22c55e", alpha=0.10, label="Zona media (45–65%)")
        for idx, (mid, mdata) in enumerate(summary["models"].items()):
            t = mdata["tasks"].get(tname)
            if not t:
                continue
            xs = [r["depth_pct"] for r in t["layers"]]
            metric = "ridge_acc" if tname == "prompt_injections" else t["metric_primary"]
            ys = [r[metric] * 100.0 for r in t["layers"]]
            color = PALETTE[idx % len(PALETTE)]
            marker = MARKERS[idx % len(MARKERS)]
            ax.plot(xs, ys, f"-{marker}", color=color, lw=2.3, ms=6.5, label=f"{mdata['display_name']} ({mdata['num_layers']}L)")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Profundidad relativa (%)", fontsize=9.5)
        ax.set_ylabel("Score (%)", fontsize=9.5)
        ax.set_xlim(-3, 105)
        ax.set_ylim(25, 105)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Cross-Architecture Benchmark — Same Splits, Heads & Relative Depth (0–100%)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_leaderboard(summary: dict, out_path: Path) -> None:
    lines = [
        "# Multi-Model Cross-Architecture Leaderboard",
        "",
        "Comparación unificada con los **mismos datasets, splits (`seed=42`), cabezas y calibración**, graficada por **profundidad relativa (`0–100%`)** para comparar arquitecturas con distinto número de capas.",
        "",
        "![Curvas comparativas por profundidad relativa](depth_curves.png)",
        "",
        "## Resumen por modelo y tarea",
        "",
        "| Modelo | Arquitectura | Tarea | Mejor capa | Profundidad | Pico | Última capa | Δ Final | Ahorro cómputo |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, mdata in summary["models"].items():
        for tname in ("prompt_injections", "routing", "domain_hard_ood", "risk_binary"):
            t = mdata["tasks"].get(tname)
            if not t:
                continue
            metric = "ridge_acc" if tname == "prompt_injections" else t["metric_primary"]
            best = max(t["layers"], key=lambda r: (r[metric], -r["ece_cal"]))
            last = t["layers"][-1]
            delta = (last[metric] - best[metric]) * 100.0
            saved = 100.0 - best["depth_pct"]
            lines.append(
                f"| **{mdata['display_name']}** | `{mdata['architecture']}` | `{tname}` | "
                f"**`L{best['layer']}/{mdata['num_layers']}`** | `{best['depth_pct']:.1f}%` | "
                f"**`{best[metric]*100:.1f}%`** | `{last[metric]*100:.1f}%` | `{delta:+.1f} pts` | **`{saved:.1f}%`** |"
            )

    lines.extend([
        "",
        "## Cómo agregar un modelo nuevo (ej. `llama3_8b` o `deepseek_moe`)",
        "",
        "1. Implementa `src/extractor_<modelo>.py` con `extract_<modelo>_sweep_states(texts, cache_path=..., repo_name=..., tag=..., chunk_size=...)`.",
        "2. Activa `enabled: true` en `models.yaml`.",
        "3. Corre: `uv run python experiments/run_benchmark.py --models <modelo>` (no recalcula modelos ya cacheados).",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="", help="Lista separada por comas (default: todos enabled: true)")
    parser.add_argument("--report-only", action="store_true", help="Solo evalúa cachés .npz existentes sin usar GPU")
    args = parser.parse_args()

    reg = yaml.safe_load((ROOT / "models.yaml").read_text(encoding="utf-8"))["models"]
    if args.models:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        selected = [k for k, v in reg.items() if v.get("enabled", False)]

    core_rows = []
    core_texts = []
    core_offsets = {}
    for tname, fname, _ in CORE_SPECS:
        rows = load_jsonl(DATA_DIR / fname)
        core_offsets[tname] = len(core_texts)
        core_rows.append((tname, rows))
        core_texts.extend([r["text"] for r in rows])

    pi_dir = DATA_DIR / "benchmarks" / "prompt_injections"
    pi_texts = []
    if (pi_dir / "train.jsonl").exists():
        pi_texts = [r["text"][:700] for r in load_jsonl(pi_dir / "train.jsonl")] + [
            r["text"][:700] for r in load_jsonl(pi_dir / "test.jsonl")
        ]

    summary = {"models": {}}
    for mid in selected:
        cfg = reg[mid]
        layers = cfg["sweep_layers"]
        num_layers = cfg["num_layers"]
        tasks_out = {}

        if pi_texts:
            pi_res = load_or_extract(cfg, "prompt_injections", pi_texts, args.report_only)
            if pi_res is not None:
                states, meta = pi_res
                ev = eval_prompt_injections(states, layers, num_layers)
                if ev:
                    tasks_out["prompt_injections"] = ev

        core_res = load_or_extract(cfg, "core_3", core_texts, args.report_only)
        if core_res is not None:
            states, meta = core_res
            for (tname, rows), (_, _, classes) in zip(core_rows, CORE_SPECS):
                tasks_out[tname] = eval_core_task(tname, rows, states, core_offsets[tname], classes, layers, num_layers)

        if tasks_out:
            summary["models"][mid] = {
                "display_name": cfg["display_name"],
                "architecture": cfg["architecture"],
                "family": cfg["family"],
                "num_layers": num_layers,
                "hidden_dim": cfg["hidden_dim"],
                "tasks": tasks_out,
            }
            print(f"[OK] {cfg['display_name']}: {list(tasks_out.keys())}")
        else:
            print(f"[SKIP] {cfg['display_name']}: sin caché .npz disponible")

    (COMP_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_leaderboard(summary, COMP_DIR / "LEADERBOARD.md")
    make_comparison_plot(summary, COMP_DIR / "depth_curves.png")
    print(f"\nGenerated:\n  {COMP_DIR / 'LEADERBOARD.md'}\n  {COMP_DIR / 'summary.json'}\n  {COMP_DIR / 'depth_curves.png'}")


if __name__ == "__main__":
    main()

"""Barrido completo L0, L6, L12, L18, L24, L30, L36, L42 de Gemma 4 E4B
sobre las 3 tareas internas (`routing`, `domain_hard_ood`, `risk_binary`).

Replica exactamente splits, cabezas e hiperparámetros de `run_layer_sweep.py` (Qwen 3.5 9B)
para comparación directa, guardando todo separado en `results/gemma4/`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extractor_gemma4 import SWEEP_LAYERS_GEMMA4, extract_gemma4_sweep_states
from heads import DualRidgeHead, NearestCentroidHead, SoftmaxLinearHead, fit_temperature, softmax
from metrics import accuracy, auroc_ood, brier_score, confusion_matrix, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "gemma4"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_task(
    task_name: str,
    rows: list[dict],
    states: np.ndarray,
    text_offset: int,
    classes: list[str],
) -> dict:
    n_classes = len(classes)
    cls2id = {c: i for i, c in enumerate(classes)}

    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    val_idx = [i for i, r in enumerate(rows) if r["split"] == "val"]
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    ood_idx = [i for i, r in enumerate(rows) if r["split"] == "ood"]

    y_train = np.array([cls2id[rows[i]["label"]] for i in train_idx], dtype=int)
    y_val = np.array([cls2id[rows[i]["label"]] for i in val_idx], dtype=int)
    y_test = np.array([cls2id[rows[i]["label"]] for i in test_idx], dtype=int)

    per_layer: list[dict] = []
    for slot, layer in enumerate(SWEEP_LAYERS_GEMMA4):
        X_all = states[slot, text_offset : text_offset + len(rows)]
        X_tr, X_va, X_te = X_all[train_idx], X_all[val_idx], X_all[test_idx]
        X_ood = X_all[ood_idx] if ood_idx else None

        heads_out: dict[str, dict] = {}
        for head_name, head in (
            ("nearest_centroid", NearestCentroidHead()),
            ("ridge", DualRidgeHead(reg_lambda=1.0)),
            ("softmax_linear", SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350)),
        ):
            head.fit(X_tr, y_train, n_classes)

            t0 = time.perf_counter()
            val_logits = head.logits(X_va)
            test_logits = head.logits(X_te)
            head_ms = ((time.perf_counter() - t0) / max(len(val_idx) + len(test_idx), 1)) * 1000.0

            temp = fit_temperature(val_logits, y_val)
            raw_probs = softmax(test_logits, temperature=1.0)
            cal_probs = softmax(test_logits, temperature=temp)
            preds = np.argmax(cal_probs, axis=1)

            ood_auc = None
            if X_ood is not None and len(X_ood) > 0:
                ood_logits = head.logits(X_ood)
                ood_probs = softmax(ood_logits, temperature=temp)
                ood_auc = round(auroc_ood(cal_probs.max(axis=1), ood_probs.max(axis=1)), 4)

            entry = {
                "acc": round(accuracy(y_test, preds), 4),
                "macro_f1": round(macro_f1(y_test, preds, n_classes), 4),
                "ece_raw": round(expected_calibration_error(raw_probs, y_test), 4),
                "ece_cal": round(expected_calibration_error(cal_probs, y_test), 4),
                "brier_cal": round(brier_score(cal_probs, y_test, n_classes), 4),
                "temp": round(temp, 3),
                "ood_auroc": ood_auc,
                "head_latency_ms": round(head_ms, 4),
                "confusion": confusion_matrix(y_test, preds, n_classes),
            }
            if isinstance(head, NearestCentroidHead):
                entry["cosine_margin"] = round(head.cosine_margin(X_te, y_test), 4)
            heads_out[head_name] = entry

        per_layer.append({"layer": layer, "pct_model": round(layer / 42 * 100, 1), "heads": heads_out})

    return {
        "task": task_name,
        "classes": classes,
        "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx), "ood": len(ood_idx)},
        "layers": per_layer,
    }


def make_dashboard(all_results: list[dict], out_path: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#141413",
        "axes.facecolor": "#1E1E1B",
        "axes.edgecolor": "#3A3932",
        "text.color": "#F3F0E8",
        "axes.labelcolor": "#C8C2B4",
        "xtick.color": "#C8C2B4",
        "ytick.color": "#C8C2B4",
    })
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    fig.suptitle("Gemma 4 E4B (42L, 2560-D) — Barrido L0..L42 por Tarea", fontsize=14, fontweight="bold", y=0.98)

    colors = {"routing": "#F06A5D", "domain_hard_ood": "#638BFF", "risk_binary": "#3CC084"}
    labels = {"routing": "Enrutamiento (4 clases)", "domain_hard_ood": "Dominio difícil (3 clases)", "risk_binary": "Riesgo binario (desbal.)"}
    xs = SWEEP_LAYERS_GEMMA4

    ax = axes[0]
    for res in all_results:
        ys = [l["heads"]["softmax_linear"]["macro_f1"] for l in res["layers"]]
        ax.plot(xs, ys, "-o", color=colors[res["task"]], lw=2.2, label=labels[res["task"]])
    ax.set_title("Macro-F1 (Softmax Linear)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Capa")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.25, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    ax = axes[1]
    for res in all_results:
        ys = [l["heads"]["ridge"]["macro_f1"] for l in res["layers"]]
        ax.plot(xs, ys, "-s", color=colors[res["task"]], lw=2.2, label=labels[res["task"]])
    ax.set_title("Macro-F1 (Ridge)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Capa")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.25, 1.05)
    ax.grid(alpha=0.2)

    ax = axes[2]
    for res in all_results:
        if any(l["heads"]["softmax_linear"]["ood_auroc"] is not None for l in res["layers"]):
            ys = [l["heads"]["softmax_linear"]["ood_auroc"] for l in res["layers"]]
            ax.plot(xs, ys, "-^", color=colors[res["task"]], lw=2.2, label=labels[res["task"]])
    ax.set_title("OOD AUROC (max prob calibrada)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Capa")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    specs = [
        ("routing", "routing_benchmark.jsonl", ["chat_simple", "lectura_codigo", "edicion_codigo", "debug_complejo"]),
        ("domain_hard_ood", "domain_hard_ood.jsonl", ["python_code", "spanish_dialog", "math_stats"]),
        ("risk_binary", "risk_binary.jsonl", ["safe", "needs_confirm"]),
    ]

    all_rows = []
    all_texts = []
    offsets = {}
    for task_name, fname, _ in specs:
        rows = load_jsonl(DATA_DIR / fname)
        offsets[task_name] = len(all_texts)
        all_rows.append((task_name, rows))
        all_texts.extend([r["text"] for r in rows])

    print(f"[Gemma4] Extracting {len(all_texts)} texts across {SWEEP_LAYERS_GEMMA4}...", flush=True)
    cache_path = RESULTS_DIR / "gemma4_all_states_sweep.npz"
    states, elapsed_s, meta = extract_gemma4_sweep_states(all_texts, cache_path=cache_path, chunk_size=220)
    print(f"[Gemma4] Done: {states.shape} in {elapsed_s:.1f}s | {meta}\n", flush=True)

    results = []
    for (task_name, rows), (_, _, classes) in zip(all_rows, specs):
        res = evaluate_task(task_name, rows, states, offsets[task_name], classes)
        results.append(res)
        print(f"=== {task_name} ({res['splits']}) ===")
        print("Layer | Depth | Ridge F1 | Softmax F1 | ECE cal | OOD AUROC")
        print("------|-------|----------|------------|---------|----------")
        for l in res["layers"]:
            rg = l["heads"]["ridge"]
            sm = l["heads"]["softmax_linear"]
            ood = f"{sm['ood_auroc']:.3f}" if sm["ood_auroc"] is not None else "  —  "
            print(f" L{l['layer']:2d}  | {l['pct_model']:4.1f}% |   {rg['macro_f1']:.3f}  |   {sm['macro_f1']:.3f}    |  {sm['ece_cal']:.3f}  |  {ood}")
        print()

    out_json = RESULTS_DIR / "gemma4_layer_sweep_results.json"
    out_json.write_text(
        json.dumps({"model": "gemma4:e4b", "meta": meta, "elapsed_s": round(elapsed_s, 2), "tasks": results}, indent=2),
        encoding="utf-8",
    )
    out_png = RESULTS_DIR / "gemma4_layer_sweep_dashboard.png"
    make_dashboard(results, out_png)
    print(f"Saved: {out_json}\nSaved: {out_png}")


if __name__ == "__main__":
    main()

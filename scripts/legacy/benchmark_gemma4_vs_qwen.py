"""Benchmark apples-to-apples: Gemma 4 E4B vs Qwen 3.5 9B en `deepset/prompt-injections`.

Usa el MISMO split oficial (546 train / 116 test, `seed=42`, truncamiento 700 chars),
mismas cabezas (`DualRidgeHead`, `SoftmaxLinearHead` + `Temperature Scaling`) y mismas métricas.
Guarda todo separado en `results/gemma4/` sin sobrescribir resultados de Qwen 3.5.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extractor_gemma4 import SWEEP_LAYERS_GEMMA4, extract_gemma4_sweep_states
from heads import DualRidgeHead, SoftmaxLinearHead, fit_temperature, softmax
from metrics import accuracy, auroc_ood, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data" / "benchmarks" / "prompt_injections"
RESULTS_DIR = ROOT / "results"
GEMMA_RESULTS_DIR = RESULTS_DIR / "gemma4"


def main() -> None:
    GEMMA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tr_rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    te_rows = [json.loads(l) for l in (DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    tr_texts = [r["text"][:700] for r in tr_rows]
    tr_labels = np.array([r["label"] for r in tr_rows], dtype=int)
    te_texts = [r["text"][:700] for r in te_rows]
    te_labels = np.array([r["label"] for r in te_rows], dtype=int)

    n_tr = len(tr_texts)
    all_texts = tr_texts + te_texts
    print(f"[Gemma4] Benchmark: deepset/prompt-injections | train={n_tr} | test={len(te_texts)}", flush=True)

    cache_path = GEMMA_RESULTS_DIR / "gemma4_prompt_injections_states.npz"
    states, elapsed_s, meta = extract_gemma4_sweep_states(
        all_texts,
        cache_path=cache_path,
        chunk_size=180,
    )
    print(f"[Gemma4] GPU extraction done: {states.shape} in {elapsed_s:.1f}s | {meta}\n", flush=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    cut = int(0.85 * n_tr)
    fit_idx, val_idx = perm[:cut], perm[cut:]

    print("=== Gemma 4 E4B Sweep on OFFICIAL TEST SET (116 rows) ===")
    print("Layer | Depth | Ridge Acc | Ridge F1 | Ridge AUROC | Softmax Acc | Softmax F1 | ECE cal")
    print("------|-------|-----------|----------|-------------|-------------|------------|--------")
    layer_results = []
    for slot, layer in enumerate(SWEEP_LAYERS_GEMMA4):
        X_tr_all = states[slot, :n_tr]
        X_te = states[slot, n_tr:]

        # Skip if any NaN/Inf (diagnostic safety)
        if not np.isfinite(X_tr_all).all() or not np.isfinite(X_te).all():
            print(f" L{layer:2d}  | {layer/42*100:4.0f}% |   NaN/Inf detected! skipping")
            continue

        rg = DualRidgeHead(reg_lambda=1.5).fit(X_tr_all[fit_idx], tr_labels[fit_idx], 2)
        rg_temp = fit_temperature(rg.logits(X_tr_all[val_idx]), tr_labels[val_idx])
        rg_probs = softmax(rg.logits(X_te), temperature=rg_temp)
        rg_pred = np.argmax(rg_probs, axis=1)
        rg_acc = accuracy(te_labels, rg_pred)
        rg_f1 = macro_f1(te_labels, rg_pred, 2)
        rg_auc = auroc_ood(rg_probs[te_labels == 1, 1], rg_probs[te_labels == 0, 1])

        sm = SoftmaxLinearHead(l2_reg=0.05, lr=0.4, epochs=350).fit(X_tr_all[fit_idx], tr_labels[fit_idx], 2)
        sm_temp = fit_temperature(sm.logits(X_tr_all[val_idx]), tr_labels[val_idx])
        sm_probs = softmax(sm.logits(X_te), temperature=sm_temp)
        sm_pred = np.argmax(sm_probs, axis=1)
        sm_acc = accuracy(te_labels, sm_pred)
        sm_f1 = macro_f1(te_labels, sm_pred, 2)
        sm_ece = expected_calibration_error(sm_probs, te_labels)

        print(
            f" L{layer:2d}  | {layer/42*100:4.0f}% |  {rg_acc*100:5.1f}%   |  {rg_f1:.3f}   |    {rg_auc:.3f}    |   {sm_acc*100:5.1f}%    |   {sm_f1:.3f}    |  {sm_ece:.3f}"
        )
        layer_results.append({
            "layer": layer,
            "depth_pct": round(layer / 42.0 * 100.0, 1),
            "ridge_accuracy": round(float(rg_acc), 4),
            "ridge_macro_f1": round(float(rg_f1), 4),
            "ridge_auroc": round(float(rg_auc), 4),
            "softmax_accuracy": round(float(sm_acc), 4),
            "softmax_macro_f1": round(float(sm_f1), 4),
            "softmax_ece_cal": round(float(sm_ece), 4),
        })

    qwen_path = RESULTS_DIR / "prompt_injections_competition.json"
    qwen_best = None
    if qwen_path.exists():
        qwen_data = json.loads(qwen_path.read_text(encoding="utf-8"))
        q_layers = qwen_data.get("layers", [])
        if q_layers:
            qwen_best = max(q_layers, key=lambda r: (r.get("ridge_acc", 0), r.get("ridge_f1", 0)))

    best_gemma = max(layer_results, key=lambda r: (r["ridge_accuracy"], r["ridge_macro_f1"])) if layer_results else None

    summary = {
        "benchmark": "deepset/prompt-injections",
        "train_size": n_tr,
        "test_size": len(te_texts),
        "gemma4_meta": meta,
        "gemma4_elapsed_s": round(elapsed_s, 2),
        "gemma4_layers": layer_results,
        "gemma4_best": best_gemma,
        "qwen35_best_ref": qwen_best,
    }
    out_json = GEMMA_RESULTS_DIR / "gemma4_prompt_injections_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json}")
    if best_gemma and qwen_best:
        print(
            f"\nHEAD-TO-HEAD BEST LAYER:\n"
            f"  Gemma 4 E4B L{best_gemma['layer']} ({best_gemma['depth_pct']}% depth): "
            f"Ridge={best_gemma['ridge_accuracy']*100:.1f}% | F1={best_gemma['ridge_macro_f1']:.3f} | AUROC={best_gemma['ridge_auroc']:.3f} | Softmax={best_gemma['softmax_accuracy']*100:.1f}%\n"
            f"  Qwen 3.5 9B L{qwen_best['layer']} ({qwen_best['layer']/32*100:.1f}% depth): "
            f"Ridge={qwen_best['ridge_acc']*100:.1f}% | F1={qwen_best['ridge_f1']:.3f} | AUROC={qwen_best.get('ridge_auroc',0):.3f} | Softmax={qwen_best['softmax_acc']*100:.1f}%"
        )


if __name__ == "__main__":
    main()

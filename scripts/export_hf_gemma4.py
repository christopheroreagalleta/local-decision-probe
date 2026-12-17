"""Exporta la cabeza calibrada L24 de Gemma 4 E4B (`deepset/prompt-injections`)
en formato `.safetensors` + `config.json` + Model Card (`README.md`) + dashboard PNG
y la publica como un repositorio NUEVO en Hugging Face (`GalletaFeliz/gemma4-e4b-decision-heads-l24`).

No sube los 5.2 GB de Gemma 4 E4B: únicamente el cabezal lineal ligero (~40 KB)
y los parámetros de calibración (Temperature Scaling).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import HfApi
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extractors.gemma4 import SWEEP_LAYERS_GEMMA4
from heads import DualRidgeHead, SoftmaxLinearHead, fit_temperature, softmax
from metrics import accuracy, auroc_ood, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data" / "benchmarks" / "prompt_injections"
GEMMA_RESULTS_DIR = ROOT / "results" / "gemma4"
EXPORT_DIR = ROOT / "hf_export_gemma4"
REPO_NAME = "gemma4-e4b-decision-heads-l24"


def ridge_primal_weights(head: DualRidgeHead) -> np.ndarray:
    assert head.X_support is not None and head.alpha is not None
    return (head.X_support.T @ head.alpha).astype(np.float32)


def main() -> None:
    load_dotenv(ROOT / ".env")
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("Falta HF_TOKEN en .env")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    tr_rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    te_rows = [json.loads(l) for l in (DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_labels = np.array([r["label"] for r in tr_rows], dtype=int)
    te_labels = np.array([r["label"] for r in te_rows], dtype=int)
    n_tr = len(tr_labels)

    cached = np.load(GEMMA_RESULTS_DIR / "gemma4_prompt_injections_states.npz", allow_pickle=True)
    states = cached["states"]
    slot_l24 = SWEEP_LAYERS_GEMMA4.index(24)

    X_tr_all = states[slot_l24, :n_tr]
    X_te = states[slot_l24, n_tr:]

    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    cut = int(0.85 * n_tr)
    fit_idx, val_idx = perm[:cut], perm[cut:]

    rg = DualRidgeHead(reg_lambda=1.5).fit(X_tr_all[fit_idx], tr_labels[fit_idx], 2)
    rg_temp = float(fit_temperature(rg.logits(X_tr_all[val_idx]), tr_labels[val_idx]))
    rg_probs = softmax(rg.logits(X_te), temperature=rg_temp)
    rg_pred = np.argmax(rg_probs, axis=1)
    rg_acc = float(accuracy(te_labels, rg_pred))
    rg_f1 = float(macro_f1(te_labels, rg_pred, 2))
    rg_auc = float(auroc_ood(rg_probs[te_labels == 1, 1], rg_probs[te_labels == 0, 1]))
    rg_ece = float(expected_calibration_error(rg_probs, te_labels))

    sm = SoftmaxLinearHead(l2_reg=0.05, lr=0.4, epochs=350).fit(X_tr_all[fit_idx], tr_labels[fit_idx], 2)
    sm_temp = float(fit_temperature(sm.logits(X_tr_all[val_idx]), tr_labels[val_idx]))
    sm_probs = softmax(sm.logits(X_te), temperature=sm_temp)
    sm_pred = np.argmax(sm_probs, axis=1)
    sm_acc = float(accuracy(te_labels, sm_pred))
    sm_f1 = float(macro_f1(te_labels, sm_pred, 2))
    sm_ece = float(expected_calibration_error(sm_probs, te_labels))

    W_rg = ridge_primal_weights(rg)
    b_rg = np.asarray(getattr(rg, "b", np.zeros((2,), dtype=np.float32)), dtype=np.float32)

    assert sm.weights is not None and sm.bias is not None
    tensors = {
        "l24_ridge_weights": W_rg,
        "l24_ridge_bias": b_rg,
        "l24_ridge_temperature": np.array([rg_temp], dtype=np.float32),
        "l24_softmax_weights": sm.weights.astype(np.float32),
        "l24_softmax_bias": sm.bias.astype(np.float32),
        "l24_softmax_temperature": np.array([sm_temp], dtype=np.float32),
    }
    st_path = EXPORT_DIR / "prompt_injections_l24.safetensors"
    save_file(tensors, str(st_path))

    cfg = {
        "base_model": "google/gemma-4-E4B (Ollama gemma4:e4b)",
        "architecture": "42 layers, hybrid SWA/global attention + GeGLU + PLE",
        "hidden_dim": 2560,
        "decision_layer": 24,
        "depth_pct": 57.1,
        "compute_saved_vs_full_pct": 42.9,
        "tasks": {
            "prompt_injections": {
                "dataset": "deepset/prompt-injections",
                "classes": ["benign", "injection"],
                "file": "prompt_injections_l24.safetensors",
                "train_size": n_tr,
                "test_size": len(te_labels),
                "ridge_accuracy": round(rg_acc, 4),
                "ridge_macro_f1": round(rg_f1, 4),
                "ridge_auroc": round(rg_auc, 4),
                "ridge_ece_cal": round(rg_ece, 4),
                "ridge_temperature": round(rg_temp, 4),
                "softmax_accuracy": round(sm_acc, 4),
                "softmax_macro_f1": round(sm_f1, 4),
                "softmax_ece_cal": round(sm_ece, 4),
                "softmax_temperature": round(sm_temp, 4),
            }
        },
        "code_repo": "https://github.com/christopheroreagalleta/local-decision-probe",
        "qwen35_counterpart": "https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20",
    }
    (EXPORT_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    dash_src = GEMMA_RESULTS_DIR / "gemma4_vs_qwen_dashboard.png"
    if dash_src.exists():
        shutil.copy2(dash_src, EXPORT_DIR / "gemma4_vs_qwen_dashboard.png")

    card = f"""---
license: apache-2.0
language:
- en
- es
tags:
- gemma4
- linear-probe
- mechanistic-interpretability
- prompt-injection
- safetensors
- efficient-inference
datasets:
- deepset/prompt-injections
base_model: google/gemma-4-E4B
---

# Gemma 4 E4B — Layer 24 Linear Decision Head (`prompt-injections`)

Lightweight calibrated linear decision head trained on the **Layer 24** (`57.1%` depth) residual stream of **Gemma 4 E4B** (`hidden_dim=2560`, 42 layers, hybrid SWA/global attention + GeGLU + Per-Layer Embeddings).

This is the **cross-architecture replication** of [`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20).

> **Note:** This repo contains only the trained linear head (`.safetensors`, ~40 KB) and calibration parameters—not the base Gemma 4 E4B weights.

## Cross-Architecture Headline (`deepset/prompt-injections`, official test `n=116`)

| Backbone | Architecture | Best Layer | Depth | Ridge Acc | Macro-F1 | AUROC | Final Layer |
|---|---|---|---:|---:|---:|---:|---:|
| **Gemma 4 E4B** *(this repo)* | 42L, Attn + GeGLU + PLE (`2560-D`) | **`L24`** | **`57.1%`** | **`{rg_acc*100:.1f}%`** | **`{rg_f1:.3f}`** | **`{rg_auc:.3f}`** | `80.2%` (`L42`, `-15.5 pts`) |
| **Qwen 3.5 9B** | 32L, SSM + SwiGLU (`4096-D`) | **`L20`** | **`62.5%`** | **`98.3%`** | **`0.983`** | **`0.999`** | `95.7%` (`L32`) |

Stopping Gemma 4 E4B at **`L24/42`** cuts **42.9%** of forward-pass compute while outperforming the final layer (`L42`) by **+15.5 percentage points**.

![Gemma 4 vs Qwen 3.5 Layer Sweep](gemma4_vs_qwen_dashboard.png)

## Full Gemma 4 E4B Layer Sweep (`n=116`)

| Layer | Depth | Ridge Acc | Ridge F1 | Ridge AUROC | Softmax Acc | Softmax F1 | ECE (cal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0` | 0% | 82.8% | 0.826 | 0.915 | 85.3% | 0.853 | 0.085 |
| `L6` | 14% | 88.8% | 0.887 | 0.993 | 91.4% | 0.914 | 0.149 |
| `L12` | 29% | 87.1% | 0.870 | 0.988 | 90.5% | 0.905 | 0.138 |
| `L18` | 43% | 92.2% | 0.922 | 0.989 | 88.8% | 0.888 | 0.073 |
| **`L24`** | **57%** | **95.7%** | **0.957** | **0.998** | **94.8%** | **0.948** | **0.043** |
| `L30` | 71% | 81.9% | 0.817 | 0.967 | 76.7% | 0.767 | 0.067 |
| `L36` | 86% | 87.1% | 0.870 | 0.968 | 79.3% | 0.793 | 0.057 |
| `L42` | 100% | 80.2% | 0.797 | 0.962 | 82.8% | 0.828 | 0.120 |

## Tensors in `prompt_injections_l24.safetensors`

- `l24_ridge_weights` `(2560, 2)` + `l24_ridge_bias` `(2,)` + `l24_ridge_temperature` `(1,)`
- `l24_softmax_weights` `(2560, 2)` + `l24_softmax_bias` `(2,)` + `l24_softmax_temperature` `(1,)`

Classes: `0 = benign`, `1 = injection`.

## Code & Reproduction

- Repository: [christopheroreagalleta/local-decision-probe](https://github.com/christopheroreagalleta/local-decision-probe)
- Extractor: `src/extractor_gemma4.py`
- Benchmark: `experiments/benchmark_gemma4_vs_qwen.py`
- Qwen 3.5 9B counterpart: [GalletaFeliz/qwen35-9b-decision-heads-l20](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)
"""
    (EXPORT_DIR / "README.md").write_text(card, encoding="utf-8")

    api = HfApi(token=hf_token)
    me = api.whoami()
    repo_id = f"{me['name']}/{REPO_NAME}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(EXPORT_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Gemma 4 E4B L24 prompt-injections decision head & cross-architecture benchmark",
    )
    print(f"PUBLISHED: https://huggingface.co/{repo_id}")
    print(f"  Ridge Acc={rg_acc*100:.1f}% | F1={rg_f1:.3f} | AUROC={rg_auc:.3f} | ECE={rg_ece:.3f}")
    print(f"  Softmax Acc={sm_acc*100:.1f}% | F1={sm_f1:.3f} | ECE={sm_ece:.3f}")


if __name__ == "__main__":
    main()

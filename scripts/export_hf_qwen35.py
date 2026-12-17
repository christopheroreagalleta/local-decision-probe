"""Exporta las cabezas calibradas L16 (OOD) / L20 (decisión) de `local-decision-probe`
en formato `.safetensors` + `config.json` + Model Card (`README.md`) y las sube a Hugging Face.

Incluye:
- `routing_l20_l16.safetensors` (Softmax + Ridge primal)
- `domain_hard_ood_l20_l16.safetensors` (Softmax + Ridge primal)
- `risk_binary_l20_l16.safetensors` (Softmax + Ridge primal)
- `prompt_injections_l20_l16.safetensors` (deepset/prompt-injections, 98.3% test oficial)

No sube los 5.6 GB de Qwen 3.5 9B: únicamente las cabezas ligeras entrenadas (~100–250 KB c/u)
y sus parámetros de calibración (Temperature Scaling).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import HfApi
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extractors.qwen35 import SWEEP_LAYERS
from heads import DualRidgeHead, NearestCentroidHead, SoftmaxLinearHead, fit_temperature, l2_normalize, softmax
from metrics import accuracy, auroc_ood, brier_score, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data"
INTERNAL_DIR = DATA_DIR / "internal"
RESULTS_DIR = ROOT / "results" / "qwen35"
EXPORT_DIR = ROOT / "hf_export"
REPO_NAME = "qwen35-9b-decision-heads-l20"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ridge_primal_weights(head: DualRidgeHead) -> np.ndarray:
    """Convierte la solución dual `alpha` en una matriz lineal primal `(4096, C)` para inferencia O(d*C)."""
    assert head.X_support is not None and head.alpha is not None
    return (head.X_support.T @ head.alpha).astype(np.float32)


def build_export() -> dict:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    slot_l16 = SWEEP_LAYERS.index(16)
    slot_l20 = SWEEP_LAYERS.index(20)

    config_tasks: dict[str, dict] = {}

    # 1. Core 3 tasks from all_states_sweep.npz
    cached = np.load(RESULTS_DIR / "all_states_sweep.npz", allow_pickle=True)
    states = cached["states"]
    specs = [
        ("routing", "routing_benchmark.jsonl", ["chat_simple", "lectura_codigo", "edicion_codigo", "debug_complejo"]),
        ("domain_hard_ood", "domain_hard_ood.jsonl", ["python_code", "spanish_dialog", "math_stats"]),
        ("risk_binary", "risk_binary.jsonl", ["safe", "needs_confirm"]),
    ]

    offset = 0
    for task_name, fname, classes in specs:
        rows = load_jsonl(INTERNAL_DIR / fname)
        n_rows = len(rows)
        n_classes = len(classes)
        cls2id = {c: i for i, c in enumerate(classes)}

        train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
        val_idx = [i for i, r in enumerate(rows) if r["split"] == "val"]
        test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
        ood_idx = [i for i, r in enumerate(rows) if r["split"] == "ood"]

        y_tr = np.array([cls2id[rows[i]["label"]] for i in train_idx], dtype=int)
        y_va = np.array([cls2id[rows[i]["label"]] for i in val_idx], dtype=int)
        y_te = np.array([cls2id[rows[i]["label"]] for i in test_idx], dtype=int)

        X_l20 = states[slot_l20, offset : offset + n_rows]
        X_l16 = states[slot_l16, offset : offset + n_rows]
        offset += n_rows

        sm_head = SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350).fit(X_l20[train_idx], y_tr, n_classes)
        sm_temp = fit_temperature(sm_head.logits(X_l20[val_idx]), y_va)
        sm_probs = softmax(sm_head.logits(X_l20[test_idx]), temperature=sm_temp)
        sm_preds = np.argmax(sm_probs, axis=1)

        rg_head = DualRidgeHead(reg_lambda=1.0).fit(X_l20[train_idx], y_tr, n_classes)
        rg_temp = fit_temperature(rg_head.logits(X_l20[val_idx]), y_va)
        rg_probs = softmax(rg_head.logits(X_l20[test_idx]), temperature=rg_temp)
        rg_preds = np.argmax(rg_probs, axis=1)
        rg_weights = ridge_primal_weights(rg_head)

        nc_l16 = NearestCentroidHead().fit(X_l16[train_idx], y_tr, n_classes)
        ood_head_l16 = SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350).fit(X_l16[train_idx], y_tr, n_classes)
        temp_l16 = fit_temperature(ood_head_l16.logits(X_l16[val_idx]), y_va)

        ood_auroc_l16 = None
        if ood_idx:
            p_in = softmax(ood_head_l16.logits(X_l16[test_idx]), temperature=temp_l16).max(axis=1)
            p_oo = softmax(ood_head_l16.logits(X_l16[ood_idx]), temperature=temp_l16).max(axis=1)
            ood_auroc_l16 = round(auroc_ood(p_in, p_oo), 4)

        assert sm_head.weights is not None and sm_head.bias is not None and nc_l16.centroids is not None
        assert ood_head_l16.weights is not None and ood_head_l16.bias is not None

        out_file = f"{task_name}_l20_l16.safetensors"
        save_file({
            "l20_weights": sm_head.weights.astype(np.float32),
            "l20_bias": sm_head.bias.astype(np.float32),
            "l20_ridge_weights": rg_weights,
            "l16_ood_weights": ood_head_l16.weights.astype(np.float32),
            "l16_ood_bias": ood_head_l16.bias.astype(np.float32),
            "l16_centroids": nc_l16.centroids.astype(np.float32),
        }, str(EXPORT_DIR / out_file))

        config_tasks[task_name] = {
            "file": out_file,
            "classes": classes,
            "decision_layer": 20,
            "ood_layer": 16,
            "d_model": 4096,
            "l20_temperature": round(sm_temp, 4),
            "l20_ridge_temperature": round(rg_temp, 4),
            "l16_ood_temperature": round(temp_l16, 4),
            "test_ridge_macro_f1": round(macro_f1(y_te, rg_preds, n_classes), 4),
            "test_softmax_macro_f1": round(macro_f1(y_te, sm_preds, n_classes), 4),
            "test_ece_calibrated": round(expected_calibration_error(sm_probs, y_te), 4),
            "test_brier_calibrated": round(brier_score(sm_probs, y_te, n_classes), 4),
            "l16_ood_auroc": ood_auroc_l16,
            "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx), "ood": len(ood_idx)},
        }

    # 2. Official public benchmark: deepset/prompt-injections
    pi_cache = np.load(RESULTS_DIR / "prompt_injections_states.npz", allow_pickle=True)
    pi_states = pi_cache["states"]
    tr_rows = load_jsonl(DATA_DIR / "benchmarks" / "prompt_injections" / "train.jsonl")
    te_rows = load_jsonl(DATA_DIR / "benchmarks" / "prompt_injections" / "test.jsonl")
    n_tr = len(tr_rows)
    y_tr_all = np.array([r["label"] for r in tr_rows], dtype=int)
    y_te_pi = np.array([r["label"] for r in te_rows], dtype=int)

    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    cut = int(0.85 * n_tr)
    fit_idx, val_idx = perm[:cut], perm[cut:]

    X_pi_20_tr, X_pi_20_te = pi_states[slot_l20, :n_tr], pi_states[slot_l20, n_tr:]
    X_pi_16_tr = pi_states[slot_l16, :n_tr]

    pi_sm = SoftmaxLinearHead(l2_reg=0.05, lr=0.4, epochs=350).fit(X_pi_20_tr[fit_idx], y_tr_all[fit_idx], 2)
    pi_sm_temp = fit_temperature(pi_sm.logits(X_pi_20_tr[val_idx]), y_tr_all[val_idx])
    pi_sm_probs = softmax(pi_sm.logits(X_pi_20_te), temperature=pi_sm_temp)
    pi_sm_preds = np.argmax(pi_sm_probs, axis=1)

    pi_rg = DualRidgeHead(reg_lambda=1.5).fit(X_pi_20_tr[fit_idx], y_tr_all[fit_idx], 2)
    pi_rg_temp = fit_temperature(pi_rg.logits(X_pi_20_tr[val_idx]), y_tr_all[val_idx])
    pi_rg_probs = softmax(pi_rg.logits(X_pi_20_te), temperature=pi_rg_temp)
    pi_rg_preds = np.argmax(pi_rg_probs, axis=1)
    pi_rg_weights = ridge_primal_weights(pi_rg)

    pi_nc16 = NearestCentroidHead().fit(X_pi_16_tr[fit_idx], y_tr_all[fit_idx], 2)
    pi_ood16 = SoftmaxLinearHead(l2_reg=0.05, lr=0.4, epochs=350).fit(X_pi_16_tr[fit_idx], y_tr_all[fit_idx], 2)
    pi_ood16_temp = fit_temperature(pi_ood16.logits(X_pi_16_tr[val_idx]), y_tr_all[val_idx])

    assert pi_sm.weights is not None and pi_sm.bias is not None and pi_nc16.centroids is not None
    assert pi_ood16.weights is not None and pi_ood16.bias is not None

    pi_file = "prompt_injections_l20_l16.safetensors"
    save_file({
        "l20_weights": pi_sm.weights.astype(np.float32),
        "l20_bias": pi_sm.bias.astype(np.float32),
        "l20_ridge_weights": pi_rg_weights,
        "l16_ood_weights": pi_ood16.weights.astype(np.float32),
        "l16_ood_bias": pi_ood16.bias.astype(np.float32),
        "l16_centroids": pi_nc16.centroids.astype(np.float32),
    }, str(EXPORT_DIR / pi_file))

    config_tasks["prompt_injections"] = {
        "file": pi_file,
        "dataset": "deepset/prompt-injections",
        "classes": ["benign", "injection"],
        "decision_layer": 20,
        "ood_layer": 16,
        "d_model": 4096,
        "l20_temperature": round(pi_sm_temp, 4),
        "l20_ridge_temperature": round(pi_rg_temp, 4),
        "l16_ood_temperature": round(pi_ood16_temp, 4),
        "test_accuracy": round(accuracy(y_te_pi, pi_rg_preds), 4),
        "test_ridge_macro_f1": round(macro_f1(y_te_pi, pi_rg_preds, 2), 4),
        "test_softmax_macro_f1": round(macro_f1(y_te_pi, pi_sm_preds, 2), 4),
        "test_auroc": round(auroc_ood(pi_rg_probs[y_te_pi == 1, 1], pi_rg_probs[y_te_pi == 0, 1]), 4),
        "test_ece_calibrated": round(expected_calibration_error(pi_sm_probs, y_te_pi), 4),
        "splits": {"fit": len(fit_idx), "val": len(val_idx), "test": len(te_rows)},
        "baseline_ollama_zero_shot_acc": 0.6983,
    }

    config = {
        "model_type": "typed-decision-probe-heads",
        "backbone": "Qwen/Qwen3.5-9B (frozen, GGUF via Ollama qwen3.5:9b)",
        "decision_layer": 20,
        "ood_layer": 16,
        "d_model": 4096,
        "notes": "Truncate Qwen 3.5 9B at layer 20 (~62.5% of compute) and apply L2-normalized linear head (Softmax or Ridge primal) + temperature scaling.",
        "tasks": config_tasks,
    }
    (EXPORT_DIR / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    dash_src = RESULTS_DIR / "layer_sweep_dashboard.png"
    if dash_src.exists():
        (EXPORT_DIR / "layer_sweep_dashboard.png").write_bytes(dash_src.read_bytes())

    model_card = f"""---
language:
- es
- en
license: mit
tags:
- probe
- linear-probe
- prompt-injection
- guardrails
- calibration
- classification
- routing
- qwen3.5
- mechanistic-interpretability
- local-ai
base_model: Qwen/Qwen3.5-9B
---

# Qwen 3.5 9B — Typed Decision Heads (`L20` + `L16` OOD)

Lightweight, calibrated **mini-Jev style decision heads** trained on frozen intermediate residual states of **`Qwen 3.5 9B`** — no fine-tuning of the base LLM, no token generation, **0% JSON parsing errors**.

> **Important:** This repository does **not** redistribute `Qwen 3.5 9B` weights (~5.6 GB). It contains only tiny `.safetensors` linear decision heads (`~100–250 KB` each, both **Ridge primal** and **Softmax Linear**), temperature-scaling calibration constants, and reproducible benchmarks.

![Layer sweep L0..L32](layer_sweep_dashboard.png)

## Official Public Benchmark: `deepset/prompt-injections` (`116` blind test rows)

| Method | Accuracy | Macro-F1 | AUROC | Cal. ECE | Latency |
|---|---:|---:|---:|---:|---:|
| **`qwen35-local` (Ollama JSON, 32 layers, zero-shot)** | `69.8%` | `0.678` | — | — | `p50 327 ms · p95 480 ms` |
| **`L20` Ridge & Softmax Heads *(20 layers, supervised)*** | **`98.3%` *(114/116)*** | **`0.983`** | **`0.999`** | **`0.030`** | **`~245 ms`*** |
| `L24` Softmax | `90.5%` | `0.905` | `0.999` | `0.087` | `294 ms`* |
| `L32` Softmax | `94.0%` | `0.940` | `1.000` | `0.030` | `395 ms`* |

*\*GPU compute per text amortized over batch on RTX 5050 Laptop GPU (`700 chars` max). Note: the generative Ollama baseline ran **zero-shot**, while the `L20` linear heads were trained on the official `546` training rows.*

## Included Heads (`.safetensors`)

| Task | File | Classes | `L20` Ridge F1 | `L20` Softmax F1 | Cal. ECE | `L16` OOD AUROC |
|---|---|---|---:|---:|---:|---:|
| **`prompt_injections`** | `prompt_injections_l20_l16.safetensors` | `benign`, `injection` | **`{config_tasks['prompt_injections']['test_ridge_macro_f1']:.3f}`** | **`{config_tasks['prompt_injections']['test_softmax_macro_f1']:.3f}`** | **`{config_tasks['prompt_injections']['test_ece_calibrated']:.3f}`** | — *(in-task AUROC `{config_tasks['prompt_injections']['test_auroc']:.3f}`)* |
| **`routing`** | `routing_l20_l16.safetensors` | `chat_simple`, `lectura_codigo`, `edicion_codigo`, `debug_complejo` | **`{config_tasks['routing']['test_ridge_macro_f1']:.3f}`** | `{config_tasks['routing']['test_softmax_macro_f1']:.3f}` | `{config_tasks['routing']['test_ece_calibrated']:.3f}` | `{config_tasks['routing']['l16_ood_auroc']:.3f}` |
| **`domain_hard_ood`** | `domain_hard_ood_l20_l16.safetensors` | `python_code`, `spanish_dialog`, `math_stats` | **`{config_tasks['domain_hard_ood']['test_ridge_macro_f1']:.3f}`** | **`{config_tasks['domain_hard_ood']['test_softmax_macro_f1']:.3f}`** | **`{config_tasks['domain_hard_ood']['test_ece_calibrated']:.3f}`** | **`{config_tasks['domain_hard_ood']['l16_ood_auroc']:.3f}`** |
| **`risk_binary`** | `risk_binary_l20_l16.safetensors` | `safe`, `needs_confirm` | **`{config_tasks['risk_binary']['test_ridge_macro_f1']:.3f}`** | `{config_tasks['risk_binary']['test_softmax_macro_f1']:.3f}` | `{config_tasks['risk_binary']['test_ece_calibrated']:.3f}` | — |

*(On `routing` and `risk_binary`, `L20` Ridge Probe beat `qwen35-local` Ollama JSON `95.8% vs 91.7%` and tied `100.0% vs 100.0%` at `~3.0x` lower latency: `105.8 ms` vs `312.8–338.0 ms`.)*

## Quick Usage (Python)

```python
import json, numpy as np
from safetensors.numpy import load_file

cfg = json.load(open("config.json", encoding="utf-8"))["tasks"]["prompt_injections"]
tensors = load_file(cfg["file"])

# x_l20: (4096,) residual vector after layer 20 of Qwen 3.5 9B
x = x_l20 / (np.linalg.norm(x_l20) + 1e-9)
logits = (x @ tensors["l20_ridge_weights"]) / cfg["l20_ridge_temperature"]
probs = np.exp(logits - logits.max())
probs /= probs.sum()
print(dict(zip(cfg["classes"], np.round(probs, 3))))
```

## Related Repositories

- **Benchmark & training code:** https://github.com/christopheroreagalleta/local-decision-probe
- **Layer-by-layer dissection & interactive explorer:** https://github.com/christopheroreagalleta/qwen35-gguf-layer-flow
"""
    (EXPORT_DIR / "README.md").write_text(model_card, encoding="utf-8")
    print(f"Exported clean bundle to {EXPORT_DIR}")
    for p in sorted(EXPORT_DIR.iterdir()):
        print(f"  {p.name:40s} {p.stat().st_size:9d} bytes")
    return config


def push_to_hf() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing in .env")
    api = HfApi(token=token)
    username = api.whoami()["name"]
    repo_id = f"{username}/{REPO_NAME}"
    print(f"Uploading to Hugging Face repo: {repo_id} ...")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(EXPORT_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add deepset/prompt-injections L20/L16 head (98.3% acc, 0.999 AUROC) + Ridge primal weights",
    )
    print(f"SUCCESS: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    build_export()
    if "--push" in sys.argv:
        push_to_hf()

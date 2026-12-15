"""Exporta las cabezas calibradas L16 (OOD) / L20 (decisión) de `local-decision-probe`
en formato `.safetensors` + `config.json` + Model Card (`README.md`) y las sube a Hugging Face.

No sube los 5.6 GB de Qwen 3.5 9B: únicamente las cabezas ligeras entrenadas (~100 KB c/u)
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

from extractor import SWEEP_LAYERS
from heads import NearestCentroidHead, SoftmaxLinearHead, fit_temperature, l2_normalize, softmax
from metrics import auroc_ood, brier_score, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EXPORT_DIR = ROOT / "hf_export"
REPO_NAME = "qwen35-9b-decision-heads-l20"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_export() -> dict:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    cached = np.load(RESULTS_DIR / "all_states_sweep.npz", allow_pickle=True)
    states = cached["states"]  # (9, 213, 4096)
    slot_l16 = SWEEP_LAYERS.index(16)
    slot_l20 = SWEEP_LAYERS.index(20)

    specs = [
        ("routing", "routing_benchmark.jsonl", ["chat_simple", "lectura_codigo", "edicion_codigo", "debug_complejo"]),
        ("domain_hard_ood", "domain_hard_ood.jsonl", ["python_code", "spanish_dialog", "math_stats"]),
        ("risk_binary", "risk_binary.jsonl", ["safe", "needs_confirm"]),
    ]

    config_tasks: dict[str, dict] = {}
    offset = 0
    for task_name, fname, classes in specs:
        rows = load_jsonl(DATA_DIR / fname)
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

        head = SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350).fit(X_l20[train_idx], y_tr, n_classes)
        temp = fit_temperature(head.logits(X_l20[val_idx]), y_va)
        cal_probs = softmax(head.logits(X_l20[test_idx]), temperature=temp)
        preds = np.argmax(cal_probs, axis=1)

        # L16 OOD head (Nearest-Centroid + Softmax Linear for abstention signal)
        nc_l16 = NearestCentroidHead().fit(X_l16[train_idx], y_tr, n_classes)
        ood_head_l16 = SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350).fit(X_l16[train_idx], y_tr, n_classes)
        temp_l16 = fit_temperature(ood_head_l16.logits(X_l16[val_idx]), y_va)

        ood_auroc_l16 = None
        if ood_idx:
            p_in = softmax(ood_head_l16.logits(X_l16[test_idx]), temperature=temp_l16).max(axis=1)
            p_oo = softmax(ood_head_l16.logits(X_l16[ood_idx]), temperature=temp_l16).max(axis=1)
            ood_auroc_l16 = round(auroc_ood(p_in, p_oo), 4)

        assert head.weights is not None and head.bias is not None and nc_l16.centroids is not None
        assert ood_head_l16.weights is not None and ood_head_l16.bias is not None

        tensors = {
            "l20_weights": head.weights.astype(np.float32),
            "l20_bias": head.bias.astype(np.float32),
            "l16_ood_weights": ood_head_l16.weights.astype(np.float32),
            "l16_ood_bias": ood_head_l16.bias.astype(np.float32),
            "l16_centroids": nc_l16.centroids.astype(np.float32),
        }
        out_file = f"{task_name}_l20_l16.safetensors"
        save_file(tensors, str(EXPORT_DIR / out_file))

        config_tasks[task_name] = {
            "file": out_file,
            "classes": classes,
            "decision_layer": 20,
            "ood_layer": 16,
            "d_model": 4096,
            "l20_temperature": round(temp, 4),
            "l16_ood_temperature": round(temp_l16, 4),
            "test_macro_f1": round(macro_f1(y_te, preds, n_classes), 4),
            "test_ece_calibrated": round(expected_calibration_error(cal_probs, y_te), 4),
            "test_brier_calibrated": round(brier_score(cal_probs, y_te, n_classes), 4),
            "l16_ood_auroc": ood_auroc_l16,
            "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx), "ood": len(ood_idx)},
        }

    config = {
        "model_type": "typed-decision-probe-heads",
        "backbone": "Qwen/Qwen3.5-9B (frozen, GGUF via Ollama qwen3.5:9b)",
        "decision_layer": 20,
        "ood_layer": 16,
        "d_model": 4096,
        "notes": "Truncate Qwen 3.5 9B at layer 20 (~62.5% of compute, ~106 ms/text on RTX 5050) and apply L2-normalized linear head + temperature scaling.",
        "tasks": config_tasks,
    }
    (EXPORT_DIR / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Copy dashboard image into export dir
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
- calibration
- classification
- routing
- qwen3.5
- mechanistic-interpretability
- local-ai
base_model: Qwen/Qwen3.5-9B
---

# Qwen 3.5 9B — Typed Decision Heads (`L20` + `L16` OOD)

Lightweight, calibrated **mini-Jev style decision heads** trained on frozen intermediate residual states of **`Qwen 3.5 9B`** (no fine-tuning of the base LLM, no token generation, **0% JSON parsing errors**).

> **Important:** This repository does **not** redistribute `Qwen 3.5 9B` weights (~5.6 GB). It contains only the tiny `.safetensors` linear decision heads (`~100–200 KB` each), temperature-scaling calibration constants, and reproduction results.

![Layer sweep L0..L32](layer_sweep_dashboard.png)

## Why `L20` (and `L16` for OOD) instead of `L24` or `L32`?

In a full GPU sweep (`L0, L4, L8, L12, L16, L20, L24, L28, L32`) on an **RTX 5050 Laptop GPU (`2,193 MiB` peak VRAM)**:
- **`L20` (`62.5%` of layers, `~106 ms/text`)** gave the strongest overall decision robustness and cosine margin, avoiding both the sparse collapse seen on imbalanced `risk_binary` at `L24` and the vocabulary rotation degradation at `L32`.
- **`L16` (`50%` of layers)** gave the strongest out-of-distribution (OOD) detection signal (`AUROC = 0.954` on hard domains).

## Included Heads (`.safetensors`)

| Task | File | Classes | Test Macro-F1 (`L20`) | Cal. ECE | L16 OOD AUROC |
|---|---|---|---:|---:|---:|
| **`routing`** | `routing_l20_l16.safetensors` | `chat_simple`, `lectura_codigo`, `edicion_codigo`, `debug_complejo` | `{config_tasks['routing']['test_macro_f1']:.3f}` | `{config_tasks['routing']['test_ece_calibrated']:.3f}` | `{config_tasks['routing']['l16_ood_auroc']:.3f}` |
| **`domain_hard_ood`** | `domain_hard_ood_l20_l16.safetensors` | `python_code`, `spanish_dialog`, `math_stats` | `{config_tasks['domain_hard_ood']['test_macro_f1']:.3f}` | `{config_tasks['domain_hard_ood']['test_ece_calibrated']:.3f}` | `{config_tasks['domain_hard_ood']['l16_ood_auroc']:.3f}` |
| **`risk_binary`** | `risk_binary_l20_l16.safetensors` | `safe`, `needs_confirm` | `{config_tasks['risk_binary']['test_macro_f1']:.3f}` | `{config_tasks['risk_binary']['test_ece_calibrated']:.3f}` | — |

## Quick Usage (Python)

```python
import json, numpy as np
from safetensors.numpy import load_file

cfg = json.load(open("config.json", encoding="utf-8"))["tasks"]["routing"]
tensors = load_file(cfg["file"])

# x_l20: (4096,) residual vector after layer 20 of Qwen 3.5 9B
x = x_l20 / (np.linalg.norm(x_l20) + 1e-9)
logits = (x @ tensors["l20_weights"] + tensors["l20_bias"]) / cfg["l20_temperature"]
probs = np.exp(logits - logits.max())
probs /= probs.sum()
print(dict(zip(cfg["classes"], np.round(probs, 3))))
```

## Related Repositories

- **Benchmark & training code:** https://github.com/christopherorea/local-decision-probe
- **Layer-by-layer dissection & interactive explorer:** https://github.com/christopherorea/qwen35-gguf-layer-flow
"""
    (EXPORT_DIR / "README.md").write_text(model_card, encoding="utf-8")
    print(f"Exported clean bundle to {EXPORT_DIR}")
    for p in sorted(EXPORT_DIR.iterdir()):
        print(f"  {p.name:36s} {p.stat().st_size:9d} bytes")
    return config


def push_to_hf() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing in .env")
    api = HfApi(token=token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/{REPO_NAME}"
    print(f"Uploading to Hugging Face repo: {repo_id} ...")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(EXPORT_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload calibrated L20/L16 typed decision heads for Qwen 3.5 9B",
    )
    print(f"SUCCESS: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    build_export()
    if "--push" in sys.argv:
        push_to_hf()

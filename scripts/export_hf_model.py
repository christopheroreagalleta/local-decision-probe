"""Exportador genérico de cabezas `.safetensors` a Hugging Face para cualquier modelo en `configs/models.yaml`.

Lee los cachés `.npz` ya calculados (cero GPU), entrena las cabezas óptimas por tarea
(`prompt_injections`, `sst2`, `ag_news`, `routing`, `domain_hard_ood`, `risk_binary`),
genera `config.json` + Model Card (`README.md`) + `depth_curves.png` y publica en HF.

Uso:
    python scripts/export_hf_model.py --model llama3_8b --repo-name llama31-8b-decision-heads
    python scripts/export_hf_model.py --model deepseek_moe --repo-name deepseek-v2-16b-moe-decision-heads
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv
from huggingface_hub import HfApi
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from heads import DualRidgeHead, SoftmaxLinearHead, fit_temperature, softmax
from metrics import accuracy, auroc_ood, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data"
INTERNAL_DIR = DATA_DIR / "internal"
CONFIGS_DIR = ROOT / "configs"
COMP_DIR = ROOT / "results" / "comparison"

CORE_SPECS = [
    ("routing", "routing_benchmark.jsonl", ["chat_simple", "lectura_codigo", "edicion_codigo", "debug_complejo"]),
    ("domain_hard_ood", "domain_hard_ood.jsonl", ["python_code", "spanish_dialog", "math_stats"]),
    ("risk_binary", "risk_binary.jsonl", ["safe", "needs_confirm"]),
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ridge_primal_weights(head: DualRidgeHead) -> np.ndarray:
    assert head.X_support is not None and head.alpha is not None
    return (head.X_support.T @ head.alpha).astype(np.float32)


def export_model(model_id: str, repo_name: str, hf_token: str) -> None:
    model_reg = yaml.safe_load((CONFIGS_DIR / "models.yaml").read_text(encoding="utf-8"))["models"]
    bench_reg = yaml.safe_load((CONFIGS_DIR / "benchmarks.yaml").read_text(encoding="utf-8"))["benchmarks"]
    mcfg = model_reg[model_id]
    layers = mcfg["sweep_layers"]
    num_layers = mcfg["num_layers"]
    hidden_dim = mcfg["hidden_dim"]

    summary_path = COMP_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_summary = summary["models"][model_id]

    export_dir = ROOT / f"hf_export_{model_id}"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    tasks_meta: dict[str, dict] = {}
    table_rows: list[str] = []

    # 1. Public benchmarks (prompt_injections, sst2, ag_news)
    for bid in ("prompt_injections", "sst2", "ag_news"):
        if bid not in model_summary["tasks"]:
            continue
        bcfg = bench_reg[bid]
        cache_path = ROOT / mcfg["cache_files"].get(bid, f"{mcfg['results_dir']}/{bid}_states.npz")
        if not cache_path.exists():
            continue
        tinfo = model_summary["tasks"][bid]
        metric = tinfo["metric_primary"]
        best = max(tinfo["layers"], key=lambda r: (r[metric], -r["ece_cal"]))
        best_layer = int(best["layer"])
        slot = layers.index(best_layer)

        tr_rows = load_jsonl(DATA_DIR / "benchmarks" / bid / "train.jsonl")
        te_rows = load_jsonl(DATA_DIR / "benchmarks" / bid / "test.jsonl")
        tr_y = np.array([int(r["label"]) for r in tr_rows], dtype=int)
        te_y = np.array([int(r["label"]) for r in te_rows], dtype=int)
        n_classes = max(len(bcfg.get("classes", [])), int(max(tr_y.max(), te_y.max())) + 1)
        n_tr = len(tr_y)

        states = np.load(cache_path, allow_pickle=True)["states"]
        X_tr_all = states[slot, :n_tr]
        X_te = states[slot, n_tr : n_tr + len(te_y)]

        rng = np.random.default_rng(42)
        perm = rng.permutation(n_tr)
        cut = int(0.85 * n_tr)
        fit_idx, val_idx = perm[:cut], perm[cut:]

        rg = DualRidgeHead(reg_lambda=float(bcfg.get("reg_lambda", 1.5))).fit(X_tr_all[fit_idx], tr_y[fit_idx], n_classes)
        rg_t = float(fit_temperature(rg.logits(X_tr_all[val_idx]), tr_y[val_idx]))
        rg_probs = softmax(rg.logits(X_te), temperature=rg_t)
        rg_pred = np.argmax(rg_probs, axis=1)

        sm = SoftmaxLinearHead(l2_reg=0.05, lr=float(bcfg.get("softmax_lr", 0.4)), epochs=350).fit(
            X_tr_all[fit_idx], tr_y[fit_idx], n_classes
        )
        sm_t = float(fit_temperature(sm.logits(X_tr_all[val_idx]), tr_y[val_idx]))
        sm_probs = softmax(sm.logits(X_te), temperature=sm_t)
        sm_pred = np.argmax(sm_probs, axis=1)

        assert sm.weights is not None and sm.bias is not None
        out_file = f"{bid}_l{best_layer}.safetensors"
        save_file({
            f"l{best_layer}_ridge_weights": ridge_primal_weights(rg),
            f"l{best_layer}_ridge_temperature": np.array([rg_t], dtype=np.float32),
            f"l{best_layer}_softmax_weights": sm.weights.astype(np.float32),
            f"l{best_layer}_softmax_bias": sm.bias.astype(np.float32),
            f"l{best_layer}_softmax_temperature": np.array([sm_t], dtype=np.float32),
        }, str(export_dir / out_file))

        rg_acc = float(accuracy(te_y, rg_pred))
        rg_f1 = float(macro_f1(te_y, rg_pred, n_classes))
        sm_acc = float(accuracy(te_y, sm_pred))
        sm_ece = float(expected_calibration_error(sm_probs, te_y))
        auc = round(float(auroc_ood(rg_probs[te_y == 1, 1], rg_probs[te_y == 0, 1])), 4) if n_classes == 2 else None
        last_score = tinfo["layers"][-1][metric]

        tasks_meta[bid] = {
            "dataset": bcfg["hf_dataset"],
            "classes": bcfg.get("classes", []),
            "file": out_file,
            "best_layer": best_layer,
            "depth_pct": best["depth_pct"],
            "compute_saved_pct": round(100.0 - best["depth_pct"], 1),
            "ridge_accuracy": round(rg_acc, 4),
            "ridge_macro_f1": round(rg_f1, 4),
            "ridge_auroc": auc,
            "softmax_accuracy": round(sm_acc, 4),
            "softmax_ece_cal": round(sm_ece, 4),
            "final_layer_primary": round(float(last_score), 4),
        }
        table_rows.append(
            f"| `{bid}` | público | **`L{best_layer}/{num_layers}`** (`{best['depth_pct']:.1f}%`) | "
            f"**`{best[metric]*100:.1f}%`** | `{last_score*100:.1f}%` | `{100.0-best['depth_pct']:.1f}%` | `{sm_ece:.3f}` |"
        )

    # 2. Internal 3 tasks (routing, domain_hard_ood, risk_binary)
    core_cache = ROOT / mcfg["cache_files"]["core_3"]
    if core_cache.exists():
        core_states = np.load(core_cache, allow_pickle=True)["states"]
        offset = 0
        for tname, fname, classes in CORE_SPECS:
            rows = load_jsonl(INTERNAL_DIR / fname)
            n_rows = len(rows)
            n_classes = len(classes)
            cls2id = {c: i for i, c in enumerate(classes)}
            tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
            va_idx = [i for i, r in enumerate(rows) if r["split"] == "val"]
            te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
            y_tr = np.array([cls2id[rows[i]["label"]] for i in tr_idx], dtype=int)
            y_va = np.array([cls2id[rows[i]["label"]] for i in va_idx], dtype=int)
            y_te = np.array([cls2id[rows[i]["label"]] for i in te_idx], dtype=int)

            tinfo = model_summary["tasks"][tname]
            metric = tinfo["metric_primary"]
            best = max(tinfo["layers"], key=lambda r: (r[metric], -r["ece_cal"]))
            best_layer = int(best["layer"])
            slot = layers.index(best_layer)

            X_all = core_states[slot, offset : offset + n_rows]
            offset += n_rows

            rg = DualRidgeHead(reg_lambda=1.0).fit(X_all[tr_idx], y_tr, n_classes)
            rg_t = float(fit_temperature(rg.logits(X_all[va_idx]), y_va))
            sm = SoftmaxLinearHead(l2_reg=0.05, lr=0.5, epochs=350).fit(X_all[tr_idx], y_tr, n_classes)
            sm_t = float(fit_temperature(sm.logits(X_all[va_idx]), y_va))
            sm_probs = softmax(sm.logits(X_all[te_idx]), temperature=sm_t)
            sm_ece = float(expected_calibration_error(sm_probs, y_te))

            assert sm.weights is not None and sm.bias is not None
            out_file = f"{tname}_l{best_layer}.safetensors"
            save_file({
                f"l{best_layer}_ridge_weights": ridge_primal_weights(rg),
                f"l{best_layer}_ridge_temperature": np.array([rg_t], dtype=np.float32),
                f"l{best_layer}_softmax_weights": sm.weights.astype(np.float32),
                f"l{best_layer}_softmax_bias": sm.bias.astype(np.float32),
                f"l{best_layer}_softmax_temperature": np.array([sm_t], dtype=np.float32),
            }, str(export_dir / out_file))

            last_score = tinfo["layers"][-1][metric]
            tasks_meta[tname] = {
                "classes": classes,
                "file": out_file,
                "best_layer": best_layer,
                "depth_pct": best["depth_pct"],
                "compute_saved_pct": round(100.0 - best["depth_pct"], 1),
                "primary_metric": metric,
                "primary_score": round(float(best[metric]), 4),
                "softmax_ece_cal": round(sm_ece, 4),
                "final_layer_primary": round(float(last_score), 4),
            }
            table_rows.append(
                f"| `{tname}` | interno | **`L{best_layer}/{num_layers}`** (`{best['depth_pct']:.1f}%`) | "
                f"**`{best[metric]*100:.1f}%`** | `{last_score*100:.1f}%` | `{100.0-best['depth_pct']:.1f}%` | `{sm_ece:.3f}` |"
            )

    shutil.copy2(COMP_DIR / "depth_curves.png", export_dir / "depth_curves.png")

    cfg = {
        "display_name": mcfg["display_name"],
        "architecture": mcfg["architecture"],
        "family": mcfg["family"],
        "ollama_source": f"{mcfg['ollama_repo']}:{mcfg['ollama_tag']}",
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "tasks": tasks_meta,
        "code_repo": "https://github.com/christopheroreagalleta/local-decision-probe",
        "leaderboard": "https://github.com/christopheroreagalleta/local-decision-probe/blob/main/results/comparison/LEADERBOARD.md",
    }
    (export_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    card = f"""---
license: apache-2.0
language:
- en
- es
tags:
- linear-probe
- mechanistic-interpretability
- early-exit
- safetensors
- efficient-inference
- {mcfg['family']}
---

# {mcfg['display_name']} — Early Decision Heads (`.safetensors`)

Calibrated linear decision heads trained on the optimal intermediate layer (`L*`) of **{mcfg['display_name']}** ({mcfg['architecture']}, `hidden_dim={hidden_dim}`).

> **Note:** Contains only the lightweight trained linear heads (`.safetensors`) and Temperature Scaling parameters — **not** the base model weights.

![Cross-architecture benchmark curves](depth_curves.png)

## Results Across All 6 Tasks

| Task | Kind | Best Layer (Depth) | Peak | Final Layer (`L{num_layers}`) | Compute Saved | ECE (cal) |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

## Family Comparison

Part of the 4-architecture study in [`christopheroreagalleta/local-decision-probe`](https://github.com/christopheroreagalleta/local-decision-probe):
- **Qwen 3.5 9B (`L20`/`L16`):** [`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)
- **Gemma 4 E4B (`L24`):** [`GalletaFeliz/gemma4-e4b-decision-heads-l24`](https://huggingface.co/GalletaFeliz/gemma4-e4b-decision-heads-l24)
- **Llama 3.1 8B:** [`GalletaFeliz/llama31-8b-decision-heads`](https://huggingface.co/GalletaFeliz/llama31-8b-decision-heads)
- **DeepSeek V2 16B MoE:** [`GalletaFeliz/deepseek-v2-16b-moe-decision-heads`](https://huggingface.co/GalletaFeliz/deepseek-v2-16b-moe-decision-heads)
"""
    (export_dir / "README.md").write_text(card, encoding="utf-8")

    api = HfApi(token=hf_token)
    me = api.whoami()
    repo_id = f"{me['name']}/{repo_name}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {mcfg['display_name']} optimal early-decision heads across 6 benchmarks",
    )
    print(f"PUBLISHED: https://huggingface.co/{repo_id} ({len(tasks_meta)} tasks)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--repo-name", required=True)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("Falta HF_TOKEN en .env")
    export_model(args.model, args.repo_name, hf_token)


if __name__ == "__main__":
    main()

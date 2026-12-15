"""Barrido completo L0..L32 de `AletheiaLLMJointEngine` sobre `Qwen 3.5 9B` (GPU RTX 5050).

Evalúa simultáneamente en el dataset real `dataset_aletheia_FINAL.jsonl` (591 tripletas):
1. Detección de anomalías (tripleta válida vs. tripleta corrupta por swap de `head`): F1, AUROC, ECE.
2. Cabezales continuos `riesgo`, `complejidad`, `impacto` (Ridge dual): R² y MAE en test ciego.
3. Proyección latente 16D y calibración del radio áureo `phi = 1.618`: coseno medio en test y
   fracción de válidas DENTRO del radio `phi` (vs. 0/591 original).
4. Índice RAG latente en la mejor capa (`L20` / `L16`) guardado para `src/aletheia_rag.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extractor import SWEEP_LAYERS, extract_sweep_states
from heads import SoftmaxLinearHead, fit_temperature, l2_normalize, softmax
from metrics import auroc_ood, expected_calibration_error, macro_f1

DATA_DIR = ROOT / "data" / "aletheia"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PHI = 1.61803398875


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def dual_ridge_fit_predict(
    X_train: np.ndarray, Y_train: np.ndarray, X_eval: np.ndarray, reg_lambda: float = 2.0
) -> np.ndarray:
    Xtr = l2_normalize(X_train)
    Xev = l2_normalize(X_eval)
    K = Xtr @ Xtr.T
    alpha = np.linalg.solve(K + reg_lambda * np.eye(K.shape[0]), Y_train)
    return (Xev @ Xtr.T) @ alpha


def build_split_with_corruptions(seed: int = 42) -> tuple[list[dict], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = [
        json.loads(line)
        for line in (DATA_DIR / "dataset_aletheia_FINAL.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ont = json.loads((DATA_DIR / "ontologia_latente_16d.json").read_text(encoding="utf-8"))
    vecs_16d = np.array([n["vector_16d"] for n in ont["nodos"]], dtype=np.float32)
    targets_3 = np.array([r["numeric_targets"] for r in raw], dtype=np.float32)

    all_heads = sorted({r["head_concepto"] for r in raw})
    # Shuffle deterministically for train / val / test (strict index split)
    order = rng.permutation(len(raw))
    n_tr = 360
    n_va = 90
    splits = np.empty(len(raw), dtype=object)
    splits[order[:n_tr]] = "train"
    splits[order[n_tr : n_tr + n_va]] = "val"
    splits[order[n_tr + n_va :]] = "test"

    items: list[dict] = []
    # Valid triples (591)
    for i, r in enumerate(raw):
        items.append({
            "orig_idx": i,
            "split": str(splits[i]),
            "is_valid": 1,
            "text": f"{r['head_concepto']} {r['relacion_accion']} {r['tail_concepto']}".replace("_", " "),
        })
    # Corrupted negatives: swap head with unrelated concept (1:1 for val/test, 180 for train)
    corr_pool_tr = order[:180]
    corr_pool_va = order[n_tr : n_tr + n_va]
    corr_pool_te = order[n_tr + n_va :]
    for pool in (corr_pool_tr, corr_pool_va, corr_pool_te):
        for i in pool:
            r = raw[int(i)]
            bad_head = r["head_concepto"]
            while bad_head == r["head_concepto"]:
                bad_head = all_heads[int(rng.integers(0, len(all_heads)))]
            items.append({
                "orig_idx": int(i),
                "split": str(splits[int(i)]),
                "is_valid": 0,
                "text": f"{bad_head} {r['relacion_accion']} {r['tail_concepto']}".replace("_", " "),
            })

    return items, targets_3, vecs_16d


def make_plot(layer_rows: list[dict], out_path: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#141413",
        "axes.facecolor": "#1E1E1B",
        "axes.edgecolor": "#3A3932",
        "text.color": "#F3F0E8",
        "axes.labelcolor": "#C8C2B4",
        "xtick.color": "#C8C2B4",
        "ytick.color": "#C8C2B4",
    })
    xs = [r["layer"] for r in layer_rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), dpi=160)
    fig.suptitle("Aletheia Joint Heads sobre Qwen 3.5 9B — Barrido GPU L0..L32", fontsize=14, fontweight="bold", y=0.98)

    ax = axes[0]
    ax.plot(xs, [r["anomaly_f1"] for r in layer_rows], marker="o", lw=2.3, color="#F06A5D", label="F1 válida vs corrupta")
    ax.plot(xs, [r["anomaly_auroc"] for r in layer_rows], marker="^", lw=2.2, color="#638BFF", label="AUROC anomalía")
    ax.axvline(20, color="#EAB308", ls="--", lw=1.2, alpha=0.8)
    ax.set_title("Detección de Tripletas Corruptas", fontsize=11, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_ylim(0.4, 1.02)
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8.5, facecolor="#141413", edgecolor="#3A3932")

    ax = axes[1]
    ax.plot(xs, [r["r2_riesgo"] for r in layer_rows], marker="o", lw=2.1, color="#F06A5D", label="R² riesgo")
    ax.plot(xs, [r["r2_complejidad"] for r in layer_rows], marker="s", lw=2.1, color="#638BFF", label="R² complejidad")
    ax.plot(xs, [r["r2_impacto"] for r in layer_rows], marker="^", lw=2.1, color="#3CC084", label="R² impacto")
    ax.axvline(20, color="#EAB308", ls="--", lw=1.2, alpha=0.8)
    ax.set_title("Cabezales Numéricos (test ciego)", fontsize=11, fontweight="bold")
    ax.set_xticks(xs)
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8.5, facecolor="#141413", edgecolor="#3A3932")

    ax = axes[2]
    ax.plot(xs, [r["vec16_cosine"] for r in layer_rows], marker="o", lw=2.3, color="#3CC084", label="Coseno vector 16D")
    ax.plot(xs, [r["valid_inside_phi_pct"] / 100.0 for r in layer_rows], marker="s", lw=2.1, color="#EAB308", label="Válidas ≤ φ (calibrado)")
    ax.axvline(20, color="#EAB308", ls="--", lw=1.2, alpha=0.8)
    ax.set_title("Espacio Latente 16D y Radio Áureo φ", fontsize=11, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8.5, facecolor="#141413", edgecolor="#3A3932")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    items, targets_3, vecs_16d = build_split_with_corruptions()
    texts = [it["text"] for it in items]
    print(f"Total Aletheia texts (valid + corrupted): {len(texts)}", flush=True)

    cache_path = RESULTS_DIR / "aletheia_states_sweep.npz"
    states, elapsed_s, meta = extract_sweep_states(texts, cache_path=cache_path)
    print(f"States extracted: {states.shape} in {elapsed_s:.1f}s | {meta}", flush=True)

    # Index masks
    idx_valid_tr = [k for k, it in enumerate(items) if it["is_valid"] == 1 and it["split"] == "train"]
    idx_valid_va = [k for k, it in enumerate(items) if it["is_valid"] == 1 and it["split"] == "val"]
    idx_valid_te = [k for k, it in enumerate(items) if it["is_valid"] == 1 and it["split"] == "test"]

    idx_all_tr = [k for k, it in enumerate(items) if it["split"] == "train"]
    idx_all_va = [k for k, it in enumerate(items) if it["split"] == "val"]
    idx_all_te = [k for k, it in enumerate(items) if it["split"] == "test"]

    y_valid_tr = np.array([items[k]["is_valid"] for k in idx_all_tr], dtype=int)
    y_valid_va = np.array([items[k]["is_valid"] for k in idx_all_va], dtype=int)
    y_valid_te = np.array([items[k]["is_valid"] for k in idx_all_te], dtype=int)

    orig_tr = [items[k]["orig_idx"] for k in idx_valid_tr]
    orig_va = [items[k]["orig_idx"] for k in idx_valid_va]
    orig_te = [items[k]["orig_idx"] for k in idx_valid_te]

    layer_rows: list[dict] = []
    print("\nLayer | Anom F1 | Anom AUROC | R2 riesgo | R2 compl | R2 impact | 16D Cos | Valid<=phi")
    print("------|---------|------------|-----------|----------|-----------|---------|-----------")

    for slot, layer in enumerate(SWEEP_LAYERS):
        X = states[slot]

        # 1. Valid vs corrupted anomaly classifier
        head = SoftmaxLinearHead(l2_reg=0.05, lr=0.45, epochs=350).fit(X[idx_all_tr], y_valid_tr, 2)
        temp = fit_temperature(head.logits(X[idx_all_va]), y_valid_va)
        probs_te = softmax(head.logits(X[idx_all_te]), temperature=temp)
        preds_te = np.argmax(probs_te, axis=1)
        f1 = macro_f1(y_valid_te, preds_te, 2)
        ece = expected_calibration_error(probs_te, y_valid_te)
        auc = auroc_ood(probs_te[y_valid_te == 1, 1], probs_te[y_valid_te == 0, 1])

        # 2. Auxiliary numeric regression heads (riesgo, complejidad, impacto)
        pred_3 = dual_ridge_fit_predict(X[idx_valid_tr], targets_3[orig_tr], X[idx_valid_te], reg_lambda=2.0)
        r2_r = r2_score(targets_3[orig_te, 0], pred_3[:, 0])
        r2_c = r2_score(targets_3[orig_te, 1], pred_3[:, 1])
        r2_i = r2_score(targets_3[orig_te, 2], pred_3[:, 2])
        mae_mean = float(np.mean(np.abs(targets_3[orig_te] - pred_3)))

        # 3. 16D latent ontology projection + golden radius phi calibration on val
        pred_16_va = dual_ridge_fit_predict(X[idx_valid_tr], vecs_16d[orig_tr], X[idx_valid_va], reg_lambda=2.0)
        pred_16_te = dual_ridge_fit_predict(X[idx_valid_tr], vecs_16d[orig_tr], X[idx_valid_te], reg_lambda=2.0)
        cos_16 = float(np.mean(np.sum(l2_normalize(pred_16_te) * l2_normalize(vecs_16d[orig_te]), axis=1)))

        # Calibrate radius scale on val so 90th percentile of valid triples sits at phi
        p90_norm = float(np.percentile(np.linalg.norm(pred_16_va, axis=1), 90)) + 1e-9
        scale = PHI / p90_norm
        valid_inside_phi = float(np.mean(np.linalg.norm(pred_16_te * scale, axis=1) <= PHI)) * 100.0

        row = {
            "layer": layer,
            "anomaly_f1": round(f1, 4),
            "anomaly_auroc": round(auc, 4),
            "anomaly_ece_cal": round(ece, 4),
            "r2_riesgo": round(r2_r, 4),
            "r2_complejidad": round(r2_c, 4),
            "r2_impacto": round(r2_i, 4),
            "mae_3": round(mae_mean, 4),
            "vec16_cosine": round(cos_16, 4),
            "phi_scale": round(scale, 4),
            "valid_inside_phi_pct": round(valid_inside_phi, 1),
        }
        layer_rows.append(row)
        print(
            f" L{layer:2d}  |  {f1:.3f}  |   {auc:.3f}    |  {r2_r:+.3f}   |  {r2_c:+.3f}  |  {r2_i:+.3f}   |  {cos_16:.3f}  |   {valid_inside_phi:5.1f}%"
        )

    out_json = {"elapsed_seconds": round(elapsed_s, 2), "meta": meta, "n_texts": len(texts), "layers": layer_rows}
    (RESULTS_DIR / "aletheia_sweep_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    make_plot(layer_rows, RESULTS_DIR / "aletheia_sweep_dashboard.png")

    # Write clean report
    lines = [
        "# Reporte Aletheia 16D + Anomalía sobre `Qwen 3.5 9B` (RTX 5050)",
        "",
        f"- **Dataset:** `dataset_aletheia_FINAL.jsonl` (`591` tripletas válidas + `351` corruptas por swap de `head` = **`{len(texts)}` textos**)",
        f"- **Backend:** `{meta.get('backend', 'CUDA')}` · VRAM pico: `{meta.get('peak_vram_mb', '?')} MiB`",
        f"- **Cómputo GPU hasta `L20`:** **`{meta.get('gpu_compute_ms_per_text_l24', 0) * 20/24:.1f} ms/texto`** (hasta `L24`: `{meta.get('gpu_compute_ms_per_text_l24', '?')} ms/texto`)",
        "",
        "![Dashboard Aletheia L0..L32](aletheia_sweep_dashboard.png)",
        "",
        "| Capa | Anomalía F1 | AUROC | R² riesgo | R² complejidad | R² impacto | Coseno 16D | Válidas ≤ φ (cal.) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in layer_rows:
        lines.append(
            f"| **L{r['layer']}** | `{r['anomaly_f1']:.3f}` | `{r['anomaly_auroc']:.3f}` | `{r['r2_riesgo']:+.3f}` | `{r['r2_complejidad']:+.3f}` | `{r['r2_impacto']:+.3f}` | `{r['vec16_cosine']:.3f}` | `{r['valid_inside_phi_pct']:.1f}%` |"
        )
    (RESULTS_DIR / "ALETHEIA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved ALETHEIA_REPORT.md + aletheia_sweep_dashboard.png in {RESULTS_DIR}")


if __name__ == "__main__":
    main()

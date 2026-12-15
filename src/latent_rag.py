"""RAG latente en PyTorch/NumPy sobre las representaciones `L20` (con portero de anomalía `L16`).

Construye un índice vectorial directamente desde `results/aletheia_states_sweep.npz` +
`data/aletheia/dataset_aletheia_FINAL.jsonl` sin necesidad de un modelo de embeddings aparte
ni generación de tokens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extractors.qwen35 import SWEEP_LAYERS
from heads import SoftmaxLinearHead, fit_temperature, l2_normalize, softmax


class AletheiaLatentRAG:
    def __init__(self, layer_index: int = 20, ood_layer: int = 16) -> None:
        self.layer_index = layer_index
        self.ood_layer = ood_layer
        self.index_vectors: np.ndarray | None = None
        self.nodes: list[dict] = []
        self.anomaly_head: SoftmaxLinearHead | None = None
        self.anomaly_temp: float = 1.0

    def build_from_cache(
        self,
        cache_path: Path,
        dataset_path: Path,
    ) -> AletheiaLatentRAG:
        raw = [
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cached = np.load(cache_path, allow_pickle=True)
        states = cached["states"]  # (9, 1002, 4096) — first 591 are the valid triples in order
        n_valid = len(raw)

        slot_rag = SWEEP_LAYERS.index(self.layer_index)
        slot_ood = SWEEP_LAYERS.index(self.ood_layer)

        self.index_vectors = l2_normalize(states[slot_rag, :n_valid]).astype(np.float32)
        self.nodes = raw

        # Fit lightweight binary anomaly gate (valid vs corrupted) on L16
        X_all_ood = states[slot_ood]
        n_total = X_all_ood.shape[0]
        y_all = np.zeros(n_total, dtype=int)
        y_all[:n_valid] = 1
        # Use 80% for fit, 20% for temperature calibration
        rng = np.random.default_rng(42)
        perm = rng.permutation(n_total)
        cut = int(0.8 * n_total)
        tr_idx, va_idx = perm[:cut], perm[cut:]

        self.anomaly_head = SoftmaxLinearHead(l2_reg=0.05, lr=0.45, epochs=300).fit(
            X_all_ood[tr_idx], y_all[tr_idx], 2
        )
        self.anomaly_temp = fit_temperature(self.anomaly_head.logits(X_all_ood[va_idx]), y_all[va_idx])
        return self

    def query(self, vec_l20: np.ndarray, vec_l16: np.ndarray | None = None, top_k: int = 5) -> dict:
        assert self.index_vectors is not None
        q = l2_normalize(vec_l20.reshape(1, -1))[0]
        sims = self.index_vectors @ q
        top_idx = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in top_idx:
            node = self.nodes[int(idx)]
            results.append({
                "score": round(float(sims[int(idx)]), 4),
                "triple": f"{node['head_concepto']} {node['relacion_accion']} {node['tail_concepto']}",
                "metricas": node["numeric_targets"],  # [riesgo, complejidad, impacto]
            })

        valid_prob = None
        if vec_l16 is not None and self.anomaly_head is not None:
            logits = self.anomaly_head.logits(vec_l16.reshape(1, -1))
            valid_prob = round(float(softmax(logits, temperature=self.anomaly_temp)[0, 1]), 4)

        return {
            "layer_rag": self.layer_index,
            "layer_ood": self.ood_layer,
            "p_valid_l16": valid_prob,
            "top_k": results,
        }


def main() -> None:
    cache_path = ROOT / "results" / "aletheia_states_sweep.npz"
    dataset_path = ROOT / "data" / "aletheia" / "dataset_aletheia_FINAL.jsonl"
    if not cache_path.exists():
        raise FileNotFoundError("Corre primero experiments/run_aletheia_sweep.py")

    rag = AletheiaLatentRAG(layer_index=20, ood_layer=16).build_from_cache(cache_path, dataset_path)
    cached = np.load(cache_path, allow_pickle=True)
    states = cached["states"]
    slot_20 = SWEEP_LAYERS.index(20)
    slot_16 = SWEEP_LAYERS.index(16)

    # Sanity demo: query with a real triple (idx 0) and a corrupted triple (last item)
    print("=== Demo 1: Consulta Válida (idx 0) ===")
    out_ok = rag.query(states[slot_20, 0], states[slot_16, 0], top_k=5)
    print(json.dumps(out_ok, ensure_ascii=False, indent=2))

    print("\n=== Demo 2: Consulta Corrupta (último item) ===")
    out_bad = rag.query(states[slot_20, -1], states[slot_16, -1], top_k=3)
    print(json.dumps(out_bad, ensure_ascii=False, indent=2))

    # Measure Leave-One-Out Top-5 Concept Overlap (same head_concepto) across all 591 triples
    index_norm = rag.index_vectors
    sim_mat = index_norm @ index_norm.T
    np.fill_diagonal(sim_mat, -2.0)
    hits_top5 = 0
    for i, node in enumerate(rag.nodes):
        head_i = node["head_concepto"]
        top5 = np.argpartition(sim_mat[i], -5)[-5:]
        if any(rag.nodes[int(j)]["head_concepto"] == head_i for j in top5):
            hits_top5 += 1
    recall_at_5 = hits_top5 / len(rag.nodes)
    print(f"\nLOO Concept Recall@5 (L20 latent RAG, 591 triples): {recall_at_5*100:.1f}% ({hits_top5}/{len(rag.nodes)})")


if __name__ == "__main__":
    main()

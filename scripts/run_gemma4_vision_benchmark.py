"""Phase 2 multimodal probe: Gemma 4 E4B vision encoder (`gemma4v`, 16 layers + proj).

Tests whether the same intermediate-layer decision phenomenon seen in text LLMs
also appears inside Gemma 4's unquantized BF16/F32 vision tower (224x224 -> 196 patches).

Four balanced synthetic visual tasks (`seed=42`, `240 train / 80 val / 80 test` each):
  - shapes_4:       circle vs square vs triangle vs cross (4 classes)
  - orientation_hv: horizontal vs vertical stripes (2 classes)
  - quadrant_4:     bright target quadrant amidst distractors (4 classes)
  - count_bin:      few (2-3) vs many (8-10) colored blobs (2 classes)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from extractors.gemma4_vision import extract_gemma4_vision_sweep  # noqa: E402
from heads import DualRidgeHead, SoftmaxLinearHead, softmax  # noqa: E402

IMG_SIZE = 224
SWEEP_LAYERS = [0, 2, 4, 6, 8, 10, 12, 14, 16]


def _rand_color(rng: np.random.Generator, min_v: float = 0.5, max_v: float = 1.0) -> np.ndarray:
    c = rng.uniform(min_v, max_v, size=3).astype(np.float32)
    return c


def _make_shapes_4(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    imgs = np.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    ys = np.empty(n, dtype=np.int64)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    for i in range(n):
        cls = i % 4
        ys[i] = cls
        bg = rng.uniform(0.05, 0.22, size=(3, 1, 1)).astype(np.float32)
        img = np.broadcast_to(bg, (3, IMG_SIZE, IMG_SIZE)).copy()
        img += rng.normal(0.0, 0.04, size=img.shape).astype(np.float32)
        cx = rng.uniform(62, 162)
        cy = rng.uniform(62, 162)
        r = rng.uniform(26, 48)
        fg = _rand_color(rng)[:, None, None]

        if cls == 0:  # circle
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        elif cls == 1:  # square
            mask = (np.abs(xx - cx) <= r * 0.85) & (np.abs(yy - cy) <= r * 0.85)
        elif cls == 2:  # triangle pointing up
            dy = (yy - (cy - r)) / (2 * r + 1e-6)
            mask = (dy >= 0.0) & (dy <= 1.0) & (np.abs(xx - cx) <= dy * r)
        else:  # cross / plus
            t = r * 0.30
            mask = ((np.abs(xx - cx) <= t) & (np.abs(yy - cy) <= r)) | (
                (np.abs(yy - cy) <= t) & (np.abs(xx - cx) <= r)
            )
        img[:, mask] = fg[:, 0, 0][:, None]
        imgs[i] = np.clip(img, 0.0, 1.0)
    return imgs, ys


def _make_orientation_hv(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    imgs = np.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    ys = np.empty(n, dtype=np.int64)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    for i in range(n):
        cls = i % 2
        ys[i] = cls
        bg = rng.uniform(0.05, 0.25, size=(3, 1, 1)).astype(np.float32)
        fg = _rand_color(rng, 0.65, 1.0)[:, None, None]
        freq = rng.uniform(0.10, 0.28)
        phase = rng.uniform(0.0, 2 * np.pi)
        coord = yy if cls == 0 else xx
        stripe = (np.sin(coord * freq + phase) > 0.0).astype(np.float32)[None, :, :]
        img = bg + (fg - bg) * stripe + rng.normal(0.0, 0.06, size=(3, IMG_SIZE, IMG_SIZE)).astype(np.float32)
        imgs[i] = np.clip(img, 0.0, 1.0)
    return imgs, ys


def _make_quadrant_4(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    imgs = np.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    ys = np.empty(n, dtype=np.int64)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    centers = [(56, 56), (168, 56), (56, 168), (168, 168)]
    for i in range(n):
        cls = i % 4
        ys[i] = cls
        bg = rng.uniform(0.05, 0.18, size=(3, 1, 1)).astype(np.float32)
        img = np.broadcast_to(bg, (3, IMG_SIZE, IMG_SIZE)).copy()
        img += rng.normal(0.0, 0.04, size=img.shape).astype(np.float32)
        for q, (qx, qy) in enumerate(centers):
            cx = qx + rng.uniform(-18, 18)
            cy = qy + rng.uniform(-18, 18)
            r = rng.uniform(16, 26)
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
            if q == cls:
                col = np.array([1.0, 0.92, 0.25], dtype=np.float32) + rng.normal(0.0, 0.06, 3).astype(np.float32)
            else:
                col = rng.uniform(0.22, 0.36, size=3).astype(np.float32)
            img[:, mask] = np.clip(col, 0.0, 1.0)[:, None]
        imgs[i] = np.clip(img, 0.0, 1.0)
    return imgs, ys


def _make_count_bin(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    imgs = np.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    ys = np.empty(n, dtype=np.int64)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    for i in range(n):
        cls = i % 2
        ys[i] = cls
        count = int(rng.integers(2, 4)) if cls == 0 else int(rng.integers(8, 11))
        bg = rng.uniform(0.05, 0.18, size=(3, 1, 1)).astype(np.float32)
        img = np.broadcast_to(bg, (3, IMG_SIZE, IMG_SIZE)).copy()
        img += rng.normal(0.0, 0.04, size=img.shape).astype(np.float32)
        for _ in range(count):
            cx = rng.uniform(22, 202)
            cy = rng.uniform(22, 202)
            r = rng.uniform(10, 17)
            col = _rand_color(rng, 0.55, 1.0)
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
            img[:, mask] = col[:, None]
        imgs[i] = np.clip(img, 0.0, 1.0)
    return imgs, ys


def _split_indices(y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(0.6 * n)
        n_va = int(0.2 * n)
        tr.append(idx[:n_tr])
        va.append(idx[n_tr : n_tr + n_va])
        te.append(idx[n_tr + n_va :])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "results" / "gemma4_vision"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = {
        "shapes_4": (_make_shapes_4, 4),
        "orientation_hv": (_make_orientation_hv, 2),
        "quadrant_4": (_make_quadrant_4, 4),
        "count_bin": (_make_count_bin, 2),
    }

    rng = np.random.default_rng(42)
    results: dict = {
        "model": "Gemma 4 E4B Vision (gemma4v, BF16/F32, 16L, 768-D -> proj 2560-D)",
        "sweep_layers": SWEEP_LAYERS,
        "n_per_task": 400,
        "split": "240 train / 80 val / 80 test (stratified, seed=42)",
        "tasks": {},
    }

    keys_order: list[int | str] = list(SWEEP_LAYERS) + ["proj"]

    for task_name, (gen_fn, n_classes) in tasks.items():
        print(f"\n=== Vision task: {task_name} ({n_classes} classes, 400 imgs) ===")
        imgs, ys = gen_fn(400, rng)
        tr, va, te = _split_indices(ys, seed=42)
        feats = extract_gemma4_vision_sweep(imgs, sweep_layers=SWEEP_LAYERS, batch_size=32, include_projected=True)

        task_res: dict[str, dict[str, float]] = {}
        for k in keys_order:
            X = feats[k]
            assert np.isfinite(X).all(), f"Non-finite features in {task_name} layer {k}"
            sm = SoftmaxLinearHead(l2_reg=0.02, lr=0.5, epochs=350).fit(X[tr], ys[tr], n_classes)
            sm_acc = float((sm.logits(X[te]).argmax(axis=1) == ys[te]).mean())
            rd = DualRidgeHead(reg_lambda=0.5).fit(X[tr], ys[tr], n_classes)
            rd_acc = float((rd.logits(X[te]).argmax(axis=1) == ys[te]).mean())
            l2_norm = float(np.linalg.norm(X[te], axis=1).mean())
            label = "proj" if k == "proj" else f"L{k}"
            task_res[label] = {
                "softmax_acc": round(sm_acc, 4),
                "ridge_acc": round(rd_acc, 4),
                "mean_l2_norm": round(l2_norm, 3),
            }
            print(f"  {label:>4s}: Softmax={sm_acc*100:5.1f}%  Ridge={rd_acc*100:5.1f}%  ||x||={l2_norm:6.2f}")

        results["tasks"][task_name] = task_res

    # Compute averages per layer across all 4 vision tasks
    avg = {}
    for k in keys_order:
        label = "proj" if k == "proj" else f"L{k}"
        avg[label] = {
            "softmax_acc": round(float(np.mean([results["tasks"][t][label]["softmax_acc"] for t in tasks])), 4),
            "ridge_acc": round(float(np.mean([results["tasks"][t][label]["ridge_acc"] for t in tasks])), 4),
        }
    results["average"] = avg

    json_path = out_dir / "vision_benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot depth curves
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    xs = list(range(len(SWEEP_LAYERS)))
    x_labels = [f"L{l}" for l in SWEEP_LAYERS]
    palette = {"shapes_4": "#38bdf8", "orientation_hv": "#34d399", "quadrant_4": "#a78bfa", "count_bin": "#f97316"}
    for task_name, color in palette.items():
        ys_plot = [results["tasks"][task_name][f"L{l}"]["ridge_acc"] * 100 for l in SWEEP_LAYERS]
        ax.plot(xs, ys_plot, marker="o", linewidth=2.4, color=color, label=task_name)
    avg_plot = [avg[f"L{l}"]["ridge_acc"] * 100 for l in SWEEP_LAYERS]
    ax.plot(xs, avg_plot, marker="s", linewidth=2.8, linestyle="--", color="#111827", label="Average (4 tasks)")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Test Accuracy (%) — Ridge Probe")
    ax.set_xlabel("Gemma 4 E4B Vision Layer (0 = patch + 2D pos embd, 16 = final)")
    ax.set_title("Gemma 4 E4B Vision Tower (gemma4v): Decision Accuracy by Depth")
    ax.set_ylim(20, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "vision_depth_curves.png")
    plt.close(fig)

    print(f"\n=== AVERAGE (4 vision tasks, Ridge) ===")
    for k in keys_order:
        label = "proj" if k == "proj" else f"L{k}"
        print(f"  {label:>4s}: {avg[label]['ridge_acc']*100:5.1f}%  (Softmax {avg[label]['softmax_acc']*100:5.1f}%)")
    print(f"\nSaved: {json_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

"""Real-photo multimodal benchmark: Gemma 4 E4B Vision (`gemma4v`) on `uoft-cs/cifar10`.

Fetches stratified splits directly from Hugging Face's `datasets-server` REST API
(zero `pyarrow` / zero `scikit-learn`), runs all vision layers `L0..L16 + proj (2560-D)`
on CUDA, and evaluates linear probes (`Ridge` & `Softmax`) on blind test images.
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from extractors.gemma4_vision import extract_gemma4_vision_sweep  # noqa: E402
from heads import DualRidgeHead, SoftmaxLinearHead  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SWEEP_LAYERS = [0, 2, 4, 6, 8, 10, 12, 14, 16]
IMG_SIZE = 224


def _fetch_rows(split: str, offset: int, length: int) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=uoft-cs/cifar10&config=plain_text&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))["rows"]


def _collect_stratified(split: str, per_class: int) -> list[tuple[str, int]]:
    buckets: dict[int, list[str]] = {c: [] for c in range(10)}
    offset = 0
    while any(len(buckets[c]) < per_class for c in range(10)) and offset < 5000:
        rows = _fetch_rows(split, offset, 100)
        if not rows:
            break
        for item in rows:
            row = item["row"]
            lbl = int(row["label"])
            if len(buckets[lbl]) < per_class:
                buckets[lbl].append(row["img"]["src"])
        offset += 100
    pairs: list[tuple[str, int]] = []
    for c in range(10):
        for src in buckets[c][:per_class]:
            pairs.append((src, c))
    return pairs


def _download_one(pair: tuple[str, int]) -> tuple[np.ndarray, int]:
    url, lbl = pair
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read()
    im = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1)), lbl


def _load_split(split: str, per_class: int) -> tuple[np.ndarray, np.ndarray]:
    print(f"Fetching stratified {split} ({per_class}/class = {per_class * 10} images)...")
    pairs = _collect_stratified(split, per_class)
    with ThreadPoolExecutor(max_workers=12) as pool:
        items = list(pool.map(_download_one, pairs))
    xs = np.stack([x for x, _ in items], axis=0)
    ys = np.array([y for _, y in items], dtype=np.int64)
    return xs, ys


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "results" / "gemma4_vision"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train_img, y_train = _load_split("train", per_class=50)
    X_test_img, y_test = _load_split("test", per_class=20)
    all_imgs = np.concatenate([X_train_img, X_test_img], axis=0)
    n_tr = len(y_train)
    print(f"Downloaded {len(all_imgs)} real CIFAR-10 images in {time.time() - t0:.1f}s. Running gemma4v on CUDA...")

    t1 = time.time()
    feats = extract_gemma4_vision_sweep(all_imgs, sweep_layers=SWEEP_LAYERS, batch_size=32, include_projected=True)
    print(f"Extraction finished in {time.time() - t1:.1f}s")

    keys_order: list[int | str] = list(SWEEP_LAYERS) + ["proj"]
    layer_results: dict[str, dict[str, float]] = {}

    print("\n=== CIFAR-10 (10 classes, chance=10.0%) — Gemma 4 E4B Vision ONLY ===")
    for k in keys_order:
        X = feats[k]
        assert np.isfinite(X).all(), f"Non-finite features in layer {k}"
        X_tr, X_te = X[:n_tr], X[n_tr:]
        sm = SoftmaxLinearHead(l2_reg=0.02, lr=0.5, epochs=400).fit(X_tr, y_train, 10)
        sm_acc = float((sm.logits(X_te).argmax(axis=1) == y_test).mean())
        rd = DualRidgeHead(reg_lambda=0.5).fit(X_tr, y_train, 10)
        rd_acc = float((rd.logits(X_te).argmax(axis=1) == y_test).mean())
        l2_norm = float(np.linalg.norm(X_te, axis=1).mean())
        label = "proj" if k == "proj" else f"L{k}"
        layer_results[label] = {
            "softmax_acc": round(sm_acc, 4),
            "ridge_acc": round(rd_acc, 4),
            "mean_l2_norm": round(l2_norm, 3),
        }
        print(f"  {label:>4s}: Ridge={rd_acc*100:5.1f}%  Softmax={sm_acc*100:5.1f}%  ||x||={l2_norm:7.2f}")

    best_lbl = max([f"L{l}" for l in SWEEP_LAYERS], key=lambda k: layer_results[k]["ridge_acc"])
    results = {
        "dataset": "uoft-cs/cifar10 (real photos, 10 classes, chance=10%)",
        "model": "Gemma 4 E4B Vision ONLY (gemma4v, BF16/F32, 16L -> proj 2560-D, NO text LLM)",
        "split": f"{n_tr} train (50/class) / {len(y_test)} test (20/class)",
        "classes": CLASSES,
        "layers": layer_results,
        "best_encoder_layer": best_lbl,
        "best_encoder_ridge_acc": layer_results[best_lbl]["ridge_acc"],
        "final_l16_ridge_acc": layer_results["L16"]["ridge_acc"],
        "proj_ridge_acc": layer_results["proj"]["ridge_acc"],
    }

    json_path = out_dir / "cifar10_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    labels_x = [f"L{l}" for l in SWEEP_LAYERS] + ["proj"]
    xs = list(range(len(labels_x)))
    ys_rd = [layer_results[lbl]["ridge_acc"] * 100 for lbl in labels_x]
    ys_sm = [layer_results[lbl]["softmax_acc"] * 100 for lbl in labels_x]

    ax.plot(xs, ys_rd, marker="o", linewidth=2.8, color="#38bdf8", label="Ridge Probe (test)")
    ax.plot(xs, ys_sm, marker="s", linewidth=2.2, linestyle="--", color="#a78bfa", label="Softmax Probe (test)")
    ax.axhline(10.0, color="#f43f5e", linestyle=":", linewidth=1.5, label="Azar (10% · 10 clases)")

    best_idx = labels_x.index(best_lbl)
    ax.scatter([best_idx], [ys_rd[best_idx]], s=110, color="#38bdf8", edgecolor="#0b0f19", zorder=5)
    ax.annotate(
        f"Pico {best_lbl}: {ys_rd[best_idx]:.1f}%",
        xy=(best_idx, ys_rd[best_idx]),
        xytext=(best_idx - 1.4, min(96, ys_rd[best_idx] + 8)),
        fontsize=9.5,
        fontweight="bold",
        color="#0369a1",
        arrowprops=dict(arrowstyle="->", color="#0369a1"),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Exactitud en fotos reales de prueba (%)")
    ax.set_xlabel("Capa del ojo de Gemma 4 E4B (0 = parches crudos, 16 = final, proj = entrada al texto)")
    ax.set_title("CIFAR-10 (fotos reales): ¿El ojo de Gemma 4 E4B decide sin el texto?")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "cifar10_depth_curve.png")
    plt.close(fig)

    print(f"\nSaved: {json_path}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

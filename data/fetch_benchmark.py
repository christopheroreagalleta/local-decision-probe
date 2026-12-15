"""Descargador ligero de benchmarks públicos desde Hugging Face Datasets Server REST API.

Evita `pyarrow` y `datasets` (bloqueados por Windows Application Control).
Lee `benchmarks.yaml` y guarda splits deterministas (`seed=42`, estratificados cuando aplica)
en `data/benchmarks/<id>/{train.jsonl, test.jsonl}` con esquema `{"text": str, "label": int}`.

Uso:
    python data/fetch_benchmark.py --benchmark ag_news
    python data/fetch_benchmark.py --all
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data" / "benchmarks"
API_BASE = "https://datasets-server.huggingface.co/rows"


def fetch_split_rows(
    dataset: str,
    config: str,
    split: str,
    text_field: str,
    label_field: str,
    max_fetch: int,
    max_chars: int,
) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    page_size = 100
    while len(rows) < max_fetch:
        length = min(page_size, max_fetch - len(rows))
        params = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        })
        url = f"{API_BASE}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "local-decision-probe/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            r = item.get("row", {})
            text = str(r.get(text_field, "")).strip()
            lbl = r.get(label_field)
            if not text or lbl is None or int(lbl) < 0:
                continue
            rows.append({"text": text[:max_chars], "label": int(lbl)})
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def stratified_sample(rows: list[dict], target_n: int, seed: int = 42) -> list[dict]:
    if len(rows) <= target_n:
        return rows
    rng = random.Random(seed)
    by_label: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    for lbl in by_label:
        rng.shuffle(by_label[lbl])

    labels = sorted(by_label.keys())
    per_cls = max(1, target_n // len(labels))
    selected: list[dict] = []
    leftover: list[dict] = []
    for lbl in labels:
        selected.extend(by_label[lbl][:per_cls])
        leftover.extend(by_label[lbl][per_cls:])
    rng.shuffle(leftover)
    if len(selected) < target_n:
        selected.extend(leftover[: target_n - len(selected)])
    rng.shuffle(selected)
    return selected[:target_n]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def fetch_one(bid: str, cfg: dict) -> None:
    out_dir = OUT_ROOT / bid
    train_path = out_dir / "train.jsonl"
    test_path = out_dir / "test.jsonl"
    if train_path.exists() and test_path.exists():
        n_tr = sum(1 for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip())
        n_te = sum(1 for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip())
        print(f"[SKIP] {bid}: ya existe (train={n_tr}, test={n_te})")
        return

    max_tr = int(cfg["max_train"])
    max_te = int(cfg["max_test"])
    # Fetch slightly more than needed so stratified sampling balances classes cleanly
    tr_raw = fetch_split_rows(
        cfg["hf_dataset"], cfg.get("hf_config", "default"), cfg["train_split"],
        cfg["text_field"], cfg["label_field"],
        max_fetch=min(max_tr * 2, 2000), max_chars=int(cfg.get("max_chars", 500)),
    )
    te_raw = fetch_split_rows(
        cfg["hf_dataset"], cfg.get("hf_config", "default"), cfg["test_split"],
        cfg["text_field"], cfg["label_field"],
        max_fetch=min(max_te * 2, 1000), max_chars=int(cfg.get("max_chars", 500)),
    )
    tr = stratified_sample(tr_raw, max_tr, seed=42)
    te = stratified_sample(te_raw, max_te, seed=43)

    write_jsonl(train_path, tr)
    write_jsonl(test_path, te)
    tr_dist = {k: sum(1 for r in tr if r["label"] == k) for k in sorted({r["label"] for r in tr})}
    te_dist = {k: sum(1 for r in te if r["label"] == k) for k in sorted({r["label"] for r in te})}
    print(f"[OK] {bid} ({cfg['hf_dataset']}): train={len(tr)} {tr_dist} | test={len(te)} {te_dist}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="", help="ID de benchmark en benchmarks.yaml")
    parser.add_argument("--all", action="store_true", help="Descarga todos los enabled: true")
    args = parser.parse_args()

    reg = yaml.safe_load((ROOT / "configs" / "benchmarks.yaml").read_text(encoding="utf-8"))["benchmarks"]
    if args.benchmark:
        fetch_one(args.benchmark, reg[args.benchmark])
    elif args.all:
        for bid, cfg in reg.items():
            if cfg.get("enabled", False):
                fetch_one(bid, cfg)
    else:
        parser.error("Usa --benchmark <id> o --all")


if __name__ == "__main__":
    main()

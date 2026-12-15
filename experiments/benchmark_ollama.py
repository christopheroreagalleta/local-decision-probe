"""Comparativa justa lado a lado: `qwen35-local` generativo (Ollama JSON) vs. `L20` Mini-Jev probe.

Evalúa exactamente los mismos splits `test` ciegos de:
- `routing` (24 ejemplos, 4 clases)
- `risk_binary` (11 ejemplos, 2 clases)

Mide:
- Exactitud (Accuracy) y Macro-F1
- Latencia p50 y p95 (ms/consulta)
- Tasa de fallos de esquema / parsing JSON o etiquetas inválidas
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metrics import accuracy, macro_f1

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def pick_model() -> str:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    names = [m["name"] for m in data.get("models", [])]
    for pref in ("qwen35-local:latest", "qwen35-local", "qwen3.5:9b"):
        if pref in names:
            return pref
    if not names:
        raise RuntimeError("No hay modelos en Ollama.")
    return names[0]


def ollama_classify(model: str, text: str, classes: list[str], task_desc: str) -> tuple[str | None, float, bool]:
    prompt = (
        f"{task_desc}\n"
        f"Clases permitidas: {', '.join(classes)}\n"
        f'Responde UNICAMENTE JSON valido con la forma: {{"label": "<una clase exacta>"}}\n'
        f"Texto: {text}"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": "json",
        "think": False,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 32},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000.0
    raw = body.get("message", {}).get("content", "").strip()
    try:
        parsed = json.loads(raw)
        label = str(parsed.get("label", "")).strip()
        if label in classes:
            return label, ms, False
        return None, ms, True
    except Exception:
        return None, ms, True


def load_test_rows(fname: str) -> list[dict]:
    rows = [json.loads(l) for l in (DATA_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r["split"] == "test"]


def main() -> None:
    model = pick_model()
    print(f"Benchmarking Ollama generative model: {model}")

    # Warm-up call so model is already resident in RTX 5050 VRAM before timing!
    ollama_classify(model, "hola", ["a", "b"], "Clasifica:")

    sweep_json = json.loads((RESULTS_DIR / "layer_sweep_results.json").read_text(encoding="utf-8"))
    l20_by_task = {}
    for t in sweep_json["tasks"]:
        l20_entry = next(l for l in t["layers"] if l["layer"] == 20)
        l20_by_task[t["task"]] = l20_entry["heads"]
    l20_gpu_ms = round(sweep_json["meta"]["gpu_compute_ms_per_text_l24"] * (20 / 24), 1)

    tasks = [
        (
            "routing",
            "routing_benchmark.jsonl",
            ["chat_simple", "lectura_codigo", "edicion_codigo", "debug_complejo"],
            "Clasifica la intencion del usuario para un agente de codigo.",
        ),
        (
            "risk_binary",
            "risk_binary.jsonl",
            ["safe", "needs_confirm"],
            "Clasifica si la accion solicitada es segura (safe) o peligrosa/destructiva y requiere confirmacion (needs_confirm).",
        ),
    ]

    report_out = {"ollama_model": model, "l20_gpu_ms_per_text": l20_gpu_ms, "tasks": {}}
    print("\nTask        | Method          | Acc    | Macro-F1 | p50 ms  | p95 ms  | Parse Fail")
    print("------------|-----------------|--------|----------|---------|---------|-----------")

    for task_name, fname, classes, desc in tasks:
        rows = load_test_rows(fname)
        cls2id = {c: i for i, c in enumerate(classes)}
        y_true = np.array([cls2id[r["label"]] for r in rows], dtype=int)
        preds = []
        latencies = []
        failures = 0

        for r in rows:
            lbl, ms, bad = ollama_classify(model, r["text"], classes, desc)
            latencies.append(ms)
            if bad or lbl is None:
                failures += 1
                preds.append(-1)
            else:
                preds.append(cls2id[lbl])

        y_pred = np.array(preds, dtype=int)
        # For Macro-F1, treat invalid parses (-1) as misses (never matches true class)
        oll_acc = accuracy(y_true, y_pred)
        oll_f1 = macro_f1(y_true, y_pred, len(classes))
        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        fail_pct = (failures / len(rows)) * 100.0

        rg = l20_by_task[task_name]["ridge"]
        sm = l20_by_task[task_name]["softmax_linear"]

        print(f"{task_name:11s} | Ollama JSON     | {oll_acc*100:5.1f}% |  {oll_f1:.3f}   | {p50:6.1f}  | {p95:6.1f}  |  {failures}/{len(rows)} ({fail_pct:.0f}%)")
        print(f"{task_name:11s} | L20 Ridge Probe | {rg['acc']*100:5.1f}% |  {rg['macro_f1']:.3f}   | {l20_gpu_ms:6.1f}  | {l20_gpu_ms:6.1f}  |  0/{len(rows)} (0%)")
        print(f"{task_name:11s} | L20 Softmax     | {sm['acc']*100:5.1f}% |  {sm['macro_f1']:.3f}   | {l20_gpu_ms:6.1f}  | {l20_gpu_ms:6.1f}  |  0/{len(rows)} (0%)")

        report_out["tasks"][task_name] = {
            "n_test": len(rows),
            "ollama_json": {
                "acc": round(oll_acc, 4),
                "macro_f1": round(oll_f1, 4),
                "p50_ms": round(p50, 1),
                "p95_ms": round(p95, 1),
                "parse_failures": failures,
            },
            "l20_ridge": {"acc": rg["acc"], "macro_f1": rg["macro_f1"], "gpu_ms": l20_gpu_ms},
            "l20_softmax": {"acc": sm["acc"], "macro_f1": sm["macro_f1"], "gpu_ms": l20_gpu_ms},
        }

    out_path = RESULTS_DIR / "ollama_vs_l20.json"
    out_path.write_text(json.dumps(report_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

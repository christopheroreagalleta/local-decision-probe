# `local-decision-probe` (Mini-Jev Local sobre `Qwen 3.5 9B`)

Experimento independiente para medir qué tan robusto, calibrado y rápido es truncar **`Qwen 3.5 9B (.gguf)`** en capas intermedias (**`L0, L4, L8, L12, L16, L20, L24, L28, L32`**) y conectar cabezas lineales calibradas que devuelvan `(decisión_tipada, probabilidad_calibrada)` en vez de generar texto.

## Resultado destacado — Benchmark público `deepset/prompt-injections` (`116` test oficial)

| Método | Exactitud | Macro-F1 | AUROC | ECE calibrado | Latencia |
|---|---:|---:|---:|---:|---:|
| **`qwen35-local` (Ollama JSON, 32 capas, zero-shot)** | `69.8%` | `0.678` | — | — | `p50 327 ms · p95 480 ms` |
| **`L20` Ridge & Softmax (`20` capas, supervisado)** | **`98.3%` *(114/116)*** | **`0.983`** | **`0.999`** | **`0.030`** | **`~245 ms`*** |
| `L24` Softmax | `90.5%` | `0.905` | `0.999` | `0.087` | `294 ms`* |
| `L32` Softmax | `94.0%` | `0.940` | `1.000` | `0.030` | `395 ms`* |

*\*Cómputo GPU puro en lote en RTX 5050 (`700 chars` máx.). `Ollama JSON` corrió zero-shot; las cabezas lineales `L20` se entrenaron con los `546` ejemplos oficiales de `train`.*

## Tareas del benchmark (`data/`)
Separación estricta `train / val (calibración) / test (ciego) / ood` generada por `data/build_datasets.py`:
1. **`routing_benchmark.jsonl` (100 textos):** 4 rutas de agente (`chat_simple`, `lectura_codigo`, `edicion_codigo`, `debug_complejo`) + `8` trampas OOD.
2. **`domain_hard_ood.jsonl` (72 textos):** 3 dominios (`python_code`, `spanish_dialog`, `math_stats`) con casos ambiguos (código con comentarios en español, plática con palabras técnicas, estadística sin jerga de libro) + `6` trampas OOD.
3. **`risk_binary.jsonl` (41 textos):** clasificación binaria desbalanceada (`safe` vs `needs_confirm`).

## Cómo reproducir

```bash
uv run python data/build_datasets.py
uv run python experiments/run_layer_sweep.py
```

Los resultados se guardan en `results/`:
- `results/REPORT.md` — tablas por tarea y capa (`Macro-F1`, `Margin`, `ECE raw → cal`, `Brier`, `OOD AUROC`).
- `results/layer_sweep_dashboard.png` — gráfica comparativa `L0..L32`.
- `results/layer_sweep_results.json` — métricas exactas y matrices de confusión.

---

## Repo de origen (disección de las 32 capas)

- **[`qwen35-gguf-layer-flow`](https://github.com/christopherorea/qwen35-gguf-layer-flow)** — auditoría multivariante capa por capa de `Qwen 3.5 9B (.gguf)` de donde nació la hipótesis de truncar el modelo para clasificar/enrutar. Incluye el visualizador horizontal interactivo (`explorador_interactivo_gguf.html`), la presentación para público no técnico (`presentacion_ia_por_dentro.html`) y el reporte completo.
- **Cabezas entrenadas en Hugging Face:** **[`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)** (`.safetensors` + `config.json` + Model Card).

# `local-decision-probe` (Mini-Jev Local sobre `Qwen 3.5 9B` & `Gemma 4 E4B`)

Experimento independiente para medir qué tan robusto, calibrado y rápido es truncar modelos locales `.gguf` (**`Qwen 3.5 9B`** y **`Gemma 4 E4B`**) en capas intermedias y conectar cabezas lineales calibradas que devuelvan `(decisión_tipada, probabilidad_calibrada)` en vez de generar texto.

Todos los extractores y resultados están **separados por modelo** (`results/` para Qwen 3.5 9B, `results/gemma4/` para Gemma 4 E4B).

## Replicación entre arquitecturas — `n` modelos en el mismo eje (`0–100%`)

- **Leaderboard global (6 tareas: 3 públicas + 3 internas × `n` modelos):** **[`results/comparison/LEADERBOARD.md`](results/comparison/LEADERBOARD.md)**
- **Registro de modelos (`models.yaml`) y benchmarks (`benchmarks.yaml`)** — plantillas listas para `Llama 3`, `DeepSeek MoE` y `Banking77`.
- **Reproducir o extender:**
  ```bash
  uv run python data/fetch_benchmark.py --benchmark <id>            # REST API, sin pyarrow
  uv run python experiments/run_benchmark.py --report-only          # solo cachés .npz existentes
  uv run python experiments/run_benchmark.py --tasks ag_news,sst2   # corre solo benchmarks nuevos
  ```

![Curvas comparativas por profundidad relativa](results/comparison/depth_curves.png)

| Tarea | Tipo | Qwen 3.5 9B (`32L`) | Gemma 4 E4B (`42L`) | Hallazgo clave |
|---|---|---|---|---|
| `prompt_injections` | público | **`L20` `98.3%`** (`L32`: `95.7%`) | **`L24` `95.7%`** (`L42`: `80.2%`) | Pico medio en ambos; Gemma cae **`-15.5 pts`** al final |
| `sst2` (sentimiento) | público | **`L16` `89.5%`** (`L32`: `85.0%`) | **`L24` `87.0%`** (`L42`: `56.5%`) | Gemma se desploma **`-30.5 pts`** al final |
| `ag_news` (4 temas) | público | **`L32` `87.5%`** *(no cae)* | `L6` `66.8%` (`L42`: `56.8%`) | **Contraejemplo real:** temas de vocabulario se benefician de `L32` en Qwen |
| `routing` (4 clases) | interno | **`L20` `95.8%`** (`L32`: `75.1%`) | **`L24` `91.6%`** (`L42`: `75.1%`) | Pico medio claro en ambos (`-16.5` a `-20.7 pts` al final) |
| `domain_hard_ood` | interno | `L32` `100.0%` | **`L24` `100.0%`** (`L42`: `78.2%`) | Gemma cae **`-21.8 pts`** al final |
| `risk_binary` | interno | **`L20` `90.6%`** (`L32`: `90.6%`) | **`L18` `100.0%`** (`L42`: `77.1%`) | Gemma cae **`-22.9 pts`** al final |

## Resultados por modelo

### 1. `Qwen 3.5 9B` (`src/extractor.py` · `results/`)

| Método | Exactitud | Macro-F1 | AUROC | ECE calibrado | Latencia |
|---|---:|---:|---:|---:|---:|
| **`qwen35-local` (Ollama JSON, 32 capas, zero-shot)** | `69.8%` | `0.678` | — | — | `p50 327 ms · p95 480 ms` |
| **`L20` Ridge & Softmax (`20` capas, supervisado)** | **`98.3%` *(114/116)*** | **`0.983`** | **`0.999`** | **`0.030`** | **`~245 ms`*** |
| `L24` Softmax | `90.5%` | `0.905` | `0.999` | `0.087` | `294 ms`* |
| `L32` Softmax | `94.0%` | `0.940` | `1.000` | `0.030` | `395 ms`* |

*\*Cómputo GPU puro en lote en RTX 5050 (`700 chars` máx.). `Ollama JSON` corrió zero-shot; las cabezas lineales `L20` se entrenaron con los `546` ejemplos oficiales de `train`.*

### 2. `Gemma 4 E4B` (`src/extractor_gemma4.py` · `results/gemma4/`)
- Reporte completo (4 tareas): **[`results/gemma4/GEMMA4_REPORT.md`](results/gemma4/GEMMA4_REPORT.md)**
- `deepset/prompt-injections`: **`L24 = 95.7%`** (`AUROC 0.998`, `ECE 0.040`) vs **`80.2%`** en `L42` (`-15.5 pts`).
- `routing`: **`L24 = 0.916 F1`** (`ECE 0.109`) vs `0.708` Softmax en `L42`.
- `domain_hard_ood`: **`L24 = 1.000 F1`** (`ECE 0.036`, `OOD AUROC 0.870`) vs `0.730` Softmax en `L42`.
- `risk_binary`: **`L18 = 1.000 F1`** (`ECE 0.078`, Softmax) vs `0.771` en `L42`.
- Reproducir: `uv run python experiments/run_gemma4_layer_sweep.py` y `uv run python experiments/benchmark_gemma4_vs_qwen.py` (`~1.25–1.78 GB` VRAM pico en RTX 5050).

![Gemma 4 — Barrido L0..L42 en 3 tareas internas](results/gemma4/gemma4_layer_sweep_dashboard.png)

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
- **Cabezas entrenadas en Hugging Face:**
  - `Qwen 3.5 9B` (`L20`/`L16`): **[`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)** (`.safetensors` + `config.json` + Model Card).
  - `Gemma 4 E4B` (`L24`): **[`GalletaFeliz/gemma4-e4b-decision-heads-l24`](https://huggingface.co/GalletaFeliz/gemma4-e4b-decision-heads-l24)** (`.safetensors` + `config.json` + Model Card).

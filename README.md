# `local-decision-probe` — Multi-Model Mid-Layer Probing Suite

Suite reproducible para medir en qué capa un LLM local (`.gguf` vía `mmap` + PyTorch CUDA) toma mejores decisiones tipadas `(clase, probabilidad_calibrada)` antes de gastar cómputo generando texto.

Compara **`4` arquitecturas distintas** contra **`6` tareas** (`24` barridos completos) en el mismo eje de **profundidad relativa (`0–100%`)**, con **< 1 GB–1.5 GB de VRAM pico** en una laptop (`RTX 5050`).

---

## Resultados globales (`4` arquitecturas × `6` tareas = `24` barridos)

En **`20 de 24` pruebas (`83.3%`)**, cortar antes de la última capa empata o supera al final. En **Capa 0 (embedding)** las 4 familias empatan cerca del azar (`~47.8%–48.9%`).

Reporte completo: **[`results/comparison/LEADERBOARD.md`](results/comparison/LEADERBOARD.md)** · Presentación interactiva (18 slides): **[GitHub Pages](https://christopheroreagalleta.github.io/qwen35-gguf-layer-flow/)** · Artículo: **[Medium](https://medium.com/@thcookieh/llms-decide-before-they-speak-what-i-found-after-opening-4-open-weight-models-on-a-single-laptop-e90bddde6965)**

![Curvas comparativas por profundidad relativa](results/comparison/depth_curves.png)

| Tarea | Tipo | **Qwen 3.5 9B** (`32L` SSM+SwiGLU) | **Gemma 4 E4B** (`42L` Attn+PLE) | **Llama 3.1 8B** (`32L` Denso GQA) | **DeepSeek V2 16B** (`27L` MoE `64+2`) |
|---|---|---|---|---|---|
| `prompt_injections` | público | **`L20` `98.3%`** (`L32`: `95.7%`) | **`L24` `95.7%`** (`L42`: `80.2%`) | **`L4` `94.8%`** (`L32`: `94.0%`) | **`L12` `87.1%`** (`L27`: `82.8%`) |
| `sst2` (sentimiento) | público | **`L16` `89.5%`** (`L32`: `85.0%`) | **`L24` `87.0%`** (`L42`: `56.5%`) | `L28` `67.5%` (`L32`: `65.0%`) | `L24` `61.0%` (`L27`: `58.5%`) |
| `ag_news` (4 temas) | público | **`L32` `87.5%`** *(no cae)* | `L6` `66.8%` (`L42`: `56.8%`) | `L32` `81.9%` | `L24` `69.5%` (`L27`: `65.2%`) |
| `routing` (4 clases) | interno | **`L20` `95.8%`** (`L32`: `75.1%`) | **`L24` `91.6%`** (`L42`: `75.1%`) | **`L12` `74.5%`** (`L32`: `53.2%`) | `L24` `61.1%` (`L27`: `58.4%`) |
| `domain_hard_ood` | interno | `L32` `100.0%` | **`L24` `100.0%`** (`L42`: `78.2%`) | **`L8` `100.0%`** (`L32`: `58.5%`) | **`L20` `88.6%`** (`L27`: `77.5%`) |
| `risk_binary` | interno | **`L20` `90.6%`** (`L32`: `90.6%`) | **`L18` `100.0%`** (`L42`: `77.1%`) | **`L12` `77.1%`** (`L32`: `45.0%`) | `L27` `90.6%` |

- **Dos patrones de profundidad:** `Qwen`, `Gemma` y `Llama` forman un **arco** (suben rápido y luego bajan hacia la capa final); `DeepSeek V2 MoE` sube en **rampa continua** hasta `L27`.
- **Contraejemplo honesto:** en tópicos léxicos (`ag_news`), `Qwen` y `Llama` sí mejoran hasta `L32`.

---

## Fase 2 — Exploración Multimodal y Validación Extendida *(solo resultados)*

> *(Nota: los detalles de implementación de la arquitectura modular adaptada se mantienen privados; aquí únicamente se publican resultados en benchmarks públicos.)*

### 1. Encoder de visión de Gemma 4 E4B (`gemma4v`, sin texto)

- **Sintético (`4` tareas):** [`results/gemma4_vision/vision_depth_curves.png`](results/gemma4_vision/vision_depth_curves.png) — rasgos simples se resuelven en capas tempranas; geometría global requiere mayor profundidad.
- **Fotos reales (`CIFAR-10`, `10` clases, azar `10%`):** [`results/gemma4_vision/cifar10_depth_curve.png`](results/gemma4_vision/cifar10_depth_curve.png) — pico en capas intermedias-altas (`37.0%` sin el backbone de texto).

### 2. Arquitectura modular adaptada (`< 1 GB` VRAM, backbones congelados)

| Benchmark (test ciego) | Clases (azar) | Baseline visual solo | **Arquitectura adaptada** | Δ | `ECE` | `OOD` AUROC |
|---|---|---|---|---|---|---|
| `CIFAR-10` (fotos `32×32`) | `10` (`10.0%`) | `63.0%` | **`66.0%`** | **`+3.0 pts`** | — | — |
| `Fashion-MNIST` (ropa gris) | `10` (`10.0%`) | **`84.5%`** | `84.0%` | `-0.5 pts` | `0.108` | **`0.943`** |
| `Beans` (enfermedades frijol HD) | `3` (`33.3%`) | `86.7%` | **`91.7%`** | **`+5.0 pts`** | **`0.066`** | `0.778` |
| `CIFAR-100` (`20` superclases) | `20` (`5.0%`) | `62.0%` | **`63.7%`** | **`+1.7 pts`** | `0.106` | `0.691` |

### 3. Benchmarks de referencia (seguridad, OOD y routing fino — `Qwen 3.5 9B`)

*(Probes supervisados en split `train`, test ciego; a diferencia de modelos frontera evaluados zero-shot.)*

| Benchmark público | Métrica clave | Mejor profundidad | Final (`L32`) | Cómputo ahorrado |
|---|---|---|---|---|
| **`XSTest`** *(seguridad vs. falsos bloqueos)* | **`96.8%`** Ridge · **`AUROC 0.990`** (`1.1%` falso bloqueo) | **`L16`** (`94.3%` Softmax) | `96.2%` / `89.9%` (`0.950`) | **`−50.0%` capas** |
| **`CLINC150-OOD`** *(fuera de dominio oficial)* | **`92.0%`** Ridge · **`AUROC 0.957`** | **`L8`** (`91.1%` Softmax) | `88.4%` / `82.1%` (`0.907`) | **`−75.0%` capas** |
| **`Banking77-10`** *(`10/77` intenciones reales)* | **`92.5%`** Ridge (`85.0%` Softmax) | **`L12`** | `88.8%` / `51.2%` | **`−62.5%` capas** |

### 4. Enrutamiento híbrido (español)

En prueba de 3 vías (**bloqueo de riesgo / rutina operativa / escalado a modelo completo**), alcanzó **`4/4` (`100%`)** en local (`< 1 GB` VRAM).

---

## Estructura del repositorio

```text
local-decision-probe/
├── configs/
│   ├── models.yaml                      # Registro de las 4 arquitecturas
│   └── benchmarks.yaml                  # Registro de benchmarks públicos (HF REST API)
├── data/
│   ├── fetch_benchmark.py               # Descargador REST API (sin pyarrow)
│   ├── build_datasets.py                # Generador de las 3 tareas internas
│   └── internal/                        # routing, domain_hard_ood, risk_binary (.jsonl)
├── src/
│   ├── gguf_reader.py                   # Lector binario GGUF v3 con mmap (incluye Q4_0)
│   ├── heads.py                         # Ridge, Softmax Linear, Nearest Centroid + Temperature Scaling
│   ├── metrics.py                       # Accuracy, Macro-F1, ECE, Brier, OOD AUROC
│   ├── latent_rag.py                    # Índice RAG latente + gate OOD
│   └── extractors/
│       ├── qwen35.py                    # Qwen 3.5 9B (32L híbrido SSM + GQA)
│       ├── gemma4.py                    # Gemma 4 E4B (42L SWA/Global + GeGLU + PLE)
│       ├── gemma4_vision.py             # Encoder de visión Gemma 4 E4B (16L BF16/F32)
│       ├── llama3.py                    # Llama 3.1 8B (32L denso GQA + RoPE)
│       └── deepseek_v2.py               # DeepSeek V2 16B (27L MoE 64+2 + MLA)
├── scripts/
│   ├── run_benchmark.py                 # Runner único multi-modelo × multi-benchmark
│   ├── run_gemma4_vision_benchmark.py   # Barrido sintético del encoder de visión gemma4v
│   ├── run_gemma4_cifar10_benchmark.py  # Barrido real CIFAR-10 sobre gemma4v
│   ├── export_hf_model.py               # Exportador genérico .safetensors a Hugging Face
│   ├── export_hf_qwen35.py              # Exportador Qwen 3.5 9B
│   ├── export_hf_gemma4.py              # Exportador Gemma 4 E4B
│   └── legacy/                          # Scripts exploratorios iniciales
└── results/
    ├── comparison/                      # LEADERBOARD.md, summary.json, depth_curves.png
    ├── qwen35/                          # Resultados de Qwen 3.5 9B
    ├── gemma4/                          # Resultados de Gemma 4 E4B
    ├── gemma4_vision/                   # Curvas y JSONs de gemma4v (sintético + CIFAR-10)
    ├── llama3/                          # Resultados de Llama 3.1 8B
    └── deepseek/                        # Resultados de DeepSeek V2 16B MoE
```

---

## Uso rápido

```bash
# 1. Regenerar tablas y gráficas desde cachés .npz existentes (0s de GPU)
uv run python scripts/run_benchmark.py --report-only

# 2. Descargar un benchmark público nuevo (declarado en configs/benchmarks.yaml)
uv run python data/fetch_benchmark.py --benchmark ag_news

# 3. Correr un modelo o tarea específica (reutiliza todo lo ya cacheado)
uv run python scripts/run_benchmark.py --models llama3_8b --tasks sst2
```

---

## Repositorio hermano y modelos publicados

- **Presentación visual en vivo (18 slides):** [`christopheroreagalleta.github.io/qwen35-gguf-layer-flow`](https://christopheroreagalleta.github.io/qwen35-gguf-layer-flow/)
- **Explorador y análisis visual:** [`christopheroreagalleta/qwen35-gguf-layer-flow`](https://github.com/christopheroreagalleta/qwen35-gguf-layer-flow)
- **Cabezas `.safetensors` en Hugging Face (4 familias completas):**
  - `Qwen 3.5 9B` (`L20`/`L16`): [`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)
  - `Gemma 4 E4B` (`L24`): [`GalletaFeliz/gemma4-e4b-decision-heads-l24`](https://huggingface.co/GalletaFeliz/gemma4-e4b-decision-heads-l24)
  - `Llama 3.1 8B` (`6` tareas): [`GalletaFeliz/llama31-8b-decision-heads`](https://huggingface.co/GalletaFeliz/llama31-8b-decision-heads)
  - `DeepSeek V2 16B MoE` (`6` tareas): [`GalletaFeliz/deepseek-v2-16b-moe-decision-heads`](https://huggingface.co/GalletaFeliz/deepseek-v2-16b-moe-decision-heads)

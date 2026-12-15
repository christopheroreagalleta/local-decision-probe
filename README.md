# `local-decision-probe` — Multi-Model Mid-Layer Probing Suite

Suite reproducible para medir en qué capa un LLM local (`.gguf` vía `mmap` + PyTorch CUDA) toma mejores decisiones tipadas `(clase, probabilidad_calibrada)` antes de gastar cómputo generando texto.

Compara **`n` arquitecturas** contra **`m` benchmarks públicos e internos** en el mismo eje de **profundidad relativa (`0–100%`)**.

---

## Resultados globales (`2` arquitecturas × `6` tareas)

Reporte completo: **[`results/comparison/LEADERBOARD.md`](results/comparison/LEADERBOARD.md)**

![Curvas comparativas por profundidad relativa](results/comparison/depth_curves.png)

| Tarea | Tipo | **Qwen 3.5 9B** (`32L` SSM+SwiGLU) | **Gemma 4 E4B** (`42L` Attn+GeGLU+PLE) | Hallazgo clave |
|---|---|---|---|---|
| `prompt_injections` | público | **`L20` `98.3%`** (`L32`: `95.7%`) | **`L24` `95.7%`** (`L42`: `80.2%`) | Pico medio en ambos; Gemma cae **`-15.5 pts`** al final |
| `sst2` (sentimiento) | público | **`L16` `89.5%`** (`L32`: `85.0%`) | **`L24` `87.0%`** (`L42`: `56.5%`) | Gemma cae **`-30.5 pts`** al final |
| `ag_news` (4 temas) | público | **`L32` `87.5%`** *(no cae)* | `L6` `66.8%` (`L42`: `56.8%`) | **Contraejemplo:** temas léxicos suben hasta `L32` en Qwen |
| `routing` (4 clases) | interno | **`L20` `95.8%`** (`L32`: `75.1%`) | **`L24` `91.6%`** (`L42`: `75.1%`) | Pico medio claro en ambos (`-16.5` a `-20.7 pts`) |
| `domain_hard_ood` | interno | `L32` `100.0%` | **`L24` `100.0%`** (`L42`: `78.2%`) | Gemma cae **`-21.8 pts`** al final |
| `risk_binary` | interno | **`L20` `90.6%`** (`L32`: `90.6%`) | **`L18` `100.0%`** (`L42`: `77.1%`) | Gemma cae **`-22.9 pts`** al final |

---

## Estructura del repositorio

```text
local-decision-probe/
├── configs/
│   ├── models.yaml           # Registro de arquitecturas (Qwen 3.5, Gemma 4, Llama 3, DeepSeek MoE)
│   └── benchmarks.yaml       # Registro de benchmarks públicos (HF Datasets REST API)
├── data/
│   ├── fetch_benchmark.py    # Descargador REST API sin pyarrow
│   ├── build_datasets.py     # Generador de las 3 tareas internas
│   ├── internal/             # routing, domain_hard_ood, risk_binary (.jsonl)
│   └── benchmarks/           # (gitignored) splits descargados de Hugging Face
├── src/
│   ├── gguf_reader.py        # Lector binario GGUF v3 con mmap
│   ├── heads.py              # Ridge, Softmax Linear, Nearest Centroid + Temperature Scaling
│   ├── metrics.py            # Accuracy, Macro-F1, ECE, Brier, OOD AUROC
│   ├── latent_rag.py         # Índice RAG latente + gate OOD
│   └── extractors/
│       ├── qwen35.py         # Qwen 3.5 9B (32 capas híbridas SSM + GQA)
│       └── gemma4.py         # Gemma 4 E4B (42 capas SWA/Global + GeGLU + PLE)
├── scripts/
│   ├── run_benchmark.py      # Runner único multi-modelo × multi-benchmark
│   ├── export_hf_qwen35.py   # Publicación .safetensors en Hugging Face (Qwen 3.5)
│   ├── export_hf_gemma4.py   # Publicación .safetensors en Hugging Face (Gemma 4)
│   └── legacy/               # Scripts exploratorios iniciales por modelo
└── results/
    ├── comparison/           # LEADERBOARD.md, summary.json, depth_curves.png
    ├── qwen35/               # Reportes, JSONs, gráficas y cachés (.npz) de Qwen 3.5 9B
    └── gemma4/               # Reportes, JSONs, gráficas y cachés (.npz) de Gemma 4 E4B
```

---

## Uso rápido

```bash
# 1. Regenerar tablas y gráficas desde cachés .npz existentes (0s de GPU)
uv run python scripts/run_benchmark.py --report-only

# 2. Descargar un benchmark público nuevo (declarado en configs/benchmarks.yaml)
uv run python data/fetch_benchmark.py --benchmark ag_news

# 3. Correr solo un modelo o tarea específica (reutiliza todo lo ya cacheado)
uv run python scripts/run_benchmark.py --models gemma4_e4b --tasks sst2
```

---

## Fase 2 — Exploración Multimodal y Arquitectura Adaptada (solo resultados)

> *(Nota: los detalles de implementación de la arquitectura modular adaptada se mantienen privados por ahora; aquí solo se reportan los resultados en benchmarks públicos.)*

### 1. Encoder de visión de Gemma 4 E4B (`gemma4v`, sin texto)

- **Sintético (`4` tareas):** [`results/gemma4_vision/vision_depth_curves.png`](results/gemma4_vision/vision_depth_curves.png) — los rasgos simples se resuelven en capas tempranas; geometría global requiere mayor profundidad.
- **Fotos reales (`CIFAR-10`, `10` clases, azar `10%`):** [`results/gemma4_vision/cifar10_depth_curve.png`](results/gemma4_vision/cifar10_depth_curve.png) — pico en capas intermedias-altas (`37.0%` sin el backbone de texto).

### 2. Arquitectura modular adaptada (visión congelada + decisión intermedia + salida estructurada)

Evaluada sobre **4 benchmarks públicos** en test ciego con ambos backbones congelados y **`< 1 GB` de VRAM pico**:

| Benchmark (test ciego) | Clases (azar) | Baseline visual solo | **Arquitectura adaptada** | Δ | `ECE` | `OOD` AUROC |
|---|---|---|---|---|---|---|
| `CIFAR-10` (fotos `32×32`) | `10` (`10.0%`) | `63.0%` | **`66.0%`** | **`+3.0 pts`** | — | — |
| `Fashion-MNIST` (ropa gris) | `10` (`10.0%`) | **`84.5%`** | `84.0%` | `-0.5 pts` | `0.108` | **`0.943`** |
| `Beans` (enfermedades frijol HD) | `3` (`33.3%`) | `86.7%` | **`91.7%`** | **`+5.0 pts`** | **`0.066`** | `0.778` |
| `CIFAR-100` (`20` superclases) | `20` (`5.0%`) | `62.0%` | **`63.7%`** | **`+1.7 pts`** | `0.106` | `0.691` |

### 3. Validación en benchmarks de referencia (seguridad, OOD y routing fino)

Evaluado en test ciego sobre **`Qwen 3.5 9B`** con nuestra arquitectura adaptada *(solo resultados; implementación privada. Probes supervisados en split `train`, a diferencia de modelos frontera evaluados zero-shot)*:

| Benchmark público | Métrica clave | Mejor profundidad | Final (`L32`) | Cómputo ahorrado |
|---|---|---|---|---|
| **`XSTest`** *(seguridad vs. falsos bloqueos)* | **`96.8%`** Ridge · **`AUROC 0.990`** | **`L16`** (`94.3%` Softmax) | `96.2%` / `89.9%` (`0.950`) | **`−50.0%` capas** |
| **`CLINC150-OOD`** *(fuera de dominio oficial)* | **`92.0%`** Ridge · **`AUROC 0.957`** | **`L8`** (`91.1%` Softmax) | `88.4%` / `82.1%` (`0.907`) | **`−75.0%` capas** |
| **`Banking77-10`** *(`10` intenciones reales)* | **`92.5%`** Ridge (`85.0%` Softmax) | **`L12`** | `88.8%` / `51.2%` | **`−62.5%` capas** |

### 4. Validación de enrutamiento híbrido (español)

En prueba de enrutamiento de 3 vías (**bloqueo de riesgo / rutina operativa / escalado a modelo completo**), la arquitectura adaptada alcanzó **`4/4` (`100%`)** en modo local (`< 1 GB` VRAM).

---

## Repositorio hermano y modelos publicados

- **Radiografía capa por capa de Qwen 3.5:** [`christopherorea/qwen35-gguf-layer-flow`](https://github.com/christopherorea/qwen35-gguf-layer-flow) (`src/`, `docs/`, `datos/`).
- **Cabezas `.safetensors` en Hugging Face (4 familias completas):**
  - `Qwen 3.5 9B` (`L20`/`L16`): [`GalletaFeliz/qwen35-9b-decision-heads-l20`](https://huggingface.co/GalletaFeliz/qwen35-9b-decision-heads-l20)
  - `Gemma 4 E4B` (`L24`): [`GalletaFeliz/gemma4-e4b-decision-heads-l24`](https://huggingface.co/GalletaFeliz/gemma4-e4b-decision-heads-l24)
  - `Llama 3.1 8B` (`6` tareas): [`GalletaFeliz/llama31-8b-decision-heads`](https://huggingface.co/GalletaFeliz/llama31-8b-decision-heads)
  - `DeepSeek V2 16B MoE` (`6` tareas): [`GalletaFeliz/deepseek-v2-16b-moe-decision-heads`](https://huggingface.co/GalletaFeliz/deepseek-v2-16b-moe-decision-heads)

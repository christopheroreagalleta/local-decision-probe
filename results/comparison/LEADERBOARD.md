# Multi-Model Cross-Architecture Leaderboard

Comparación unificada con los **mismos datasets, splits (`seed=42`), cabezas y calibración**, graficada por **profundidad relativa (`0–100%`)** para comparar arquitecturas con distinto número de capas.

![Curvas comparativas por profundidad relativa](depth_curves.png)

## Resumen por modelo y tarea

| Modelo | Arquitectura | Tarea | Mejor capa | Profundidad | Pico | Última capa | Δ Final | Ahorro cómputo |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `prompt_injections` | **`L20/32`** | `62.5%` | **`98.3%`** | `95.7%` | `-2.6 pts` | **`37.5%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `routing` | **`L20/32`** | `62.5%` | **`95.8%`** | `75.1%` | `-20.7 pts` | **`37.5%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `domain_hard_ood` | **`L32/32`** | `100.0%` | **`100.0%`** | `100.0%` | `+0.0 pts` | **`0.0%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `risk_binary` | **`L20/32`** | `62.5%` | **`90.6%`** | `90.6%` | `+0.0 pts` | **`37.5%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `prompt_injections` | **`L24/42`** | `57.1%` | **`95.7%`** | `80.2%` | `-15.5 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `routing` | **`L24/42`** | `57.1%` | **`91.6%`** | `75.1%` | `-16.5 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `domain_hard_ood` | **`L24/42`** | `57.1%` | **`100.0%`** | `78.2%` | `-21.8 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `risk_binary` | **`L18/42`** | `42.9%` | **`100.0%`** | `77.1%` | `-22.9 pts` | **`57.1%`** |

## Cómo agregar un modelo nuevo (ej. `llama3_8b` o `deepseek_moe`)

1. Implementa `src/extractor_<modelo>.py` con `extract_<modelo>_sweep_states(texts, cache_path=..., repo_name=..., tag=..., chunk_size=...)`.
2. Activa `enabled: true` en `models.yaml`.
3. Corre: `uv run python experiments/run_benchmark.py --models <modelo>` (no recalcula modelos ya cacheados).

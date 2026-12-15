# Multi-Model × Multi-Benchmark Leaderboard

Comparación unificada con los **mismos datasets, splits (`seed=42`), cabezas y calibración**, graficada por **profundidad relativa (`0–100%`)** para comparar arquitecturas con distinto número de capas.

![Curvas comparativas por profundidad relativa](depth_curves.png)

## Resumen por modelo y tarea

| Modelo | Arquitectura | Tarea | Tipo | Mejor capa | Profundidad | Pico | Última capa | Δ Final | Ahorro cómputo |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `prompt_injections` | público | **`L20/32`** | `62.5%` | **`98.3%`** | `95.7%` | `-2.6 pts` | **`37.5%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `ag_news` | público | **`L32/32`** | `100.0%` | **`87.5%`** | `87.5%` | `+0.0 pts` | **`0.0%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `sst2` | público | **`L16/32`** | `50.0%` | **`89.5%`** | `85.0%` | `-4.5 pts` | **`50.0%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `routing` | interno | **`L20/32`** | `62.5%` | **`95.8%`** | `75.1%` | `-20.7 pts` | **`37.5%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `domain_hard_ood` | interno | **`L32/32`** | `100.0%` | **`100.0%`** | `100.0%` | `+0.0 pts` | **`0.0%`** |
| **Qwen 3.5 9B** | `32L · Híbrido SSM (DeltaNet) + GQA + SwiGLU` | `risk_binary` | interno | **`L20/32`** | `62.5%` | **`90.6%`** | `90.6%` | `+0.0 pts` | **`37.5%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `prompt_injections` | público | **`L24/42`** | `57.1%` | **`95.7%`** | `80.2%` | `-15.5 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `ag_news` | público | **`L6/42`** | `14.3%` | **`66.8%`** | `56.8%` | `-10.1 pts` | **`85.7%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `sst2` | público | **`L24/42`** | `57.1%` | **`87.0%`** | `56.5%` | `-30.5 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `routing` | interno | **`L24/42`** | `57.1%` | **`91.6%`** | `75.1%` | `-16.5 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `domain_hard_ood` | interno | **`L24/42`** | `57.1%` | **`100.0%`** | `78.2%` | `-21.8 pts` | **`42.9%`** |
| **Gemma 4 E4B** | `42L · SWA/Global Attn + GeGLU + PLE` | `risk_binary` | interno | **`L18/42`** | `42.9%` | **`100.0%`** | `77.1%` | `-22.9 pts` | **`57.1%`** |

## Cómo agregar un benchmark público nuevo

1. Agrégalo en `configs/benchmarks.yaml` con `enabled: true`.
2. Descárgalo (sin `pyarrow`): `uv run python data/fetch_benchmark.py --benchmark <id>`.
3. Corre: `uv run python scripts/run_benchmark.py --tasks <id>` (reutiliza cachés previos).

## Cómo agregar un modelo nuevo (ej. `llama3_8b` o `deepseek_moe`)

1. Implementa `src/extractors/<modelo>.py` con `extract_<modelo>_sweep_states(...)`.
2. Activa `enabled: true` en `configs/models.yaml`.
3. Corre: `uv run python scripts/run_benchmark.py --models <modelo>`.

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
| **Llama 3.1 8B** | `32L · Transformer denso (GQA + SwiGLU + RoPE)` | `prompt_injections` | público | **`L4/32`** | `12.5%` | **`94.8%`** | `94.0%` | `-0.9 pts` | **`87.5%`** |
| **Llama 3.1 8B** | `32L · Transformer denso (GQA + SwiGLU + RoPE)` | `ag_news` | público | **`L32/32`** | `100.0%` | **`81.9%`** | `81.9%` | `+0.0 pts` | **`0.0%`** |
| **Llama 3.1 8B** | `32L · Transformer denso (GQA + SwiGLU + RoPE)` | `sst2` | público | **`L28/32`** | `87.5%` | **`67.5%`** | `65.0%` | `-2.5 pts` | **`12.5%`** |
| **Llama 3.1 8B** | `32L · Transformer denso (GQA + SwiGLU + RoPE)` | `routing` | interno | **`L12/32`** | `37.5%` | **`74.5%`** | `53.2%` | `-21.3 pts` | **`62.5%`** |
| **Llama 3.1 8B** | `32L · Transformer denso (GQA + SwiGLU + RoPE)` | `domain_hard_ood` | interno | **`L8/32`** | `25.0%` | **`100.0%`** | `58.5%` | `-41.5 pts` | **`75.0%`** |
| **Llama 3.1 8B** | `32L · Transformer denso (GQA + SwiGLU + RoPE)` | `risk_binary` | interno | **`L12/32`** | `37.5%` | **`77.1%`** | `45.0%` | `-32.1 pts` | **`62.5%`** |
| **DeepSeek V2 16B (MoE)** | `27L · MoE (64 exp + 2 sh, top-6) + MLA` | `prompt_injections` | público | **`L12/27`** | `44.4%` | **`87.1%`** | `82.8%` | `-4.3 pts` | **`55.6%`** |
| **DeepSeek V2 16B (MoE)** | `27L · MoE (64 exp + 2 sh, top-6) + MLA` | `ag_news` | público | **`L24/27`** | `88.9%` | **`69.5%`** | `65.2%` | `-4.3 pts` | **`11.1%`** |
| **DeepSeek V2 16B (MoE)** | `27L · MoE (64 exp + 2 sh, top-6) + MLA` | `sst2` | público | **`L24/27`** | `88.9%` | **`61.0%`** | `58.5%` | `-2.5 pts` | **`11.1%`** |
| **DeepSeek V2 16B (MoE)** | `27L · MoE (64 exp + 2 sh, top-6) + MLA` | `routing` | interno | **`L24/27`** | `88.9%` | **`61.1%`** | `58.4%` | `-2.8 pts` | **`11.1%`** |
| **DeepSeek V2 16B (MoE)** | `27L · MoE (64 exp + 2 sh, top-6) + MLA` | `domain_hard_ood` | interno | **`L20/27`** | `74.1%` | **`88.6%`** | `77.5%` | `-11.0 pts` | **`25.9%`** |
| **DeepSeek V2 16B (MoE)** | `27L · MoE (64 exp + 2 sh, top-6) + MLA` | `risk_binary` | interno | **`L27/27`** | `100.0%` | **`90.6%`** | `90.6%` | `+0.0 pts` | **`0.0%`** |

## Cómo agregar un benchmark público nuevo

1. Agrégalo en `configs/benchmarks.yaml` con `enabled: true`.
2. Descárgalo (sin `pyarrow`): `uv run python data/fetch_benchmark.py --benchmark <id>`.
3. Corre: `uv run python scripts/run_benchmark.py --tasks <id>` (reutiliza cachés previos).

## Cómo agregar un modelo nuevo (ej. `llama3_8b` o `deepseek_moe`)

1. Implementa `src/extractors/<modelo>.py` con `extract_<modelo>_sweep_states(...)`.
2. Activa `enabled: true` en `configs/models.yaml`.
3. Corre: `uv run python scripts/run_benchmark.py --models <modelo>`.

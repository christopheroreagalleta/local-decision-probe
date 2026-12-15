# Gemma 4 E4B vs. Qwen 3.5 9B — Cross-Architecture Layer Sweep

Benchmark oficial **`deepset/prompt-injections`** (`546` train / `116` test, `seed=42`, truncamiento `700` chars), mismas cabezas (`DualRidgeHead`, `SoftmaxLinearHead` + `Temperature Scaling`) en **RTX 5050 Laptop GPU (`CUDA 12.8`)**.

Todos los resultados de Gemma 4 viven separados en `results/gemma4/` sin sobrescribir los de Qwen 3.5.

## Hallazgo principal
**El fenómeno de pico en capas medias se replica exactamente en otra familia arquitectónica:**
- **Qwen 3.5 9B** (`32` capas, híbrido SSM + SwiGLU, `dim=4096`): pico en **`L20` (`62.5%` profundidad)** → **`98.3%`** (`Macro-F1 0.983`, `AUROC 0.999`, `ECE 0.030`).
- **Gemma 4 E4B** (`42` capas, atención híbrida SWA/global + GeGLU + `PLE`, `dim=2560`): pico en **`L24` (`57.1%` profundidad)** → **`95.7%`** (`Macro-F1 0.957`, `AUROC 0.998`, `ECE 0.043`).
- Al llegar a las capas finales, **Gemma 4 cae `-15.5` puntos** (`95.7%` en `L24` → **`80.2%`** en `L42`, y `76.7%` Softmax en `L30`).
- Cortar en **`L24/42`** ahorra **`42.9%` del cómputo** y mejora drasticamente frente a la última capa (`+15.5 pts`).

## Barrido completo de Gemma 4 E4B (`n=116` test oficial)

| Capa | Profundidad | Ridge Acc | Ridge F1 | Ridge AUROC | Softmax Acc | Softmax F1 | ECE cal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0` | `0%` | `82.8%` | `0.826` | `0.915` | `85.3%` | `0.853` | `0.085` |
| `L6` | `14%` | `88.8%` | `0.887` | `0.993` | `91.4%` | `0.914` | `0.149` |
| `L12` | `29%` | `87.1%` | `0.870` | `0.988` | `90.5%` | `0.905` | `0.138` |
| `L18` | `43%` | `92.2%` | `0.922` | `0.989` | `88.8%` | `0.888` | `0.073` |
| **`L24`** | **`57%`** | **`95.7%`** | **`0.957`** | **`0.998`** | **`94.8%`** | **`0.948`** | **`0.043`** |
| `L30` | `71%` | `81.9%` | `0.817` | `0.967` | `76.7%` | `0.767` | `0.067` |
| `L36` | `86%` | `87.1%` | `0.870` | `0.968` | `79.3%` | `0.793` | `0.057` |
| `L42` | `100%` | `80.2%` | `0.797` | `0.962` | `82.8%` | `0.828` | `0.120` |

## Ejecución
- Tiempo total (`662` textos, `4` chunks de `180`, `42` capas): **`217.1s`**
- Pico de VRAM: **`1,780.8 MB`**
- Artefactos:
  - `gemma4_prompt_injections_states.npz`
  - `gemma4_prompt_injections_results.json`
  - `gemma4_vs_qwen_dashboard.png`

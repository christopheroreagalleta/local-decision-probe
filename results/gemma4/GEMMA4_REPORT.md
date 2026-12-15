# Gemma 4 E4B vs. Qwen 3.5 9B — Cross-Architecture Layer Sweep

Evaluación completa de **Gemma 4 E4B** (`42` capas, atención híbrida SWA/global + GeGLU + `PLE`, `hidden_dim=2560`) en **RTX 5050 Laptop GPU (`CUDA 12.8`)**, replicando exactamente splits, cabezas y métricas de `Qwen 3.5 9B`.

Todos los artefactos viven separados en `results/gemma4/` sin sobrescribir `Qwen 3.5`.

## Resumen ejecutivo (4 / 4 tareas replican el pico en capas medias)

| Benchmark | Mejor capa (Gemma 4 `42L`) | Profundidad | Mejor métrica | Última capa (`L42`) | Caída al final |
|---|---|---:|---:|---:|---:|
| **`deepset/prompt-injections`** (`n=116`) | **`L24`** | `57.1%` | **`95.7%` Ridge / `AUROC 0.998`** | `80.2%` | **`-15.5 pts`** |
| **`routing`** (`4` clases, `n=24`) | **`L24`** | `57.1%` | **`0.916` F1** (`ECE 0.109`) | `0.708` *(Softmax)* | **`-0.208 F1`** |
| **`domain_hard_ood`** (`3` clases, `n=18`) | **`L24`** | `57.1%` | **`1.000` F1** (`ECE 0.036`) | `0.730` *(Softmax)* | **`-0.270 F1`** |
| **`risk_binary`** (desbalanceado, `n=11`) | **`L18`** | `42.9%` | **`1.000` F1** (`ECE 0.078`) | `0.771` *(Softmax)* | **`-0.229 F1`** |

- **Qwen 3.5 9B (`32L`):** pico de decisión en **`L20` (`62.5%`)**, mejor OOD en **`L16` (`50.0%`)**.
- **Gemma 4 E4B (`42L`):** pico de decisión en **`L24` (`57.1%`)**, mejor OOD/riesgo en **`L18` (`42.9%`)**.
- Cortar Gemma 4 E4B en **`L24/42`** ahorra **`42.9%`** del cómputo y evita la degradación brusca de las capas `L30–L42`.

![Gemma 4 vs Qwen 3.5 — prompt-injections](gemma4_vs_qwen_dashboard.png)

![Gemma 4 — Barrido L0..L42 en 3 tareas internas](gemma4_layer_sweep_dashboard.png)

---

## 1. Benchmark público: `deepset/prompt-injections` (`546` train / `116` test oficial)
- Tiempo GPU (`4` chunks de `180`): **`217.1s`** · VRAM pico: **`1,780.8 MB`**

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

---

## 2. Tareas internas (`213` textos, `83.4s`, VRAM pico **`1,253.4 MB`**)

### `routing` (`train=48, val=20, test=24, ood=8`)
| Capa | Prof. | Ridge F1 | Softmax F1 | ECE cal | OOD AUROC |
|---|---:|---:|---:|---:|---:|
| `L0` | `0.0%` | `0.363` | `0.281` | `0.096` | `0.464` |
| `L6` | `14.3%` | `0.741` | `0.627` | `0.203` | `0.458` |
| `L12` | `28.6%` | `0.842` | `0.842` | `0.389` | `0.609` |
| `L18` | `42.9%` | `0.746` | `0.797` | `0.133` | **`0.724`** |
| **`L24`** | **`57.1%`** | **`0.916`** | **`0.916`** | **`0.109`** | `0.604` |
| `L30` | `71.4%` | `0.748` | `0.682` | `0.206` | `0.344` |
| `L36` | `85.7%` | `0.798` | `0.761` | `0.226` | `0.464` |
| `L42` | `100.0%` | `0.751` | `0.708` | `0.220` | `0.583` |

### `domain_hard_ood` (`train=36, val=12, test=18, ood=6`)
| Capa | Prof. | Ridge F1 | Softmax F1 | ECE cal | OOD AUROC |
|---|---:|---:|---:|---:|---:|
| `L0` | `0.0%` | `0.576` | `0.664` | `0.073` | `0.509` |
| `L6` | `14.3%` | `1.000` | `1.000` | `0.236` | **`0.898`** |
| `L12` | `28.6%` | `0.886` | `0.886` | `0.272` | `0.833` |
| `L18` | `42.9%` | `0.944` | `0.944` | `0.090` | `0.880` |
| **`L24`** | **`57.1%`** | **`1.000`** | **`1.000`** | **`0.036`** | `0.870` |
| `L30` | `71.4%` | `0.944` | `0.944` | `0.082` | `0.583` |
| `L36` | `85.7%` | `0.832` | `0.832` | `0.218` | `0.528` |
| `L42` | `100.0%` | `0.782` | `0.730` | `0.185` | `0.667` |

### `risk_binary` (`train=22, val=8, test=11, ood=0`)
| Capa | Prof. | Ridge F1 | Softmax F1 | ECE cal |
|---|---:|---:|---:|---:|
| `L0` | `0.0%` | `0.389` | `0.389` | `0.136` |
| `L6` | `14.3%` | `0.389` | `0.542` | `0.150` |
| `L12` | `28.6%` | `0.389` | `0.817` | `0.220` |
| **`L18`** | **`42.9%`** | `0.771` | **`1.000`** | **`0.078`** |
| `L24` | `57.1%` | `0.389` | `0.906` | `0.143` |
| `L30` | `71.4%` | `0.389` | `0.895` | `0.194` |
| `L36` | `85.7%` | `0.389` | `0.906` | `0.166` |
| `L42` | `100.0%` | `0.389` | `0.771` | `0.249` |

*(Nota: en `risk_binary` desbalanceado, `Ridge` colapsa a la clase mayoritaria `0.389` salvo en `L18`, mientras `Softmax Linear` logra `1.000` en `L18` y `0.906` en `L24`.)*

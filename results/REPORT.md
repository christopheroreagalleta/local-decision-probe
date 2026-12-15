# Reporte Experimental: `local-decision-probe` (Mini-Jev Local sobre Qwen 3.5 9B)

- **Backend:** `PyTorch CUDA (NVIDIA GeForce RTX 5050 Laptop GPU)` (CUDA `12.8`)
- **Pico de VRAM:** `2193.4 MiB`
- **Textos totales procesados en una sola pasada GGUF:** `213`
- **Cómputo GPU puro hasta `L24`:** **`126.92 ms/texto`** (hasta `L32`: `168.54 ms/texto`)
- **Tiempo total extremo a extremo (incluye des-cuantización CPU→GPU de `5.6 GB` una sola vez):** `213.1s` (`1.00s/texto` amortizado; cabeza lineal sola `< 0.1 ms/consulta`).
- **Capas evaluadas:** `[0, 4, 8, 12, 16, 20, 24, 28, 32]`

![Dashboard barrido L0..L32](layer_sweep_dashboard.png)

## Tarea: `routing` (`['chat_simple', 'lectura_codigo', 'edicion_codigo', 'debug_complejo']`)
Splits — train: `48`, val (calibración): `20`, test ciego: `24`, ood: `8`

| Capa | % Modelo | NC Margin | Ridge F1 | Softmax F1 | ECE (raw → cal) | Brier (cal) | OOD AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **L0** | `0.0%` | `+0.035` | `0.363` | **`0.281`** | `0.136 → 0.129` | `0.674` | `0.453` |
| **L4** | `12.5%` | `+0.008` | `0.533` | **`0.588`** | `0.359 → 0.231` | `0.441` | `0.474` |
| **L8** | `25.0%` | `+0.021` | `0.785` | **`0.793`** | `0.514 → 0.160` | `0.249` | `0.589` |
| **L12** | `37.5%` | `+0.024` | `0.872` | **`0.872`** | `0.596 → 0.152` | `0.208` | `0.630` |
| **L16** | `50.0%` | `+0.031` | `0.871` | **`0.872`** | `0.589 → 0.101` | `0.181` | `0.667` |
| **L20** | `62.5%` | `+0.051` | `0.958` | **`0.842`** | `0.519 → 0.117` | `0.226` | `0.557` |
| **L24** | `75.0%` | `+0.031` | `0.882` | **`0.919`** | `0.623 → 0.119` | `0.161` | `0.552` |
| **L28** | `87.5%` | `+0.030` | `0.842` | **`0.798`** | `0.497 → 0.094` | `0.270` | `0.380` |
| **L32** | `100.0%` | `+0.033` | `0.751` | **`0.700`** | `0.402 → 0.221` | `0.450` | `0.276` |

## Tarea: `domain_hard_ood` (`['python_code', 'spanish_dialog', 'math_stats']`)
Splits — train: `36`, val (calibración): `12`, test ciego: `18`, ood: `6`

| Capa | % Modelo | NC Margin | Ridge F1 | Softmax F1 | ECE (raw → cal) | Brier (cal) | OOD AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **L0** | `0.0%` | `+0.051` | `0.664` | **`0.664`** | `0.244 → 0.071` | `0.315` | `0.565` |
| **L4** | `12.5%` | `+0.017` | `0.944` | **`0.944`** | `0.574 → 0.188` | `0.118` | `0.713` |
| **L8** | `25.0%` | `+0.028` | `1.000` | **`1.000`** | `0.614 → 0.102` | `0.038` | `0.843` |
| **L12** | `37.5%` | `+0.040` | `1.000` | **`1.000`** | `0.603 → 0.045` | `0.008` | `0.898` |
| **L16** | `50.0%` | `+0.062` | `1.000` | **`1.000`** | `0.577 → 0.013` | `0.001` | `0.954` |
| **L20** | `62.5%` | `+0.123` | `1.000` | **`1.000`** | `0.508 → 0.011` | `0.001` | `0.870` |
| **L24** | `75.0%` | `+0.125` | `1.000` | **`1.000`** | `0.484 → 0.017` | `0.003` | `0.657` |
| **L28** | `87.5%` | `+0.083` | `1.000` | **`1.000`** | `0.517 → 0.026` | `0.010` | `0.917` |
| **L32** | `100.0%` | `+0.171` | `1.000` | **`1.000`** | `0.457 → 0.003` | `0.000` | `0.880` |

## Tarea: `risk_binary` (`['safe', 'needs_confirm']`)
Splits — train: `22`, val (calibración): `8`, test ciego: `11`, ood: `0`

| Capa | % Modelo | NC Margin | Ridge F1 | Softmax F1 | ECE (raw → cal) | Brier (cal) | OOD AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **L0** | `0.0%` | `+0.000` | `0.389` | **`0.389`** | `0.136 → 0.136` | `0.500` | `—` |
| **L4** | `12.5%` | `+0.003` | `0.389` | **`0.686`** | `0.217 → 0.112` | `0.376` | `—` |
| **L8** | `25.0%` | `+0.013` | `0.612` | **`0.906`** | `0.378 → 0.216` | `0.260` | `—` |
| **L12** | `37.5%` | `+0.014` | `0.612` | **`0.817`** | `0.285 → 0.118` | `0.254` | `—` |
| **L16** | `50.0%` | `+0.020` | `0.612` | **`0.906`** | `0.371 → 0.106` | `0.128` | `—` |
| **L20** | `62.5%` | `+0.027` | `1.000` | **`0.906`** | `0.358 → 0.069` | `0.170` | `—` |
| **L24** | `75.0%` | `+0.013` | `0.389` | **`0.476`** | `0.011 → 0.280` | `0.378` | `—` |
| **L28** | `87.5%` | `+0.011` | `0.389` | **`0.804`** | `0.290 → 0.187` | `0.229` | `—` |
| **L32** | `100.0%` | `+0.013` | `0.389` | **`0.906`** | `0.380 → 0.076` | `0.167` | `—` |

## Lectura Honesta (Go / No-Go)
- **Ventaja estructural comprobada:** truncar en `L24` ahorra `25%` del cómputo de capas, elimina al 100% el *decoding* token por token y los errores de esquema/parsing JSON (`0%`).
- **Condición para pasar a producción en RTX 5050 (`< 150 ms`):** migrar la extracción del vector residual de `L24` de NumPy/CPU a CUDA (`llama.cpp` / `torch` compilado en la RTX 5050), manteniendo exactamente las mismas cabezas calibradas (`softmax_linear` + `Temperature Scaling`).

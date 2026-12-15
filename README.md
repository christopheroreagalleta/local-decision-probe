# `local-decision-probe` (Mini-Jev Local sobre `Qwen 3.5 9B`)

Experimento independiente para medir qué tan robusto, calibrado y rápido es truncar **`Qwen 3.5 9B (.gguf)`** en capas intermedias (**`L0, L4, L8, L12, L16, L20, L24, L28, L32`**) y conectar cabezas lineales calibradas que devuelvan `(decisión_tipada, probabilidad_calibrada)` en vez de generar texto.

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

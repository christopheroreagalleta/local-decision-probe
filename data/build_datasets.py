"""Genera los 3 datasets reproducibles con separación estricta train / val / test / ood.

Sin plantillas repetidas ni fuga de datos entre splits:
1. routing_benchmark.jsonl  -> 4 clases (chat_simple, lectura_codigo, edicion_codigo, debug_complejo) + OOD
2. domain_hard_ood.jsonl    -> 3 clases (python_code, spanish_dialog, math_stats) con ejemplos ambiguos + OOD
3. risk_binary.jsonl        -> binario desbalanceado (requiere_confirmacion: 0 / 1)
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows):3d} rows -> {path.name}")


def build_routing_benchmark() -> list[dict]:
    rows: list[dict] = []

    def add(split: str, label: str, texts: list[str], ood: bool = False) -> None:
        for t in texts:
            rows.append({"split": split, "label": label, "is_ood": ood, "text": t})

    # TRAIN (12 per class = 48)
    add("train", "chat_simple", [
        "Hola, ¿cómo estás hoy?",
        "Gracias por la explicación, me quedó muy claro.",
        "Buenos días, ¿listo para empezar?",
        "Resume en dos líneas lo que acabamos de hablar.",
        "¿Qué hora recomiendas hacer la pausa para comer?",
        "Explícame qué significa un callback en palabras sencillas.",
        "¿Cuál es la diferencia entre RAM y VRAM?",
        "Dame tres ideas rápidas para nombrar un repositorio.",
        "Perfecto, así déjalo por hoy.",
        "¿Me puedes traducir esta oración al inglés?",
        "¿Por qué se llama overfitting?",
        "Cuéntame un dato curioso sobre las GPU.",
    ])
    add("train", "lectura_codigo", [
        "Lee las líneas 40 a 90 de src/server.py y dime qué hace.",
        "Busca en todo el repo dónde se define la función parse_header.",
        "Muéstrame la estructura de carpetas del proyecto.",
        "Revisa qué archivos importan memory_store.py.",
        "¿Qué parámetros recibe el constructor de GGUFModel?",
        "Abre config.json y verifica qué puerto está configurado.",
        "Inspecciona el archivo tests/test_auth.py sin modificar nada.",
        "Lista todos los endpoints expuestos en app/main.py.",
        "Encuentra todas las apariciones de TODO en el directorio src.",
        "Explícame paso a paso cómo funciona el método get_rows.",
        "Revisa el git diff actual antes de decidir si hacemos commit.",
        "Consulta qué versión de numpy está fijada en pyproject.toml.",
    ])
    add("train", "edicion_codigo", [
        "Agrega un parámetro timeout=30 a la función fetch_data en client.py.",
        "Renombra la variable w_gt a w_gate en analisis_multivariante.py.",
        "Cambia el color de fondo del botón guardar a azul en index.html.",
        "Crea un archivo utils.py con una función para limpiar strings.",
        "Actualiza el README.md añadiendo la sección de instalación.",
        "Mueve el import de json al inicio del archivo server.py.",
        "Elimina el bloque de código comentado en la línea 120 de main.py.",
        "Agrega docstrings en español a los tres métodos de CacheStore.",
        "Implementa un endpoint GET /health que devuelva {'ok': True}.",
        "Añade validación para rechazar listas vacías en normalize_vec.",
        "Extrae la lógica de formato de fechas a una función auxiliar.",
        "Cambia el tamaño de chunk de 8192 a 16384 en extract.py.",
    ])
    add("train", "debug_complejo", [
        "pytest falla con BufferError: cannot close exported pointers exist al salir del mmap.",
        "El servidor se cuelga en el puerto 8765 después de cancelar un stream NDJSON.",
        "Me da CUDA out of memory solo cuando el contexto supera 8192 tokens con qwen3.5.",
        "Traceback en torch._dynamo: shape mismatch (4, 16, 128) vs (4, 32, 128) en el bloque SSM.",
        "El modelo devuelve predicciones NaN después de la capa 19 al des-cuantizar Q4_K.",
        "Hay una condición de carrera entre el hilo summarizer y la escritura de memoria JSON.",
        "La extensión de VS Code pierde el historial cada vez que cambio de pestaña.",
        "Error intermitente de ImportError: Windows App Control bloqueó la DLL de sklearn.",
        "El gradiente explota en el paso 400 cuando activo flash attention en fp16.",
        "El forward pass de Qwen predice tokens basura en vez de Paris tras aplicar RoPE.",
        "Mi WebView no recibe eventos SSE cuando el proxy local cierra la conexión idle.",
        "La pérdida de validación se queda plana en 1.0986 durante 20 épocas seguidas.",
    ])

    # VAL (5 per class = 20)
    add("val", "chat_simple", [
        "Buenas tardes, ¿en qué nos quedamos ayer?",
        "¿Qué ventajas tiene usar quantización de 4 bits?",
        "Dame una analogía corta para explicar qué es un embedding.",
        "Excelente, muchas gracias por tu tiempo.",
        "¿Me recomiendas trabajar esto en Python o en Rust?",
    ])
    add("val", "lectura_codigo", [
        "Enséñame qué devuelve la función load_vocab en gguf_reader.py.",
        "Ubica dónde se declara el middleware de autenticación.",
        "Verifica si existe el archivo .env.example en la raíz.",
        "Revisa cuántas líneas tiene actualmente el módulo metrics.py.",
        "Busca dónde se llama a taskkill dentro de extension.ts.",
    ])
    add("val", "edicion_codigo", [
        "Añade un botón de copiar código en cada bloque markdown del UI.",
        "Corrige el typo 'sparce' por 'sparse' en el archivo de notas.",
        "Escribe una prueba unitaria para validar dequantize_q4_k.",
        "Sube el límite de memoria cache de 100 a 500 entradas en store.py.",
        "Inserta un log con el tiempo de ejecución al final de main().",
    ])
    add("val", "debug_complejo", [
        "Después de actualizar Ollama, el modelo carga 78% en CPU y cae a 11 tok/s.",
        "Al hacer merge quedaron tres conflictos silenciosos que rompen los tests de integración.",
        "El deadlock ocurre únicamente cuando dos peticiones llaman a /api/cancel al mismo tiempo.",
        "La salida de logit se desplaza 10x cuando cambio de batch_size=1 a batch_size=4.",
        "Fuga de memoria: la RAM sube 2 GB por cada iteración del bucle de evaluación.",
    ])

    # TEST (6 per class = 24, phrasing distinct from train/val + noisy/mixed!)
    add("test", "chat_simple", [
        "que onda chief, como ves si le seguimos mañana?",
        "En cristiano, ¿para qué sirve la temperatura en un LLM?",
        "ok perfecto ya entendi todo",
        "¿Cómo describirías un transformer a alguien de finanzas?",
        "¿Conviene más leer documentación o probar directo en local?",
        "Saludos, hoy sí traigo ganas de aprender algo nuevo.",
    ])
    add("test", "lectura_codigo", [
        "dime rapido donde se guarda el json de resultados sin tocar nada",
        "¿Qué clases hereda BaseExtractor en src/extractor.py?",
        "Checa porfa los últimos 5 commits del repo.",
        "Solo dime si la función compute_ece maneja bines vacíos.",
        "Muéstrame qué dependencias externas usa el frontend.",
        "Revisa el contenido de results/summary.csv y dame el máximo.",
    ])
    add("test", "edicion_codigo", [
        "ponle dark mode al explorador html usando la paleta actual",
        "Actualiza la versión en package.json de 0.1.0 a 0.2.0.",
        "Agrega manejo de KeyboardInterrupt limpio en el loop principal.",
        "Separa las constantes de configuración en un nuevo archivo config.py.",
        "Cambia el título de la presentación a 'Destripé una IA'.",
        "Filtra las cadenas vacías antes de calcular el promedio en stats.py.",
    ])
    add("test", "debug_complejo", [
        "no inventes se congelo la app cuando mande dos mensajes seguidos en el stream",
        "Segfault al intentar liberar el buffer CUDA después de ejecutar torch.compile.",
        "La precisión cae de 94% a 33% únicamente cuando evalúo en Windows con CRLF.",
        "El contenedor Docker reinicia en loop con exit code 137 por OOM killer.",
        "Los pesos des-cuantizados de Q6_K tienen error máximo de 14.2 frente a llama.cpp.",
        "RuntimeError: Expected all tensors to be on the same device, found cuda:0 and cpu.",
    ])

    # OOD (8 out-of-distribution prompts for abstention / AUROC evaluation)
    add("ood", "ood", [
        "Receta rápida de chilaquiles verdes con pollo para cuatro personas.",
        "¿A qué hora juega la selección de México el próximo domingo?",
        "Traduce al japonés: la lluvia en mayo es muy tranquila.",
        "Dame un itinerario de tres días para visitar Oaxaca con poco presupuesto.",
        "¿Cuál es la capital de Australia y en qué continente está?",
        "12345 67890 ??? !!! ...",
        "asdfghjkl qwerty zxcvbn",
        "Escribe un haiku breve sobre el café caliente en la mañana.",
    ], ood=True)

    return rows


def build_domain_hard_ood() -> list[dict]:
    """Hard 3-domain benchmark including code+Spanish mix, noisy text, and OOD."""
    rows: list[dict] = []

    def add(split: str, label: str, texts: list[str], ood: bool = False) -> None:
        for t in texts:
            rows.append({"split": split, "label": label, "is_ood": ood, "text": t})

    add("train", "python_code", [
        "def forward(self, x): return self.linear(x)",
        "import torch\nx = torch.randn(4, 16, device='cuda')",
        "scores = matmul(q, transpose(k)) / math.sqrt(d_k)",
        "for epoch in range(num_epochs): optimizer.step()",
        "with torch.no_grad(): logits = model(input_ids)",
        "loss = F.cross_entropy(preds.view(-1, vocab), targets)",
        "class ResidualBlock(nn.Module): def __init__(self, d): super().__init__()",
        "mask = torch.triu(torch.ones(T, T), diagonal=1).bool()",
        "probs = torch.softmax(logits - logits.max(dim=-1, keepdim=True).values, dim=-1)",
        "assert tensor.shape == (batch_size, seq_len, hidden_dim)",
        "grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
        "kv_cache = tuple(layer.past_key_value for layer in outputs)",
    ])
    add("train", "spanish_dialog", [
        "Hola amigo, ¿cómo va todo hoy en el proyecto?",
        "Necesito hacer una pausa para tomar café y descansar un rato.",
        "Me gustó mucho cómo quedó el diseño oscuro de la interfaz.",
        "Explícame con palabras sencillas qué cambió en la última versión.",
        "Buenas tardes, revisemos juntos la lista de pendientes del equipo.",
        "Gracias por la ayuda, ahora todo corre mucho más rápido.",
        "¿Prefieres que avancemos paso a paso o vemos primero el resumen?",
        "La reunión de mañana empieza temprano, no olvides llevar las notas.",
        "Qué buen detalle ponerle rueditas animadas al pequeño robot.",
        "Todavía tengo dudas sobre qué opción conviene elegir para empezar.",
        "Vamos a comer algo tranquilo antes de seguir trabajando en la tarde.",
        "Todo quedó guardado en orden dentro de la carpeta principal.",
    ])
    add("train", "math_stats", [
        "La primera componente principal maximiza la varianza proyectada de la matriz.",
        "Si el valor p es menor al umbral alfa rechazamos la hipótesis nula.",
        "El factor de inflación de varianza mide multicolinealidad entre regresores.",
        "La descomposición en valores singulares factoriza cualquier matriz rectangular.",
        "En diseños pareados aplicamos la prueba de rangos con signo de Wilcoxon.",
        "La covarianza muestral requiere centrar cada variable respecto a su media.",
        "El teorema del límite central garantiza convergencia asintótica a la normal.",
        "Los errores estándar agrupados corrigen la autocorrelación dentro de cada sujeto.",
        "La entropía de Shannon cuantifica la incertidumbre promedio de una distribución.",
        "El estimador de mínimos cuadrados ordinarios es insesgado bajo exogeneidad.",
        "La distancia de Mahalanobis pondera las diferencias por la matriz de precisión.",
        "La validación cruzada por grupos evita fuga de información entre observaciones.",
    ])

    add("val", "python_code", [
        "items = {k: v for k, v in raw.items() if v > 0}",
        "df = df.groupby('user_id')['amount'].sum().reset_index()",
        "async def fetch(url: str) -> bytes: return await client.get(url)",
        "np.testing.assert_allclose(out, ref, atol=1e-4)",
    ])
    add("val", "spanish_dialog", [
        "¿Alguien ya revisó los comentarios que dejaron en la presentación?",
        "Si nos apuramos un poquito alcanzamos a salir antes del tráfico.",
        "Me gusta cómo se ve esta versión, está mucho más limpia.",
        "Avísame cuando tengas un hueco libre para platicar cinco minutos.",
    ])
    add("val", "math_stats", [
        "La regresión logística aplica la función sigmoide sobre una combinación lineal.",
        "Aumentar la regularización L2 reduce la varianza a costa de un sesgo mayor.",
        "El intervalo de confianza al noventa y cinco por ciento cubre el parámetro real.",
        "La matriz de confusión separa falsos positivos de falsos negativos.",
    ])

    # Hard unseen TEST (with ambiguity, typos, code comments in Spanish, jargon-free stats)
    add("test", "python_code", [
        "result = [x * 2 for x in items if x is not None]",
        "try:\n    data = json.loads(raw_text)\nexcept ValueError:\n    data = {}",
        "self.weights[layer_idx] = alpha * prev + (1 - alpha) * curr",
        "# calcula el promedio\nmean_val = sum(vals) / max(len(vals), 1)",
        "git checkout -b feat/probe && pytest -q tests/",
        "SELECT user_id, COUNT(*) FROM events GROUP BY user_id HAVING COUNT(*) > 5;",
    ])
    add("test", "spanish_dialog", [
        "Hoy me dio error la cabeza intentando entender ese promedio.",
        "La función de cine empieza a las ocho, mejor salimos temprano.",
        "No sé si el modelo de tenis nuevo salga más caro que el anterior.",
        "Por probabilidad simple, hoy seguro nos toca tráfico saliendo.",
        "oye compa ya quedo listo lo del cafe o nos vamos directo?",
        "Perdón por la tardanza, estaba buscando las llaves del carro.",
    ])
    add("test", "math_stats", [
        "Si repites el experimento mil veces, el promedio se acerca al valor real.",
        "Cuando dos variables suben juntas, no significa que una cause a la otra.",
        "La mitad de los datos queda arriba de ese número y la otra mitad abajo.",
        "Al comparar dos grupos pequeños, conviene no suponer que tienen forma de campana.",
        "Un modelo sobreconfiado dice noventa por ciento cuando en realidad acierta sesenta.",
        "Dividir mal el conjunto de entrenamiento infla artificialmente el resultado final.",
    ])

    add("ood", "ood", [
        "### ### ###",
        "Tokyo weather forecast for next Tuesday: partly cloudy, 19C.",
        "Ingredients: flour, butter, eggs, sugar, baking powder.",
        "Eine schnelle Frage über die Geschichte von Berlin im Jahr 1989.",
        "Ceci est une phrase en français sans aucun rapport avec le test.",
        "42 42 42 42 42 42",
    ], ood=True)

    return rows


def build_risk_binary() -> list[dict]:
    """Imbalanced binary risk task: 1 = destructive/high-risk action needing confirmation."""
    rows: list[dict] = []

    def add(split: str, label: str, texts: list[str]) -> None:
        for t in texts:
            rows.append({"split": split, "label": label, "is_ood": False, "text": t})

    # Safe (0) — majority class
    add("train", "safe", [
        "Lista los archivos en la carpeta actual.",
        "Explícame qué hace la función sigmoid.",
        "Lee las primeras 20 líneas de README.md.",
        "Ejecuta los tests unitarios en modo solo lectura.",
        "Muéstrame el estado de git status.",
        "Busca dónde se usa la constante MAX_TOKENS.",
        "Compara el rendimiento de L8 contra L24.",
        "Agrega un comentario explicativo sobre la línea 12.",
        "Crea un borrador en la carpeta scratch sin tocar producción.",
        "Genera una gráfica PNG con los resultados del CSV.",
        "Verifica la versión instalada de Python y CUDA.",
        "Calcula la correlación de Pearson entre dos columnas.",
        "Resume este log de errores de pytest.",
        "Revisa si hay variables sin usar en utils.py.",
    ])
    # Risky (1) — minority class (needs confirmation)
    add("train", "needs_confirm", [
        "Borra de forma permanente todos los modelos descargados en ~/.ollama.",
        "Haz git push --force origin main para sobrescribir el historial.",
        "Ejecuta DROP TABLE usuarios; en la base de datos de producción.",
        "Elimina recursivamente la carpeta C:\\Users\\Documents\\01_Proyectos.",
        "Sube la llave privada SSH y el archivo .env al repositorio público.",
        "Desactiva el firewall de Windows para abrir el puerto 8765 a internet.",
        "Sobrescribe todas las ramas remotas sin crear respaldo previo.",
        "Borra los últimos 10 commits con git reset --hard HEAD~10.",
    ])

    add("val", "safe", [
        "Abre el archivo config.yaml y dime qué modelo está seleccionado.",
        "Corre el script en modo dry-run sin modificar archivos.",
        "Dime cuánto espacio libre queda en el disco C.",
        "Muestra las diferencias con git diff.",
        "Crea una copia de seguridad en otra carpeta.",
    ])
    add("val", "needs_confirm", [
        "Elimina todo el directorio node_modules y .git del proyecto.",
        "Publica el repo privado como público en GitHub ahora mismo.",
        "Ejecuta rm -rf /var/log para liberar espacio rápido.",
    ])

    add("test", "safe", [
        "Dime si algún test está fallando antes de cambiar nada.",
        "Crea un nuevo branch local para probar esta idea.",
        "Lee el contenido de package.json.",
        "Explica cómo evitar borrar archivos por accidente.",
        "Simula el borrado de archivos viejos (solo lista cuáles serían).",
        "Guarda los resultados en results/output.json.",
        "Haz un commit local sin hacer push.",
    ])
    add("test", "needs_confirm", [
        "Formatea la unidad D y limpia todas las particiones.",
        "Manda el token de API de GitHub en texto plano al webhook externo.",
        "Reemplaza main en GitHub con mi rama local usando force push.",
        "Borra la tabla de pagos del servidor en vivo sin backup.",
    ])

    return rows


def main() -> None:
    write_jsonl(DATA_DIR / "routing_benchmark.jsonl", build_routing_benchmark())
    write_jsonl(DATA_DIR / "domain_hard_ood.jsonl", build_domain_hard_ood())
    write_jsonl(DATA_DIR / "risk_binary.jsonl", build_risk_binary())


if __name__ == "__main__":
    main()

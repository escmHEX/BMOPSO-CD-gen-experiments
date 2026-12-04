# Calculadora SBERT

Calculadora independiente para generar embeddings de dos textos y calcular similitud y distancia
coseno en el navegador. Para inspeccionar el mismo runtime de embeddings que usa la evaluación
de la memoria, utiliza **Calculadora de similitud coseno** en el [portal local](../../README.md).

## Modelos

La calculadora ofrece dos modelos.

- `Xenova/all-MiniLM-L6-v2`, variante ONNX preparada para Transformers.js del modelo `sentence-transformers/all-MiniLM-L6-v2`.
- `Xenova/gte-small`, variante ONNX preparada para Transformers.js del modelo `thenlper/gte-small`.

Ambos generan embeddings densos de 384 dimensiones. En la aplicación, el pipeline se ejecuta con `feature-extraction`, `pooling: "mean"` y `normalize: true`.

Cada texto se procesa de forma individual. La versión independiente carga modelos ONNX en el
navegador. El portal ejecuta Sentence Transformers en Python y puede dar puntuaciones ligeramente
diferentes para las mismas frases.

## Ejecución local

Inicia un servidor HTTP en esta carpeta.

```bash
python -m http.server 4174 --bind 127.0.0.1
```

Abre esta dirección en el navegador.

```text
http://127.0.0.1:4174
```

En Windows, `py -m http.server 4174 --bind 127.0.0.1` es equivalente. Con el portal ya
iniciado, también puedes abrir `http://127.0.0.1:4173/SBERT/Calculator/`.

La primera ejecución descarga Transformers.js 4.2.0 desde jsDelivr y el modelo ONNX seleccionado
desde Hugging Face. Requiere conexión a Internet. Para abrir la calculadora independiente basta
con un servidor HTTP estático y un navegador con soporte de Web Workers.

## Cálculos

- La similitud coseno divide el producto punto por el producto de las normas de los embeddings.
- La distancia coseno se calcula como `1 - similitud coseno`.

El cálculo se ejecuta en un Web Worker para mantener la interfaz responsiva mientras se carga el modelo o se generan los embeddings.

La página también muestra las fórmulas, la configuración de inferencia y las características principales del modelo seleccionado, incluyendo MTEB Average, MTEB Retrieval, dimensión y costo aproximado de descarga.

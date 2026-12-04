# Calculadora SBERT

Compara dos textos en el navegador con similitud y distancia coseno. Para usar los modelos Python
de la memoria, abre **Calculadora SBERT** en el [portal local](../../README.md).

## Modelos

La calculadora ofrece dos modelos.

- `Xenova/all-MiniLM-L6-v2`, variante ONNX preparada para Transformers.js del modelo `sentence-transformers/all-MiniLM-L6-v2`.
- `Xenova/gte-small`, variante ONNX preparada para Transformers.js del modelo `thenlper/gte-small`.

Ambos generan vectores de 384 dimensiones con `feature-extraction`, `pooling: "mean"` y
`normalize: true`. Las versiones ONNX del navegador y los modelos Python del portal pueden dar
puntuaciones ligeramente diferentes para las mismas frases.

## Ejecución local

En Ubuntu, ejecuta este comando en Bash desde la carpeta de la calculadora.

```bash
python -m http.server 4174 --bind 127.0.0.1
```

En Windows, ejecuta `py -m http.server 4174 --bind 127.0.0.1` en PowerShell desde esa carpeta.
Abre [la calculadora](http://127.0.0.1:4174/) y pega un texto en cada campo. Si el portal ya
está abierto, puedes usar [la calculadora desde el mismo servidor](http://127.0.0.1:4173/SBERT/Calculator/).

La primera ejecución descarga Transformers.js 4.2.0 desde jsDelivr y el modelo ONNX seleccionado
desde Hugging Face. Requiere conexión a Internet. Para abrir la calculadora independiente basta
con un servidor HTTP estático y un navegador con soporte de Web Workers.

## Cálculos

- La similitud coseno divide el producto punto por el producto de las normas de los embeddings.
- La distancia coseno se calcula como `1 - similitud coseno`.

La ficha del modelo muestra su tamaño de descarga y sus métricas MTEB.

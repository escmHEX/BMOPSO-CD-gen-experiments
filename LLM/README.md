# Uso del portal de experimentos

Completa la [instalación y verificación](../README.md#instalación) y abre el
[portal local](http://127.0.0.1:4173/LLM/). El **texto de referencia** es el mensaje con el que se
comparan los resultados. Una **plantilla** es la instrucción que se rellena antes de enviarla al
modelo. En BMOPSO-CD, sus partes principales son el rol de quien escribe, el tema y la acción.
SBERT convierte cada texto en números para comparar su significado. La **fidelidad** mide la similitud
con la referencia. La **diversidad** mide cuánto se diferencian los resultados entre sí.

## Qué hace cada herramienta

| Herramienta del menú | Qué hace | Cuándo usarla |
| --- | --- | --- |
| Evaluador de plantillas | Prueba instrucciones para cambiar una parte del prompt y muestra qué sugerencias pasan las reglas. | Previsualiza la instrucción, ajusta la plantilla y compara la tasa de respuestas válidas. |
| Probar evaluación de soluciones | Genera mensajes a partir de prompts de ejemplo y calcula su fidelidad y diversidad. | Revisa cómo se puntúan los mensajes. Puedes medir diversidad entre textos generados o entre prompts. |
| Estrategia de gen. de pob. inicial | Construye el primer conjunto de prompts y mensajes desde una referencia con la estrategia híbrida v7. | Sigue las frases clave, las listas de roles, temas y acciones, y los mensajes al final de la inicialización. |
| Comparación de estrategias de gen. de pob. inicial | Ejecuta la etapa de inicialización de la estrategia híbrida, EVOLMD y EVOLMD-MO con el mismo presupuesto. | Compara la fidelidad y diversidad de los primeros mensajes, además del tiempo y las llamadas al modelo. |
| Comparación operador turbulencia | Prueba cambios en una parte del prompt con un LLM, WordNet y PPDB, o DistilBERT. | Mira cuántos cambios se aceptan y compara los mensajes con los del prompt original. |
| Comparador de propuestas | Ejecuta optimizadores completos y evalúa sus resultados con las mismas medidas de fidelidad y diversidad. | Configura una comparación entre métodos, revisa calidad y costo y descarga las salidas. |
| Obtención de texto de referencia | Agrupa textos parecidos de un archivo TSV y elige una muestra de representantes variados. | Prepara nuevas referencias de prueba y guárdalas para seleccionarlas en otras herramientas. |
| Calculadora SBERT | Mide la similitud y distancia entre dos textos a partir de su significado. | Pega dos frases para ver cómo las compara SBERT e inspeccionar los vectores que usó. |

Si quieres comprobar SBERT primero, abre **Calculadora SBERT** y compara dos frases en inglés.
Si quieres ejecutar el optimizador completo, empieza por la siguiente prueba.

## Primera corrida en el comparador

1. Abre **Comparador de propuestas** y selecciona un **Texto de referencia guardado**. Puedes usar
   `Diego, EVOLMD-MO - Ref. 3`.
2. En **Catálogo de propuestas**, deja seleccionada solo una instancia de **Binary MOPSO-CD**.
3. Elige `llama3.1:8b` en **Modelo Ollama**. Binary también usa `gemma4:e4b` para seleccionar frases
   clave en su configuración predeterminada. Fija **N individuos** en `2`, **Generaciones / iteraciones**
   en `1` y **K repeticiones** en `1`.
4. Pulsa **Ejecutar comparación**. Cuando termine, mira **Resumen por propuesta** y usa
   **Descargar datos** para guardar las salidas. Para volver a verla, pega su identificador en
   **Reanudar Run ID** y pulsa **Reanudar corrida**.

## Comparación final de la memoria

1. En **Comparador de propuestas**, usa **Texto de referencia guardado** para cargar uno de estos tres
   casos. Sus identificadores aparecen en [`data/reference_texts.json`](../data/reference_texts.json).

   | Orden en la memoria (§4.2.1) | Etiqueta en el portal | ID |
   | --- | --- | --- |
   | 1 | `BMOPSO-Ref1` | `bmopso-ref1-a14a75e8` |
   | 2 | `Diego, EVOLMD-MO - Ref. 1` | `diego-evolmd-mo-ref-1` |
   | 3 | `Diego, EVOLMD-MO - Ref. 3` | `diego-evolmd-mo-ref-3` |

   Para la tercera referencia elige `Diego, EVOLMD-MO - Ref. 3`, que conserva la redacción de
   la memoria, incluida la errata `udpated`. `Default - action center SMB` contiene una variante.

2. Para seguir el diseño del §4.5, crea una corrida independiente por texto con **Binary MOPSO-CD**,
   **EVOLMD** y **EVOLMD-MO**, `N = 100`, `G = 100` y **K repeticiones** = `3`. **Top K tabla**
   controla cuántos resultados se muestran. MESAP se ofrece para exploración adicional.
3. En **Configurar instancia** de Binary, comprueba que `experiment.frozen_components` contiene
   solo `role` (condición **CT_A**) y deja desmarcado **Sin enrutamiento (heuristicas base)**.
   Comprueba que las opciones `router.heuristics.*` conserven sus valores `true` de
   `configs/default.yaml`.
   Los valores de `mopso` de ese archivo coinciden con la Tabla 4.7 de la memoria (`alpha: 0.3`,
   `c1: 1.25`, `c2: 1.75`, `archive_multiplier: 0.7`, `leader_tournament_size: 5`,
   `omega_max: 0.9`, `omega_min: 0.4`, `p_tur_max: 0.08`, `p_tur_min: 0.02`).
4. Usa el modo **Comparación justa (secuencial)** al analizar costos. Desactiva **Actualizar repos
   antes de ejecutar** y registra las revisiones y los modelos utilizados. Conserva
   `runs/comparator/<runId>/summary.json`, las salidas por repetición y el archivo que ofrece
   **Descargar datos**.

Consulta las [métricas comunes](#métricas-comunes) para interpretar los resultados y sus diferencias
con la memoria.

## Selección de nuevas referencias

Los textos de la memoria ya están en **Texto de referencia guardado**. Para elegir otros, abre
**Obtención de texto de referencia** e indica un TSV UTF-8 con encabezados `tweetId` y `texto`. La
ruta predeterminada es `data/external/covid19_tweets/hydrated/10k_data.tsv`. Puedes indicar otro archivo
en el formulario.

El [corpus COVID-19 de Lamsal en IEEE DataPort](https://doi.org/10.21227/781w-ef42) publica
identificadores. Recuperar sus textos requiere acceso propio a la plataforma de origen y depende de la
disponibilidad de cada publicación. Las pruebas de instalación usan las referencias ya incluidas.

Si tienes los textos recuperados en `corpus.csv` con encabezados `tweetId,texto`, puedes preparar
un TSV desde ese archivo local. Los siguientes comandos se ejecutan desde la raíz del repositorio.

```bash
# Ubuntu
uv pip install --python .venv/bin/python -r requirements.dataset.txt
.venv/bin/python scripts/build_lamsal_covid_corpus.py --filtered --quality --format tsv \
  --cache-only --cache-source corpus.csv --output corpus.tsv
```

```powershell
# Windows
uv pip install --python .\.venv\Scripts\python.exe -r requirements.dataset.txt
.\.venv\Scripts\python.exe scripts\build_lamsal_covid_corpus.py --filtered --quality --format tsv `
  --cache-only --cache-source corpus.csv --output corpus.tsv
```

En el selector, indica `corpus.tsv` en **Ruta TSV** y pulsa **Obtener textos**. Puedes ver
los grupos y sus representantes, y usar **Guardar en referencias** para reutilizar
las referencias elegidas en otros módulos.

## Referencia técnica

### Conexión con Ollama

El evaluador usa Ollama en modo `openai` de forma predeterminada. Consulta los modelos en
`http://127.0.0.1:11434/v1/models` y genera texto en
`http://127.0.0.1:11434/v1/chat/completions`.

También admite LM Studio con modo `native` y base `http://127.0.0.1:1234`. Cada prueba
envía una solicitud independiente. El modo `native` usa `store: false` para mantener
las solicitudes separadas.

La interfaz llama a `POST /api/lm-studio/chat` y `POST /api/lm-studio/models` en el
servidor del portal. `llm_studio.py` adapta ambas operaciones al modo seleccionado.

### Evaluador de plantillas LLM

El evaluador sustituye los valores de la plantilla, llama al LLM local y analiza hasta
`num_candidates` líneas. Calcula embeddings de los candidatos y del objetivo, y muestra
la similitud y distancia coseno.

En el operador de influencia, el candidato debe respetar la longitud configurada, diferir
del componente actual y del objetivo, y cumplir las siguientes condiciones.

```text
cos(candidate, target) > cos(current, target) + eta
cos(candidate, target) < tau_target_copy
```

`tau_target_copy` vale `0.94` de forma predeterminada. Los candidatos que alcanzan ese
umbral se marcan como `semantic_copy_target`. Las líneas duplicadas se mantienen en la tabla
con la marca `duplicate_output`.

El resumen muestra tasa de éxito, mejor similitud promedio, mejora promedio y número de
candidatos válidos. La tasa de éxito incluye las ejecuciones sin candidatos analizables.

### Probar evaluación de soluciones

**Probar evaluación de soluciones** elige combinaciones de rol, tema y acción de un conjunto de ejemplos.
Rellena la plantilla, genera los mensajes con el modelo y calcula los objetivos
con `all-MiniLM-L6-v2` o `thenlper/gte-small`.

| Objetivo | Cálculo mostrado |
| --- | --- |
| `F1` | Similitud coseno del texto generado con la referencia |
| `F2` | Distancia coseno promedio a las demás soluciones. **Base diversidad F2** permite usar los textos generados o los prompts. |

El portal señala las soluciones no dominadas al maximizar ambos objetivos. Esta prueba
también muestra estimaciones basadas en el tiempo promedio medido. Para ver tiempos de
ejecuciones reales de los otros métodos, usa el **Comparador de propuestas**. La
estimación para EVOLMD-MO
considera Init Agent y Data Agent por solución y una probabilidad de mutación de `0.05`.
Para MESAP considera 3 llamadas por solución y un sobrecosto temporal de `18 %`.

### Comparador de propuestas

El portal unifica la evaluación de los textos generados por cada programa. La
[receta de comparación](#comparación-final-de-la-memoria) indica cómo
seleccionar los textos y las propuestas de la memoria.

| Propuesta | Repositorio local | Salidas usadas |
| --- | --- | --- |
| EVOLMD | `baselines/external/evolmd` | `data_final_evaluada.json` |
| EVOLMD-MO | `baselines/external/evolmd-mo` | `pareto_front.json` |
| MESAP | `baselines/external/mesap` | `population_final.json` |
| Binary MOPSO-CD | `baselines/external/binary-mopso-cd` | `pareto_front.json`, `final_selection_hybrid.json`, `evolucion_metricas.csv`, `llm_calls.jsonl` |

EVOLMD, EVOLMD-MO y MESAP son submódulos. El instalador clona `dev` de `escmHEX/BMOPSO-CD`
para Binary y escribe `baselines/comparator_config.local.json` con el Python de cada
propuesta. También prepara el índice PPDB de Binary en `data/turbulence/ppdb_index.sqlite`.

Los adaptadores en `baselines/comparator.py` ejecutan los `main.py` de los submódulos mediante
`baselines/bootstrap.py`, que prepara sus importaciones. Binary usa `python -m binary_mopso_cd`.
Las propuestas se conectan al servicio Ollama de `http://127.0.0.1:11434`.

Cada corrida guarda `summary.json`, la configuración y las salidas en
`runs/comparator/<runId>/`. **Descargar datos** permite extraer el material de la corrida
desde el portal.

#### Configuración y API

`baselines/comparator_config.json` define rutas de repositorios, ejecutables Python, entradas
de `PYTHONPATH`, módulos requeridos y valores predeterminados. `COMPARATOR_CONFIG_PATH`
permite cargar otro archivo. Para una instalación manual, comprueba el `pythonExecutable`
de cada propuesta y las rutas `models.ppdb.source_path` y `models.ppdb.index_path` de Binary.

Al consumir la API, `selectedProposalIds` indica las propuestas y
`proposalConfigs[proposalId].cliValues` define los argumentos configurables. El comparador
gestiona las semillas, la referencia y la ubicación de las salidas.

| Operación | Endpoint |
| --- | --- |
| Listar propuestas y sus dependencias | `GET /api/comparator/proposals` |
| Iniciar corrida | `POST /api/comparator/runs` |
| Consultar estado y progreso | `GET /api/comparator/runs/{runId}` |
| Cancelar | `POST /api/comparator/runs/{runId}/cancel` |

En el modo exploratorio, `proposalParallelism` controla cuántas propuestas ejecuta el
comparador simultáneamente. Los algoritmos conservan su propio paralelismo interno.
`timeoutMinutes` limita cuánto puede durar el proceso de cada propuesta.

#### Métricas comunes

El comparador usa SBERT `all-MiniLM-L6-v2` para calcular la fidelidad y la diversidad de
los textos finales. La fidelidad es la similitud coseno con la referencia. La diversidad
es la distancia coseno promedio respecto de las demás soluciones del conjunto.
`proxyObjectiveVector` guarda ambos valores y `comparableObjectiveVector` los lleva a
`[0,1]` mediante `(fidelidad + 1) / 2` y `diversidad / 2`. Las salidas conservan
también los objetivos nativos de cada propuesta.

En el esquema de métricas `4`, el conteo de no dominadas, HV, Contribution, Extent y Unary
Entropy se calculan sobre el frente no dominado comparable. HV usa el punto `[0,0]`.
Contribution se calcula sobre el frente combinado `P*`, con crédito repartido por igual
entre las propuestas que comparten un punto.

Esta versión usa 5 intervalos por eje para Unary Entropy. El §4.2.2 de la memoria describe
10. K-means Inertia usa hasta 5 grupos y divide la inercia por el número de embeddings.
Entity Entropy usa lemas de sustantivos, verbos y adjetivos extraídos por spaCy y divide la
entropía de Shannon por `log2(total de lemas)`.

`costSummary` resume el costo de la corrida y `proposal.cost` el de la propuesta. El registro
distingue el tiempo total, el tiempo del algoritmo, las llamadas a Ollama, el postprocesamiento
y la extracción de métricas. Conserva el tiempo informado por Ollama cuando está disponible,
los tokens de entrada y salida, las llamadas fallidas y el tiempo medio por llamada.

#### Repeticiones

Con `repetitionsK` mayor que 1, el comparador inicia procesos separados con semillas
`seed + indice_repeticion` y carpetas `rep-XXX`. En Binary se fija `experiment.runs = 1`
en cada proceso.

Cada repetición completada tiene el mismo peso en `proposal.metrics` y `proposal.cost`.
Las métricas opcionales solo se promedian en las repeticiones que las reportan.

- `totalRows`, `completedRows` y `nonDominatedRows` promedian los conteos por repetición.
- `hypervolume`, `extent` y `unaryEntropy` promedian resultados calculados sobre el frente
  de cada repetición. `contribution` se calcula sobre el frente combinado.
- `bestObjectiveVector`, `bestComparableObjectiveVector` y `bestDiagnosticObjectiveVector`
  promedian cada componente de los vectores reportados.
- `series` promedia métricas de las repeticiones por número de generación.
- `rows` y `selectedRows` concatenan filas y conservan `repetitionIndex` y `repetitionSeed`.

Los totales de costo se conservan en `costSummary` y en campos con sufijo `Total`, como
`llmCallsTotal`, `totalTokensTotal` y `processWallClockSecondsTotal`.
`llmAverageCallSeconds` divide `llmClientWallClockSecondsTotal` por `llmCallsTotal`.
`runtimeBreakdownTotal` acumula los tiempos por etapa.

`repetitions` y `metricsPaths` permiten consultar cada repetición. Si alguna falla, `error`
describe el faltante. Cuando todas fallan o se cancelan, se conservan los costos disponibles
de esos intentos.

### Simulación de iteración PSO

Activa **Simular iteración PSO** en **Componente semántico**. El simulador toma los primeros
`N individuos` de `LLM/data/pso-individuals.json`, que contiene 200 ejemplos. Recorre
`role`, `topic` y `action` y aplica el operador cuando el sorteo supera el umbral de cambio.
Los prompts se construyen con los componentes vigentes. Si cambia `role`, los operadores
posteriores de ese individuo reciben el rol actualizado.

Con influencia, el simulador sortea un objetivo entre `pbest` y el líder. Aplica el candidato
válido de mayor similitud con ese objetivo. Con turbulencia, usa el componente actual como
ancla y exige que `cos(candidate, current)` esté entre `turbulence_min` y `turbulence_max`,
que valen `0.55` y `0.9` en la configuración inicial. Entre los candidatos válidos elige
uno al azar. Ambos operadores validan longitud, coincidencias exactas y duplicados.

Una prueba puede hacer hasta `3 * N` llamadas al LLM. Con `N = 200`, el máximo es 600.
El resumen muestra componentes sorteados, cambios, candidatos válidos y errores. El total
de tiempo LLM suma las duraciones de las solicitudes. Con paralelismo, la suma puede superar
la duración de la corrida.

### Embeddings

`sbert_service.py` ejecuta Sentence Transformers en Python con `normalize_embeddings=True`.
La calculadora integrada llama a `POST /api/sbert/pair`. Las herramientas que solicitan
los vectores usan `POST /api/sbert/embeddings`.

El portal carga `sentence-transformers/all-MiniLM-L6-v2` o `thenlper/gte-small`. Los alias
`Xenova/all-MiniLM-L6-v2` y `Xenova/gte-small` se resuelven a sus equivalentes en Python.

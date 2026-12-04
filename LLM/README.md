# Portal de herramientas LLM

El portal permite inspeccionar los operadores semánticos, probar la evaluación de soluciones
y comparar propuestas con las métricas de la memoria. Completa la
[instalación del portal](../README.md#instalación), inicia `server.py` con su entorno virtual
y abre [http://127.0.0.1:4173/LLM/](http://127.0.0.1:4173/LLM/).

## Conexión con Ollama

El evaluador usa Ollama en modo `openai` de forma predeterminada. Consulta los modelos en
`http://127.0.0.1:11434/v1/models` y genera texto en
`http://127.0.0.1:11434/v1/chat/completions`.

También admite LM Studio con modo `native` y base `http://127.0.0.1:1234`. Cada prueba
envía una solicitud independiente. El modo `native` usa `store: false` para mantener
las solicitudes separadas.

La interfaz llama a `POST /api/lm-studio/chat` y `POST /api/lm-studio/models` en el
servidor del portal. `llm_studio.py` adapta ambas operaciones al modo seleccionado.

## Evaluador de plantillas LLM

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

## Prueba de evaluación de soluciones

**Probar evaluación de soluciones** genera ejemplos de `role`, `topic` y `action` a partir
de las referencias del catálogo. Rellena la plantilla determinista, llama al LLM generador
y calcula los embeddings con `all-MiniLM-L6-v2` o `thenlper/gte-small`.

| Objetivo | Cálculo mostrado |
| --- | --- |
| `F1` | Similitud coseno del texto generado con la referencia |
| `F2` | Distancia coseno promedio del texto generado respecto de las demás soluciones |

El portal señala las soluciones no dominadas al maximizar ambos objetivos. Esta prueba
también muestra estimaciones basadas en el tiempo promedio medido. Para EVOLMD-MO
considera Init Agent y Data Agent por solución y una probabilidad de mutación de `0.05`.
Para MESAP considera 3 llamadas por solución y un sobrecosto temporal de `18 %`.

## Comparador de propuestas

El portal unifica la evaluación de los textos generados por cada programa. La
[receta de comparación](../README.md#comparación-final-de-la-memoria) indica cómo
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

### Configuración y API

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

### Métricas comunes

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

### Repeticiones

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

## Simulación de iteración PSO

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

## Embeddings

`sbert_service.py` ejecuta Sentence Transformers en Python con `normalize_embeddings=True`.
La calculadora integrada llama a `POST /api/sbert/pair`. Las herramientas que solicitan
los vectores usan `POST /api/sbert/embeddings`.

El portal carga `sentence-transformers/all-MiniLM-L6-v2` o `thenlper/gte-small`. Los alias
`Xenova/all-MiniLM-L6-v2` y `Xenova/gte-small` se resuelven a sus equivalentes en Python.

# Experimentos BMOPSO-CD

Portal local de la memoria para estudiar los componentes de BMOPSO-CD y comparar propuestas con el mismo
texto de referencia. El portal prepara las ejecuciones, llama a los programas de cada propuesta y reúne
sus salidas y métricas. El [repositorio BMOPSO-CD](https://github.com/escmHEX/BMOPSO-CD/tree/dev)
contiene el optimizador y su CLI para ejecutar o modificar el algoritmo directamente.

## Requisitos

Los instaladores preparan **Python 3.13**. Los entornos cubiertos son **Ubuntu 24.04 LTS x86-64**
y **Windows x86-64 con PowerShell**. La instalación completa en macOS y ARM queda sin verificar.
El servidor y los adaptadores están escritos en Python. El servidor sirve directamente la
interfaz HTML, CSS y JavaScript que se abre en el navegador.

| Dependencia | Para qué se usa | Cómo se obtiene |
| --- | --- | --- |
| Git, `curl` en Ubuntu | Clonar el portal, los comparadores y descargar instaladores | Disponibles antes de comenzar |
| [uv](https://docs.astral.sh/uv/) | Crear el entorno del portal y uno separado para cada propuesta | Lo prepara el instalador |
| PyTorch, Transformers, Sentence Transformers, NLTK y spaCy | Embeddings y similitud con SBERT, modelos enmascarados, WordNet y análisis lingüístico | Dependencias de Python instaladas automáticamente. La preparación descarga los modelos de Hugging Face y recursos de NLTK |
| [Ollama](https://ollama.com/download) | Servir los modelos generativos en `http://127.0.0.1:11434` | Instálalo antes del portal en Windows. En Ubuntu el instalador lo prepara si hace falta |
| [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) | Descargar PPDB si el archivo local falta | Lo instala el script. Configura un token para que pueda descargar el dataset |
| [PPDB 2.0 S-all](https://aclanthology.org/P15-2070/) | Proponer paráfrasis o reemplazos léxicos en turbulencia. Binary usa un índice SQLite, el portal usa un índice JSON compacto | Descarga desde Kaggle o coloca una copia local en la ruta indicada abajo |

Se necesita Internet para clonar repositorios y descargar paquetes, modelos y datos. La descarga
comprimida de PPDB ocupa unos 585 MB y el archivo extraído unos 4 GB. Reserva espacio adicional para el
índice SQLite, los entornos y varios GB por modelo Ollama. Una GPU compatible con Ollama reduce los
tiempos de inferencia. Los costos de la memoria corresponden al equipo descrito en su §4.1.2.

## Instalación

### 1. Clonar la rama `dev`

En Windows, abre PowerShell en una carpeta de trabajo con ruta corta, por ejemplo `C:\src`, antes
de clonar. Algunos archivos de Transformers quedan varios niveles por debajo de `baselines/venvs/`.
Si `verify_install.py` indica que falta un archivo de Transformers en una ruta profunda, vuelve a
clonar en una carpeta corta y ejecuta el instalador allí.

```bash
git clone --branch dev --recurse-submodules https://github.com/escmHEX/BMOPSO-CD-gen-experiments.git
cd BMOPSO-CD-gen-experiments
```

EVOLMD, EVOLMD-MO y MESAP se obtienen como submódulos fijados a revisiones concretas. El instalador clona
`dev` de BMOPSO-CD en `baselines/external/binary-mopso-cd`. El comparador muestra ese motor como
**Binary MOPSO-CD**. La instalación del optimizador por separado solo se necesita si quieres trabajar
con su CLI fuera del portal.

### 2. Preparar PPDB

Para que el instalador descargue
[PPDB 2.0 S-all desde Kaggle](https://www.kaggle.com/datasets/cudawarrior/ppdb-2-0-s-all), abre
[la configuración de la API de Kaggle](https://www.kaggle.com/settings/api), elige
**Generate New Token** y copia el token. Configura `KAGGLE_API_TOKEN` en la misma terminal en la que vas
a ejecutar el instalador.

En Ubuntu, escribe `read -r -s -p 'Token de Kaggle: ' KAGGLE_API_TOKEN`, pega el token cuando se
solicite y luego ejecuta `export KAGGLE_API_TOKEN`. En PowerShell 7 o posterior, usa
`$env:KAGGLE_API_TOKEN = Read-Host 'Token de Kaggle' -MaskInput`.

En Windows PowerShell 5.1, guarda el token como único contenido del archivo `access_token` en
`%USERPROFILE%\.kaggle\`. La misma opción funciona con `~/.kaggle/access_token` en Ubuntu.
Sigue la
[guía de autenticación de Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)
y guarda el token fuera del repositorio.

Si ya tienes el archivo, puedes omitir la configuración de Kaggle. Extrae `ppdb-2.0-s-all` del
[ZIP del dataset](https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all) y déjalo en
`data/external/ppdb/ppdb-2.0-s-all`, sin extensión adicional.

En una instalación limpia de Ubuntu 24.04 bajo WSL, la descarga directa de Kaggle devolvió
`HTTP 404` y funcionó al usar `curl --http1.1 -4`. Si te ocurre, descarga y extrae el ZIP público
desde la raíz del clon con estos comandos.

```bash
mkdir -p data/external/ppdb
curl --http1.1 -4 -fsSL --retry 3 --output "$HOME/ppdb.zip" \
  https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all
python3 -m zipfile -e "$HOME/ppdb.zip" data/external/ppdb
```

Continúa con el paso 3. El instalador generará `data/turbulence/ppdb_index.sqlite` a partir del
archivo local. El índice JSON para las pruebas de turbulencia del portal viene en el repositorio.

### 3. Ejecutar el instalador

**Ubuntu**

```bash
bash scripts/install_ubuntu.sh
```

Si la cuenta no dispone de `sudo`, usa `bash scripts/install_ubuntu.sh --no-sudo`. Debes poder ejecutar
`git` y `curl`. Si Ollama falta, el script lo instala en `.local/ollama` y prepara
`.local/ollama-models/` para los pesos. Con una instalación estándar de Ollama, puedes iniciarlo con
`ollama serve` si el servicio local todavía no responde.

**Windows PowerShell**

Instala [Ollama para Windows](https://ollama.com/download/windows) y abre una nueva terminal.
Ejecuta `ollama --version` para confirmar que el CLI está disponible. El instalador del portal
reutiliza el servidor local en ejecución o inicia `ollama serve`.

En Windows se comprobó [Ollama 0.40.21](https://github.com/ollama/ollama/releases/tag/v0.40.21) con
`llama3.1:8b` y `gemma4:e4b`. La versión `0.30.10` usada en la memoria devolvió HTTP 500 al cargar
la etiqueta actual de `gemma4:e4b`. Si ocurre ese error, actualiza Ollama y repite la prueba de Binary.

```powershell
.\scripts\install_windows.ps1
```

Si PowerShell bloquea scripts locales, usa la política aprobada para tu equipo. Si puedes
habilitar scripts únicamente para ese proceso, el comando es
`powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1`.

En ambos sistemas se crea `.venv` para el portal y `baselines/venvs/` para los comparadores. Se genera
`baselines/comparator_config.local.json`, con las rutas de cada ejecutable. La preparación normal
descarga los modelos Ollama `llama3`, `llama3.1:8b` y `gemma4:e4b` y los recursos Python usados por los
distintos módulos. `llama3` es el modelo inicial del comparador y `llama3.1:8b` y `gemma4:e4b` se usan en
el enrutamiento de BMOPSO-CD. Usa `ollama list` para comprobar las etiquetas si gestionas los modelos a
mano.

### 4. Abrir y verificar el portal

Inicia el servidor desde la raíz del repositorio y deja esa terminal abierta.

```bash
# Ubuntu
.venv/bin/python server.py
```

```powershell
# Windows
.\.venv\Scripts\python.exe server.py
```

Abre [http://127.0.0.1:4173/LLM/](http://127.0.0.1:4173/LLM/). En otra terminal, desde la misma carpeta,
verifica el entorno.

```bash
# Ubuntu
.venv/bin/python scripts/verify_install.py --base-url http://127.0.0.1:4173
```

```powershell
# Windows
.\.venv\Scripts\python.exe scripts\verify_install.py --base-url http://127.0.0.1:4173
```

La verificación consulta el portal y los modelos de Ollama, realiza una llamada de chat, calcula una
similitud con SBERT, comprueba los recursos de PPDB y revisa la disponibilidad de las estrategias y los
cuatro comparadores. Para ejecutar el optimizador, sigue la comparación reducida de abajo.
Si falla al descargar o cargar un modelo, comprueba `ollama list`. Si la primera carga necesita
más tiempo, aumenta el límite de la verificación con `--timeout 180`.

En **Calculadora de similitud coseno**, elige `all-MiniLM-L6-v2` y prueba dos frases en inglés para ver
los vectores, la similitud y la distancia. En **Evaluador de plantillas LLM**, selecciona un modelo
presente en `ollama list` y ejecuta una plantilla una vez. Con eso puedes probar ambos servicios antes de
iniciar una comparación larga.

## Relación con la memoria

| Sección de la memoria | Módulo del portal |
| --- | --- |
| §3, diseño de la propuesta | **Evaluador de plantillas LLM**, **Probar evaluación de soluciones** y **Estrategia de gen. de pob. inicial** permiten inspeccionar prompts, similitud y generación de la población inicial |
| §4.2.1, selección de referencias | **Obtención de texto de referencia** combina filtrado por longitud, embeddings SBERT, agrupamiento y selección representativa sobre un TSV local |
| §4.5, comparación final | **Comparador de propuestas** lanza las implementaciones y evalúa sus textos finales con métricas comunes |

### Comparación final de la memoria

1. En **Comparador de propuestas**, usa **Texto de referencia guardado** para cargar uno de estos tres
   casos. Sus identificadores aparecen en [`data/reference_texts.json`](data/reference_texts.json).

   | Orden en la memoria (§4.2.1) | Etiqueta en el portal | ID |
   | --- | --- | --- |
   | 1 | `BMOPSO-Ref1` | `bmopso-ref1-a14a75e8` |
   | 2 | `Diego, EVOLMD-MO - Ref. 1` | `diego-evolmd-mo-ref-1` |
   | 3 | `Diego, EVOLMD-MO - Ref. 3` | `diego-evolmd-mo-ref-3` |

   Para la tercera referencia elige `Diego, EVOLMD-MO - Ref. 3`, que conserva la redacción de
   la memoria, incluida la errata `udpated`. `Default - action center SMB` contiene una variante.

2. Para una primera prueba, selecciona **Binary MOPSO-CD** y configura `N = 2`, `G = 1` y `K = 1`.
   Asegúrate de que `llama3.1:8b` y `gemma4:e4b` estén disponibles para sus tareas. Usa `llama3.1:8b`
   en **Modelo Ollama**. Ese selector define el modelo general y los modelos por tarea de Binary
   se eligen en la configuración de su instancia. Al finalizar, revisa el resumen de la propuesta.
3. Para seguir el diseño del §4.5, crea una corrida independiente por texto con **Binary MOPSO-CD**,
   **EVOLMD** y **EVOLMD-MO**, `N = 100`, `G = 100` y **K repeticiones** = `3`. **Top K tabla**
   controla cuántos resultados se muestran. MESAP se ofrece para exploración adicional.
4. En **Configurar instancia** de Binary, comprueba que `experiment.frozen_components` contiene
   solo `role` (condición **CT_A**) y deja desmarcado **Sin enrutamiento (heuristicas base)**.
   Comprueba que las opciones `router.heuristics.*` conserven sus valores `true` de
   `configs/default.yaml`.
   Los valores de `mopso` de ese archivo coinciden con la Tabla 4.7 de la memoria (`alpha: 0.3`,
   `c1: 1.25`, `c2: 1.75`, `archive_multiplier: 0.7`, `leader_tournament_size: 5`,
   `omega_max: 0.9`, `omega_min: 0.4`, `p_tur_max: 0.08`, `p_tur_min: 0.02`).
5. Usa el modo **Comparación justa (secuencial)** al analizar costos. Desactiva **Actualizar repos
   antes de ejecutar** y registra las revisiones y los modelos utilizados. Conserva
   `runs/comparator/<runId>/summary.json`, las salidas por repetición y el archivo que ofrece
   **Descargar datos**.

El comparador recalcula fidelidad y diversidad a partir de los textos generados con el mismo modelo
SBERT. Conserva también los objetivos nativos por propuesta. Los valores de calidad actuales pueden
variar respecto de las tablas de la memoria. Por ejemplo, el §4.2.2 describe 10 intervalos por eje para
Unary Entropy y esta rama usa 5. La
[guía de herramientas y métricas](LLM/README.md#comparador-de-propuestas) detalla el cálculo y la
agregación que devuelve el portal.

### Selección de nuevas referencias

El catálogo versionado basta para repetir las corridas con los textos de la memoria. Para ejecutar
**Obtención de texto de referencia**, selecciona un TSV UTF-8 con encabezados `tweetId` y `texto`. La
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

En el formulario del selector, indica `corpus.tsv` en la ruta del dataset.

## Opciones de ejecución

- Para un puerto alternativo, añade `--port 4174` al comando `server.py` y ajusta `--base-url` en la
  verificación.
- Si ya descargaste modelos, `--skip-model-pull` en Ubuntu y `-SkipModelPull` en Windows evitan repetir
  esa etapa. `--skip-warmup` / `-SkipWarmup` difieren también las descargas y las cargas de los modelos
  Python. `--skip-ppdb` / `-SkipPpdb` omiten la preparación de PPDB local, necesaria para validar el
  comparador Binary con el recurso completo.
- Si prefieres un servicio de usuario, `bash scripts/start_server_daemon_ubuntu.sh start` usa
  `systemd --user` cuando está disponible. Con `--nohup` puedes iniciarlo en segundo plano sin `systemd`.
  En Windows, `.\scripts\start_server_daemon_windows.ps1 -Action Start` usa el Programador de tareas.
  Los mensajes de diagnóstico quedan en `runs/server-daemon/`.
- En Windows, `-RequireNvidiaOllama` activa la ruta especializada de CUDA para Ollama `0.30.10` y
  puede sustituir una instalación existente. Combínala con `-SkipOllamaInstall` para exigir que esa
  versión ya esté instalada. Para las pruebas con los modelos actuales, sigue el flujo normal de Windows.
- Para el evaluador del portal también se puede usar LM Studio con modo `native` y base
  `http://127.0.0.1:1234`. El comparador de propuestas requiere Ollama en `http://127.0.0.1:11434`.

Para desarrollar o modificar el portal, instala también `requirements.dataset.txt` y ejecuta
`python -m unittest discover -s tests` con `.venv`. La
[guía de la calculadora independiente](SBERT/Calculator/README.md) describe la versión que se ejecuta en
el navegador.

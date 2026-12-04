# Experimentos BMOPSO-CD

Portal local de la memoria para estudiar los componentes de BMOPSO-CD y comparar propuestas con el mismo
texto de referencia. El portal prepara las ejecuciones, llama a los programas de cada propuesta y reúne
sus salidas y métricas. El [repositorio BMOPSO-CD](https://github.com/escmHEX/BMOPSO-CD/tree/dev)
contiene el optimizador y su CLI para ejecutar o modificar el algoritmo directamente.
La [guía de uso](LLM/README.md) describe las herramientas y las corridas de la memoria.

## Requisitos

Usa **Ubuntu 24.04 LTS x86-64** o **Windows x86-64 con PowerShell**. El instalador prepara
**Python 3.13** para el servidor y los comparadores. El navegador ejecuta la interfaz en
HTML, CSS y JavaScript.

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
tiempos de inferencia.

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

Los submódulos incluyen EVOLMD, EVOLMD-MO y MESAP. El instalador clona también `dev` de BMOPSO-CD,
que aparece como **Binary MOPSO-CD** en el comparador. Para usar la CLI fuera del portal, instala
el motor por separado.

### 2. Preparar PPDB

**Descarga automática con Kaggle**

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

**Descarga manual**

Si descargas el ZIP público o ya tienes el archivo, omite la configuración del token.
Extrae `ppdb-2.0-s-all` del
[ZIP del dataset](https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all)
y déjalo en `data/external/ppdb/ppdb-2.0-s-all`, sin extensión adicional.

La descarga directa de Kaggle puede devolver `HTTP 404` en WSL. Para descargar y extraer el ZIP,
ejecuta estos comandos desde la raíz del clon.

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

Instala [Ollama 0.40.21 para Windows](https://github.com/ollama/ollama/releases/tag/v0.40.21) y abre
una terminal nueva. Si `gemma4:e4b` devuelve `HTTP 500` con Ollama `0.30.10`, actualiza Ollama y
reinicia el servicio. El instalador del portal reutiliza el servidor local o ejecuta `ollama serve`.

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

El verificador revisa el portal, Ollama, SBERT, PPDB y la disponibilidad de las estrategias y los
comparadores. Para ejecutar el optimizador, sigue la
[primera corrida en el comparador](LLM/README.md#primera-corrida-en-el-comparador).
Si falla al descargar o cargar un modelo, comprueba `ollama list`. Si la primera carga necesita
más tiempo, aumenta el límite de la verificación con `--timeout 180`.

## Uso del portal

La [guía de uso del portal](LLM/README.md) explica para qué sirve cada módulo y cómo
hacer una primera comparación, seguir el protocolo de la memoria o preparar nuevas
referencias.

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
  versión ya esté instalada.
- Para el evaluador del portal también se puede usar LM Studio con modo `native` y base
  `http://127.0.0.1:1234`. El comparador de propuestas requiere Ollama en `http://127.0.0.1:11434`.

Para desarrollar o modificar el portal, instala también `requirements.dataset.txt` y ejecuta
`python -m unittest discover -s tests` con `.venv`. La
[guía de la calculadora independiente](SBERT/Calculator/README.md) describe la versión que se ejecuta en
el navegador.

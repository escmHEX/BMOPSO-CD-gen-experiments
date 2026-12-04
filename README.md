# Experimentos BMOPSO-CD

Portal local para explorar los componentes de BMOPSO-CD y comparar distintas propuestas con el mismo
texto de referencia. El portal ejecuta cada propuesta y reúne sus resultados. La
[guía de uso](LLM/README.md) describe las herramientas y los experimentos de la memoria. El
[repositorio BMOPSO-CD](https://github.com/escmHEX/BMOPSO-CD/tree/dev) contiene el optimizador y su CLI.

## Requisitos

Usa **Ubuntu 24.04 LTS x86-64** o **Windows x86-64**. Ejecuta los comandos en Bash en Ubuntu y en
PowerShell en Windows. El instalador prepara **Python 3.13** para el servidor y los comparadores.
La interfaz usa HTML, CSS y JavaScript.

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

En Windows, instala [Ollama 0.40.21](https://github.com/ollama/ollama/releases/tag/v0.40.21) antes
de abrir PowerShell. Si usas el ZIP `ollama-windows-amd64.zip` de la misma versión, extrae su
contenido, añade la carpeta al `PATH` de la sesión y ejecuta `ollama serve` en otra terminal que
tenga la misma ruta. Clona en una carpeta con ruta física corta, como `C:\src`. Algunos
instaladores resuelven la ruta original de una unidad creada con `subst`.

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

En Ubuntu, ejecuta en Bash `read -r -s -p 'Token de Kaggle: ' KAGGLE_API_TOKEN`, pega el token y
luego ejecuta `export KAGGLE_API_TOKEN`. En Windows, si usas PowerShell 7 o posterior, ejecuta
`$env:KAGGLE_API_TOKEN = Read-Host 'Token de Kaggle' -MaskInput` y pega el token.

Con PowerShell 5.1, guarda el token como único contenido de `%USERPROFILE%\.kaggle\access_token`.
También puedes usar un archivo en Ubuntu, en `~/.kaggle/access_token`. Consulta las demás opciones
en la [guía de autenticación de Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication).

**Descarga manual**

Si descargas el ZIP público o ya tienes el archivo, omite la configuración del token.
Extrae `ppdb-2.0-s-all` del
[ZIP del dataset](https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all)
y déjalo en `data/external/ppdb/ppdb-2.0-s-all`, sin extensión adicional.

La descarga directa de Kaggle puede devolver `HTTP 404` en WSL. Para descargar y extraer el ZIP,
ejecuta estos comandos en Bash desde la raíz del repositorio.

```bash
mkdir -p data/external/ppdb
curl --http1.1 -4 -fsSL --retry 3 --output "$HOME/ppdb.zip" \
  https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all
python3 -m zipfile -e "$HOME/ppdb.zip" data/external/ppdb
```

En Windows, descarga y extrae el ZIP en PowerShell desde la raíz del repositorio.

```powershell
$ppdbZip = Join-Path $env:TEMP 'ppdb.zip'
curl.exe --http1.1 -4 -fsSL --retry 3 --output $ppdbZip `
  https://www.kaggle.com/api/v1/datasets/download/cudawarrior/ppdb-2-0-s-all
if ($LASTEXITCODE -ne 0) { throw 'No se pudo descargar PPDB.' }
New-Item -ItemType Directory -Force -Path .\data\external\ppdb | Out-Null
tar.exe -xf $ppdbZip -C .\data\external\ppdb
```

Continúa con el paso 3. El instalador generará `data/turbulence/ppdb_index.sqlite` a partir del
archivo local. El índice JSON para las pruebas de turbulencia del portal viene en el repositorio.

### 3. Ejecutar el instalador

**Ubuntu**

Ejecuta el instalador en Bash.

```bash
bash scripts/install_ubuntu.sh
```

Si tu cuenta no tiene `sudo`, usa `bash scripts/install_ubuntu.sh --no-sudo`. Si falta Ollama,
el instalador usa `.local/ollama` para la aplicación y `.local/ollama-models/` para los modelos.
Si Ollama está instalado en el sistema y el servicio no responde, inícialo con `ollama serve`.

**Windows**

Ejecuta el instalador en PowerShell. Si configuraste `KAGGLE_API_TOKEN`, usa la misma sesión.

```powershell
.\scripts\install_windows.ps1
```

Si PowerShell bloquea scripts locales, usa la política aprobada para tu equipo. Si puedes
habilitar scripts únicamente para ese proceso, el comando es
`powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1`.

Si `gemma4:e4b` devuelve `HTTP 500` con Ollama `0.30.10`, actualiza Ollama y reinicia el servicio.
Si Ollama se queda en `discovering available GPUs`, cierra el servicio y sigue los pasos para
[iniciarlo con Vulkan desactivado](https://github.com/escmHEX/BMOPSO-CD/blob/dev/README.md#2-iniciar-ollama-y-descargar-los-modelos).

El instalador crea los entornos del portal y de los comparadores. También descarga los recursos de
Python y los modelos de Ollama `llama3`, `llama3.1:8b` y `gemma4:e4b`. Si gestionas los modelos
a mano, comprueba las etiquetas con `ollama list`.

### 4. Abrir y verificar el portal

Inicia el servidor desde la raíz del repositorio y deja esa terminal abierta.

En Ubuntu, usa Bash.

```bash
.venv/bin/python server.py
```

En Windows, usa PowerShell.

```powershell
.\.venv\Scripts\python.exe server.py
```

Abre el [portal local](http://127.0.0.1:4173/LLM/). Para verificar el entorno, abre otra terminal
en la misma carpeta y ejecuta el comando para tu sistema.

**Ubuntu, en Bash**

```bash
.venv/bin/python scripts/verify_install.py --base-url http://127.0.0.1:4173
```

**Windows, en PowerShell**

```powershell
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
- Usa `--skip-model-pull` en Ubuntu o `-SkipModelPull` en Windows para omitir la descarga de los
  modelos de Ollama. `--skip-warmup` y `-SkipWarmup` omiten la precarga, incluidos los modelos de
  Ollama. El diagnóstico de Ubuntu puede descargar SBERT durante la instalación.
  `--skip-ppdb` y `-SkipPpdb` omiten la preparación de PPDB local.
- Si el instalador dejó Ollama en `.local/ollama` y el servicio ya no responde, ejecuta
  `OLLAMA_MODELS="$PWD/.local/ollama-models" .local/ollama/bin/ollama serve` en Bash, desde la raíz
  del repositorio. Para listar los modelos de esta instalación, usa `.local/ollama/bin/ollama list`.
- Si prefieres un servicio de usuario, `bash scripts/start_server_daemon_ubuntu.sh start` usa
  `systemd --user` cuando está disponible. Con `--nohup` puedes iniciarlo en segundo plano sin `systemd`.
  En Windows, ejecuta `.\scripts\start_server_daemon_windows.ps1 -Action Start` en PowerShell
  para iniciarlo con el Programador de tareas.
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

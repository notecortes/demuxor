# Demuxor

Aplicación local y gratuita para separar todas las canciones de una carpeta en pistas MP3 independientes usando **Demucs (`htdemucs_6s`)** y **FFmpeg**. Incluye interfaz web en HTML, CSS y JavaScript puros (sin Node.js ni dependencias de frontend) y modo por línea de comandos (CLI).

## Qué hace

Escanea el nivel superior de una carpeta de entrada y, para cada canción, crea una subcarpeta con su nombre en la carpeta de salida (por defecto la misma carpeta de entrada) con las siguientes pistas MP3:

- `bateria.mp3` — pista `drums`
- `bajo.mp3` — pista `bass`
- `teclados_otros.mp3` — suma de `piano` + `other` (sin voz)
- `voz.mp3` — pista `vocals`
- `guitarra.mp3` — pista `guitar` (opcional, activada por defecto)

### Modo videoclip karaoke (MP4 + SRT)

Para cada canción sigue este orden estricto dentro de su subcarpeta:

1. **Audio karaoke (`instrumental.mp3`)**: usa Demucs `htdemucs` para aislar únicamente la voz y restarla del audio original dejando un nivel opcional de **voz guía** (`0%`, `15%` por defecto, `25%`), sin separar todos los instrumentos.
2. **Letra sincronizada (`letra.srt` + `letra.ass`)**: busca la letra en **LRCLIB** (idioma original, sin traducir) y la **alinea palabra a palabra contra la voz aislada** usando `faster-whisper`; si no hay coincidencia, transcribe en local con `faster-whisper`. `letra.ass` muestra 2 líneas (arriba la frase actual con espera en blanco y barrido amarillo, abajo la siguiente), más una cuenta atrás visual (`●  ●  ●`) antes de entrar tras el inicio o pausas largas (`> 3 s`).
3. **Videoclip (`karaoke.mp4`)**: genera un vídeo H.264 1920×1080 (24 fps) + AAC usando `instrumental.mp3`, los subtítulos karaoke incrustados (`letra.ass`), la imagen fija `fondo.jpg` y fundido de negro a normal en el primer segundo y de normal a negro en el último segundo.

Características principales:

- **Formatos de entrada compatibles**: `.mp3`, `.wav`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.opus`, `.wma`, `.aiff`, `.aif`.
- **Salida MP3 directa**: decodifica y codifica con `ffmpeg` (`libmp3lame`) mediante tuberías en memoria, sin archivos WAV temporales. Calidad seleccionable entre `192k`, `256k` y `320k` (por defecto `320k`).
- **Procesamiento seguro**: no entra en subcarpetas ya generadas, resuelve colisiones si dos canciones comparten nombre con distinta extensión (por ejemplo `tema_mp3` y `tema_wav`), escribe primero en un archivo temporal y omite canciones ya separadas salvo que se indique lo contrario.
- **Uso automático de GPU/CPU**: usa CUDA si hay una GPU NVIDIA compatible con al menos 1500 MiB de VRAM libre; en caso contrario cambia automáticamente a CPU para evitar errores de memoria (`OOM`).
- **Cero Node.js**: el servidor web (`app.py`) solo utiliza la biblioteca estándar de Python y sirve los archivos estáticos de `web/`.
- **Cola FIFO en vivo y zona de arrastrar/soltar**: desde la interfaz web puedes arrastrar y soltar canciones directamente (sin buscar carpeta) o encolar todas las canciones de uno o varios directorios (incluso mientras ya se está procesando una cola) y se irán haciendo en orden automáticamente, pudiendo quitar elementos pendientes o limpiar los finalizados.

## Estructura del proyecto

- `separator.py`: motor Demucs `htdemucs_6s`, E/S con `ffmpeg`, procesamiento por lotes y CLI.
- `karaoke.py`: pipeline de videoclips karaoke (`letra.srt`, `instrumental.mp3`, `karaoke.mp4`) y CLI.
- `app.py`: servidor HTTP local (`127.0.0.1:8765`) con API JSON y selector de carpetas.
- `web/`: interfaz web en HTML, CSS y JavaScript puros (`index.html`, `style.css`, `app.js`).
- `run.sh`: lanzador para Linux/macOS (interfaz web por defecto, `--cli` para pistas o `--karaoke` para videoclips).
- `test_separator.py` y `test_karaoke.py`: pruebas unitarias y de endpoints HTTP.

## Cómo ejecutarlo en este equipo

### Interfaz web

```bash
./run.sh
```

Abre `http://127.0.0.1:8765` en el navegador. Opciones útiles:

```bash
./run.sh --port 9000 --no-browser
```

### Modo consola (CLI)

```bash
./run.sh --cli /ruta/a/las/canciones
```

Ejemplo con opciones:

```bash
./run.sh --cli /ruta/a/las/canciones -o /ruta/de/salida --no-guitar --bitrate 256k --overwrite --device auto
```

Opciones disponibles en CLI:

| Opción | Descripción |
| --- | --- |
| `input_dir` | Carpeta con las canciones a separar (obligatorio). |
| `-o`, `--output` | Carpeta de salida (por defecto la misma carpeta de entrada). |
| `--no-guitar` | Omite la pista opcional `guitarra.mp3`. |
| `--bitrate` | Calidad MP3: `192k`, `256k` o `320k` (por defecto `320k`). |
| `--overwrite` | Reprocesa canciones aunque ya tengan sus archivos MP3. |
| `--device` | Dispositivo de inferencia: `auto`, `cuda` o `cpu` (por defecto `auto`). |

### Modo karaoke (CLI)

```bash
./run.sh --karaoke /ruta/a/las/canciones
```

Ejemplo con opciones:

```bash
./run.sh --karaoke /ruta/a/las/canciones -o /salida -b fondo.jpg --lyrics-source auto --vocal-level 0.15 --whisper-model small --language es --overwrite
```

### Ejecutar pruebas

```bash
.venv/bin/python test_separator.py -v && .venv/bin/python test_karaoke.py -v
```

## Cómo instalarlo y usarlo en otro equipo

### 1. Qué copiar

Copia todo el proyecto **excepto la carpeta `.venv/`** (el entorno virtual contiene binarios y rutas específicas del equipo original y debe crearse de nuevo en el destino).

### 2. Requisitos previos

- **Python 3.12** o superior.
- **FFmpeg** instalado y disponible en el `PATH` con soporte para `libmp3lame` (comprueba con `ffmpeg -version`).
- **uv** (recomendado) o `pip` estándar de Python.

### 3. Instalación en Linux o macOS

Con `uv`:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python demucs numpy faster-whisper
chmod +x run.sh
```

Alternativa con `python3` y `pip`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install demucs numpy faster-whisper
chmod +x run.sh
```

> **Nota:** se instala `numpy` explícitamente junto a `demucs` porque `demucs 4.1.0` en Linux omite `numpy` en sus metadatos de PyPI aunque lo importa en tiempo de ejecución.

### 4. Instalación en Windows (PowerShell)

Con `uv`:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe demucs numpy faster-whisper
```

Alternativa con `python` y `pip`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install demucs numpy faster-whisper
```

### 5. Ejecución en el nuevo equipo

**Linux / macOS:**

```bash
./run.sh
./run.sh --cli /ruta/a/las/canciones
./run.sh --karaoke /ruta/a/las/canciones
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\python.exe app.py
.venv\Scripts\python.exe separator.py C:\ruta\a\las\canciones
.venv\Scripts\python.exe karaoke.py C:\ruta\a\las\canciones
```

### Notas importantes

- **Primera ejecución:** Demuxor descarga automáticamente los pesos del modelo `htdemucs_6s` (~55 MB) desde Hugging Face y los deja cacheados para los siguientes usos.
- **GPU NVIDIA frente a CPU:** en equipos con GPU NVIDIA y CUDA compatible, `PyTorch` aprovecha la GPU automáticamente cuando hay VRAM libre suficiente (al menos 1500 MiB). En equipos sin GPU o con poca VRAM libre funciona igualmente en CPU, aunque el tiempo por canción será mayor.

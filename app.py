"""Servidor web local para Demuxor basado solo en la biblioteca estándar de Python."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

from karaoke import (
    DEFAULT_BACKGROUND,
    STEM_FILENAMES,
    VALID_LYRICS_SOURCES,
    is_stem_folder,
    process_karaoke_directory,
    resolve_karaoke_targets,
)
from separator import (
    DEFAULT_MODEL,
    SUPPORTED_EXTENSIONS,
    VALID_BITRATES,
    get_device_info,
    list_audio_files,
    process_directory,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/style.css": "style.css",
    "/app.js": "app.js",
}
MAX_LOG_LINES = 200
MAX_REQUEST_BYTES = 1024 * 1024


class JobState:
    """Gestiona el estado thread-safe del trabajo de separación en curso."""

    def __init__(self) -> None:
        """Inicializa el estado inactivo y el bloqueo de concurrencia."""
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",
            "mode": "stems",
            "message": "Listo para separar canciones.",
            "input_dir": "",
            "output_dir": "",
            "include_guitar": True,
            "bitrate": "320k",
            "skip_existing": True,
            "background_path": str(DEFAULT_BACKGROUND),
            "lyrics_source": "auto",
            "total": 0,
            "completed": 0,
            "skipped": 0,
            "failed": 0,
            "processed": 0,
            "active_song": None,
            "songs": [],
            "logs": [],
            "error": None,
        }

    def snapshot(self) -> dict[str, Any]:
        """Devuelve una copia serializable del estado actual."""
        with self._lock:
            return {
                **self._state,
                "songs": [dict(song) for song in self._state["songs"]],
                "logs": list(self._state["logs"]),
            }

    def _append_log(self, line: str) -> None:
        """Añade una línea al historial de registro respetando el límite máximo."""
        self._state["logs"].append(line)
        if len(self._state["logs"]) > MAX_LOG_LINES:
            self._state["logs"] = self._state["logs"][-MAX_LOG_LINES:]

    def start_job(
        self,
        input_dir: str,
        output_dir: str,
        include_guitar: bool,
        bitrate: str,
        skip_existing: bool,
        mode: str = "stems",
        background_path: str = "",
        lyrics_source: str = "auto",
    ) -> tuple[bool, str]:
        """Inicia un trabajo en segundo plano si no hay otro ejecutándose."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False, "Ya hay un proceso de separación en curso."

            effective_bg = background_path or str(DEFAULT_BACKGROUND)
            self._cancel_event = threading.Event()
            self._state = {
                "status": "starting",
                "mode": mode,
                "message": "Preparando lista de canciones...",
                "input_dir": input_dir,
                "output_dir": output_dir or input_dir,
                "include_guitar": include_guitar,
                "bitrate": bitrate,
                "skip_existing": skip_existing,
                "background_path": effective_bg,
                "lyrics_source": lyrics_source,
                "total": 0,
                "completed": 0,
                "skipped": 0,
                "failed": 0,
                "processed": 0,
                "active_song": None,
                "songs": [],
                "logs": [],
                "error": None,
            }
            mode_label = "karaoke" if mode == "karaoke" else "pistas MP3"
            self._append_log(f"Iniciando trabajo ({mode_label}) en: {input_dir}")

            self._worker = threading.Thread(
                target=self._run_job,
                args=(
                    input_dir,
                    output_dir,
                    include_guitar,
                    bitrate,
                    skip_existing,
                    mode,
                    effective_bg,
                    lyrics_source,
                ),
                daemon=True,
            )
            self._worker.start()
            return True, "Proceso iniciado."

    def request_cancel(self) -> tuple[bool, str]:
        """Solicita detener el proceso de forma segura tras la canción actual."""
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                return False, "No hay ningún proceso activo para cancelar."
            self._cancel_event.set()
            self._state["message"] = "Cancelación solicitada. Esperando a que termine la canción actual..."
            self._append_log("Cancelación solicitada por el usuario.")
            return True, "Cancelación solicitada."

    def _handle_event(self, event: dict[str, Any]) -> None:
        """Actualiza el estado interno a partir de un evento emitido por separator.py."""
        event_type = event.get("type")
        with self._lock:
            if event_type == "start":
                songs = [
                    {
                        "name": item["name"],
                        "output_dir": item["output_dir"],
                        "status": "pendiente",
                        "error": None,
                    }
                    for item in event["songs"]
                ]
                self._state["songs"] = songs
                self._state["total"] = len(songs)
                self._state["status"] = "running"
                self._state["message"] = f"Encontradas {len(songs)} canciones."
                self._append_log(f"Canciones detectadas: {len(songs)}")

            elif event_type == "loading_model":
                self._state["status"] = "loading_model"
                device_label = event.get("device_name") or event.get("device")
                self._state["message"] = f"Cargando modelo {event['model']} en {device_label}..."
                self._append_log(self._state["message"])

            elif event_type == "song_start":
                index = event["index"]
                song_name = event["name"]
                self._state["status"] = "running"
                self._state["active_song"] = song_name
                action = "Karaoke" if self._state["mode"] == "karaoke" else "Separando"
                self._state["message"] = f"{action} ({index + 1}/{self._state['total']}): {song_name}"
                self._state["songs"][index]["status"] = "procesando"
                self._append_log(self._state["message"])

            elif event_type == "song_step":
                index = event["index"]
                step_text = str(event["step"])
                self._state["message"] = (
                    f"({index + 1}/{self._state['total']}) {event['name']} — {step_text}"
                )
                self._append_log(f"  {event['name']}: {step_text}")

            elif event_type == "song_done":
                index = event["index"]
                self._state["songs"][index]["status"] = "completada"
                self._state["completed"] += 1
                self._state["processed"] += 1
                self._state["active_song"] = None
                self._append_log(
                    f"Completada: {event['name']} -> {event['output_dir']} ({event['elapsed_sec']:.1f} s)"
                )

            elif event_type == "song_skipped":
                index = event["index"]
                self._state["songs"][index]["status"] = "omitida"
                self._state["skipped"] += 1
                self._state["processed"] += 1
                self._append_log(f"Omitida (ya separada): {event['name']}")

            elif event_type == "song_error":
                index = event["index"]
                error_text = str(event["error"])
                self._state["songs"][index]["status"] = "error"
                self._state["songs"][index]["error"] = error_text
                self._state["failed"] += 1
                self._state["processed"] += 1
                self._state["active_song"] = None
                self._append_log(f"Error en {event['name']}: {error_text}")

            elif event_type == "cancelled":
                self._state["status"] = "cancelled"
                self._state["active_song"] = None
                self._state["message"] = "Proceso cancelado por el usuario."
                self._append_log(self._state["message"])

            elif event_type == "finished":
                if self._state["status"] != "cancelled":
                    self._state["status"] = "finished"
                    self._state["active_song"] = None
                    self._state["message"] = (
                        f"Finalizado: {event['completed']} completadas, "
                        f"{event['skipped']} omitidas, {event['failed']} errores."
                    )
                    self._append_log(self._state["message"])

    def _run_job(
        self,
        input_dir: str,
        output_dir: str,
        include_guitar: bool,
        bitrate: str,
        skip_existing: bool,
        mode: str,
        background_path: str,
        lyrics_source: str,
    ) -> None:
        """Ejecuta el procesamiento por lotes y captura errores no controlados."""
        try:
            if mode == "karaoke":
                process_karaoke_directory(
                    input_dir=input_dir,
                    output_dir=output_dir or None,
                    background_path=background_path,
                    bitrate=bitrate,
                    skip_existing=skip_existing,
                    lyrics_source=lyrics_source,
                    cancel_event=self._cancel_event,
                    on_event=self._handle_event,
                )
            else:
                process_directory(
                    input_dir=input_dir,
                    output_dir=output_dir or None,
                    include_guitar=include_guitar,
                    bitrate=bitrate,
                    skip_existing=skip_existing,
                    cancel_event=self._cancel_event,
                    on_event=self._handle_event,
                )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._state["status"] = "error"
                self._state["active_song"] = None
                self._state["error"] = str(exc)
                self._state["message"] = f"Error: {exc}"
                self._append_log(f"Error crítico: {exc}")


JOB_STATE = JobState()


def list_subdirectories(target_dir: str, include_files: bool = False) -> dict[str, Any]:
    """Devuelve la ruta actual, la carpeta padre, subcarpetas y opcionalmente archivos de audio."""
    raw_path = target_dir.strip() if target_dir else ""
    current = Path(raw_path).expanduser() if raw_path else Path.home()
    resolved = current.resolve()
    if resolved.is_file():
        resolved = resolved.parent

    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"La carpeta no existe o no es válida: {resolved}")

    entries: list[dict[str, str]] = []
    files: list[dict[str, str]] = []
    for child in sorted(resolved.iterdir(), key=lambda path: path.name.lower()):
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                entries.append({"name": child.name, "path": str(child)})
            elif (
                include_files
                and child.is_file()
                and child.suffix.lower() in SUPPORTED_EXTENSIONS
                and child.name.lower() not in STEM_FILENAMES
            ):
                files.append({"name": child.name, "path": str(child)})
        except OSError:
            continue

    parent = str(resolved.parent) if resolved.parent != resolved else None
    return {
        "current": str(resolved),
        "parent": parent,
        "directories": entries,
        "files": files,
    }


class DemuxorHandler(BaseHTTPRequestHandler):
    """Atiende archivos estáticos y endpoints JSON de la aplicación Demuxor."""

    def log_message(self, format: str, *args: Any) -> None:
        """Silencia el registro HTTP por defecto para mantener limpia la consola."""
        return

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        """Envía una respuesta JSON UTF-8 con el código HTTP indicado."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static_file(self, filename: str) -> None:
        """Sirve un archivo estático permitido desde la carpeta web/."""
        file_path = (WEB_DIR / filename).resolve()
        if not file_path.is_file() or WEB_DIR.resolve() not in file_path.parents:
            self._send_json({"error": "Archivo no encontrado."}, status=HTTPStatus.NOT_FOUND)
            return

        content = file_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(file_path))
        content_type = mime_type or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type = f"{content_type}; charset=utf-8"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> dict[str, Any]:
        """Lee y valida el cuerpo JSON de una petición POST."""
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Cabecera Content-Length inválida.") from exc

        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Tamaño de petición fuera de rango.")
        if length == 0:
            return {}

        raw_body = self.rfile.read(length)
        data = json.loads(raw_body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("El cuerpo JSON debe ser un objeto.")
        return data

    def do_GET(self) -> None:
        """Enruta peticiones GET para interfaz web y consultas de API."""
        parsed = urlparse(self.path)
        route = parsed.path
        params = parse_qs(parsed.query)

        if route in STATIC_FILES:
            self._send_static_file(STATIC_FILES[route])
            return

        if route == "/api/system":
            info = get_device_info()
            info["model"] = DEFAULT_MODEL
            info["bitrates"] = list(VALID_BITRATES)
            info["default_background"] = str(DEFAULT_BACKGROUND)
            info["background_exists"] = DEFAULT_BACKGROUND.is_file()
            info["lyrics_sources"] = list(VALID_LYRICS_SOURCES)
            self._send_json(info)
            return

        if route == "/api/browse":
            target = params.get("dir", [""])[0]
            include_files = params.get("include_files", ["0"])[0] == "1"
            try:
                result = list_subdirectories(target, include_files=include_files)
                self._send_json(result)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except PermissionError:
                self._send_json(
                    {"error": f"Permiso denegado para leer: {target}"},
                    status=HTTPStatus.FORBIDDEN,
                )
            return

        if route == "/api/scan":
            target = params.get("dir", [""])[0].strip()
            mode = params.get("mode", ["stems"])[0].strip()
            if not target:
                self._send_json(
                    {"error": "Debes indicar una carpeta o archivo de entrada."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                resolved = Path(target).expanduser().resolve()
                if resolved.is_file():
                    if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        self._send_json(
                            {"error": f"Formato no compatible: {resolved.name}"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    files_payload = [
                        {"name": resolved.name, "size_bytes": resolved.stat().st_size}
                    ]
                elif mode == "karaoke" and is_stem_folder(resolved):
                    total_bytes = sum(
                        p.stat().st_size
                        for p in resolved.iterdir()
                        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                    )
                    files_payload = [
                        {
                            "name": f"{resolved.name} (carpeta de pistas -> 1 karaoke)",
                            "size_bytes": total_bytes,
                        }
                    ]
                else:
                    audio_files = list_audio_files(resolved)
                    if mode == "karaoke":
                        audio_files = [
                            p for p in audio_files if p.name.lower() not in STEM_FILENAMES
                        ]
                    files_payload = [
                        {"name": path.name, "size_bytes": path.stat().st_size}
                        for path in audio_files
                    ]
                self._send_json(
                    {
                        "dir": str(resolved),
                        "count": len(files_payload),
                        "files": files_payload,
                    }
                )
            except (FileNotFoundError, NotADirectoryError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except PermissionError:
                self._send_json(
                    {"error": f"Permiso denegado para leer: {target}"},
                    status=HTTPStatus.FORBIDDEN,
                )
            return

        if route == "/api/status":
            self._send_json(JOB_STATE.snapshot())
            return

        self._send_json({"error": "Ruta no encontrada."}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        """Enruta peticiones POST para iniciar y cancelar la separación."""
        route = urlparse(self.path).path

        if route == "/api/start":
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            mode = str(body.get("mode", "stems")).strip()
            input_dir = str(body.get("input_dir", "")).strip()
            output_dir = str(body.get("output_dir", "")).strip()
            include_guitar = bool(body.get("include_guitar", True))
            bitrate = str(body.get("bitrate", "320k")).strip()
            skip_existing = bool(body.get("skip_existing", True))
            background_path = str(body.get("background_path", str(DEFAULT_BACKGROUND))).strip()
            lyrics_source = str(body.get("lyrics_source", "auto")).strip()

            if mode not in ("stems", "karaoke"):
                self._send_json(
                    {"error": "Modo inválido. Usa 'stems' o 'karaoke'."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if not input_dir:
                self._send_json(
                    {"error": "La carpeta de entrada es obligatoria."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if bitrate not in VALID_BITRATES:
                self._send_json(
                    {"error": f"Bitrate inválido. Usa uno de: {', '.join(VALID_BITRATES)}."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if mode == "karaoke":
                if lyrics_source not in VALID_LYRICS_SOURCES:
                    self._send_json(
                        {"error": f"Origen de letra inválido. Usa uno de: {', '.join(VALID_LYRICS_SOURCES)}."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                resolved_bg = Path(background_path).expanduser().resolve()
                if not resolved_bg.is_file():
                    self._send_json(
                        {"error": f"No se encontró la imagen de fondo: {resolved_bg}"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                background_path = str(resolved_bg)

            try:
                resolved_input = Path(input_dir).expanduser().resolve()
                if mode == "karaoke":
                    targets = resolve_karaoke_targets(resolved_input)
                    has_items = bool(targets)
                else:
                    audio_files = list_audio_files(resolved_input)
                    has_items = bool(audio_files)
            except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if not has_items:
                self._send_json(
                    {"error": "No se encontraron canciones compatibles en esa ruta."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            resolved_output = str(Path(output_dir).expanduser().resolve()) if output_dir else ""
            started, message = JOB_STATE.start_job(
                input_dir=str(resolved_input),
                output_dir=resolved_output,
                include_guitar=include_guitar,
                bitrate=bitrate,
                skip_existing=skip_existing,
                mode=mode,
                background_path=background_path,
                lyrics_source=lyrics_source,
            )
            if not started:
                self._send_json({"error": message}, status=HTTPStatus.CONFLICT)
                return

            self._send_json({"message": message, "status": JOB_STATE.snapshot()})
            return

        if route == "/api/cancel":
            ok, message = JOB_STATE.request_cancel()
            status = HTTPStatus.OK if ok else HTTPStatus.CONFLICT
            self._send_json({"message": message}, status=status)
            return

        self._send_json({"error": "Ruta no encontrada."}, status=HTTPStatus.NOT_FOUND)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Crea la instancia del servidor HTTP local."""
    return ThreadingHTTPServer((host, port), DemuxorHandler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analiza los argumentos de arranque del servidor web."""
    default_port = int(os.environ.get("PORT", "8765"))
    parser = argparse.ArgumentParser(description="Interfaz web local para Demuxor.")
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help="Puerto HTTP local (por defecto 8765 o variable PORT).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="No abre el navegador automáticamente al arrancar.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Inicia el servidor local en 127.0.0.1 y opcionalmente abre el navegador."""
    args = parse_args(argv)
    server = create_server(host="127.0.0.1", port=args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Demuxor disponible en {url} (Ctrl+C para salir)")

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando servidor Demuxor...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

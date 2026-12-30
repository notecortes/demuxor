"""Servidor web local para Demuxor con cola FIFO en vivo (solo biblioteca estándar)."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

from karaoke import (
    DEFAULT_BACKGROUND,
    DEFAULT_VOCAL_LEVEL,
    STEM_FILENAMES,
    VALID_LYRICS_SOURCES,
    VALID_VOCAL_LEVELS,
    is_stem_folder,
    resolve_karaoke_targets,
    run_karaoke_target,
)
from separator import (
    DEFAULT_MODEL,
    SUPPORTED_EXTENSIONS,
    VALID_BITRATES,
    build_song_output_dirs,
    get_device_info,
    is_song_already_separated,
    list_audio_files,
    load_demucs_model,
    resolve_device,
    separate_song,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
UPLOADS_DIR = BASE_DIR / "uploads"
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/style.css": "style.css",
    "/app.js": "app.js",
}
MAX_LOG_LINES = 250
MAX_REQUEST_BYTES = 1024 * 1024
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 64 * 1024
FINISHED_STATUSES = {"completada", "omitida", "error", "cancelada"}


def _sanitize_upload_filename(raw_name: str) -> str:
    """Limpia el nombre de archivo subido y valida que sea un formato de audio permitido."""
    clean_name = Path(raw_name.strip()).name
    if not clean_name or clean_name in (".", "..") or clean_name.startswith("."):
        raise ValueError("Nombre de archivo inválido.")
    if Path(clean_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Formato de audio no compatible: {clean_name}")
    return clean_name


class JobState:
    """Gestiona una cola FIFO thread-safe de canciones y videoclips karaoke."""

    def __init__(self) -> None:
        """Inicializa la cola vacía y el control del hilo trabajador."""
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._next_id = 1
        self._items: list[dict[str, Any]] = []
        self._status = "idle"
        self._message = "Listo para encolar canciones."
        self._active_song: str | None = None
        self._logs: list[str] = []

    def _append_log(self, line: str) -> None:
        """Añade una línea al registro manteniendo un tamaño máximo."""
        self._logs.append(line)
        if len(self._logs) > MAX_LOG_LINES:
            self._logs = self._logs[-MAX_LOG_LINES:]

    def _serialize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        """Devuelve la vista pública JSON de un elemento de la cola."""
        return {
            "id": item["id"],
            "mode": item["mode"],
            "name": item["name"],
            "source_path": item["source_path"],
            "output_dir": item["output_dir"],
            "status": item["status"],
            "step": item["step"],
            "error": item["error"],
        }

    def snapshot(self) -> dict[str, Any]:
        """Devuelve una copia serializable del estado global y de todos los elementos."""
        with self._lock:
            total = len(self._items)
            completed = sum(1 for item in self._items if item["status"] == "completada")
            skipped = sum(1 for item in self._items if item["status"] == "omitida")
            failed = sum(1 for item in self._items if item["status"] == "error")
            cancelled = sum(1 for item in self._items if item["status"] == "cancelada")
            queued = sum(1 for item in self._items if item["status"] == "en_cola")
            processed = completed + skipped + failed + cancelled
            return {
                "status": self._status,
                "message": self._message,
                "total": total,
                "completed": completed,
                "skipped": skipped,
                "failed": failed,
                "cancelled": cancelled,
                "queued": queued,
                "processed": processed,
                "active_song": self._active_song,
                "songs": [self._serialize_item(item) for item in self._items],
                "logs": list(self._logs),
            }

    def _resolve_candidates(
        self,
        mode: str,
        input_dir: str,
        output_dir: str,
    ) -> list[dict[str, Any]]:
        """Resuelve los elementos de una carpeta o archivo según el modo elegido."""
        resolved_input = Path(input_dir).expanduser().resolve()
        if mode == "karaoke":
            targets = resolve_karaoke_targets(resolved_input, output_dir or None)
            candidates: list[dict[str, Any]] = []
            for target in targets:
                source_path = (
                    str(target["stem_dir"])
                    if target["mode"] == "stem_folder"
                    else str(target["audio_path"])
                )
                candidates.append(
                    {
                        "name": str(target["name"]),
                        "source_path": source_path,
                        "output_dir": str(target["output_dir"]),
                        "target": target,
                    }
                )
            return candidates

        # Modo separación en pistas MP3 (soporta carpeta o archivo suelto).
        if resolved_input.is_file():
            if resolved_input.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Formato de audio no compatible: {resolved_input.name}")
            output_root = (
                Path(output_dir).expanduser().resolve() if output_dir else resolved_input.parent
            )
            song_files = [resolved_input]
        else:
            output_root = (
                Path(output_dir).expanduser().resolve() if output_dir else resolved_input
            )
            song_files = list_audio_files(resolved_input)

        output_dirs = build_song_output_dirs(song_files, output_root)
        return [
            {
                "name": path.name,
                "source_path": str(path),
                "output_dir": str(output_dirs[path]),
                "target": None,
            }
            for path in song_files
        ]

    def enqueue(
        self,
        input_dir: str,
        output_dir: str,
        include_guitar: bool,
        bitrate: str,
        skip_existing: bool,
        mode: str = "stems",
        background_path: str = "",
        lyrics_source: str = "auto",
        vocal_level: float = DEFAULT_VOCAL_LEVEL,
    ) -> tuple[int, int, str]:
        """Añade a la cola FIFO todas las canciones de la ruta indicada e inicia el trabajador."""
        candidates = self._resolve_candidates(mode=mode, input_dir=input_dir, output_dir=output_dir)
        if not candidates:
            raise ValueError("No se encontraron canciones compatibles en esa ruta.")

        effective_bg = background_path or str(DEFAULT_BACKGROUND)
        added = 0
        duplicates = 0

        with self._lock:
            active_keys = {
                (item["mode"], item["source_path"], item["output_dir"])
                for item in self._items
                if item["status"] in ("en_cola", "procesando")
            }

            for candidate in candidates:
                dedup_key = (mode, candidate["source_path"], candidate["output_dir"])
                if dedup_key in active_keys:
                    duplicates += 1
                    continue

                item_id = self._next_id
                self._next_id += 1
                self._items.append(
                    {
                        "id": item_id,
                        "mode": mode,
                        "name": candidate["name"],
                        "source_path": candidate["source_path"],
                        "output_dir": candidate["output_dir"],
                        "target": candidate["target"],
                        "include_guitar": include_guitar,
                        "bitrate": bitrate,
                        "skip_existing": skip_existing,
                        "background_path": effective_bg,
                        "lyrics_source": lyrics_source,
                        "vocal_level": float(vocal_level),
                        "status": "en_cola",
                        "step": "",
                        "error": None,
                    }
                )
                active_keys.add(dedup_key)
                added += 1

            mode_label = "karaoke" if mode == "karaoke" else "pistas MP3"
            if added > 0:
                self._append_log(f"Encoladas {added} canciones ({mode_label}) desde: {input_dir}")
            if duplicates > 0:
                self._append_log(f"Omitidas {duplicates} canciones ya presentes en cola.")

            worker_alive = self._worker is not None and self._worker.is_alive()
            if added > 0 and not worker_alive:
                self._cancel_event = threading.Event()
                self._status = "running"
                self._message = f"Iniciando cola ({added} pendientes)..."
                self._worker = threading.Thread(target=self._worker_loop, daemon=True)
                self._worker.start()

        if added == 0 and duplicates > 0:
            return 0, duplicates, "Todas esas canciones ya están en la cola."
        if duplicates > 0:
            return added, duplicates, f"Añadidas {added} a la cola ({duplicates} ya en cola)."
        return added, 0, f"Añadidas {added} canciones a la cola."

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
        """Alias compatible que encola canciones sin bloquear si ya hay una cola activa."""
        try:
            added, _, message = self.enqueue(
                input_dir=input_dir,
                output_dir=output_dir,
                include_guitar=include_guitar,
                bitrate=bitrate,
                skip_existing=skip_existing,
                mode=mode,
                background_path=background_path,
                lyrics_source=lyrics_source,
                vocal_level=vocal_level,
            )
            return added >= 0, message
        except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
            return False, str(exc)

    def remove_item(self, item_id: int) -> tuple[bool, str]:
        """Elimina una canción de la cola únicamente si sigue pendiente."""
        with self._lock:
            for index, item in enumerate(self._items):
                if item["id"] != item_id:
                    continue
                if item["status"] != "en_cola":
                    return False, "Solo se pueden quitar canciones que están en cola."
                removed = self._items.pop(index)
                self._append_log(f"Quitada de la cola: {removed['name']}")
                return True, f"Quitada de la cola: {removed['name']}"
        return False, "Canción no encontrada en la cola."

    def clear_finished(self) -> int:
        """Limpia los elementos finalizados manteniendo los pendientes y el activo."""
        with self._lock:
            before = len(self._items)
            self._items = [
                item for item in self._items if item["status"] not in FINISHED_STATUSES
            ]
            removed = before - len(self._items)
            if removed > 0:
                self._append_log(f"Cola limpiada: {removed} elementos retirados.")
            return removed

    def request_cancel(self) -> tuple[bool, str]:
        """Solicita detener la cola al terminar la canción en curso."""
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                return False, "No hay ningún proceso activo para cancelar."
            self._cancel_event.set()
            self._message = "Cancelación solicitada. Esperando a que termine la canción actual..."
            self._append_log("Cancelación solicitada por el usuario.")
            return True, "Cancelación solicitada."

    def _next_pending_item(self) -> dict[str, Any] | None:
        """Extrae y marca como procesando el primer elemento pendiente de la cola."""
        with self._lock:
            for item in self._items:
                if item["status"] == "en_cola":
                    item["status"] = "procesando"
                    item["step"] = "Preparando..."
                    self._status = "running"
                    self._active_song = item["name"]
                    queued_left = sum(1 for entry in self._items if entry["status"] == "en_cola")
                    self._message = (
                        f"Procesando: {item['name']} ({queued_left} más en cola)"
                    )
                    self._append_log(f"Iniciando ({item['mode']}): {item['name']}")
                    return item
            return None

    def _set_item_step(self, item: dict[str, Any], step_text: str) -> None:
        """Actualiza el texto de progreso del elemento activo."""
        with self._lock:
            item["step"] = step_text
            self._message = f"{item['name']} — {step_text}"
            self._append_log(f"  {item['name']}: {step_text}")

    def _set_loading_model(self, model_name: str, device_name: str) -> None:
        """Registra en estado y logs la carga de un modelo Demucs."""
        with self._lock:
            self._status = "loading_model"
            self._message = f"Cargando modelo {model_name} en {device_name}..."
            self._append_log(self._message)

    def _mark_remaining_cancelled(self) -> None:
        """Marca como cancelados todos los elementos que seguían esperando en cola."""
        with self._lock:
            for item in self._items:
                if item["status"] == "en_cola":
                    item["status"] = "cancelada"
                    item["step"] = ""
            self._status = "cancelled"
            self._active_song = None
            self._message = "Cola cancelada por el usuario."
            self._append_log(self._message)

    def _process_single_item(self, item: dict[str, Any]) -> tuple[str, float]:
        """Ejecuta el trabajo de una sola canción según su modo y devuelve (resultado, segundos)."""
        started_at = time.monotonic()
        if item["mode"] == "karaoke":
            outcome = run_karaoke_target(
                target=item["target"],
                background_path=item["background_path"],
                bitrate=item["bitrate"],
                skip_existing=item["skip_existing"],
                lyrics_source=item["lyrics_source"],
                vocal_level=item.get("vocal_level", DEFAULT_VOCAL_LEVEL),
                on_step=lambda step: self._set_item_step(item, step),
                on_loading_model=lambda m, _d, label: self._set_loading_model(m, label),
            )
            return outcome, time.monotonic() - started_at

        song_dir = Path(item["output_dir"])
        if item["skip_existing"] and is_song_already_separated(
            song_dir, include_guitar=item["include_guitar"]
        ):
            return "skipped", time.monotonic() - started_at

        active_device, device_name = resolve_device("auto")
        self._set_loading_model(DEFAULT_MODEL, device_name)
        model = load_demucs_model(model_name=DEFAULT_MODEL, device=active_device)
        self._set_item_step(item, "Separando pistas MP3...")
        separate_song(
            audio_path=Path(item["source_path"]),
            song_dir=song_dir,
            model=model,
            device=active_device,
            include_guitar=item["include_guitar"],
            bitrate=item["bitrate"],
        )
        return "completed", time.monotonic() - started_at

    def _worker_loop(self) -> None:
        """Procesa los elementos de la cola FIFO secuencialmente hasta vaciarla o cancelar."""
        while True:
            if self._cancel_event.is_set():
                self._mark_remaining_cancelled()
                return

            item = self._next_pending_item()
            if item is None:
                with self._lock:
                    self._status = "finished"
                    self._active_song = None
                    completed = sum(1 for entry in self._items if entry["status"] == "completada")
                    skipped = sum(1 for entry in self._items if entry["status"] == "omitida")
                    failed = sum(1 for entry in self._items if entry["status"] == "error")
                    self._message = (
                        f"Cola finalizada: {completed} completadas, "
                        f"{skipped} omitidas, {failed} errores."
                    )
                    self._append_log(self._message)
                return

            try:
                outcome, elapsed = self._process_single_item(item)
                with self._lock:
                    if outcome == "skipped":
                        item["status"] = "omitida"
                        item["step"] = "Ya existía"
                        self._append_log(f"Omitida (ya procesada): {item['name']}")
                    else:
                        item["status"] = "completada"
                        item["step"] = f"Hecho en {elapsed:.1f} s"
                        self._append_log(
                            f"Completada: {item['name']} -> {item['output_dir']} ({elapsed:.1f} s)"
                        )
                    self._active_song = None
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    item["status"] = "error"
                    item["step"] = ""
                    item["error"] = str(exc)
                    self._active_song = None
                    self._append_log(f"Error en {item['name']}: {exc}")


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

    def _handle_enqueue(self) -> None:
        """Valida el cuerpo JSON y añade todas las canciones encontradas a la cola."""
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
        try:
            vocal_level = float(body.get("vocal_level", DEFAULT_VOCAL_LEVEL))
        except (ValueError, TypeError):
            self._send_json(
                {"error": "Nivel de voz guía inválido. Usa un número entre 0.0 y 0.5."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        if mode not in ("stems", "karaoke"):
            self._send_json(
                {"error": "Modo inválido. Usa 'stems' o 'karaoke'."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if not input_dir:
            self._send_json(
                {"error": "La carpeta o archivo de entrada es obligatorio."},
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
            if vocal_level < 0.0 or vocal_level > 0.5:
                self._send_json(
                    {"error": "Nivel de voz guía inválido. Usa un valor entre 0.0 y 0.5."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

        resolved_output = str(Path(output_dir).expanduser().resolve()) if output_dir else ""
        try:
            added, duplicates, message = JOB_STATE.enqueue(
                input_dir=input_dir,
                output_dir=resolved_output,
                include_guitar=include_guitar,
                bitrate=bitrate,
                skip_existing=skip_existing,
                mode=mode,
                background_path=background_path,
                lyrics_source=lyrics_source,
                vocal_level=vocal_level,
            )
        except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json(
            {
                "added": added,
                "duplicates": duplicates,
                "message": message,
                "status": JOB_STATE.snapshot(),
            }
        )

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
            info["default_vocal_level"] = DEFAULT_VOCAL_LEVEL
            info["vocal_levels"] = list(VALID_VOCAL_LEVELS)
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
                elif mode == "karaoke":
                    targets = resolve_karaoke_targets(resolved)
                    files_payload = []
                    for item in targets:
                        if item["mode"] == "stem_folder":
                            stem_dir = Path(item["stem_dir"])
                            total_bytes = sum(
                                p.stat().st_size
                                for p in stem_dir.iterdir()
                                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                            )
                            files_payload.append(
                                {
                                    "name": f"{item['name']} (pistas -> 1 karaoke)",
                                    "size_bytes": total_bytes,
                                }
                            )
                        else:
                            audio_path = Path(item["audio_path"])
                            files_payload.append(
                                {
                                    "name": audio_path.name,
                                    "size_bytes": audio_path.stat().st_size,
                                }
                            )
                else:
                    audio_files = list_audio_files(resolved)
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
            except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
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

    def _handle_upload_enqueue(self, params: dict[str, list[str]]) -> None:
        """Recibe un archivo de audio en streaming, lo guarda en uploads/ y lo encola."""
        raw_filename = params.get("filename", [""])[0]
        try:
            safe_name = _sanitize_upload_filename(raw_filename)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        mode = params.get("mode", ["stems"])[0].strip()
        output_dir = params.get("output_dir", [""])[0].strip()
        include_guitar = params.get("include_guitar", ["1"])[0] == "1"
        bitrate = params.get("bitrate", ["320k"])[0].strip()
        skip_existing = params.get("skip_existing", ["1"])[0] == "1"
        background_path = params.get("background_path", [str(DEFAULT_BACKGROUND)])[0].strip()
        lyrics_source = params.get("lyrics_source", ["auto"])[0].strip()
        try:
            vocal_level = float(params.get("vocal_level", [str(DEFAULT_VOCAL_LEVEL)])[0])
        except (ValueError, TypeError):
            self._send_json(
                {"error": "Nivel de voz guía inválido. Usa un número entre 0.0 y 0.5."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        if mode not in ("stems", "karaoke"):
            self._send_json(
                {"error": "Modo inválido. Usa 'stems' o 'karaoke'."},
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
            if vocal_level < 0.0 or vocal_level > 0.5:
                self._send_json(
                    {"error": "Nivel de voz guía inválido. Usa un valor entre 0.0 y 0.5."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(
                {"error": "Cabecera Content-Length inválida."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._send_json(
                {"error": "Tamaño de archivo fuera de rango (máximo 300 MB)."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        saved_path = UPLOADS_DIR / safe_name
        temp_path = UPLOADS_DIR / f"{safe_name}.tmp"
        remaining = content_length
        try:
            with temp_path.open("wb") as handle:
                while remaining > 0:
                    chunk = self.rfile.read(min(UPLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    handle.write(chunk)
                    remaining -= len(chunk)
            if remaining != 0:
                raise ValueError("La carga del archivo quedó incompleta.")
            temp_path.replace(saved_path)
        except (OSError, ValueError) as exc:
            if temp_path.exists():
                temp_path.unlink()
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        resolved_output = str(Path(output_dir).expanduser().resolve()) if output_dir else ""
        try:
            added, duplicates, message = JOB_STATE.enqueue(
                input_dir=str(saved_path),
                output_dir=resolved_output,
                include_guitar=include_guitar,
                bitrate=bitrate,
                skip_existing=skip_existing,
                mode=mode,
                background_path=background_path,
                lyrics_source=lyrics_source,
                vocal_level=vocal_level,
            )
        except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json(
            {
                "added": added,
                "duplicates": duplicates,
                "saved_path": str(saved_path),
                "message": message,
                "status": JOB_STATE.snapshot(),
            }
        )

    def do_POST(self) -> None:
        """Enruta peticiones POST para gestionar la cola y cancelaciones."""
        parsed = urlparse(self.path)
        route = parsed.path

        if route in ("/api/start", "/api/queue/add"):
            self._handle_enqueue()
            return

        if route == "/api/queue/upload":
            self._handle_upload_enqueue(parse_qs(parsed.query))
            return

        if route == "/api/queue/remove":
            try:
                body = self._read_json_body()
                item_id = int(body.get("id", 0))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": f"ID inválido: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            removed, message = JOB_STATE.remove_item(item_id)
            status = HTTPStatus.OK if removed else HTTPStatus.CONFLICT
            self._send_json({"message": message, "status": JOB_STATE.snapshot()}, status=status)
            return

        if route == "/api/queue/clear":
            removed = JOB_STATE.clear_finished()
            self._send_json(
                {
                    "removed": removed,
                    "message": f"Eliminados {removed} elementos finalizados.",
                    "status": JOB_STATE.snapshot(),
                }
            )
            return

        if route == "/api/cancel":
            ok, message = JOB_STATE.request_cancel()
            status = HTTPStatus.OK if ok else HTTPStatus.CONFLICT
            self._send_json({"message": message, "status": JOB_STATE.snapshot()}, status=status)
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

"""Motor de separación de pistas con Demucs htdemucs_6s y ffmpeg."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".aiff",
    ".aif",
}
DEFAULT_MODEL = "htdemucs_6s"
VALID_BITRATES = ("192k", "256k", "320k")
MIN_FREE_VRAM_BYTES = 1500 * 1024 * 1024

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def get_device_info() -> dict[str, Any]:
    """Obtiene información sobre el dispositivo de cómputo disponible (CUDA o CPU)."""
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        vram_free_mb: int | None = None
        vram_total_mb: int | None = None
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            vram_free_mb = free_bytes // (1024 * 1024)
            vram_total_mb = total_bytes // (1024 * 1024)
        except Exception:  # noqa: BLE001
            pass
        return {
            "device": "cuda",
            "device_name": device_name,
            "cuda_available": True,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
        }

    return {
        "device": "cpu",
        "device_name": "CPU",
        "cuda_available": False,
        "vram_free_mb": None,
        "vram_total_mb": None,
    }


def resolve_device(requested_device: str = "auto") -> tuple[str, str]:
    """Determina el dispositivo real de ejecución según la preferencia y VRAM libre."""
    if requested_device == "cpu":
        return "cpu", "CPU"

    if not torch.cuda.is_available():
        return "cpu", "CPU"

    device_name = torch.cuda.get_device_name(0)
    if requested_device == "cuda":
        return "cuda", device_name

    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        if free_bytes < MIN_FREE_VRAM_BYTES:
            free_mb = free_bytes // (1024 * 1024)
            return "cpu", f"CPU (VRAM libre insuficiente en {device_name}: {free_mb} MiB)"
    except Exception:  # noqa: BLE001
        return "cpu", "CPU"

    return "cuda", device_name


def list_audio_files(input_dir: str | Path) -> list[Path]:
    """Devuelve la lista ordenada de audios compatibles en el nivel superior."""
    directory = Path(input_dir).expanduser()
    if not directory.exists():
        raise FileNotFoundError(f"La carpeta de entrada no existe: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"La ruta de entrada no es una carpeta: {directory}")

    audio_files = [
        entry
        for entry in directory.iterdir()
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(audio_files, key=lambda path: path.name.lower())


def build_song_output_dirs(
    audio_files: list[Path], output_root: str | Path
) -> dict[Path, Path]:
    """Asigna una subcarpeta única por canción evitando colisiones de nombre."""
    root = Path(output_root).expanduser()
    stem_counts = Counter(path.stem for path in audio_files)
    mapping: dict[Path, Path] = {}

    for audio_path in audio_files:
        if stem_counts[audio_path.stem] > 1:
            ext_tag = audio_path.suffix.lstrip(".").lower()
            folder_name = f"{audio_path.stem}_{ext_tag}"
        else:
            folder_name = audio_path.stem
        mapping[audio_path] = root / folder_name

    return mapping


def expected_output_files(song_dir: Path, include_guitar: bool) -> list[Path]:
    """Devuelve las rutas MP3 esperadas dentro de la carpeta de una canción."""
    filenames = ["bateria.mp3", "bajo.mp3", "teclados_otros.mp3", "voz.mp3"]
    if include_guitar:
        filenames.append("guitarra.mp3")
    return [song_dir / name for name in filenames]


def is_song_already_separated(song_dir: Path, include_guitar: bool) -> bool:
    """Comprueba si todos los archivos MP3 esperados existen y no están vacíos."""
    for output_path in expected_output_files(song_dir, include_guitar):
        if not output_path.is_file() or output_path.stat().st_size == 0:
            return False
    return True


def decode_audio_to_tensor(
    audio_path: Path, sample_rate: int, channels: int
) -> torch.Tensor:
    """Decodifica un archivo de audio a tensor float32 (canales, muestras) con ffmpeg."""
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg falló al decodificar {audio_path.name}: {detail}")

    if not result.stdout:
        raise RuntimeError(f"ffmpeg devolvió audio vacío para {audio_path.name}.")

    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    usable_length = (samples.size // channels) * channels
    if usable_length == 0:
        raise RuntimeError(f"Audio sin muestras válidas en {audio_path.name}.")

    reshaped = samples[:usable_length].reshape(-1, channels).T
    return torch.from_numpy(reshaped.copy())


def encode_tensor_to_mp3(
    audio_tensor: torch.Tensor,
    sample_rate: int,
    output_path: Path,
    bitrate: str = "320k",
) -> None:
    """Codifica un tensor (canales, muestras) a MP3 usando ffmpeg de forma atómica."""
    if bitrate not in VALID_BITRATES:
        raise ValueError(f"Bitrate inválido: {bitrate}. Permitidos: {VALID_BITRATES}.")

    clamped = audio_tensor.detach().cpu().to(torch.float32).clamp(-1.0, 1.0)
    channels = int(clamped.shape[0])
    interleaved = clamped.T.contiguous().numpy().tobytes()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.mp3")

    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(temp_path),
    ]
    result = subprocess.run(command, input=interleaved, capture_output=True, check=False)
    if result.returncode != 0:
        if temp_path.exists():
            temp_path.unlink()
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg falló al codificar {output_path.name}: {detail}")

    temp_path.replace(output_path)


def combine_stems(
    stem_map: dict[str, torch.Tensor], include_guitar: bool = True
) -> dict[str, torch.Tensor]:
    """Combina las 6 pistas de htdemucs_6s en los 5 (o 4) archivos MP3 con voz separada."""
    required = ("drums", "bass", "piano", "other", "vocals")
    if include_guitar:
        required = (*required, "guitar")

    missing = [name for name in required if name not in stem_map]
    if missing:
        raise KeyError(f"Faltan pistas esperadas del modelo: {', '.join(missing)}")

    combined: dict[str, torch.Tensor] = {
        "bateria.mp3": stem_map["drums"],
        "bajo.mp3": stem_map["bass"],
        "teclados_otros.mp3": stem_map["piano"] + stem_map["other"],
        "voz.mp3": stem_map["vocals"],
    }
    if include_guitar:
        combined["guitarra.mp3"] = stem_map["guitar"]

    return combined


def load_demucs_model(model_name: str = DEFAULT_MODEL, device: str = "cpu") -> Any:
    """Carga y cachea el modelo Demucs en memoria para el dispositivo indicado."""
    cache_key = (model_name, device)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        model = get_model(model_name)
        model.to(device)
        model.eval()
        _MODEL_CACHE[cache_key] = model
        return model


def separate_song(
    audio_path: Path,
    song_dir: Path,
    model: Any,
    device: str,
    include_guitar: bool = True,
    bitrate: str = "320k",
) -> list[Path]:
    """Separa una canción en sus pistas MP3 y las guarda en song_dir."""
    sample_rate = int(model.samplerate)
    channels = int(model.audio_channels)
    wav = decode_audio_to_tensor(audio_path, sample_rate=sample_rate, channels=channels)

    reference = wav.mean(0)
    mean = reference.mean()
    std = reference.std()
    scale = std if float(std) > 0.0 else torch.tensor(1.0, dtype=wav.dtype)
    normalized = (wav - mean) / scale

    with torch.no_grad():
        sources = apply_model(
            model,
            normalized[None],
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )[0]

    sources = sources * scale + mean
    stem_map = {
        source_name: sources[index].cpu()
        for index, source_name in enumerate(model.sources)
    }

    output_tracks = combine_stems(stem_map, include_guitar=include_guitar)
    song_dir.mkdir(parents=True, exist_ok=True)

    written_files: list[Path] = []
    for filename, tensor in output_tracks.items():
        output_path = song_dir / filename
        encode_tensor_to_mp3(tensor, sample_rate=sample_rate, output_path=output_path, bitrate=bitrate)
        written_files.append(output_path)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return written_files


def _emit(
    on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]
) -> None:
    """Invoca el callback de progreso si está definido."""
    if on_event is not None:
        on_event(event)


def process_directory(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    include_guitar: bool = True,
    bitrate: str = "320k",
    skip_existing: bool = True,
    device: str = "auto",
    model_name: str = DEFAULT_MODEL,
    cancel_event: threading.Event | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Separa por lotes todas las canciones del nivel superior de input_dir."""
    if bitrate not in VALID_BITRATES:
        raise ValueError(f"Bitrate inválido: {bitrate}. Permitidos: {VALID_BITRATES}.")

    resolved_input = Path(input_dir).expanduser().resolve()
    resolved_output = Path(output_dir).expanduser().resolve() if output_dir else resolved_input

    audio_files = list_audio_files(resolved_input)
    output_dirs = build_song_output_dirs(audio_files, resolved_output)

    songs_meta = [
        {"name": audio_path.name, "output_dir": str(output_dirs[audio_path])}
        for audio_path in audio_files
    ]
    _emit(on_event, {"type": "start", "songs": songs_meta})

    if not audio_files:
        summary = {"total": 0, "completed": 0, "skipped": 0, "failed": 0}
        _emit(on_event, {"type": "finished", **summary})
        return summary

    completed = 0
    skipped = 0
    failed = 0
    model: Any = None
    active_device, device_name = resolve_device(device)

    for index, audio_path in enumerate(audio_files):
        if cancel_event is not None and cancel_event.is_set():
            _emit(on_event, {"type": "cancelled"})
            break

        song_dir = output_dirs[audio_path]
        if skip_existing and is_song_already_separated(song_dir, include_guitar=include_guitar):
            skipped += 1
            _emit(
                on_event,
                {
                    "type": "song_skipped",
                    "index": index,
                    "name": audio_path.name,
                    "output_dir": str(song_dir),
                },
            )
            continue

        if model is None:
            _emit(
                on_event,
                {
                    "type": "loading_model",
                    "model": model_name,
                    "device": active_device,
                    "device_name": device_name,
                },
            )
            model = load_demucs_model(model_name=model_name, device=active_device)

        _emit(
            on_event,
            {
                "type": "song_start",
                "index": index,
                "name": audio_path.name,
                "output_dir": str(song_dir),
            },
        )
        started_at = time.monotonic()
        try:
            separate_song(
                audio_path=audio_path,
                song_dir=song_dir,
                model=model,
                device=active_device,
                include_guitar=include_guitar,
                bitrate=bitrate,
            )
            elapsed = time.monotonic() - started_at
            completed += 1
            _emit(
                on_event,
                {
                    "type": "song_done",
                    "index": index,
                    "name": audio_path.name,
                    "output_dir": str(song_dir),
                    "elapsed_sec": elapsed,
                },
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            _emit(
                on_event,
                {
                    "type": "song_error",
                    "index": index,
                    "name": audio_path.name,
                    "output_dir": str(song_dir),
                    "error": str(exc),
                },
            )

    summary = {
        "total": len(audio_files),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
    }
    _emit(on_event, {"type": "finished", **summary})
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analiza los argumentos de línea de comandos para el modo CLI."""
    parser = argparse.ArgumentParser(
        description="Separa canciones de una carpeta en pistas MP3 con Demucs htdemucs_6s."
    )
    parser.add_argument("input_dir", help="Carpeta con las canciones a separar.")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Carpeta de salida (por defecto la misma carpeta de entrada).",
    )
    parser.add_argument(
        "--no-guitar",
        action="store_true",
        help="Omite la pista opcional guitarra.mp3.",
    )
    parser.add_argument(
        "--bitrate",
        choices=VALID_BITRATES,
        default="320k",
        help="Calidad MP3 de salida (por defecto 320k).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocesa canciones aunque ya tengan sus archivos MP3.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Dispositivo de inferencia (por defecto auto).",
    )
    return parser.parse_args(argv)


def _print_cli_event(event: dict[str, Any]) -> None:
    """Imprime en consola los eventos de progreso del modo CLI."""
    event_type = event.get("type")
    if event_type == "start":
        print(f"Canciones encontradas: {len(event['songs'])}")
    elif event_type == "loading_model":
        print(f"Cargando modelo {event['model']} en {event['device_name']}...")
    elif event_type == "song_start":
        print(f"[{event['index'] + 1}] Separando {event['name']}...")
    elif event_type == "song_done":
        print(
            f"    Listo -> {event['output_dir']} ({event['elapsed_sec']:.1f} s)"
        )
    elif event_type == "song_skipped":
        print(f"[{event['index'] + 1}] Omitida (ya separada): {event['name']}")
    elif event_type == "song_error":
        print(f"[{event['index'] + 1}] ERROR en {event['name']}: {event['error']}", file=sys.stderr)
    elif event_type == "cancelled":
        print("Proceso cancelado.")
    elif event_type == "finished":
        print(
            f"Finalizado: {event['completed']} completadas, "
            f"{event['skipped']} omitidas, {event['failed']} errores."
        )


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal para ejecutar Demuxor desde terminal."""
    args = parse_args(argv)
    summary = process_directory(
        input_dir=args.input_dir,
        output_dir=args.output,
        include_guitar=not args.no_guitar,
        bitrate=args.bitrate,
        skip_existing=not args.overwrite,
        device=args.device,
        on_event=_print_cli_event,
    )
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

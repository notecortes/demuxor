"""Pipeline de generación de videoclips karaoke (SRT -> sin voz -> MP4)."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import torch
from demucs.apply import apply_model

from separator import (
    SUPPORTED_EXTENSIONS,
    VALID_BITRATES,
    build_song_output_dirs,
    decode_audio_to_tensor,
    encode_tensor_to_mp3,
    list_audio_files,
    load_demucs_model,
    resolve_device,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BACKGROUND = BASE_DIR / "fondo.jpg"
DEFAULT_KARAOKE_MODEL = "htdemucs"
VALID_LYRICS_SOURCES = ("auto", "lrclib", "whisper")
DEFAULT_WHISPER_MODEL = "small"
LRCLIB_USER_AGENT = "Demuxor/1.0"
LRCLIB_TIMEOUT_SEC = 10
KARAOKE_LEAD_IN_SEC = 2.5
KARAOKE_LONG_GAP_SEC = 4.0
KARAOKE_COUNTDOWN_GAP_SEC = 3.0
DEFAULT_VOCAL_LEVEL = 0.15
VALID_VOCAL_LEVELS = (0.0, 0.15, 0.25)
VIDEO_FADE_SEC = 1.0

STEM_FILENAMES = {
    "bateria.mp3",
    "bajo.mp3",
    "teclados_otros.mp3",
    "guitarra.mp3",
    "voz.mp3",
    "instrumental.mp3",
}
NON_VOCAL_STEM_NAMES = ("bateria.mp3", "bajo.mp3", "teclados_otros.mp3", "guitarra.mp3")

_LRC_TIMESTAMP_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.,](\d{1,3}))?\]")
_PRACTICE_NOTE_RE = re.compile(
    r"\s*\((Versi[oó]n b[aá]sica|Riff|Intro[/_ ]Base|Base|R[ií]tmica|Solo|Lead|Doble Guitarra)\)\s*",
    flags=re.IGNORECASE,
)
_STOPWORDS = {"the", "los", "las", "el", "la", "de", "del", "of", "and", "y"}

_WHISPER_CACHE: dict[str, Any] = {}
_WHISPER_CACHE_LOCK = threading.Lock()


def _normalize_match_text(text: str) -> str:
    """Normaliza texto para comparar títulos y artistas ignorando acentos y signos."""
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    )
    ascii_text = ascii_text.replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def _strip_practice_note(title: str) -> str:
    """Elimina anotaciones de práctica (Riff, Base, Solo, etc.) del título."""
    return _PRACTICE_NOTE_RE.sub(" ", title).strip()


def parse_title_artist_from_name(name: str) -> tuple[str, str]:
    """Extrae (título, artista) desde un nombre tipo 'Título (Grupo)' o 'Grupo - Título'."""
    stem = name.strip()
    paren_match = re.match(r"^(.*)\s+\(([^()]+)\)$", stem)
    dash_match = re.match(r"^(.+?)\s+-\s+(.+)$", stem)
    if paren_match:
        title = _strip_practice_note(paren_match.group(1).strip())
        artist = paren_match.group(2).strip().replace("_", "/")
        return title.replace("_", " "), artist
    if dash_match:
        artist = dash_match.group(1).strip().replace("_", "/")
        title = _strip_practice_note(dash_match.group(2).strip())
        return title.replace("_", " "), artist
    return _strip_practice_note(stem).replace("_", " "), ""


def is_stem_folder(directory: Path) -> bool:
    """Detecta si una carpeta contiene exclusivamente pistas ya separadas por Demuxor."""
    if not directory.is_dir():
        return False
    audio_files = [
        entry
        for entry in directory.iterdir()
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return len(audio_files) >= 2 and all(
        entry.name.lower() in STEM_FILENAMES for entry in audio_files
    )


def resolve_karaoke_targets(
    input_path: str | Path, output_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Resuelve si la entrada es un archivo, una carpeta de pistas o un directorio de canciones."""
    resolved_input = Path(input_path).expanduser().resolve()
    if not resolved_input.exists():
        raise FileNotFoundError(f"La ruta de entrada no existe: {resolved_input}")

    if resolved_input.is_file():
        if resolved_input.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Formato de audio no compatible: {resolved_input.name}")
        output_root = Path(output_dir).expanduser().resolve() if output_dir else resolved_input.parent
        return [
            {
                "mode": "file",
                "name": resolved_input.name,
                "audio_path": resolved_input,
                "output_dir": output_root / resolved_input.stem,
            }
        ]

    if is_stem_folder(resolved_input):
        target_dir = Path(output_dir).expanduser().resolve() if output_dir else resolved_input
        return [
            {
                "mode": "stem_folder",
                "name": resolved_input.name,
                "stem_dir": resolved_input,
                "output_dir": target_dir,
            }
        ]

    output_root = Path(output_dir).expanduser().resolve() if output_dir else resolved_input
    raw_files = list_audio_files(resolved_input)
    song_files = [path for path in raw_files if path.name.lower() not in STEM_FILENAMES]
    if song_files:
        output_dirs = build_song_output_dirs(song_files, output_root)
        return [
            {
                "mode": "file",
                "name": path.name,
                "audio_path": path,
                "output_dir": output_dirs[path],
            }
            for path in song_files
        ]

    # Respaldo: si no hay canciones sueltas, detectar subcarpetas ya separadas en pistas.
    stem_subdirs = sorted(
        (child for child in resolved_input.iterdir() if child.is_dir() and is_stem_folder(child)),
        key=lambda path: path.name.lower(),
    )
    return [
        {
            "mode": "stem_folder",
            "name": subdir.name,
            "stem_dir": subdir,
            "output_dir": (output_root / subdir.name) if output_dir else subdir,
        }
        for subdir in stem_subdirs
    ]


def _probe_audio_metadata(audio_path: Path) -> dict[str, Any]:
    """Lee duración y etiquetas básicas de un archivo de audio con ffprobe."""
    title = ""
    artist = ""
    album = ""
    duration: float | None = None

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:format_tags=title,artist,album",
        "-of",
        "json",
        str(audio_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode == 0 and result.stdout.strip():
        try:
            payload = json.loads(result.stdout)
            fmt = payload.get("format", {})
            if fmt.get("duration") is not None:
                duration = float(fmt["duration"])
            tags = {k.lower(): str(v).strip() for k, v in (fmt.get("tags") or {}).items()}
            title = tags.get("title", "")
            artist = tags.get("artist", "")
            album = tags.get("album", "")
        except (ValueError, json.JSONDecodeError):
            pass

    return {
        "title": title,
        "artist": artist,
        "album": album,
        "duration": duration,
    }


def extract_song_metadata(audio_path: Path, name_hint: str | None = None) -> dict[str, Any]:
    """Extrae título, artista, álbum y duración usando ffprobe o un nombre de referencia."""
    meta = _probe_audio_metadata(audio_path)
    title = meta["title"]
    artist = meta["artist"]

    if name_hint:
        hint_title, hint_artist = parse_title_artist_from_name(name_hint)
        title = hint_title or title
        artist = hint_artist or artist
    elif not title or not artist:
        file_title, file_artist = parse_title_artist_from_name(audio_path.stem)
        title = title or file_title
        artist = artist or file_artist

    return {
        "title": _strip_practice_note(title),
        "artist": artist,
        "album": meta["album"],
        "duration": meta["duration"],
    }


def format_srt_timestamp(seconds: float) -> str:
    """Convierte segundos en formato de marca temporal SRT (HH:MM:SS,mmm)."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, ms = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def parse_lrc_to_cues(
    lrc_text: str, duration: float | None = None
) -> list[tuple[float, float, str]]:
    """Convierte letras sincronizadas LRC en una lista ordenada de bloques (inicio, fin, texto)."""
    entries: list[tuple[float, str]] = []

    for raw_line in lrc_text.splitlines():
        matches = list(_LRC_TIMESTAMP_RE.finditer(raw_line))
        if not matches:
            continue
        text = _LRC_TIMESTAMP_RE.sub("", raw_line).strip()
        for match in matches:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac_raw = match.group(3) or "0"
            frac_seconds = int(frac_raw.ljust(3, "0")[:3]) / 1000.0
            timestamp = minutes * 60.0 + seconds + frac_seconds
            entries.append((timestamp, text))

    entries.sort(key=lambda item: item[0])

    cues: list[tuple[float, float, str]] = []
    for index, (start, text) in enumerate(entries):
        if not text:
            continue

        if index + 1 < len(entries):
            next_start = entries[index + 1][0]
            end = min(next_start, start + 8.0)
        elif duration is not None and duration > start:
            end = min(duration, start + 6.0)
        else:
            end = start + 5.0

        if end <= start:
            end = start + 0.5

        cues.append((start, end, text))

    return cues


def format_srt(cues: list[tuple[float, float, str]]) -> str:
    """Formatea bloques (inicio, fin, texto) como contenido de archivo SRT UTF-8."""
    blocks: list[str] = []
    for idx, (start, end, text) in enumerate(cues, start=1):
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
            f"{text.strip()}"
        )
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def format_ass_timestamp(seconds: float) -> str:
    """Convierte segundos en formato de marca temporal ASS (H:MM:SS.cc)."""
    clamped = max(0.0, float(seconds))
    total_cs = int(round(clamped * 100))
    hours, remainder = divmod(total_cs, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, cs = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    """Escapa llaves y barras invertidas para evitar que ASS los interprete como etiquetas."""
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r", "")
        .replace("\n", "\\N")
    )


def estimate_word_timings(
    start: float, end: float, text: str
) -> list[tuple[float, float, str]]:
    """Estima tiempos por palabra proporcionales a su longitud dentro del bloque."""
    words = [word for word in text.strip().split() if word]
    if not words:
        return []

    total_span = max(0.2, float(end) - float(start))
    char_count = sum(max(1, sum(ch.isalnum() for ch in word)) for word in words)
    active_span = min(total_span, max(1.2, len(words) * 0.55 + char_count * 0.06))
    weights = [max(1, sum(ch.isalnum() for ch in word)) for word in words]
    total_weight = float(sum(weights))

    cursor = float(start)
    result: list[tuple[float, float, str]] = []
    for index, (word, weight) in enumerate(zip(words, weights)):
        if index == len(words) - 1:
            word_end = float(start) + active_span
        else:
            word_end = cursor + active_span * (weight / total_weight)
        result.append((cursor, max(cursor + 0.05, word_end), word))
        cursor = word_end
    return result


def build_karaoke_ass_line(
    start: float,
    end: float,
    text: str,
    words: list[tuple[float, float, str]] | None = None,
    display_start: float | None = None,
) -> str:
    """Construye una línea Dialogue ASS con espera inicial en blanco y barrido \\kf amarillo."""
    word_list = words if words else estimate_word_timings(start, end, text)
    if not word_list:
        return _escape_ass_text(text.strip())

    parts: list[str] = []
    cursor = float(display_start if display_start is not None else start)
    for index, (word_start, word_end, word_text) in enumerate(word_list):
        gap_cs = int(round((float(word_start) - cursor) * 100))
        if (index == 0 and gap_cs > 0) or gap_cs > 5:
            parts.append(f"{{\\k{gap_cs}}}")
        duration_cs = max(1, int(round((float(word_end) - float(word_start)) * 100)))
        suffix = " " if index < len(word_list) - 1 else ""
        parts.append(f"{{\\kf{duration_cs}}}{_escape_ass_text(word_text.strip())}{suffix}")
        cursor = max(cursor, float(word_end))
    return "".join(parts)


def format_ass(
    cues: list[tuple[float, float, str]],
    word_timings: list[list[tuple[float, float, str]] | None] | None = None,
) -> str:
    """Formatea archivo ASS 1920x1080 en 2 líneas: actual arriba (barrido amarillo) y siguiente abajo."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1920\n"
        "PlayResY: 1080\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Karaoke,DejaVu Sans,58,&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,4,2,2,80,80,150,1\n"
        "Style: KaraokeNext,DejaVu Sans,44,&H30DCDCDC,&H30DCDCDC,&H00000000,&H80000000,"
        "0,0,0,0,100,100,0,0,1,3,1,2,80,80,55,1\n"
        "Style: KaraokeCountdown,DejaVu Sans,42,&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,3,1,2,80,80,225,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    if not cues:
        return ""

    lines: list[str] = []
    prev_top_end = 0.0
    for index, (start, end, text) in enumerate(cues):
        is_entry_after_gap = index == 0 or (start - prev_top_end > KARAOKE_COUNTDOWN_GAP_SEC)
        if index == 0:
            top_start = max(0.0, start - KARAOKE_LEAD_IN_SEC)
        elif start - prev_top_end <= KARAOKE_LONG_GAP_SEC:
            top_start = prev_top_end
        else:
            top_start = max(prev_top_end, start - KARAOKE_LEAD_IN_SEC)

        if index + 1 < len(cues) and cues[index + 1][0] > start:
            top_end = min(end, cues[index + 1][0])
        else:
            top_end = end

        if top_end <= top_start:
            top_end = max(end, top_start + 0.1)

        if is_entry_after_gap:
            lead_in = start - top_start
            if lead_in >= 1.2:
                span = min(2.4, lead_in)
                beat = span / 3.0
                countdown_marks = ("●  ●  ●", "●  ●", "●")
                for step_idx, mark in enumerate(countdown_marks):
                    c_start = start - (3 - step_idx) * beat
                    c_end = start - (2 - step_idx) * beat
                    lines.append(
                        f"Dialogue: 0,{format_ass_timestamp(c_start)},{format_ass_timestamp(c_end)},"
                        f"KaraokeCountdown,,0,0,0,,{mark}"
                    )

        words = (
            word_timings[index]
            if word_timings is not None and index < len(word_timings)
            else None
        )
        karaoke_text = build_karaoke_ass_line(
            start, end, text, words=words, display_start=top_start
        )
        lines.append(
            f"Dialogue: 0,{format_ass_timestamp(top_start)},{format_ass_timestamp(top_end)},"
            f"Karaoke,,0,0,0,,{karaoke_text}"
        )

        if index + 1 < len(cues):
            next_start, _, next_text = cues[index + 1]
            if next_start - top_end <= KARAOKE_LONG_GAP_SEC:
                escaped_next = _escape_ass_text(next_text.strip())
                lines.append(
                    f"Dialogue: 0,{format_ass_timestamp(top_start)},{format_ass_timestamp(top_end)},"
                    f"KaraokeNext,,0,0,0,,{{\\fad(150,100)}}{escaped_next}"
                )

        prev_top_end = top_end

    return header + "\n".join(lines) + "\n"


def _http_get_json(url: str) -> Any:
    """Realiza una petición GET JSON con User-Agent de Demuxor."""
    request = Request(url, headers={"User-Agent": LRCLIB_USER_AGENT})
    with urlopen(request, timeout=LRCLIB_TIMEOUT_SEC) as response:
        return json.loads(response.read().decode("utf-8"))


def _lrclib_candidate_matches(
    item: dict[str, Any], title: str, artist: str, duration: float | None
) -> bool:
    """Comprueba estrictamente que un resultado de LRCLIB corresponde a la canción buscada."""
    req_title = _normalize_match_text(_strip_practice_note(title))
    cand_title_raw = str(item.get("trackName") or "")
    cand_title = _normalize_match_text(cand_title_raw)
    cand_title_noparen = _normalize_match_text(re.sub(r"\([^)]*\)", " ", cand_title_raw))

    if not req_title or (req_title != cand_title and req_title != cand_title_noparen):
        return False

    req_artist = _normalize_match_text(artist)
    cand_artist = _normalize_match_text(str(item.get("artistName") or ""))

    if req_artist:
        if req_artist in cand_artist or cand_artist in req_artist:
            return True
        req_tokens = set(req_artist.split()) - _STOPWORDS
        cand_tokens = set(cand_artist.split()) - _STOPWORDS
        return bool(req_tokens and req_tokens.issubset(cand_tokens))

    # Sin artista conocido, exigir coincidencia exacta de título y duración muy cercana.
    if cand_title != req_title:
        return False
    item_dur = item.get("duration")
    if duration is not None and item_dur is not None:
        return abs(float(item_dur) - duration) <= 5.0
    return False


def _pick_best_lrclib_candidate(
    candidates: list[dict[str, Any]],
    title: str = "",
    artist: str = "",
    duration: float | None = None,
) -> dict[str, Any] | None:
    """Elige el mejor resultado de LRCLIB que coincida con título y artista."""
    valid = [
        item
        for item in candidates
        if str(item.get("syncedLyrics") or "").strip()
        and _lrclib_candidate_matches(item, title=title, artist=artist, duration=duration)
    ]
    if not valid:
        return None
    if duration is None:
        return valid[0]

    def score(item: dict[str, Any]) -> tuple[int, float]:
        item_dur = item.get("duration")
        if item_dur is None:
            return (1, 9999.0)
        diff = abs(float(item_dur) - duration)
        return (0 if diff <= 15.0 else 1, diff)

    valid.sort(key=score)
    return valid[0]


def fetch_synced_lyrics_lrclib(
    title: str, artist: str, duration: float | None = None
) -> list[tuple[float, float, str]]:
    """Busca letra sincronizada exacta en LRCLIB y devuelve los bloques listos para SRT."""
    clean_title = _strip_practice_note(title)
    clean_artist = artist.strip()
    if not clean_title:
        return []

    if clean_artist:
        params: dict[str, str] = {
            "track_name": clean_title,
            "artist_name": clean_artist,
        }
        if duration is not None:
            params["duration"] = str(int(round(duration)))
        url = f"https://lrclib.net/api/get?{urlencode(params)}"
        try:
            exact = _http_get_json(url)
            if (
                isinstance(exact, dict)
                and str(exact.get("syncedLyrics") or "").strip()
                and _lrclib_candidate_matches(
                    exact, title=clean_title, artist=clean_artist, duration=duration
                )
            ):
                return parse_lrc_to_cues(exact["syncedLyrics"], duration=duration)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, ValueError):
            pass

    query = f"{clean_title} {clean_artist}".strip()
    search_url = f"https://lrclib.net/api/search?{urlencode({'q': query})}"
    try:
        results = _http_get_json(search_url)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return []

    if not isinstance(results, list):
        return []

    best = _pick_best_lrclib_candidate(
        results, title=clean_title, artist=clean_artist, duration=duration
    )
    if best is None:
        return []

    return parse_lrc_to_cues(best["syncedLyrics"], duration=duration)


def load_whisper_model(model_size: str = DEFAULT_WHISPER_MODEL) -> Any:
    """Carga y cachea un modelo local de faster-whisper en CPU int8."""
    with _WHISPER_CACHE_LOCK:
        cached = _WHISPER_CACHE.get(model_size)
        if cached is not None:
            return cached

        from faster_whisper import WhisperModel

        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _WHISPER_CACHE[model_size] = model
        return model


def extract_whisper_words(
    audio_path: Path,
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
) -> tuple[
    list[tuple[float, float, str]],
    list[list[tuple[float, float, str]] | None],
    list[tuple[float, float, str]],
]:
    """Ejecuta faster-whisper y devuelve bloques, palabras por bloque y lista plana de palabras."""
    model = load_whisper_model(model_size=model_size)
    # Decodificar con ffmpeg a float32 16 kHz mono evita incompatibilidades con PyAV reciente.
    if audio_path.is_file():
        audio_input: Any = (
            decode_audio_to_tensor(audio_path, sample_rate=16000, channels=1)
            .squeeze(0)
            .numpy()
        )
    else:
        audio_input = str(audio_path)

    segments, _ = model.transcribe(
        audio_input,
        task="transcribe",
        language=language or None,
        vad_filter=True,
        word_timestamps=True,
    )
    cues: list[tuple[float, float, str]] = []
    word_timings: list[list[tuple[float, float, str]] | None] = []
    all_words: list[tuple[float, float, str]] = []
    for segment in segments:
        text = str(segment.text).strip()
        if not text:
            continue
        start = float(segment.start)
        end = max(start + 0.5, float(segment.end))
        cues.append((start, end, text))

        raw_words = getattr(segment, "words", None) or []
        parsed_words: list[tuple[float, float, str]] = []
        for word in raw_words:
            word_text = str(getattr(word, "word", "")).strip()
            if not word_text:
                continue
            w_start = float(word.start)
            w_end = max(w_start + 0.05, float(word.end))
            entry = (w_start, w_end, word_text)
            parsed_words.append(entry)
            all_words.append(entry)
        word_timings.append(parsed_words if parsed_words else None)
    return cues, word_timings, all_words


def transcribe_lyrics_whisper_with_words(
    audio_path: Path,
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
) -> tuple[list[tuple[float, float, str]], list[list[tuple[float, float, str]] | None]]:
    """Transcribe la letra en idioma original con marcas de tiempo por palabra."""
    cues, word_timings, _ = extract_whisper_words(
        audio_path=audio_path,
        model_size=model_size,
        language=language,
    )
    return cues, word_timings


def _interpolate_line_words(
    line_words: list[str],
    aligned: list[tuple[float, float] | None],
    fallback_start: float,
    fallback_end: float,
) -> list[tuple[float, float, str]]:
    """Rellena tiempos de palabras no emparejadas interpolando entre anclas vecinas."""
    count = len(line_words)
    anchors = [idx for idx, val in enumerate(aligned) if val is not None]
    if not anchors:
        return estimate_word_timings(fallback_start, fallback_end, " ".join(line_words))

    result: list[tuple[float, float] | None] = list(aligned)
    first_idx = anchors[0]
    if first_idx > 0:
        first_start = aligned[first_idx][0]  # type: ignore[index]
        span_start = min(fallback_start, max(0.0, first_start - 0.35 * first_idx))
        if first_start <= span_start:
            span_start = max(0.0, first_start - 0.15 * first_idx)
        weights = [max(1, len(_normalize_match_text(w))) for w in line_words[:first_idx]]
        total_w = float(sum(weights))
        cursor = span_start
        for idx, weight in enumerate(weights):
            w_end = cursor + (first_start - span_start) * (weight / total_w)
            result[idx] = (cursor, max(cursor + 0.05, w_end))
            cursor = w_end

    for a_pos in range(len(anchors) - 1):
        left = anchors[a_pos]
        right = anchors[a_pos + 1]
        if right - left <= 1:
            continue
        gap_start = aligned[left][1]  # type: ignore[index]
        gap_end = aligned[right][0]  # type: ignore[index]
        if gap_end <= gap_start:
            gap_end = gap_start + 0.05 * (right - left - 1)
        weights = [max(1, len(_normalize_match_text(w))) for w in line_words[left + 1 : right]]
        total_w = float(sum(weights))
        cursor = gap_start
        for offset, weight in enumerate(weights):
            w_end = cursor + (gap_end - gap_start) * (weight / total_w)
            result[left + 1 + offset] = (cursor, max(cursor + 0.05, w_end))
            cursor = w_end

    last_idx = anchors[-1]
    if last_idx < count - 1:
        last_end = aligned[last_idx][1]  # type: ignore[index]
        span_end = max(fallback_end, last_end + 0.3 * (count - 1 - last_idx))
        weights = [max(1, len(_normalize_match_text(w))) for w in line_words[last_idx + 1 :]]
        total_w = float(sum(weights))
        cursor = last_end
        for offset, weight in enumerate(weights):
            w_end = cursor + (span_end - last_end) * (weight / total_w)
            result[last_idx + 1 + offset] = (cursor, max(cursor + 0.05, w_end))
            cursor = w_end

    return [
        (pair[0], max(pair[0] + 0.05, pair[1]), word)  # type: ignore[index]
        for pair, word in zip(result, line_words)
    ]


def align_cues_with_whisper_words(
    cues: list[tuple[float, float, str]],
    whisper_words: list[tuple[float, float, str]],
) -> tuple[list[tuple[float, float, str]], list[list[tuple[float, float, str]] | None]]:
    """Alinea la letra exacta (LRCLIB) con los tiempos reales por palabra detectados por Whisper."""
    if not cues or not whisper_words:
        return list(cues), [None for _ in cues]

    aligned_cues: list[tuple[float, float, str]] = []
    aligned_words: list[list[tuple[float, float, str]] | None] = []
    min_time = 0.0

    for index, (start, end, text) in enumerate(cues):
        line_tokens = [tok for tok in text.strip().split() if tok]
        line_norms = [_normalize_match_text(tok) for tok in line_tokens]
        if not line_tokens:
            aligned_cues.append((start, end, text))
            aligned_words.append(None)
            continue

        window_start = max(min_time, start - 1.5)
        window_end = end + 1.5
        window_words = [
            w for w in whisper_words if w[1] >= window_start and w[0] <= window_end
        ]
        window_norms = [_normalize_match_text(w[2]) for w in window_words]

        matched: list[tuple[float, float] | None] = [None] * len(line_tokens)
        if window_norms:
            matcher = SequenceMatcher(None, line_norms, window_norms, autojunk=False)
            for block in matcher.get_matching_blocks():
                for offset in range(block.size):
                    l_idx = block.a + offset
                    w_idx = block.b + offset
                    if line_norms[l_idx]:
                        w_start, w_end, _ = window_words[w_idx]
                        matched[l_idx] = (w_start, w_end)

        if any(pair is not None for pair in matched):
            line_word_timings = _interpolate_line_words(line_tokens, matched, start, end)
            new_start = max(min_time, line_word_timings[0][0])
            new_end = max(new_start + 0.3, line_word_timings[-1][1])
            if index + 1 < len(cues) and cues[index + 1][0] > new_start + 0.3:
                new_end = min(new_end, cues[index + 1][0] + 0.5)
            aligned_cues.append((new_start, new_end, text))
            aligned_words.append(line_word_timings)
            min_time = new_start + 0.1
        else:
            aligned_cues.append((start, end, text))
            aligned_words.append(None)
            min_time = max(min_time, start)

    return aligned_cues, aligned_words


def transcribe_lyrics_whisper(
    audio_path: Path,
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
) -> list[tuple[float, float, str]]:
    """Transcribe localmente la letra en el idioma original de la canción (sin traducir)."""
    cues, _ = transcribe_lyrics_whisper_with_words(
        audio_path=audio_path,
        model_size=model_size,
        language=language,
    )
    return cues


def generate_subtitles_for_song(
    audio_path: Path,
    srt_path: Path,
    ass_path: Path | None = None,
    lyrics_source: str = "auto",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    name_hint: str | None = None,
    vocals_audio_path: Path | None = None,
    align_with_whisper: bool = True,
) -> tuple[str, int]:
    """Obtiene letra en idioma original, la alinea con la voz aislada y guarda SRT/ASS."""
    if lyrics_source not in VALID_LYRICS_SOURCES:
        raise ValueError(
            f"Fuente de letra inválida: {lyrics_source}. Permitidas: {VALID_LYRICS_SOURCES}."
        )

    metadata = extract_song_metadata(audio_path, name_hint=name_hint)
    alignment_audio = vocals_audio_path if vocals_audio_path and vocals_audio_path.is_file() else audio_path
    cues: list[tuple[float, float, str]] = []
    word_timings: list[list[tuple[float, float, str]] | None] | None = None
    source_used = "ninguna"

    if lyrics_source in ("auto", "lrclib"):
        cues = fetch_synced_lyrics_lrclib(
            title=metadata["title"],
            artist=metadata["artist"],
            duration=metadata["duration"],
        )
        if cues:
            source_used = "lrclib"
            if lyrics_source == "auto" and align_with_whisper:
                try:
                    _, _, whisper_words = extract_whisper_words(
                        audio_path=alignment_audio,
                        model_size=whisper_model,
                        language=language,
                    )
                    if whisper_words:
                        cues, word_timings = align_cues_with_whisper_words(cues, whisper_words)
                        source_used = "lrclib+whisper"
                except Exception:  # noqa: BLE001
                    pass

    if not cues and lyrics_source in ("auto", "whisper"):
        cues, word_timings = transcribe_lyrics_whisper_with_words(
            audio_path=alignment_audio,
            model_size=whisper_model,
            language=language,
        )
        if cues:
            source_used = "whisper"

    srt_content = format_srt(cues)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    temp_srt = srt_path.with_name(f"{srt_path.stem}.tmp.srt")
    temp_srt.write_text(srt_content, encoding="utf-8")
    temp_srt.replace(srt_path)

    if ass_path is not None:
        ass_content = format_ass(cues, word_timings=word_timings)
        ass_path.parent.mkdir(parents=True, exist_ok=True)
        temp_ass = ass_path.with_name(f"{ass_path.stem}.tmp.ass")
        temp_ass.write_text(ass_content, encoding="utf-8")
        temp_ass.replace(ass_path)

    return source_used, len(cues)


def generate_srt_for_song(
    audio_path: Path,
    srt_path: Path,
    lyrics_source: str = "auto",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    name_hint: str | None = None,
) -> tuple[str, int]:
    """Mantiene compatibilidad generando solo letra.srt en idioma original."""
    return generate_subtitles_for_song(
        audio_path=audio_path,
        srt_path=srt_path,
        ass_path=None,
        lyrics_source=lyrics_source,
        whisper_model=whisper_model,
        language=language,
        name_hint=name_hint,
    )


def subtract_vocals(
    original_wav: torch.Tensor,
    vocals: torch.Tensor,
    vocal_level: float = 0.0,
) -> torch.Tensor:
    """Resta la pista de voz del original dejando un porcentaje opcional de voz guía (0.0 a 0.5)."""
    level = float(vocal_level)
    if level < 0.0 or level > 0.5:
        raise ValueError(f"Nivel de voz guía inválido: {vocal_level}. Debe estar entre 0.0 y 0.5.")
    min_len = min(int(original_wav.shape[-1]), int(vocals.shape[-1]))
    removal = 1.0 - level
    return original_wav[..., :min_len] - removal * vocals[..., :min_len]


def _save_vocals_wav(vocals: torch.Tensor, sample_rate: int, output_path: Path) -> Path:
    """Guarda la pista vocal aislada como WAV mono 16 kHz temporal para alineación con Whisper."""
    clamped = vocals.detach().cpu().to(torch.float32).clamp(-1.0, 1.0)
    channels = int(clamped.shape[0])
    interleaved = clamped.T.contiguous().numpy().astype(np.float32).tobytes()
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    result = subprocess.run(command, input=interleaved, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg falló al guardar voz temporal: {detail}")
    return output_path


def mix_audio_files_to_mp3(
    audio_paths: list[Path],
    output_path: Path,
    bitrate: str = "320k",
    guide_vocal_path: Path | None = None,
    vocal_level: float = 0.0,
) -> Path:
    """Mezcla pistas no vocales y opcionalmente una voz guía atenuada en un único MP3."""
    if not audio_paths:
        raise ValueError("No hay pistas instrumentales para mezclar.")
    if bitrate not in VALID_BITRATES:
        raise ValueError(f"Bitrate inválido: {bitrate}. Permitidos: {VALID_BITRATES}.")
    level = float(vocal_level)
    if level < 0.0 or level > 0.5:
        raise ValueError(f"Nivel de voz guía inválido: {vocal_level}. Debe estar entre 0.0 y 0.5.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.tmp.mp3")

    include_guide = guide_vocal_path is not None and guide_vocal_path.is_file() and level > 0.0
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    for path in audio_paths:
        command.extend(["-i", str(path.resolve())])
    if include_guide and guide_vocal_path is not None:
        command.extend(["-i", str(guide_vocal_path.resolve())])

    total_inputs = len(audio_paths) + (1 if include_guide else 0)
    if total_inputs == 1:
        command.extend(["-c:a", "libmp3lame", "-b:a", bitrate, str(temp_path.resolve())])
    elif include_guide:
        guide_idx = len(audio_paths)
        base_labels = "".join(f"[{idx}:a]" for idx in range(len(audio_paths)))
        filter_expr = (
            f"[{guide_idx}:a]volume={level:.3f}[vg];"
            f"{base_labels}[vg]amix=inputs={total_inputs}:"
            "duration=longest:dropout_transition=0:normalize=0[out]"
        )
        command.extend(
            [
                "-filter_complex",
                filter_expr,
                "-map",
                "[out]",
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                str(temp_path.resolve()),
            ]
        )
    else:
        inputs_label = "".join(f"[{idx}:a]" for idx in range(total_inputs))
        filter_expr = (
            f"{inputs_label}amix=inputs={total_inputs}:"
            "duration=longest:dropout_transition=0:normalize=0[out]"
        )
        command.extend(
            [
                "-filter_complex",
                filter_expr,
                "-map",
                "[out]",
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                str(temp_path.resolve()),
            ]
        )

    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        if temp_path.exists():
            temp_path.unlink()
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg falló al mezclar {output_path.name}: {detail}")

    temp_path.replace(output_path)
    return output_path


def remove_vocals(
    audio_path: Path,
    instrumental_path: Path,
    model: Any,
    device: str,
    bitrate: str = "320k",
    vocal_level: float = 0.0,
    vocals_out_path: Path | None = None,
) -> Path:
    """Extrae solo la pista vocal, la resta dejando voz guía opcional y guarda instrumental.mp3."""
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

    vocals_index = list(model.sources).index("vocals")
    vocals = (sources[vocals_index] * scale + mean).cpu()
    if vocals_out_path is not None:
        _save_vocals_wav(vocals, sample_rate=sample_rate, output_path=vocals_out_path)

    instrumental = subtract_vocals(wav, vocals, vocal_level=vocal_level)
    encode_tensor_to_mp3(
        instrumental,
        sample_rate=sample_rate,
        output_path=instrumental_path,
        bitrate=bitrate,
    )

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return instrumental_path


def render_karaoke_video(
    background_path: Path,
    instrumental_path: Path,
    srt_path: Path,
    video_path: Path,
) -> Path:
    """Genera el vídeo MP4 karaoke con fondo fijo, audio instrumental y subtítulos incrustados."""
    bg_resolved = Path(background_path).expanduser().resolve()
    if not bg_resolved.is_file():
        raise FileNotFoundError(f"No se encontró la imagen de fondo: {bg_resolved}")

    video_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = video_path.with_name(f"{video_path.stem}.tmp.mp4")

    video_filter = "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080"
    has_subtitles = srt_path.is_file() and bool(srt_path.read_text(encoding="utf-8").strip())
    if has_subtitles:
        # Se usa solo srt_path.name junto con cwd=srt_path.parent para evitar escapes frágiles.
        if srt_path.suffix.lower() == ".ass":
            video_filter = f"{video_filter},ass={srt_path.name}"
        else:
            style = (
                "FontName=DejaVu Sans,FontSize=26,Bold=1,"
                "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,"
                "BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=55"
            )
            video_filter = (
                f"{video_filter},subtitles={srt_path.name}:charenc=UTF-8:force_style='{style}'"
            )

    audio_duration = _probe_audio_metadata(instrumental_path)["duration"]
    if audio_duration is not None and audio_duration > 0.2:
        fade_d = min(VIDEO_FADE_SEC, audio_duration / 2.0)
        fade_out_start = max(0.0, audio_duration - fade_d)
        video_filter = (
            f"{video_filter},"
            f"fade=t=in:st=0:d={fade_d:.3f},"
            f"fade=t=out:st={fade_out_start:.3f}:d={fade_d:.3f}"
        )

    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-loop",
        "1",
        "-framerate",
        "24",
        "-i",
        str(bg_resolved),
        "-i",
        str(instrumental_path.resolve()),
        "-vf",
        video_filter,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-tune",
        "stillimage",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "24",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(temp_path.resolve()),
    ]
    result = subprocess.run(
        command,
        cwd=str(srt_path.parent.resolve()),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        if temp_path.exists():
            temp_path.unlink()
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg falló al renderizar {video_path.name}: {detail}")

    temp_path.replace(video_path)
    return video_path


def expected_karaoke_files(song_dir: Path) -> list[Path]:
    """Devuelve los cuatro archivos generados para cada videoclip karaoke."""
    return [
        song_dir / "letra.srt",
        song_dir / "letra.ass",
        song_dir / "instrumental.mp3",
        song_dir / "karaoke.mp4",
    ]


def is_karaoke_already_generated(song_dir: Path) -> bool:
    """Comprueba si la canción ya tiene letra.srt, letra.ass, instrumental.mp3 y karaoke.mp4."""
    srt_path = song_dir / "letra.srt"
    ass_path = song_dir / "letra.ass"
    instrumental_path = song_dir / "instrumental.mp3"
    video_path = song_dir / "karaoke.mp4"
    return (
        srt_path.is_file()
        and ass_path.is_file()
        and instrumental_path.is_file()
        and instrumental_path.stat().st_size > 0
        and video_path.is_file()
        and video_path.stat().st_size > 0
    )


def _emit(
    on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]
) -> None:
    """Invoca el callback de progreso si está definido."""
    if on_event is not None:
        on_event(event)


def run_karaoke_target(
    target: dict[str, Any],
    background_path: str | Path = DEFAULT_BACKGROUND,
    bitrate: str = "320k",
    skip_existing: bool = True,
    lyrics_source: str = "auto",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    device: str = "auto",
    model_name: str = DEFAULT_KARAOKE_MODEL,
    vocal_level: float = DEFAULT_VOCAL_LEVEL,
    on_step: Callable[[str], None] | None = None,
    on_loading_model: Callable[[str, str, str], None] | None = None,
) -> str:
    """Ejecuta el pipeline karaoke (audio sin/con voz guía, letra alineada y MP4 con fundidos)."""
    resolved_bg = Path(background_path).expanduser().resolve()
    if not resolved_bg.is_file():
        raise FileNotFoundError(f"No se encontró la imagen de fondo: {resolved_bg}")

    song_dir = Path(target["output_dir"])
    if skip_existing and is_karaoke_already_generated(song_dir):
        return "skipped"

    song_dir.mkdir(parents=True, exist_ok=True)
    srt_path = song_dir / "letra.srt"
    ass_path = song_dir / "letra.ass"
    instrumental_path = song_dir / "instrumental.mp3"
    video_path = song_dir / "karaoke.mp4"

    if target["mode"] == "stem_folder":
        stem_dir = Path(target["stem_dir"])
        voice_path = stem_dir / "voz.mp3"
        non_vocal_paths = [
            stem_dir / name
            for name in NON_VOCAL_STEM_NAMES
            if (stem_dir / name).is_file()
        ]
        lyric_audio = voice_path if voice_path.is_file() else non_vocal_paths[0]
        if on_step is not None:
            on_step("1/3 Obteniendo y alineando letra (.srt y .ass)")
        source_used, cue_count = generate_subtitles_for_song(
            audio_path=lyric_audio,
            srt_path=srt_path,
            ass_path=ass_path,
            lyrics_source=lyrics_source,
            whisper_model=whisper_model,
            language=language,
            name_hint=stem_dir.name,
            vocals_audio_path=voice_path if voice_path.is_file() else None,
        )
        if on_step is not None:
            on_step(f"2/3 Creando audio karaoke (letra: {source_used}, {cue_count} líneas)")
        mix_audio_files_to_mp3(
            audio_paths=non_vocal_paths,
            output_path=instrumental_path,
            bitrate=bitrate,
            guide_vocal_path=voice_path if voice_path.is_file() else None,
            vocal_level=vocal_level,
        )
    else:
        audio_path = Path(target["audio_path"])
        active_device, device_name = resolve_device(device)
        if on_loading_model is not None:
            on_loading_model(model_name, active_device, device_name)
        model = load_demucs_model(model_name=model_name, device=active_device)

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_vocals = Path(tmp_dir) / "vocals_16k.wav"
            if on_step is not None:
                pct = int(round(vocal_level * 100))
                on_step(f"1/3 Extrayendo voz y pista karaoke (voz guía: {pct}%)")
            remove_vocals(
                audio_path=audio_path,
                instrumental_path=instrumental_path,
                model=model,
                device=active_device,
                bitrate=bitrate,
                vocal_level=vocal_level,
                vocals_out_path=temp_vocals,
            )

            if on_step is not None:
                on_step("2/3 Alineando letra con la voz (.srt y .ass)")
            source_used, cue_count = generate_subtitles_for_song(
                audio_path=audio_path,
                srt_path=srt_path,
                ass_path=ass_path,
                lyrics_source=lyrics_source,
                whisper_model=whisper_model,
                language=language,
                vocals_audio_path=temp_vocals,
            )

    if on_step is not None:
        on_step(f"3/3 Generando video karaoke (.mp4, letra: {source_used}, {cue_count} líneas)")
    render_karaoke_video(
        background_path=resolved_bg,
        instrumental_path=instrumental_path,
        srt_path=ass_path,
        video_path=video_path,
    )
    return "completed"


def process_karaoke_directory(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    background_path: str | Path = DEFAULT_BACKGROUND,
    bitrate: str = "320k",
    skip_existing: bool = True,
    lyrics_source: str = "auto",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    device: str = "auto",
    model_name: str = DEFAULT_KARAOKE_MODEL,
    vocal_level: float = DEFAULT_VOCAL_LEVEL,
    cancel_event: threading.Event | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Genera videoclips karaoke en orden: SRT, quitar voz y renderizar un único MP4."""
    if bitrate not in VALID_BITRATES:
        raise ValueError(f"Bitrate inválido: {bitrate}. Permitidos: {VALID_BITRATES}.")
    if lyrics_source not in VALID_LYRICS_SOURCES:
        raise ValueError(
            f"Fuente de letra inválida: {lyrics_source}. Permitidas: {VALID_LYRICS_SOURCES}."
        )

    resolved_bg = Path(background_path).expanduser().resolve()
    if not resolved_bg.is_file():
        raise FileNotFoundError(f"No se encontró la imagen de fondo: {resolved_bg}")

    targets = resolve_karaoke_targets(input_dir, output_dir)
    songs_meta = [
        {"name": target["name"], "output_dir": str(target["output_dir"])}
        for target in targets
    ]
    _emit(on_event, {"type": "start", "songs": songs_meta})

    if not targets:
        summary = {"total": 0, "completed": 0, "skipped": 0, "failed": 0}
        _emit(on_event, {"type": "finished", **summary})
        return summary

    completed = 0
    skipped = 0
    failed = 0
    model_announced = False

    for index, target in enumerate(targets):
        if cancel_event is not None and cancel_event.is_set():
            _emit(on_event, {"type": "cancelled"})
            break

        song_dir = Path(target["output_dir"])
        target_name = str(target["name"])
        if skip_existing and is_karaoke_already_generated(song_dir):
            skipped += 1
            _emit(
                on_event,
                {
                    "type": "song_skipped",
                    "index": index,
                    "name": target_name,
                    "output_dir": str(song_dir),
                },
            )
            continue

        _emit(
            on_event,
            {
                "type": "song_start",
                "index": index,
                "name": target_name,
                "output_dir": str(song_dir),
            },
        )
        started_at = time.monotonic()

        def emit_loading(name: str, dev: str, dev_label: str) -> None:
            nonlocal model_announced
            if not model_announced:
                model_announced = True
                _emit(
                    on_event,
                    {
                        "type": "loading_model",
                        "model": name,
                        "device": dev,
                        "device_name": dev_label,
                    },
                )

        try:
            outcome = run_karaoke_target(
                target=target,
                background_path=resolved_bg,
                bitrate=bitrate,
                skip_existing=skip_existing,
                lyrics_source=lyrics_source,
                whisper_model=whisper_model,
                language=language,
                device=device,
                model_name=model_name,
                vocal_level=vocal_level,
                on_step=lambda step: _emit(
                    on_event,
                    {
                        "type": "song_step",
                        "index": index,
                        "name": target_name,
                        "step": step,
                    },
                ),
                on_loading_model=emit_loading,
            )
            elapsed = time.monotonic() - started_at
            if outcome == "skipped":
                skipped += 1
                _emit(
                    on_event,
                    {
                        "type": "song_skipped",
                        "index": index,
                        "name": target_name,
                        "output_dir": str(song_dir),
                    },
                )
            else:
                completed += 1
                _emit(
                    on_event,
                    {
                        "type": "song_done",
                        "index": index,
                        "name": target_name,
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
                    "name": target_name,
                    "output_dir": str(song_dir),
                    "error": str(exc),
                },
            )

    summary = {
        "total": len(targets),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
    }
    _emit(on_event, {"type": "finished", **summary})
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analiza los argumentos de línea de comandos para el modo karaoke."""
    parser = argparse.ArgumentParser(
        description="Genera videoclips karaoke MP4 con letra SRT en idioma original y audio sin voz."
    )
    parser.add_argument(
        "input_dir",
        help="Archivo de audio, carpeta de pistas o carpeta de canciones a procesar.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Carpeta de salida (por defecto la misma carpeta de entrada).",
    )
    parser.add_argument(
        "-b",
        "--background",
        default=str(DEFAULT_BACKGROUND),
        help="Imagen de fondo fija para el vídeo (por defecto fondo.jpg).",
    )
    parser.add_argument(
        "--lyrics-source",
        choices=VALID_LYRICS_SOURCES,
        default="auto",
        help="Origen de letra sincronizada: auto (LRCLIB + Whisper), lrclib o whisper.",
    )
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_WHISPER_MODEL,
        help="Tamaño del modelo local faster-whisper (por defecto small).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Idioma opcional para Whisper (ej. es, en).",
    )
    parser.add_argument(
        "--bitrate",
        choices=VALID_BITRATES,
        default="320k",
        help="Calidad MP3 para instrumental.mp3 (por defecto 320k).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocesa canciones aunque ya tengan letra.srt, instrumental.mp3 y karaoke.mp4.",
    )
    parser.add_argument(
        "--vocal-level",
        type=float,
        default=DEFAULT_VOCAL_LEVEL,
        help="Nivel de voz guía de 0.0 a 0.5 (por defecto 0.15 = 15%%).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Dispositivo de inferencia para Demucs (por defecto auto).",
    )
    return parser.parse_args(argv)


def _print_cli_event(event: dict[str, Any]) -> None:
    """Imprime en consola los eventos de progreso del modo karaoke CLI."""
    event_type = event.get("type")
    if event_type == "start":
        print(f"Canciones encontradas: {len(event['songs'])}")
    elif event_type == "loading_model":
        print(f"Cargando modelo {event['model']} en {event['device_name']}...")
    elif event_type == "song_start":
        print(f"[{event['index'] + 1}] Karaoke: {event['name']}")
    elif event_type == "song_step":
        print(f"    -> {event['step']}")
    elif event_type == "song_done":
        print(f"    Listo -> {event['output_dir']} ({event['elapsed_sec']:.1f} s)")
    elif event_type == "song_skipped":
        print(f"[{event['index'] + 1}] Omitida (ya generada): {event['name']}")
    elif event_type == "song_error":
        print(
            f"[{event['index'] + 1}] ERROR en {event['name']}: {event['error']}",
            file=sys.stderr,
        )
    elif event_type == "cancelled":
        print("Proceso cancelado.")
    elif event_type == "finished":
        print(
            f"Finalizado: {event['completed']} completadas, "
            f"{event['skipped']} omitidas, {event['failed']} errores."
        )


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal para ejecutar el generador karaoke desde terminal."""
    args = parse_args(argv)
    summary = process_karaoke_directory(
        input_dir=args.input_dir,
        output_dir=args.output,
        background_path=args.background,
        bitrate=args.bitrate,
        skip_existing=not args.overwrite,
        lyrics_source=args.lyrics_source,
        whisper_model=args.whisper_model,
        language=args.language,
        device=args.device,
        vocal_level=args.vocal_level,
        on_event=_print_cli_event,
    )
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

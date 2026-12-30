"""Pruebas unitarias e integración básica para karaoke.py y soporte web."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch

from app import create_server
from karaoke import (
    DEFAULT_BACKGROUND,
    _pick_best_lrclib_candidate,
    align_cues_with_whisper_words,
    format_ass,
    format_ass_timestamp,
    format_srt,
    format_srt_timestamp,
    is_karaoke_already_generated,
    is_stem_folder,
    mix_audio_files_to_mp3,
    parse_lrc_to_cues,
    render_karaoke_video,
    resolve_karaoke_targets,
    subtract_vocals,
    transcribe_lyrics_whisper,
)


class KaraokeTests(unittest.TestCase):
    """Verifica parsing LRC/SRT, validación LRCLIB, detección de pistas y renderizado MP4."""

    def test_format_srt_timestamp(self) -> None:
        """Comprueba conversión de segundos a formato HH:MM:SS,mmm."""
        self.assertEqual(format_srt_timestamp(0.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(65.432), "00:01:05,432")
        self.assertEqual(format_srt_timestamp(-3.0), "00:00:00,000")

    def test_parse_lrc_to_cues_and_format_srt(self) -> None:
        """Comprueba soporte de múltiples marcas, orden, cierre vacío y límite de duración."""
        lrc = (
            "[00:10.00][00:20.00]Coro repetido\n"
            "[00:02.50]Primera linea\n"
            "[00:12.00]\n"
            "[00:25.00]Ultima linea\n"
        )
        cues = parse_lrc_to_cues(lrc, duration=28.0)
        self.assertEqual(len(cues), 4)
        self.assertEqual(cues[0], (2.5, 10.0, "Primera linea"))
        self.assertEqual(cues[1], (10.0, 12.0, "Coro repetido"))
        self.assertEqual(cues[2], (20.0, 25.0, "Coro repetido"))
        self.assertEqual(cues[3], (25.0, 28.0, "Ultima linea"))

        srt = format_srt(cues)
        self.assertIn("1\n00:00:02,500 --> 00:00:10,000\nPrimera linea", srt)
        self.assertIn("4\n00:00:25,000 --> 00:00:28,000\nUltima linea", srt)

    def test_pick_best_lrclib_candidate_rejects_wrong_songs(self) -> None:
        """Comprueba que LRCLIB rechaza resultados aleatorios y acepta coincidencia real."""
        random_hits = [
            {
                "trackName": "Bajo el mismo techo",
                "artistName": "Algun Artista",
                "duration": 200,
                "syncedLyrics": "[00:01.00]Letra equivocada",
            }
        ]
        self.assertIsNone(
            _pick_best_lrclib_candidate(random_hits, title="bajo", artist="", duration=236.0)
        )

        creep_hits = [
            {
                "trackName": "Creep (Acoustic)",
                "artistName": "Someone Else",
                "duration": 236,
                "syncedLyrics": "[00:01.00]Cover",
            },
            {
                "trackName": "Creep",
                "artistName": "Radiohead",
                "duration": 238,
                "syncedLyrics": "[00:19.00]When you were here before",
            },
        ]
        best = _pick_best_lrclib_candidate(
            creep_hits, title="Creep", artist="Radiohead", duration=236.0
        )
        self.assertIsNotNone(best)
        self.assertEqual(best["artistName"], "Radiohead")

    def test_is_stem_folder_and_resolve_karaoke_targets(self) -> None:
        """Comprueba detección de archivo único, carpeta de pistas y carpeta de canciones."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stem_dir = root / "Creep (Radiohead)"
            stem_dir.mkdir()
            for stem_name in ("bajo.mp3", "bateria.mp3", "guitarra.mp3", "teclados_otros.mp3", "voz.mp3"):
                (stem_dir / stem_name).write_bytes(b"data")

            self.assertTrue(is_stem_folder(stem_dir))
            stem_targets = resolve_karaoke_targets(stem_dir)
            self.assertEqual(len(stem_targets), 1)
            self.assertEqual(stem_targets[0]["mode"], "stem_folder")

            song_file = root / "Creep (Radiohead).mp3"
            song_file.write_bytes(b"song")
            (root / "bajo.mp3").write_bytes(b"stray_stem")

            self.assertFalse(is_stem_folder(root))
            file_targets = resolve_karaoke_targets(song_file)
            self.assertEqual(len(file_targets), 1)
            self.assertEqual(file_targets[0]["mode"], "file")

            dir_targets = resolve_karaoke_targets(root)
            self.assertEqual([t["name"] for t in dir_targets], ["Creep (Radiohead).mp3"])

    def test_resolve_karaoke_targets_handles_dir_of_stem_subfolders(self) -> None:
        """Comprueba respaldo que detecta subcarpetas de pistas cuando no hay audios sueltos."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for song_name in ("Cancion A (Grupo)", "Cancion B (Grupo)"):
                sub = root / song_name
                sub.mkdir()
                (sub / "bajo.mp3").write_bytes(b"a")
                (sub / "voz.mp3").write_bytes(b"b")

            targets = resolve_karaoke_targets(root)
            self.assertEqual([t["mode"] for t in targets], ["stem_folder", "stem_folder"])
            self.assertEqual(
                [t["name"] for t in targets],
                ["Cancion A (Grupo)", "Cancion B (Grupo)"],
            )

    def test_transcribe_lyrics_whisper_uses_transcribe_task(self) -> None:
        """Comprueba que Whisper siempre transcribe en idioma original (task='transcribe')."""
        fake_model = MagicMock()
        fake_model.transcribe.return_value = (
            [SimpleNamespace(start=1.0, end=3.2, text=" Hello world ")],
            None,
        )
        with patch("karaoke.load_whisper_model", return_value=fake_model):
            cues = transcribe_lyrics_whisper(Path("song.mp3"), model_size="small")

        fake_model.transcribe.assert_called_once_with(
            "song.mp3",
            task="transcribe",
            language=None,
            vad_filter=True,
            word_timestamps=True,
        )
        self.assertEqual(cues, [(1.0, 3.2, "Hello world")])

    def test_format_ass_timestamp_and_karaoke_sweep(self) -> None:
        """Comprueba formato ASS, colores amarillo/blanco, etiquetas \\kf y escape de llaves."""
        self.assertEqual(format_ass_timestamp(0.0), "0:00:00.00")
        self.assertEqual(format_ass_timestamp(65.43), "0:01:05.43")
        ass_text = format_ass([(1.0, 3.0, "Hello {world}")])
        self.assertIn("&H0000FFFF", ass_text)
        self.assertIn("&H00FFFFFF", ass_text)
        self.assertIn(r"{\kf", ass_text)
        self.assertIn(r"\{world\}", ass_text)

    def test_format_ass_two_line_preview_and_lead_in(self) -> None:
        """Comprueba aparición anticipada en blanco, vista previa abajo y pausa instrumental."""
        cues = [
            (5.0, 7.0, "Primera frase"),
            (7.5, 10.0, "Segunda frase"),
            (20.0, 23.0, "Despues de pausa"),
        ]
        ass_text = format_ass(cues)
        # Frase 1 aparece 2.5 s antes en blanco (0:00:02.50 con {\k250}).
        self.assertIn("Dialogue: 0,0:00:02.50,0:00:07.00,Karaoke,,0,0,0,,{\\k250}{\\kf", ass_text)
        # Mientras suena la frase 1, abajo se previsualiza la frase 2.
        self.assertIn(
            "Dialogue: 0,0:00:02.50,0:00:07.00,KaraokeNext,,0,0,0,,{\\fad(150,100)}Segunda frase",
            ass_text,
        )
        # Cuando toca la frase 2, sube a Karaoke (sin mostrar frase 3 porque hay > 4 s de pausa).
        self.assertIn("Dialogue: 0,0:00:07.00,0:00:10.00,Karaoke,,0,0,0,,{\\k50}{\\kf", ass_text)
        self.assertNotIn("KaraokeNext,,0,0,0,,{\\fad(150,100)}Despues de pausa", ass_text)
        # Tras pausa larga, la frase 3 reaparece 2.5 s antes.
        self.assertIn("Dialogue: 0,0:00:17.50,0:00:23.00,Karaoke,,0,0,0,,{\\k250}{\\kf", ass_text)

    def test_format_ass_includes_countdown_dots(self) -> None:
        """Comprueba cuenta atrás ●  ●  ● antes de la primera frase y tras pausa > 3 s."""
        cues = [
            (5.0, 7.0, "Primera frase"),
            (7.5, 9.5, "Pegada"),
            (16.0, 18.0, "Tras pausa"),
        ]
        ass_text = format_ass(cues)
        self.assertIn("KaraokeCountdown,,0,0,0,,●  ●  ●", ass_text)
        self.assertIn("KaraokeCountdown,,0,0,0,,●  ●", ass_text)
        self.assertIn("KaraokeCountdown,,0,0,0,,●", ass_text)
        # Deben existir 2 bloques de cuenta atrás (inicio + tras pausa) = 6 líneas KaraokeCountdown.
        countdown_lines = [line for line in ass_text.splitlines() if "KaraokeCountdown,," in line]
        self.assertEqual(len(countdown_lines), 6)

    def test_align_cues_with_whisper_words(self) -> None:
        """Comprueba alineación real de palabras LRCLIB con tiempos detectados por Whisper."""
        cues = [
            (10.0, 14.0, "When you were here"),
            (30.0, 32.0, "Unmatched line"),
        ]
        whisper_words = [
            (10.2, 10.6, "When"),
            (10.7, 11.0, "you"),
            (11.6, 12.1, "here"),
        ]
        aligned_cues, aligned_words = align_cues_with_whisper_words(cues, whisper_words)
        self.assertIsNotNone(aligned_words[0])
        self.assertEqual(len(aligned_words[0]), 4)
        self.assertAlmostEqual(aligned_words[0][0][0], 10.2, places=2)
        self.assertAlmostEqual(aligned_words[0][1][0], 10.7, places=2)
        # "were" se interpola entre "you" (fin 11.0) y "here" (inicio 11.6).
        self.assertAlmostEqual(aligned_words[0][2][0], 11.0, places=2)
        self.assertAlmostEqual(aligned_words[0][2][1], 11.6, places=2)
        self.assertAlmostEqual(aligned_words[0][3][0], 11.6, places=2)
        self.assertAlmostEqual(aligned_cues[0][0], 10.2, places=2)
        # Línea sin coincidencias mantiene respaldo proporcional.
        self.assertIsNone(aligned_words[1])

    def test_subtract_vocals_with_guide_vocal_level(self) -> None:
        """Comprueba resta total (0.0) y voz guía parcial (0.2)."""
        original = torch.tensor([[1.0, 0.8], [0.6, 0.4]])
        vocals = torch.tensor([[0.5, 0.5], [0.5, 0.2]])
        no_vocal = subtract_vocals(original, vocals, vocal_level=0.0)
        self.assertTrue(torch.allclose(no_vocal, original - vocals))
        guide = subtract_vocals(original, vocals, vocal_level=0.2)
        self.assertTrue(torch.allclose(guide, original - 0.8 * vocals))

    def test_subtract_vocals_removes_voice_from_original(self) -> None:
        """Comprueba que subtract_vocals resta la voz del original y trunca si difiere la longitud."""
        original = torch.tensor([[0.8, 0.5, 0.2, 0.1, 0.9], [0.6, 0.4, 0.3, 0.2, 0.7]])
        vocals = torch.tensor([[0.3, 0.1, 0.0, 0.1], [0.2, 0.1, 0.1, 0.0]])
        result = subtract_vocals(original, vocals)
        expected = torch.tensor([[0.5, 0.4, 0.2, 0.0], [0.4, 0.3, 0.2, 0.2]])
        self.assertEqual(tuple(result.shape), (2, 4))
        self.assertTrue(torch.allclose(result, expected))

    def test_mix_audio_files_to_mp3(self) -> None:
        """Mezcla dos pistas sintéticas en un MP3 320 kbps."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "bateria.mp3"
            b = root / "bajo.mp3"
            out = root / "instrumental.mp3"
            for freq, target in ((220, a), (440, b)):
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1",
                        "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k",
                        str(target),
                    ],
                    check=True,
                )
            mix_audio_files_to_mp3([a, b], out, bitrate="320k")
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 1000)

    def test_is_karaoke_already_generated(self) -> None:
        """Comprueba detección de los 3 artefactos requeridos del videoclip karaoke."""
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "tema"
            song_dir.mkdir()
            self.assertFalse(is_karaoke_already_generated(song_dir))

            (song_dir / "letra.srt").write_text("", encoding="utf-8")
            (song_dir / "instrumental.mp3").write_bytes(b"mp3")
            (song_dir / "karaoke.mp4").write_bytes(b"mp4")
            self.assertFalse(is_karaoke_already_generated(song_dir))

            (song_dir / "letra.ass").write_text("", encoding="utf-8")
            self.assertTrue(is_karaoke_already_generated(song_dir))

    def test_render_karaoke_video_highlights_words_in_yellow(self) -> None:
        """Verifica fundido de entrada/salida, cuenta atrás en amarillo y barrido amarillo+blanco."""
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp)
            bg_path = song_dir / "bg.png"
            audio_path = song_dir / "instrumental.mp3"
            ass_path = song_dir / "letra.ass"
            video_path = song_dir / "karaoke.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=#204080:s=1920x1080:d=1",
                    "-frames:v", "1", str(bg_path),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=5.5",
                    "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k",
                    str(audio_path),
                ],
                check=True,
            )
            ass_content = format_ass(
                [(3.0, 4.8, "HELLO WORLD"), (5.0, 5.5, "NEXT LINE")],
                word_timings=[
                    [(3.0, 3.6, "HELLO"), (4.0, 4.8, "WORLD")],
                    [(5.0, 5.25, "NEXT"), (5.25, 5.5, "LINE")],
                ],
            )
            ass_path.write_text(ass_content, encoding="utf-8")

            render_karaoke_video(
                background_path=bg_path,
                instrumental_path=audio_path,
                srt_path=ass_path,
                video_path=video_path,
            )

            def sample_frame(timestamp_sec: str) -> tuple[int, int, float]:
                raw_frame = subprocess.run(
                    [
                        "ffmpeg", "-v", "error", "-ss", timestamp_sec, "-i", str(video_path),
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                    ],
                    capture_output=True,
                    check=True,
                ).stdout
                yellow_count = 0
                white_count = 0
                channel_sum = 0
                step = 30  # Muestreo rápido cada 10 píxeles
                samples = 0
                for idx in range(0, len(raw_frame), step):
                    r, g, b = raw_frame[idx], raw_frame[idx + 1], raw_frame[idx + 2]
                    channel_sum += r + g + b
                    samples += 3
                    if r > 200 and g > 200 and b < 80:
                        yellow_count += 1
                    elif r > 220 and g > 220 and b > 220:
                        white_count += 1
                mean_rgb = channel_sum / samples if samples else 0.0
                return yellow_count, white_count, mean_rgb

            # t=0.0s: inicio del fundido desde negro.
            _, _, start_mean = sample_frame("0.0")
            self.assertLess(start_mean, 10.0, f"Expected black fade-in start, got mean={start_mean:.1f}")

            # t=1.6s: fondo ya visible, cuenta atrás amarilla ●  ●  ● y frase blanca anticipada.
            lead_yellow, lead_white, lead_mean = sample_frame("1.6")
            self.assertGreater(lead_mean, 40.0, f"Expected visible background after fade-in, got {lead_mean:.1f}")
            self.assertGreater(lead_yellow, 10, f"Expected countdown yellow dots, got {lead_yellow}")
            self.assertGreater(lead_white, 20, f"Expected white preview text, got {lead_white}")

            # t=3.8s: HELLO ya cantado (amarillo) y WORLD pendiente (blanco).
            mid_yellow, mid_white, _ = sample_frame("3.8")
            self.assertGreater(mid_yellow, 20, f"Expected yellow pixels mid-line, got {mid_yellow}")
            self.assertGreater(mid_white, 20, f"Expected white pixels mid-line, got {mid_white}")

            # t=5.45s: final del fundido a negro.
            _, _, end_mean = sample_frame("5.45")
            self.assertLess(end_mean, 25.0, f"Expected near-black fade-out end, got mean={end_mean:.1f}")

    def test_render_karaoke_video_with_special_folder_name(self) -> None:
        """Renderiza un MP4 con fondo.jpg y subtítulos en carpeta con apóstrofe y corchetes."""
        if not DEFAULT_BACKGROUND.is_file():
            self.skipTest("fondo.jpg no está presente en el proyecto.")

        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "Don't Cry [Test]"
            song_dir.mkdir()
            audio_path = song_dir / "instrumental.mp3"
            srt_path = song_dir / "letra.srt"
            video_path = song_dir / "karaoke.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k",
                    str(audio_path),
                ],
                check=True,
            )
            srt_path.write_text(
                "1\n00:00:00,200 --> 00:00:01,800\nPrueba de karaoke\n",
                encoding="utf-8",
            )

            render_karaoke_video(
                background_path=DEFAULT_BACKGROUND,
                instrumental_path=audio_path,
                srt_path=srt_path,
                video_path=video_path,
            )
            self.assertTrue(video_path.is_file())
            self.assertFalse(video_path.with_name("karaoke.tmp.mp4").exists())

            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "stream=codec_type,codec_name,width,height",
                    "-of", "json", str(video_path),
                ],
                capture_output=True, text=True, check=True,
            )
            streams = json.loads(probe.stdout)["streams"]
            video_stream = next(s for s in streams if s["codec_type"] == "video")
            audio_stream = next(s for s in streams if s["codec_type"] == "audio")
            self.assertEqual(video_stream["codec_name"], "h264")
            self.assertEqual(video_stream["width"], 1920)
            self.assertEqual(video_stream["height"], 1080)
            self.assertEqual(audio_stream["codec_name"], "aac")


class KaraokeApiTests(unittest.TestCase):
    """Comprueba los metadatos de karaoke expuestos en /api/system."""

    def test_system_endpoint_includes_karaoke_fields(self) -> None:
        """Valida que /api/system expone default_background y lyrics_sources."""
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/system") as response:
                self.assertEqual(response.status, 200)
                data = json.loads(response.read().decode("utf-8"))
                self.assertIn("default_background", data)
                self.assertIn("lyrics_sources", data)
                self.assertEqual(data["lyrics_sources"], ["auto", "lrclib", "whisper"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_queue_add_remove_and_clear_endpoints(self) -> None:
        """Valida encolado de directorios en vivo, procesamiento secuencial, borrado y limpieza."""
        from app import JOB_STATE

        JOB_STATE.clear_finished()
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post_json(path: str, payload: dict) -> dict:
            req = Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                return json.loads(resp.read().decode("utf-8"))

        try:
            with tempfile.TemporaryDirectory() as tmp:
                dir1 = Path(tmp) / "lote1"
                dir2 = Path(tmp) / "lote2"
                dir1.mkdir()
                dir2.mkdir()
                (dir1 / "song1.mp3").write_bytes(b"1")
                (dir1 / "song2.mp3").write_bytes(b"2")
                (dir2 / "song3.mp3").write_bytes(b"3")

                bg = Path(tmp) / "fondo.jpg"
                bg.write_bytes(b"img")

                def fake_karaoke(**kwargs):
                    time.sleep(0.08)
                    return "completed"

                with patch("app.run_karaoke_target", side_effect=fake_karaoke):
                    res1 = post_json(
                        "/api/queue/add",
                        {
                            "mode": "karaoke",
                            "input_dir": str(dir1),
                            "background_path": str(bg),
                            "lyrics_source": "auto",
                        },
                    )
                    self.assertEqual(res1["added"], 2)

                    # Añadir segundo lote mientras la cola sigue activa no debe devolver 409.
                    res2 = post_json(
                        "/api/queue/add",
                        {
                            "mode": "karaoke",
                            "input_dir": str(dir2),
                            "background_path": str(bg),
                            "lyrics_source": "auto",
                        },
                    )
                    self.assertEqual(res2["added"], 1)

                    # Quitar song3 mientras aún esté en cola (si sigue en_cola).
                    song3 = next(s for s in res2["status"]["songs"] if s["name"] == "song3.mp3")
                    if song3["status"] == "en_cola":
                        rm = post_json("/api/queue/remove", {"id": song3["id"]})
                        self.assertIn("song3.mp3", rm["message"])

                    # Esperar a que termine la cola.
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        with urlopen(f"http://127.0.0.1:{port}/api/status") as resp:
                            snap = json.loads(resp.read().decode("utf-8"))
                        if snap["status"] == "finished":
                            break
                        time.sleep(0.05)

                    self.assertEqual(snap["status"], "finished")
                    self.assertGreaterEqual(snap["completed"], 2)

                    cleared = post_json("/api/queue/clear", {})
                    self.assertGreaterEqual(cleared["removed"], 2)
                    self.assertEqual(cleared["status"]["total"], 0)
        finally:
            JOB_STATE.clear_finished()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_upload_endpoint_enqueues_dropped_song(self) -> None:
        """Valida subida directa en streaming (POST /api/queue/upload) y rechazo de no-audio."""
        from app import JOB_STATE

        JOB_STATE.clear_finished()
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                uploads_dir = Path(tmp) / "uploads"
                bg = Path(tmp) / "fondo.jpg"
                bg.write_bytes(b"img")
                sample_bytes = b"FAKE_MP3_PAYLOAD_12345"

                with patch("app.UPLOADS_DIR", uploads_dir), patch(
                    "app.run_karaoke_target", return_value="completed"
                ):
                    params = urlencode(
                        {
                            "filename": "Canción Prueba (Grupo).mp3",
                            "mode": "karaoke",
                            "background_path": str(bg),
                            "lyrics_source": "auto",
                            "vocal_level": "0.15",
                        }
                    )
                    req = Request(
                        f"http://127.0.0.1:{port}/api/queue/upload?{params}",
                        data=sample_bytes,
                        headers={"Content-Type": "application/octet-stream"},
                        method="POST",
                    )
                    with urlopen(req) as resp:
                        self.assertEqual(resp.status, 200)
                        data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["added"], 1)
                    saved = Path(data["saved_path"])
                    self.assertEqual(saved.read_bytes(), sample_bytes)

                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        with urlopen(f"http://127.0.0.1:{port}/api/status") as resp:
                            snap = json.loads(resp.read().decode("utf-8"))
                        if snap["status"] == "finished":
                            break
                        time.sleep(0.05)
                    self.assertEqual(snap["completed"], 1)

                    bad_params = urlencode({"filename": "notas.txt", "mode": "stems"})
                    bad_req = Request(
                        f"http://127.0.0.1:{port}/api/queue/upload?{bad_params}",
                        data=b"texto",
                        method="POST",
                    )
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(bad_req)
                    self.assertEqual(ctx.exception.code, 400)
        finally:
            JOB_STATE.clear_finished()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

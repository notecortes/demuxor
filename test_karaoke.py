"""Pruebas unitarias e integración básica para karaoke.py y soporte web."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from urllib.request import urlopen

import torch

from app import create_server
from karaoke import (
    DEFAULT_BACKGROUND,
    _pick_best_lrclib_candidate,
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
        """Verifica en píxeles que el barrido ASS ilumina palabras en amarillo y deja blanco el resto."""
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp)
            bg_path = song_dir / "bg.png"
            audio_path = song_dir / "instrumental.mp3"
            ass_path = song_dir / "letra.ass"
            video_path = song_dir / "karaoke.mp4"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=1920x1080:d=1",
                    "-frames:v", "1", str(bg_path),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k",
                    str(audio_path),
                ],
                check=True,
            )
            ass_content = format_ass(
                [(0.0, 2.0, "HELLO WORLD")],
                word_timings=[[(0.0, 0.7, "HELLO"), (1.1, 2.0, "WORLD")]],
            )
            ass_path.write_text(ass_content, encoding="utf-8")

            render_karaoke_video(
                background_path=bg_path,
                instrumental_path=audio_path,
                srt_path=ass_path,
                video_path=video_path,
            )

            raw_frame = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-ss", "0.85", "-i", str(video_path),
                    "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                capture_output=True,
                check=True,
            ).stdout

            yellow_pixels = 0
            white_pixels = 0
            for idx in range(0, len(raw_frame), 3):
                r, g, b = raw_frame[idx], raw_frame[idx + 1], raw_frame[idx + 2]
                if r > 220 and g > 220 and b < 60:
                    yellow_pixels += 1
                elif r > 220 and g > 220 and b > 220:
                    white_pixels += 1

            self.assertGreater(yellow_pixels, 200, f"Expected yellow pixels, got {yellow_pixels}")
            self.assertGreater(white_pixels, 200, f"Expected white pixels, got {white_pixels}")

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


if __name__ == "__main__":
    unittest.main()

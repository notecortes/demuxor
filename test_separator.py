"""Pruebas unitarias e integración básica para separator.py y app.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from urllib.request import urlopen

import torch

from app import create_server
from separator import (
    build_song_output_dirs,
    combine_stems,
    decode_audio_to_tensor,
    encode_tensor_to_mp3,
    is_song_already_separated,
    list_audio_files,
)


class SeparatorTests(unittest.TestCase):
    """Verifica utilidades de escaneo, combinación de pistas y audio I/O con ffmpeg."""

    def test_list_audio_files_filters_and_is_non_recursive(self) -> None:
        """Comprueba que solo devuelve audios del nivel superior y omite subcarpetas."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.mp3").write_bytes(b"mp3")
            (root / "b.WAV").write_bytes(b"wav")
            (root / "notas.txt").write_text("ignorar", encoding="utf-8")
            sub = root / "cancion_ya_separada"
            sub.mkdir()
            (sub / "bateria.mp3").write_bytes(b"nested")

            found = list_audio_files(root)
            self.assertEqual([path.name for path in found], ["a.mp3", "b.WAV"])

    def test_build_song_output_dirs_disambiguates_duplicate_stems(self) -> None:
        """Comprueba que archivos con igual nombre y distinta extensión no colisionan."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / "tema.mp3", root / "tema.wav", root / "unica.flac"]
            mapping = build_song_output_dirs(files, root / "salida")

            self.assertEqual(mapping[files[0]].name, "tema_mp3")
            self.assertEqual(mapping[files[1]].name, "tema_wav")
            self.assertEqual(mapping[files[2]].name, "unica")

    def test_combine_stems_outputs_expected_tracks_with_vocals(self) -> None:
        """Comprueba suma de piano+other, voz separada y guitarra opcional."""
        stem_map = {
            "drums": torch.full((2, 4), 0.1, dtype=torch.float32),
            "bass": torch.full((2, 4), 0.2, dtype=torch.float32),
            "piano": torch.full((2, 4), 0.3, dtype=torch.float32),
            "other": torch.full((2, 4), 0.4, dtype=torch.float32),
            "guitar": torch.full((2, 4), 0.5, dtype=torch.float32),
            "vocals": torch.full((2, 4), 0.9, dtype=torch.float32),
        }

        with_guitar = combine_stems(stem_map, include_guitar=True)
        self.assertEqual(
            list(with_guitar.keys()),
            ["bateria.mp3", "bajo.mp3", "teclados_otros.mp3", "voz.mp3", "guitarra.mp3"],
        )
        self.assertTrue(
            torch.allclose(with_guitar["teclados_otros.mp3"], torch.full((2, 4), 0.7))
        )
        self.assertTrue(torch.allclose(with_guitar["voz.mp3"], stem_map["vocals"]))
        self.assertTrue(torch.allclose(with_guitar["guitarra.mp3"], stem_map["guitar"]))

        without_guitar = combine_stems(stem_map, include_guitar=False)
        self.assertEqual(
            list(without_guitar.keys()),
            ["bateria.mp3", "bajo.mp3", "teclados_otros.mp3", "voz.mp3"],
        )

    def test_is_song_already_separated(self) -> None:
        """Comprueba detección de canciones ya procesadas según voz y guitarra."""
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = Path(tmp) / "tema"
            song_dir.mkdir()
            for name in ("bateria.mp3", "bajo.mp3", "teclados_otros.mp3"):
                (song_dir / name).write_bytes(b"data")

            self.assertFalse(is_song_already_separated(song_dir, include_guitar=False))

            (song_dir / "voz.mp3").write_bytes(b"data")
            self.assertTrue(is_song_already_separated(song_dir, include_guitar=False))
            self.assertFalse(is_song_already_separated(song_dir, include_guitar=True))

            (song_dir / "guitarra.mp3").write_bytes(b"data")
            self.assertTrue(is_song_already_separated(song_dir, include_guitar=True))

    def test_ffmpeg_encode_and_decode_roundtrip(self) -> None:
        """Genera un clip sintético, lo codifica a MP3 y verifica la decodificación."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_mp3 = root / "sintetico.mp3"
            out_mp3 = root / "reencoded.mp3"

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=1",
                    "-ac",
                    "2",
                    "-ar",
                    "44100",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    str(source_mp3),
                ],
                check=True,
            )

            tensor = decode_audio_to_tensor(source_mp3, sample_rate=44100, channels=2)
            self.assertEqual(tensor.shape[0], 2)
            self.assertGreater(tensor.shape[1], 40000)

            encode_tensor_to_mp3(tensor, sample_rate=44100, output_path=out_mp3, bitrate="320k")
            self.assertTrue(out_mp3.exists())
            self.assertGreater(out_mp3.stat().st_size, 1000)
            self.assertFalse(out_mp3.with_suffix(".tmp.mp3").exists())


class WebServerTests(unittest.TestCase):
    """Comprueba endpoints HTTP básicos de app.py en un puerto efímero local."""

    def test_http_endpoints(self) -> None:
        """Valida /, /api/system, /api/browse y /api/scan."""
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/") as response:
                self.assertEqual(response.status, 200)
                html = response.read().decode("utf-8")
                self.assertIn("Demuxor", html)

            with urlopen(f"http://127.0.0.1:{port}/api/system") as response:
                self.assertEqual(response.status, 200)
                data = json.loads(response.read().decode("utf-8"))
                self.assertEqual(data["model"], "htdemucs_6s")
                self.assertIn("cuda_available", data)

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "sub").mkdir()
                (root / "prueba.mp3").write_bytes(b"123")

                with urlopen(f"http://127.0.0.1:{port}/api/browse?dir={tmp}") as response:
                    self.assertEqual(response.status, 200)
                    data = json.loads(response.read().decode("utf-8"))
                    self.assertEqual([item["name"] for item in data["directories"]], ["sub"])

                with urlopen(f"http://127.0.0.1:{port}/api/scan?dir={tmp}") as response:
                    self.assertEqual(response.status, 200)
                    data = json.loads(response.read().decode("utf-8"))
                    self.assertEqual(data["count"], 1)
                    self.assertEqual(data["files"][0]["name"], "prueba.mp3")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

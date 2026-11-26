"""Offline tests for the AI4EOSC payload builder (no cluster or model needed)."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ai4eosc_payload.py"


class PayloadCLITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                              capture_output=True, text=True)

    def test_yolo_file_payload(self):
        image = self.root / "bear.JPG"
        image.write_bytes(b"\xff\xd8\xff\xe0test")
        result = self.run_cli("--file", f"files={image}")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(set(payload), {"oscar-files"})
        self.assertEqual(payload["oscar-files"][0]["key"], "files")
        self.assertEqual(payload["oscar-files"][0]["file_format"], "jpg")
        self.assertEqual(base64.b64decode(payload["oscar-files"][0]["data"]), image.read_bytes())

    def test_other_model_with_multiple_files_and_parameters(self):
        image = self.root / "picture=1.png"
        audio = self.root / "audio.wav"
        image.write_bytes(b"png bytes")
        audio.write_bytes(b"wav bytes")
        params = self.root / "params.json"
        params.write_text(json.dumps({"demo_str": "hello", "demo_int": -3,
                                      "demo_bool": False, "demo_list": "[1.2, -1.8]"}))
        result = self.run_cli("--params", params, "--file", f"demo_image={image}",
                              "--file", f"demo_audio={audio}")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["demo_int"], -3)
        self.assertIs(payload["demo_bool"], False)
        self.assertEqual(payload["demo_list"], "[1.2, -1.8]")
        self.assertEqual([f["key"] for f in payload["oscar-files"]],
                         ["demo_image", "demo_audio"])
        self.assertEqual([base64.b64decode(f["data"]) for f in payload["oscar-files"]],
                         [image.read_bytes(), audio.read_bytes()])

    def test_help_without_file(self):
        params = self.root / "help.json"
        params.write_text('{"help":""}')
        result = self.run_cli("--params", params)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"help": ""})

    def test_rejects_bad_inputs_without_partial_json(self):
        image = self.root / "image.jpg"
        image.write_bytes(b"data")
        cases = [
            ([], "provide --params"),
            (["--file", str(image)], "MODEL_ARGUMENT=PATH"),
            (["--file", "bad.name=" + str(image)], "MODEL_ARGUMENT=PATH"),
            (["--file", "files=" + str(self.root / "missing.jpg")], "No such file"),
            (["--file", "files=" + str(self.root / "noext")], "extension"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)
        for name, contents in {"array": "[]", "null": "null", "broken": "{",
                               "trailing": "{} {}", "reserved": '{"oscar-files":[]}',
                               "complex": '{"value":[1,2]}', "bad_option": '{"bad.name":1}',
                               "nan": '{"value":NaN}', "overflow": '{"value":1e999}'}.items():
            with self.subTest(name=name):
                params = self.root / f"{name}.json"
                params.write_text(contents)
                result = self.run_cli("--params", params)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()

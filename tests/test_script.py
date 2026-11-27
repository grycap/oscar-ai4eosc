"""Offline contract tests: no OSCAR cluster or model image required."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "script.sh"
YOLO_FDL = ROOT / "examples" / "yolo" / "fdl.yml"
MOCK = '''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

if sys.argv[1:] == ["--version"]:
    print(os.environ.get("MOCK_VERSION", "2.5.1-dev"))
    sys.exit(0)
args = sys.argv[1:]
assert args[0].startswith("--deepaas_method_output=") and args[1] == "predict", args
out = args[0].split("=", 1)[1]
print("WARNING: a DEEPaaS warning", file=sys.stderr)
if "--help" in args:
    print("usage: predict --files FILES")
    sys.exit(0)
if os.environ.get("MOCK_FAIL"):
    sys.exit(2)
file_option = "--" + os.environ.get("MOCK_FILE_ARG", "files")
if file_option not in args:
    sys.exit(3)
file = Path(args[args.index(file_option) + 1])
assert file.is_file() and file.suffix in (".jpg", ".png", ".wav"), file
if file.suffix == ".wav":
    audio = file.read_bytes()
    assert audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
if os.environ.get("MOCK_OUTPUT_PNG") or ("--accept" in args and args[args.index("--accept") + 1] == "image/png"):
    Path(out + ".png").write_bytes(bytes.fromhex("89504e470d0a1a0a") + b"mock-png")
else:
    Path(out + ".json").write_text(json.dumps({"name": "bear", "size": file.stat().st_size}))
print("New output is " + out)
'''
JPEG = b"\xff\xd8\xff\xe0fake-jpeg"
PNG = b"\x89PNG\r\n\x1a\nfake-png"


class GenericScriptTest(unittest.TestCase):
    def test_yolo_fdl_references_shared_script(self):
        script_line = next(line for line in YOLO_FDL.read_text().splitlines()
                           if line.strip().startswith("script:"))
        referenced = script_line.split(":", 1)[1].strip()
        self.assertEqual((YOLO_FDL.parent / referenced).resolve(), SCRIPT.resolve())

    def test_yolo_fdl_requests_png_and_omits_other_optional_configuration(self):
        fdl = YOLO_FDL.read_text()
        self.assertIn("        environment:\n          variables:\n            DEEPAAS_ACCEPT: image/png\n", fdl)
        lines = fdl.splitlines()
        forbidden = {"labels", "synchronous", "file_stage_in"}
        self.assertFalse(forbidden.intersection(
            line.strip().split(":", 1)[0] for line in lines
        ))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self.bin_dir = self.root / "bin"
        for path in (self.input_dir, self.output_dir, self.bin_dir):
            path.mkdir()
        cli = self.bin_dir / "deepaas-cli"
        cli.write_text(MOCK)
        cli.chmod(0o755)

    def run_script(self, name, data, *, file_arg: Optional[str] = None,
                   accept: Optional[str] = None, min_version: Optional[str] = None,
                   mock_version="2.5.1-dev", binary_output=False, fail=False,
                   storage_object_key=None):
        path = self.input_dir / name
        path.write_bytes(data)
        env = dict(os.environ, INPUT_FILE_PATH=str(path),
                   TMP_OUTPUT_DIR=str(self.output_dir),
                   PATH=str(self.bin_dir) + os.pathsep + os.environ["PATH"])
        env.pop("TMP_INPUT_DIR", None)
        env.pop("STORAGE_OBJECT_KEY", None)
        if storage_object_key is not None:
            env["STORAGE_OBJECT_KEY"] = storage_object_key
        if file_arg is None:
            env.pop("DEEPAAS_INPUT_FILE_ARG", None)
        else:
            env["DEEPAAS_INPUT_FILE_ARG"] = file_arg
        env["MOCK_FILE_ARG"] = file_arg or "files"
        if binary_output:
            env["MOCK_OUTPUT_PNG"] = "1"
        else:
            env.pop("MOCK_OUTPUT_PNG", None)
        if accept is None:
            env.pop("DEEPAAS_ACCEPT", None)
        else:
            env["DEEPAAS_ACCEPT"] = accept
        if min_version is None:
            env.pop("DEEPAAS_MIN_VERSION", None)
        else:
            env["DEEPAAS_MIN_VERSION"] = min_version
        env["MOCK_VERSION"] = mock_version
        if fail:
            env["MOCK_FAIL"] = "1"
        else:
            env.pop("MOCK_FAIL", None)
        return subprocess.run(["/bin/sh", str(SCRIPT)], env=env,
                              capture_output=True, text=True)

    def test_async_raw_image_has_separate_result_and_log(self):
        proc = self.run_script("bear.jpg", JPEG)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(json.loads((self.output_dir / "bear.json").read_text())["name"], "bear")
        self.assertNotIn("WARNING", (self.output_dir / "bear.json").read_text())
        self.assertIn("WARNING", (self.output_dir / "bear.log").read_text())

    def test_sync_raw_image_without_extension_returns_only_json_artifact(self):
        proc = self.run_script("event-file-123", PNG)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("WARNING", proc.stdout)  # supervisor captures stdout in its logs
        self.assertEqual([p.name for p in self.output_dir.iterdir()], ["event-file-123.json"])
        self.assertEqual(json.loads((self.output_dir / "event-file-123.json").read_text())["name"], "bear")

    def test_raw_wav_sync_and_bucket_paths(self):
        audio = (ROOT / "tests" / "images" / "birds2.wav").read_bytes()
        proc = self.run_script("event-file-birds", audio)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(json.loads((self.output_dir / "event-file-birds.json").read_text())["size"], len(audio))
        self.assertFalse((self.output_dir / "event-file-birds.log").exists())

        proc = self.run_script("birds.wav", audio, storage_object_key="inputs/birds.wav")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(json.loads((self.output_dir / "birds.json").read_text())["size"], len(audio))
        self.assertTrue((self.output_dir / "birds.log").exists())

    def test_riff_without_wave_signature_is_not_raw_wav(self):
        proc = self.run_script("event-file-other", b"RIFF" + b"\x00" * 4 + b"NOTW" + b"data")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Cannot identify", proc.stdout)

    def test_async_binary_result_and_log(self):
        proc = self.run_script("bear.jpg", JPEG, accept="image/png")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "bear.png").read_bytes().startswith(PNG[:8]))
        self.assertIn("WARNING", (self.output_dir / "bear.log").read_text())
        self.assertFalse((self.output_dir / "bear.json").exists())

    def test_sync_binary_result_is_single_artifact(self):
        proc = self.run_script("event-file-123", PNG, accept="image/png")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual([p.name for p in self.output_dir.iterdir()], ["event-file-123.png"])

    def test_binary_result_without_accept_is_detected(self):
        proc = self.run_script("bear.jpg", JPEG, binary_output=True)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "bear.png").exists())

    def test_other_model_can_override_file_option(self):
        proc = self.run_script("bear.jpg", JPEG, file_arg="image")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "bear.json").exists())

    def test_older_deepaas_is_accepted_without_version_requirement(self):
        proc = self.run_script("bear.jpg", JPEG, mock_version="2.4.0", accept="image/png")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "bear.png").exists())

    def test_minimum_version_can_be_required_per_service(self):
        proc = self.run_script("bear.jpg", JPEG, mock_version="2.4.0",
                               min_version="2.5.0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("minimum version 2.5.0", proc.stdout)
        self.assertFalse((self.output_dir / "bear.json").exists())

    def test_json_accept_can_override_default_binary_format(self):
        payload = {"oscar-files": [{"key": "files", "file_format": "jpg",
                                    "data": base64.b64encode(JPEG).decode()}],
                   "accept": "application/json"}
        proc = self.run_script("request.json", json.dumps(payload).encode(), accept="image/png")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "request.json").exists())

    def test_bucket_object_with_sync_prefix_keeps_log(self):
        proc = self.run_script("event-file-bear.jpg", JPEG,
                               storage_object_key="inputs/event-file-bear.jpg")
        self.assertEqual(proc.returncode, 0)
        self.assertTrue((self.output_dir / "event-file-bear.json").exists())
        self.assertTrue((self.output_dir / "event-file-bear.log").exists())

    def test_json_accept_override_checks_effective_mime(self):
        payload = {"oscar-files": [{"key": "files", "file_format": "jpg",
                                    "data": base64.b64encode(JPEG).decode()}],
                   "accept": "image/jpeg"}
        proc = self.run_script("request.json", json.dumps(payload).encode(),
                               accept="image/png", binary_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse((self.output_dir / "request.png").exists())
        self.assertIn("does not match requested accept", (self.output_dir / "request.log").read_text())

    def test_built_json_runs_through_wrapper(self):
        image = self.root / "bear.jpg"
        image.write_bytes(JPEG)
        builder = ROOT / "tools" / "ai4eosc_payload.py"
        prepared = subprocess.run(["python3", str(builder), "--file", f"files={image}"],
                                  capture_output=True, text=True)
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        proc = self.run_script("request.json", prepared.stdout.encode(), accept="image/png")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "request.png").read_bytes().startswith(PNG[:8]))
        self.assertTrue((self.output_dir / "request.log").exists())

    def test_demo_app_three_files_through_wrapper_sync_and_async(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("model_runner", ROOT / "tools" / "test_models.py")
        assert spec is not None and spec.loader is not None
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        model = runner.load_models()[3]
        builder = ROOT / "tools" / "ai4eosc_payload.py"
        args = ["python3", str(builder)]
        for item in model["files"]:
            args.extend(("--file", item["argument"] + "=" + str(item["local_path"])))
        payload = subprocess.run(args, capture_output=True, text=True, check=True).stdout
        (self.bin_dir / "deepaas-cli").write_text('''#!/usr/bin/env python3
import base64
import json
from pathlib import Path
import sys
args = sys.argv[1:]
expected = {"demo_image": ".png", "demo_audio": ".wav", "demo_video": ".mp4"}
result = {"demo_str": "some-string", "labels": ["class0"], "probabilities": [1.0]}
for name, extension in expected.items():
    path = Path(args[args.index("--" + name) + 1])
    assert path.suffix == extension
    result[name] = base64.b64encode(path.read_bytes()).decode()
Path(args[0].split("=", 1)[1] + ".json").write_text(json.dumps(result))
''')
        checks = model["test_cases"][0]["result"]["validation"]
        for name in ("event-file-demo", "demo.json"):
            proc = self.run_script(name, payload.encode(), file_arg="demo_image",
                                   storage_object_key="inputs/demo.json" if name.endswith(".json") else None)
            self.assertEqual(proc.returncode, 0, proc.stdout)
            runner.validate_json(self.output_dir / (name.removesuffix(".json") + ".json"), checks)
        self.assertTrue((self.output_dir / "demo.log").is_file())

    def test_birds_audio_payload_through_wrapper_sync_and_async(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("model_runner", ROOT / "tools" / "test_models.py")
        assert spec is not None and spec.loader is not None
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        model = next(item for item in runner.load_models()
                     if item["id"] == "birds-audio-classification")
        audio = model["files"][0]["local_path"]
        builder = ROOT / "tools" / "ai4eosc_payload.py"
        payload = subprocess.run(["python3", str(builder), "--file", f"files={audio}"],
                                 capture_output=True, text=True, check=True).stdout
        (self.bin_dir / "deepaas-cli").write_text('''#!/usr/bin/env python3
import json
from pathlib import Path
import sys
args = sys.argv[1:]
file = Path(args[args.index("--files") + 1])
assert file.suffix == ".wav" and file.read_bytes()[:4] == b"RIFF"
Path(args[0].split("=", 1)[1] + ".json").write_text(json.dumps({
    "status": "OK", "labels": ["bird"], "probabilities": [0.9]}))
''')
        checks = model["test_cases"][0]["result"]["validation"]
        for name in ("event-file-birds", "birds.json"):
            proc = self.run_script(name, payload.encode(),
                                   storage_object_key="inputs/birds.json" if name.endswith(".json") else None)
            self.assertEqual(proc.returncode, 0, proc.stdout)
            runner.validate_json(self.output_dir / (name.removesuffix(".json") + ".json"), checks)
        self.assertTrue((self.output_dir / "birds.log").is_file())

    def test_json_with_base64_file_is_preserved(self):
        payload = {"oscar-files": [{"key": "files", "file_format": "jpg",
                                    "data": base64.b64encode(JPEG).decode()}]}
        proc = self.run_script("request.json", json.dumps(payload).encode())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "request.json").exists())
        self.assertTrue((self.output_dir / "request.log").exists())

    def test_json_without_suffix_is_preserved(self):
        payload = {"oscar-files": [{"key": "files", "file_format": "png",
                                    "data": base64.b64encode(PNG).decode()}]}
        proc = self.run_script("event-file-123", json.dumps(payload).encode(), file_arg=None)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "event-file-123.json").exists())

    def test_help_without_files_still_works(self):
        proc = self.run_script("event-file-123", b'{"help":""}', file_arg=None)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("usage: predict", proc.stdout)
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_unknown_format_rejected(self):
        proc = self.run_script("event-file-123", b"unknown")
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(list(self.output_dir.iterdir()), [])
        self.assertIn("Cannot identify", proc.stdout)

    def test_default_file_argument_works_without_environment(self):
        proc = self.run_script("bear.jpg", JPEG, file_arg=None)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue((self.output_dir / "bear.json").exists())

    def test_invalid_json_is_not_a_raw_file(self):
        proc = self.run_script("bad.json", b"{invalid")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Invalid JSON", (self.output_dir / "bad.log").read_text())

    def test_model_failure_keeps_log_without_prediction(self):
        proc = self.run_script("bear.jpg", JPEG, fail=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse((self.output_dir / "bear.json").exists())
        self.assertIn("Prediction failed", (self.output_dir / "bear.log").read_text())
        self.assertIn("DEEPaaS exited with status 2", proc.stdout)


if __name__ == "__main__":
    unittest.main()

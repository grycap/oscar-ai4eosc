"""Offline contract tests for the opt-in live model runner."""

import importlib.util
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess
import struct
import zlib


RUNNER = Path(__file__).resolve().parents[1] / "tools" / "test_models.py"
spec = importlib.util.spec_from_file_location("model_runner", RUNNER)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def tiny_png():
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00")) + chunk(b"IEND", b""))


class ModelRunnerTest(unittest.TestCase):
    def test_configured_image_checksum_and_model(self):
        models = runner.load_models()
        self.assertEqual([item["id"] for item in models], ["plants-classification", "yolo"])
        self.assertEqual(models[0]["image_path"].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertIsNone(models[0]["deepaas_accept"])
        self.assertEqual(models[1]["deepaas_accept"], "image/png")
        self.assertEqual(models[1]["image_path"].read_bytes()[:3], b"\xff\xd8\xff")

    def test_fdl_references_the_shared_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            path = runner.render_fdl(runner.load_models()[0], "ai4-plants-test", "localhost-oidc-grycap", Path(directory))
            lines = path.read_text().splitlines()
            relative = next(line.split(":", 1)[1].strip() for line in lines if line.strip().startswith("script:"))
            self.assertEqual((path.parent / relative).resolve(), runner.SCRIPT.resolve())
            self.assertIn("        image: ai4oshub/plants-classification:latest", lines)
            self.assertIn("            DEEPAAS_INPUT_FILE_ARG: files", lines)
            self.assertNotIn("            DEEPAAS_ACCEPT: image/png", lines)

    def test_yolo_fdl_requests_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = runner.render_fdl(runner.load_models()[1], "ai4-yolo-test", "localhost-oidc-grycap", Path(directory))
            self.assertIn("            DEEPAAS_ACCEPT: image/png", path.read_text().splitlines())
            self.assertIn("        image: ai4oshub/ai4os-yolov8-torch:latest", path.read_text().splitlines())

    def test_reject_mismatched_accept_and_result_format(self):
        models = runner.load_models()
        models[0]["deepaas_accept"] = "image/png"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            path.write_text(json.dumps({"models": [{k: v for k, v in models[0].items() if k != "image_path"}]}))
            with self.assertRaisesRegex(runner.TestFailure, "must match result_format"):
                runner.load_models(path)

    def test_png_requires_complete_image_not_just_header(self):
        png = tiny_png()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.png"
            output.write_bytes(png)
            runner.validate_prediction(output, runner.load_models()[1])
            output.write_bytes(png[:16])
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(output, runner.load_models()[1])
            output.write_bytes(png[:-4] + b"oops")
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(output, runner.load_models()[1])

    def test_yolo_runner_uses_png_for_sync_and_async(self):
        model = runner.load_models()[1]
        recorded, active_jobs = [], []
        real_command = runner.command

        def command(args, **kwargs):
            if args[0] == runner.sys.executable:
                return real_command(args, **kwargs)  # Real JSON payload builder, no cluster.
            recorded.append(args)
            operation = args[1:3]
            if operation == ["service", "list"]:
                return "NAME IMAGE\n"
            if operation == ["service", "deployment"]:
                return '{"state":"ready"}'
            if operation == ["service", "run"]:
                Path(args[args.index("--output") + 1]).write_bytes(tiny_png())
            if operation == ["service", "logs"]:
                return "\n".join(f"{job} Succeeded" for job in active_jobs)
            if operation == ["bucket", "put-file"]:
                active_jobs.append("job-" + str(len(active_jobs)))
            if operation == ["bucket", "get"]:
                prefix = args[args.index("--prefix") + 1]
                return json.dumps([{"Name": prefix + "png", "Size": len(tiny_png())}])
            if operation == ["service", "get-file"]:
                Path(args[-3]).write_bytes(tiny_png())
            return ""

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "command", side_effect=command):
                self.assertTrue(runner.run_model(model, ["mock-cli"], "localhost-oidc-grycap",
                                                 Path(directory), 1, 1))
            outputs = next(Path(directory).iterdir())
            self.assertEqual(len(list(outputs.glob("*-sync.png"))), 2)
            self.assertEqual(len(list(outputs.glob("*-async.png"))), 2)
            self.assertEqual(len([args for args in recorded if args[1:3] == ["service", "get-file"]]), 2)
            self.assertTrue(all(".png" in args[-3] for args in recorded
                                if args[1:3] == ["service", "get-file"]))

    def test_prediction_must_be_successful_not_just_parseable(self):
        model = runner.load_models()[0]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            output.write_text(json.dumps({"status": "error", "message": "model failed"}))
            with self.assertRaises(runner.TestFailure):
                runner.validate_json(output, model)
            output.write_text(json.dumps({"status": "OK", "labels": ["plant"], "probabilities": [0.9]}))
            self.assertEqual(runner.validate_json(output, model)["status"], "OK")
            output.write_text(json.dumps({"status": "OK", "labels": [], "probabilities": []}))
            with self.assertRaises(runner.TestFailure):
                runner.validate_json(output, model)

    def test_job_parser_ignores_headers_and_reports_other_jobs(self):
        output = "JOB NAME  STATUS  CREATION TIME\njob-1  Running  2026-01-01\njob-2  Succeeded  2026-01-01\n"
        self.assertEqual(runner.jobs(output), {"job-1": "Running", "job-2": "Succeeded"})

    def test_missing_image_fails_before_any_cluster_call(self):
        models = runner.load_models()
        models[0]["test_image_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "models.json"
            config.write_text(json.dumps({"models": [{k: v for k, v in models[0].items() if k != "image_path"}]}))
            with self.assertRaises(runner.TestFailure):
                runner.load_models(config)

    def test_entrypoint_uses_selected_cli_without_user_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "development_cli", return_value=nullcontext(["dev-cli"])) as cli, \
                 patch.object(runner, "command", return_value='{"oscar":{"ready":true}}') as cmd, \
                 patch.object(runner, "run_model", return_value=True) as run:
                self.assertEqual(runner.main(["--model", "plants-classification",
                                              "--results-dir", directory]), 0)
            cli.assert_called_once()
            self.assertEqual(cmd.call_args.args[0][:3], ["dev-cli", "cluster", "status"])
            self.assertEqual(run.call_args.args[1], ["dev-cli"])

    def test_old_path_cli_is_rejected_before_cluster_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "ROOT", Path(directory) / "repo"), \
                 patch.object(runner.shutil, "which", return_value="/usr/bin/oscar-cli"), \
                 patch.object(runner, "command", return_value="Usage: oscar-cli service") as cmd:
                with self.assertRaisesRegex(runner.TestFailure, "lacks service deployment"):
                    with runner.development_cli(Path(directory)):
                        pass
            self.assertEqual(cmd.call_args.args[0][-1], "--help")

    def test_all_models_continue_after_one_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            models = [{"id": "first"}, {"id": "second"}]
            with patch.object(runner, "load_models", return_value=models), \
                 patch.object(runner, "development_cli", return_value=nullcontext(["dev-cli"])), \
                 patch.object(runner, "command", return_value='{"oscar":{"ready":true}}'), \
                 patch.object(runner, "run_model", side_effect=[runner.TestFailure("deploy failed"), True]) as run:
                self.assertEqual(runner.main(["--results-dir", directory]), 1)
            self.assertEqual(run.call_count, 2)
            self.assertEqual([call.args[0]["id"] for call in run.call_args_list],
                             ["first", "second"])

    def test_cli_failure_shows_safe_error_not_response_or_credentials(self):
        failure = subprocess.CompletedProcess([], 1, "service-token-private",
                                              "Error: quota exceeded token: abc123 Bearer jwt-private\n")
        with patch.object(runner.subprocess, "run", return_value=failure):
            with self.assertRaises(runner.TestFailure) as caught:
                runner.command(["oscar-cli", "apply", "example.yml"])
        message = str(caught.exception)
        self.assertIn("quota exceeded", message)
        for secret in ("abc123", "jwt-private", "service-token-private"):
            self.assertNotIn(secret, message)

    def test_resume_requires_owned_fdl_and_skips_apply(self):
        model = runner.load_models()[0]
        service = "ai4-plants-cla-123abcd"
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / service
            directory.mkdir()
            runner.render_fdl(model, service, "localhost-oidc-grycap", directory)
            listing = "NAME IMAGE CPU MEMORY\n" + service + " " + model["image"] + " 1.0 2Gi\n"
            with patch.object(runner, "command", side_effect=[listing, runner.TestFailure("stop at readiness")]) as cmd:
                with self.assertRaisesRegex(runner.TestFailure, "stop at readiness"):
                    runner.run_model(model, ["oscar-cli"], "localhost-oidc-grycap", Path(root), 1, 1,
                                     resume=service)
            self.assertEqual(cmd.call_count, 2)
            self.assertEqual(cmd.call_args_list[1].args[0][1:4], ["service", "deployment", "status"])


if __name__ == "__main__":
    unittest.main()

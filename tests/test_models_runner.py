"""Offline contract tests for the opt-in live model runner."""

import importlib.util
import base64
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
    def test_demo_app_json_only_with_three_distinct_files(self):
        model = runner.load_models()[3]
        self.assertEqual([item["argument"] for item in model["files"]],
                         ["demo_image", "demo_audio", "demo_video"])
        self.assertEqual([case["input"] for case in model["test_cases"]], ["json"])
        recorded, active_jobs = [], []
        real_command = runner.command

        def echoed_prediction(payload):
            data = json.loads(payload.read_text())
            return json.dumps({**{entry["key"]: entry["data"] for entry in data["oscar-files"]},
                               "demo_str": "some-string", "labels": ["class0"],
                               "probabilities": [1.0]})

        def command(args, **kwargs):
            if args[0] == runner.sys.executable:
                return real_command(args, **kwargs)
            recorded.append(args)
            operation = args[1:3]
            if operation == ["service", "list"]:
                return "NAME IMAGE\n"
            if operation == ["service", "deployment"]:
                return '{"state":"ready"}'
            if operation == ["service", "run"]:
                Path(args[args.index("--output") + 1]).write_text(
                    echoed_prediction(Path(args[args.index("--file-input") + 1])))
            if operation == ["service", "logs"]:
                return "\n".join(f"{job} Succeeded" for job in active_jobs)
            if operation == ["bucket", "put-file"]:
                active_jobs.append("job-" + str(len(active_jobs)))
            if operation == ["bucket", "get"]:
                prefix = args[args.index("--prefix") + 1]
                return json.dumps([{"Name": prefix + "json", "Size": 123}])
            if operation == ["service", "get-file"]:
                destination = Path(args[-3])
                destination.write_text(echoed_prediction(destination.parent / "input.json"))
            return ""

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "command", side_effect=command):
                self.assertTrue(runner.run_model(model, ["mock-cli"], "localhost-oidc-grycap",
                                                 Path(directory), 1, 1))
            results = next(Path(directory).iterdir())
            payload = results / "input.json"
            entries = json.loads(payload.read_text())["oscar-files"]
            self.assertEqual(len(entries), 3)
            for entry, item in zip(entries, model["files"]):
                self.assertEqual(entry["key"], item["argument"])
                self.assertEqual(base64.b64decode(entry["data"]), item["local_path"].read_bytes())
            self.assertTrue((results / "json-sync.json").is_file())
            self.assertTrue((results / "json-async.json").is_file())
            self.assertEqual(len([args for args in recorded if args[1:3] == ["service", "run"]]), 1)
            self.assertEqual(len([args for args in recorded if args[1:3] == ["bucket", "put-file"]]), 1)
            checks = model["test_cases"][0]["result"]["validation"]
            corrupt = json.loads((results / "json-sync.json").read_text())
            corrupt["demo_video"] = "not base64!"
            (results / "json-sync.json").write_text(json.dumps(corrupt))
            with self.assertRaisesRegex(runner.TestFailure, "Invalid base64"):
                runner.validate_json(results / "json-sync.json", checks)

    def test_birds_audio_direct_and_json_sync_and_bucket_paths(self):
        model = next(item for item in runner.load_models()
                     if item["id"] == "birds-audio-classification")
        self.assertEqual([case["input"] for case in model["test_cases"]], ["audio", "json"])
        self.assertEqual(model["files"][0]["argument"], "files")
        self.assertEqual(model["files"][0]["local_path"].read_bytes()[:4], b"RIFF")
        recorded, active_jobs = [], []
        real_command = runner.command

        def command(args, **kwargs):
            if args[0] == runner.sys.executable:
                return real_command(args, **kwargs)
            recorded.append(args)
            operation = args[1:3]
            if operation == ["service", "list"]:
                return "NAME IMAGE\n"
            if operation == ["service", "deployment"]:
                return '{"state":"ready"}'
            if operation == ["service", "run"]:
                source = Path(args[args.index("--file-input") + 1])
                self.assertIn(source.suffix, {".wav", ".json"})
                Path(args[args.index("--output") + 1]).write_text(
                    '{"status":"OK","labels":["bird"],"probabilities":[0.9]}')
            if operation == ["service", "logs"]:
                return "\n".join(f"{job} Succeeded" for job in active_jobs)
            if operation == ["bucket", "put-file"]:
                source = Path(args[4])
                self.assertIn(source.suffix, {".wav", ".json"})
                self.assertEqual(Path(args[5]).suffix, source.suffix)
                active_jobs.append("job-" + str(len(active_jobs)))
            if operation == ["bucket", "get"]:
                prefix = args[args.index("--prefix") + 1]
                return json.dumps([{"Name": prefix + "json", "Size": 64}])
            if operation == ["service", "get-file"]:
                Path(args[-3]).write_text(
                    '{"status":"OK","labels":["bird"],"probabilities":[0.9]}')
            return ""

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "command", side_effect=command):
                self.assertTrue(runner.run_model(model, ["mock-cli"], "localhost-oidc-grycap",
                                                 Path(directory), 1, 1))
            results = next(Path(directory).iterdir())
            fdl = (results / "fdl.yml").read_text()
            self.assertIn("DEEPAAS_INPUT_FILE_ARG: files", fdl)
            self.assertNotIn("DEEPAAS_ACCEPT:", fdl)
            payload = json.loads((results / "input.json").read_text())
            self.assertEqual(len(payload["oscar-files"]), 1)
            self.assertEqual(payload["oscar-files"][0]["file_format"], "wav")
            self.assertEqual(base64.b64decode(payload["oscar-files"][0]["data"]),
                             model["files"][0]["local_path"].read_bytes())
            for kind in ("audio", "json"):
                self.assertTrue((results / f"{kind}-sync.json").is_file())
                self.assertTrue((results / f"{kind}-async.json").is_file())
            self.assertEqual([Path(args[args.index("--file-input") + 1]).suffix
                              for args in recorded if args[1:3] == ["service", "run"]],
                             [".wav", ".json"])
            self.assertEqual([Path(args[4]).suffix for args in recorded
                              if args[1:3] == ["bucket", "put-file"]], [".wav", ".json"])
            result = model["test_cases"][0]["result"]
            (results / "json-sync.json").write_text(
                '{"status":"error","labels":[],"probabilities":[]}')
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(results / "json-sync.json", result)

    def test_configured_image_checksum_and_model(self):
        models = runner.load_models()
        self.assertEqual([item["id"] for item in models], ["plants-classification", "yolo", "obsea-fish-detection", "ai4os-demo-app", "birds-audio-classification"])
        self.assertEqual(models[0]["files"][0]["local_path"].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        cases = {case["input"]: case for case in models[0]["test_cases"]}
        self.assertIsNone(cases["image"]["accept"])
        self.assertEqual(models[1]["test_cases"][0]["accept"], "image/png")
        self.assertEqual(models[1]["files"][0]["local_path"].read_bytes()[:3], b"\xff\xd8\xff")

    def test_obsea_fish_uses_png_for_raw_and_json_for_wrapped_input(self):
        model = runner.load_models()[2]
        cases = {case["input"]: case for case in model["test_cases"]}
        self.assertEqual(cases["image"]["accept"], "image/png")
        self.assertEqual(cases["image"]["result"]["format"], "png")
        self.assertEqual(cases["json"]["result"]["format"], "json")
        self.assertEqual(cases["json"]["accept"], "application/json")
        self.assertTrue(model["files"][0]["local_path"].read_bytes().startswith(bytes.fromhex("ffd8ff")))

    def test_png_jpeg_and_detection_array_validation(self):
        model = runner.load_models()[2]
        cases = {case["input"]: case for case in model["test_cases"]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.png"
            output.write_bytes(tiny_png())
            runner.validate_prediction(output, cases["image"]["result"])
            output.write_bytes(b"not png")
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(output, cases["image"]["result"])
            jpeg = Path(directory) / "result.jpg"
            jpeg.write_bytes(bytes.fromhex("ffd8ff") + b"sample" + bytes.fromhex("ffd9"))
            runner.validate_prediction(jpeg, {"format": "jpeg", "validation": [{"type": "valid_image"}]})
            jpeg.write_bytes(b"not jpeg")
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(jpeg, {"format": "jpeg", "validation": [{"type": "valid_image"}]})
            output.write_text('[{"taxa":"fish"}]')
            self.assertEqual(len(runner.validate_json(output, cases["json"]["result"]["validation"])), 1)
            output.write_text("[]")
            with self.assertRaises(runner.TestFailure):
                runner.validate_json(output, cases["json"]["result"]["validation"])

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

    def test_obsea_fish_fdl_requests_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = runner.render_fdl(runner.load_models()[2], "ai4-obsea-test", "localhost-oidc-grycap", Path(directory))
            self.assertIn("            DEEPAAS_ACCEPT: image/png", path.read_text().splitlines())

    def test_reject_mismatched_accept_and_result_format(self):
        models = json.loads(runner.CONFIG.read_text())["models"]
        models[0]["test_cases"][0]["accept"] = "image/png"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            path.write_text(json.dumps({"models": [models[0]]}))
            with self.assertRaisesRegex(runner.TestFailure, "invalid result format or accept"):
                runner.load_models(path)

    def test_reject_two_raw_modes_for_one_model(self):
        model = next(item for item in json.loads(runner.CONFIG.read_text())["models"]
                     if item["id"] == "birds-audio-classification")
        model["test_cases"].insert(0, {**model["test_cases"][0], "input": "image"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            path.write_text(json.dumps({"models": [model]}))
            with self.assertRaisesRegex(runner.TestFailure, "at most one raw file input"):
                runner.load_models(path)

    def test_png_requires_complete_image_not_just_header(self):
        png = tiny_png()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.png"
            output.write_bytes(png)
            result = runner.load_models()[1]["test_cases"][0]["result"]
            runner.validate_prediction(output, result)
            output.write_bytes(png[:16])
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(output, result)
            output.write_bytes(png[:-4] + b"oops")
            with self.assertRaises(runner.TestFailure):
                runner.validate_prediction(output, result)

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

    def test_obsea_fish_runner_uses_png_and_json_contracts(self):
        model = runner.load_models()[2]
        recorded, active_jobs = [], []
        real_command = runner.command
        png = tiny_png()

        def command(args, **kwargs):
            if args[0] == runner.sys.executable:
                return real_command(args, **kwargs)
            recorded.append(args)
            operation = args[1:3]
            if operation == ["service", "list"]:
                return "NAME IMAGE" + chr(10)
            if operation == ["service", "deployment"]:
                return '{"state":"ready"}'
            if operation == ["service", "run"]:
                target = Path(args[args.index("--output") + 1])
                target.write_bytes(png if target.suffix == ".png" else b'[{"taxa":"fish"}]')
            if operation == ["service", "logs"]:
                return chr(10).join(f"{job} Succeeded" for job in active_jobs)
            if operation == ["bucket", "put-file"]:
                active_jobs.append("job-" + str(len(active_jobs)))
            if operation == ["bucket", "get"]:
                prefix = args[args.index("--prefix") + 1]
                extension = ".png" if "image-" in prefix else ".json"
                return json.dumps([{"Name": prefix + extension.rsplit(".", 1)[-1], "Size": 20}])
            if operation == ["service", "get-file"]:
                destination = Path(args[-3])
                destination.write_bytes(png if destination.suffix == ".png" else b'[{"taxa":"fish"}]')
            return ""

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "command", side_effect=command):
                self.assertTrue(runner.run_model(model, ["mock-cli"], "localhost-oidc-grycap",
                                                 Path(directory), 1, 1))
            outputs = next(Path(directory).iterdir())
            self.assertTrue((outputs / "image-sync.png").is_file())
            self.assertTrue((outputs / "image-async.png").is_file())
            self.assertTrue((outputs / "json-sync.json").is_file())
            self.assertTrue((outputs / "json-async.json").is_file())
            payload = json.loads((outputs / "input.json").read_text())
            self.assertEqual(payload["accept"], "application/json")

    def test_prediction_must_be_successful_not_just_parseable(self):
        model = runner.load_models()[0]
        validations = model["test_cases"][0]["result"]["validation"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            output.write_text(json.dumps({"status": "error", "message": "model failed"}))
            with self.assertRaises(runner.TestFailure):
                runner.validate_json(output, validations)
            output.write_text(json.dumps({"status": "OK", "labels": ["plant"], "probabilities": [0.9]}))
            self.assertEqual(runner.validate_json(output, validations)["status"], "OK")
            output.write_text(json.dumps({"status": "OK", "labels": [], "probabilities": []}))
            with self.assertRaises(runner.TestFailure):
                runner.validate_json(output, validations)

    def test_job_parser_ignores_headers_and_reports_other_jobs(self):
        output = "JOB NAME  STATUS  CREATION TIME\njob-1  Running  2026-01-01\njob-2  Succeeded  2026-01-01\n"
        self.assertEqual(runner.jobs(output), {"job-1": "Running", "job-2": "Succeeded"})

    def test_wrong_fixture_checksum_fails_before_any_cluster_call(self):
        models = json.loads(runner.CONFIG.read_text())["models"]
        models[0]["files"][0]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "models.json"
            config.write_text(json.dumps({"models": [models[0]]}))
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
                self.assertEqual(runner.main(["--results-dir", directory, "--keep-services"]), 1)
            self.assertEqual(run.call_count, 2)
            self.assertEqual([call.args[0]["id"] for call in run.call_args_list],
                             ["first", "second"])
            self.assertTrue(all(not call.kwargs["cleanup"] for call in run.call_args_list))

    def test_all_models_clean_up_and_stop_on_deployment_error(self):
        with tempfile.TemporaryDirectory() as directory:
            models = [{"id": "first"}, {"id": "second"}]
            with patch.object(runner, "load_models", return_value=models), \
                 patch.object(runner, "development_cli", return_value=nullcontext(["dev-cli"])), \
                 patch.object(runner, "command", return_value='{"oscar":{"ready":true}}'), \
                 patch.object(runner, "run_model", side_effect=runner.TestFailure("deploy failed")) as run:
                self.assertEqual(runner.main(["--results-dir", directory]), 1)
            run.assert_called_once()
            self.assertTrue(run.call_args.kwargs["cleanup"])

    def test_cleanup_deletes_only_new_service_after_invocations(self):
        model = runner.load_models()[3]
        real_command = runner.command
        actions = []
        active_jobs = []
        service = None

        def command(args, **kwargs):
            nonlocal service
            if args[0] == runner.sys.executable:
                return real_command(args, **kwargs)
            operation = args[1:3]
            actions.append(operation)
            if operation == ["service", "list"]:
                return (f"{service} {model['image']}\n" if service else "NAME IMAGE\n")
            if args[1] == "apply":
                service = Path(args[2]).parent.name
            if operation == ["service", "deployment"]:
                return '{"state":"ready"}'
            if operation == ["service", "run"]:
                data = json.loads(Path(args[args.index("--file-input") + 1]).read_text())
                prediction = {entry["key"]: entry["data"] for entry in data["oscar-files"]}
                prediction.update(demo_str="some-string", labels=["class0"], probabilities=[1.0])
                Path(args[args.index("--output") + 1]).write_text(json.dumps(prediction))
            if operation == ["service", "logs"]:
                return "\n".join(f"{job} Succeeded" for job in active_jobs)
            if operation == ["bucket", "put-file"]:
                active_jobs.append("job-1")
            if operation == ["bucket", "get"]:
                prefix = args[args.index("--prefix") + 1]
                return json.dumps([{"Name": prefix + "json", "Size": 1}])
            if operation == ["service", "get-file"]:
                data = json.loads(next(Path(args[-3]).parent.glob("input.json")).read_text())
                prediction = {entry["key"]: entry["data"] for entry in data["oscar-files"]}
                prediction.update(demo_str="some-string", labels=["class0"], probabilities=[1.0])
                Path(args[-3]).write_text(json.dumps(prediction))
            if operation == ["service", "delete"]:
                self.assertEqual(args[3], service)
                service = None
            return ""

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "command", side_effect=command), \
                 patch.object(runner.time, "sleep") as sleep:
                self.assertTrue(runner.run_model(model, ["mock-cli"], "localhost-oidc-grycap",
                                                 Path(directory), 1, 1, cleanup=True))
            sleep.assert_called_once_with(10)
            self.assertIsNone(service)
            self.assertLess(actions.index(["service", "get-file"]), actions.index(["service", "delete"]))
            self.assertTrue((next(Path(directory).iterdir()) / "json-async.json").is_file())

    def test_resume_rejects_cleanup_before_cli_call(self):
        with patch.object(runner, "command") as cmd:
            with self.assertRaisesRegex(runner.TestFailure, "Cannot clean up a resumed service"):
                runner.run_model(runner.load_models()[0], ["mock-cli"], "localhost-oidc-grycap",
                                 Path("unused"), 1, 1, resume="ai4-plants-cla-123abcd", cleanup=True)
            cmd.assert_not_called()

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

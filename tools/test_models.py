#!/usr/bin/env python3
"""Opt-in live acceptance test for configured AI4EOSC models on OSCAR."""

import argparse
import base64
import binascii
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tests" / "models.json"
SCRIPT = ROOT / "src" / "script.sh"
NAME = re.compile(r"[a-z][a-z0-9-]*\Z")
CLUSTER = re.compile(r"[A-Za-z0-9._-]+\Z")
OPTION = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")
IMAGE = re.compile(r"[A-Za-z0-9./:_-]+\Z")
QUANTITY = re.compile(r"[0-9.]+(?:[A-Za-z]+)?\Z")
RESULTS = {"json": (".json", "application/json"), "png": (".png", "image/png"), "jpeg": (".jpg", "image/jpeg")}


class TestFailure(RuntimeError):
    pass


def command(argv, *, cwd=ROOT, timeout=180):
    """Run a command without displaying potentially sensitive output."""
    try:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise TestFailure(f"Command timed out: {' '.join(argv[:3])}") from exc
    if proc.returncode:
        # Do not print stdout (it can contain service credentials). Show only
        # short, sanitized CLI error lines from stderr for actionable failures.
        detail = next((line.split("Error:", 1)[1].strip()
                       for line in proc.stderr.splitlines() if line.startswith("Error:")), "")
        detail = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [REDACTED]", detail)
        detail = re.sub(r"(?i)\b(token|password|secret|authorization|access_key|refresh_token)\s*[:=]\s*(\"[^\"]*\"|\S+)",
                        r"\1=[REDACTED]", detail)
        detail = re.sub(r"https?://\S+", "[URL]", detail)
        detail = re.sub(r"[A-Za-z0-9_+/-]{80,}={0,2}", "[REDACTED]", detail)
        detail = "".join(ch for ch in detail[:240] if ch.isprintable())
        raise TestFailure(f"Command failed (exit {proc.returncode}): {' '.join(argv[:3])}; "
                          f"{detail or 'no safe error detail available'}")
    return proc.stdout


@contextmanager
def development_cli(results):
    """Prefer the sibling development checkout; never trust an unknown PATH CLI."""
    checkout = ROOT.parent / "oscar-cli"
    if (checkout / "main.go").is_file():
        go = shutil.which("go")
        if not go:
            raise TestFailure("Go is required to build the sibling development oscar-cli")
        with tempfile.TemporaryDirectory(prefix="oscar-cli-", dir=results) as temp:
            binary = str(Path(temp) / "oscar-cli")
            command([go, "build", "-o", binary, "main.go"], cwd=checkout, timeout=180)
            yield [binary]
    else:
        if not shutil.which("oscar-cli"):
            raise TestFailure("oscar-cli not found on PATH and no sibling oscar-cli checkout")
        cli = ["oscar-cli"]
        help_text = command([*cli, "service", "deployment", "status", "--help"])
        if "--cluster" not in help_text or "--output" not in help_text:
            raise TestFailure("oscar-cli on PATH lacks service deployment status support; update it")
        yield cli


def load_models(path=CONFIG):
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    if not isinstance(models, list) or not models:
        raise TestFailure("models must be a nonempty list")
    ids = set()
    for model in models:
        slug = model["id"]
        if not NAME.fullmatch(slug) or slug in ids:
            raise TestFailure(f"Invalid or duplicate model id: {slug}")
        ids.add(slug)
        for key in ("catalog_url", "repository"):
            if not model[key].startswith("https://"):
                raise TestFailure(f"{slug}: {key} needs an HTTPS URL")
        if not IMAGE.fullmatch(model["image"]):
            raise TestFailure(f"{slug}: invalid container image")
        files = model["files"]
        if not isinstance(files, list) or not files:
            raise TestFailure(f"{slug}: files must be a nonempty list")
        arguments = set()
        for item in files:
            argument = item["argument"]
            if not OPTION.fullmatch(argument) or argument in arguments:
                raise TestFailure(f"{slug}: invalid or duplicate file argument")
            arguments.add(argument)
            if not item["url"].startswith("https://"):
                raise TestFailure(f"{slug}: file URL needs HTTPS")
            path = (ROOT / item["path"]).resolve()
            if not path.is_relative_to(ROOT / "tests" / "images") or not path.is_file():
                raise TestFailure(f"{slug}: test file missing or outside tests/images")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise TestFailure(f"{slug}: test file checksum mismatch")
            item["local_path"] = path
        for key in ("cpu", "memory"):
            if not QUANTITY.fullmatch(model[key]):
                raise TestFailure(f"{slug}: invalid {key}")
        cases = model["test_cases"]
        inputs = {case.get("input") for case in cases} if isinstance(cases, list) else set()
        if (not cases or not inputs <= {"image", "audio", "json"} or
                len(inputs) != len(cases) or "json" not in inputs or
                {"image", "audio"} <= inputs):
            raise TestFailure(f"{slug}: test_cases need json and at most one raw file input")
        if inputs & {"image", "audio"} and len(files) != 1:
            raise TestFailure(f"{slug}: raw file input requires exactly one file")
        for case in cases:
            result = case.get("result", {})
            result_format = result.get("format")
            accept = case.get("accept")
            if result_format not in RESULTS or (accept is not None and accept != RESULTS[result_format][1]):
                raise TestFailure(f"{slug}: invalid result format or accept for {case['input']}")
            validations = result.get("validation")
            allowed = {"equals", "parallel_non_empty_arrays", "valid_image", "non_empty_array", "base64_sha256"}
            if not isinstance(validations, list) or not validations or any(v.get("type") not in allowed for v in validations):
                raise TestFailure(f"{slug}: invalid validation contract for {case['input']}")
    return models


def render_fdl(model, service, cluster, directory):
    """Use the real shared script, resolved relative to this temporary FDL."""
    if not NAME.fullmatch(service) or not CLUSTER.fullmatch(cluster):
        raise TestFailure("Invalid service or cluster identifier")
    import os
    directory = directory.resolve()
    script_path = os.path.relpath(SCRIPT.resolve(), directory)
    fdl = directory / "fdl.yml"
    raw_accept = next((case["accept"] for case in model["test_cases"] if case["input"] != "json"), None)
    fdl.write_text(
        "functions:\n  oscar:\n    - " + cluster + ":\n"
        "        name: " + service + "\n"
        "        image: " + model["image"] + "\n"
        "        cpu: '" + model["cpu"] + "'\n"
        "        memory: " + model["memory"] + "\n"
        "        script: " + script_path + "\n"
        "        log_level: CRITICAL\n"
        "        environment:\n          variables:\n"
        "            DEEPAAS_INPUT_FILE_ARG: " + model["files"][0]["argument"] + "\n" +
        ("            DEEPAAS_ACCEPT: " + raw_accept + "\n" if raw_accept else "") +
        "        input:\n          - storage_provider: minio.default\n"
        "            path: " + service + "/inputs\n"
        "        output:\n          - storage_provider: minio.default\n"
        "            path: " + service + "/outputs\n"
        "        visibility: private\n", encoding="utf-8")
    return fdl


def jobs(table):
    result = {}
    for line in table.splitlines():
        columns = line.split()
        if len(columns) >= 2 and columns[1] in {"Pending", "Running", "Succeeded", "Failed"}:
            result[columns[0]] = columns[1]
    return result


def validate_json(path, validations):
    data = json.loads(path.read_text(encoding="utf-8"))
    for check in validations:
        kind = check["type"]
        if kind == "non_empty_array":
            if not isinstance(data, list) or not data:
                raise TestFailure(f"Expected a nonempty JSON array in {path.name}")
        elif kind == "equals":
            value = data
            for key in check["path"].split("."):
                value = value.get(key) if isinstance(value, dict) else None
            if value != check["value"]:
                raise TestFailure(f"Unexpected value at {check['path']} in {path.name}")
        elif kind == "parallel_non_empty_arrays":
            arrays = [data.get(field) if isinstance(data, dict) else None for field in check["paths"]]
            if any(not isinstance(value, list) or not value for value in arrays):
                raise TestFailure(f"Missing or empty prediction arrays in {path.name}")
            if len({len(value) for value in arrays}) != 1:
                raise TestFailure(f"Prediction array lengths disagree in {path.name}")
        elif kind == "base64_sha256":
            value = data.get(check["path"]) if isinstance(data, dict) else None
            try:
                raw = base64.b64decode(value, validate=True) if isinstance(value, str) else b""
            except (ValueError, binascii.Error) as exc:
                raise TestFailure(f"Invalid base64 at {check['path']} in {path.name}") from exc
            if not raw or hashlib.sha256(raw).hexdigest() != check["sha256"]:
                raise TestFailure(f"Incorrect echoed file at {check['path']} in {path.name}")
    return data


def validate_png(path):
    """Reject truncated/corrupt files that merely start with a PNG signature."""
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise TestFailure(f"Not a PNG prediction: {path.name}")
    offset, chunks, image_data = 8, [], bytearray()
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        end = offset + 12 + length
        if end > len(data):
            break
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:end - 4]
        if zlib.crc32(kind + payload) != struct.unpack_from(">I", data, end - 4)[0]:
            break
        chunks.append(kind)
        if kind == b"IHDR" and (length != 13 or not all(struct.unpack_from(">II", payload))):
            break
        if kind == b"IDAT":
            image_data.extend(payload)
        offset = end
        if kind == b"IEND":
            if length != 0:
                break
            break
    if (chunks[:1] != [b"IHDR"] or b"IDAT" not in chunks or
            chunks[-1:] != [b"IEND"] or offset != len(data)):
        raise TestFailure(f"Incomplete PNG prediction: {path.name}")
    try:
        if not zlib.decompress(image_data):
            raise ValueError("empty image")
    except (ValueError, zlib.error) as exc:
        raise TestFailure(f"Invalid PNG image data: {path.name}") from exc


def validate_prediction(path, result):
    result_format = result["format"]
    validations = result["validation"]
    for check in validations:
        if check["type"] == "valid_image":
            if result_format == "png":
                validate_png(path)
            elif result_format == "jpeg":
                data = path.read_bytes()
                if len(data) < 4 or not data.startswith(bytes.fromhex("ffd8ff")) or not data.endswith(bytes.fromhex("ffd9")):
                    raise TestFailure(f"Invalid or incomplete JPEG image: {path.name}")
        elif result_format == "json":
            validate_json(path, validations)
            break


def wait_for(check, timeout, label, interval=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(interval)
    raise TestFailure(f"Timed out waiting for {label}")


def run_model(model, cli, cluster, results, ready_timeout, job_timeout, resume=None, cleanup=False):
    if resume and cleanup:
        raise TestFailure("Cannot clean up a resumed service")
    service = resume or "ai4-" + model["id"][:10].rstrip("-") + "-" + uuid.uuid4().hex[:7]
    directory = results / service
    if resume:
        if not NAME.fullmatch(service) or not service.startswith("ai4-" + model["id"][:10].rstrip("-") + "-"):
            raise TestFailure("Resume name does not belong to this model")
        fdl = directory / "fdl.yml"
        if not fdl.is_file():
            raise TestFailure("No test-owned FDL found for resumed service")
        content = fdl.read_text(encoding="utf-8")
        if (f"        name: {service}\n" not in content or
                f"        image: {model['image']}\n" not in content or
                f"    - {cluster}:\n" not in content):
            raise TestFailure("Resumed service does not match model and cluster FDL")
        expected_accept = next((case["accept"] for case in model["test_cases"] if case["input"] != "json"), None)
        configured_accept = re.search(r"^\s+DEEPAAS_ACCEPT:\s*(\S+)\s*$", content, re.MULTILINE)
        if (configured_accept.group(1) if configured_accept else None) != expected_accept:
            raise TestFailure("Resumed service uses a different DEEPAAS_ACCEPT")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        fdl = render_fdl(model, service, cluster, directory)
    print(f"MODEL {model['id']} service={service} results={directory}", flush=True)
    # Never update or delete an existing service, even if a random name collides.
    present = command([*cli, "service", "list", "--cluster", cluster])
    listing = {columns[0]: columns[1] for line in present.splitlines()
               if len(columns := line.split()) >= 2}
    exists = service in listing
    if resume and not exists:
        raise TestFailure(f"Resumed service does not exist: {service}")
    if resume and listing[service] != model["image"]:
        raise TestFailure("Resumed service uses a different container image")
    if not resume:
        if exists:
            raise TestFailure(f"Refusing to update existing service {service}")
        command([*cli, "apply", str(fdl), "--cluster", cluster], timeout=240)

    def ready():
        info = json.loads(command([*cli, "service", "deployment", "status", service,
                                   "--cluster", cluster, "--output", "json"]))
        state = info.get("state", "").lower()
        if state == "failed":
            raise TestFailure(f"Deployment failed: {info.get('reason', '')[:180]}")
        return state == "ready"

    wait_for(ready, ready_timeout, "service readiness")
    payload = directory / "input.json"
    file_specs = [spec for item in model["files"]
                  for spec in ("--file", item["argument"] + "=" + str(item["local_path"]))]
    payload.write_text(command([sys.executable, str(ROOT / "tools" / "ai4eosc_payload.py"),
                                *file_specs]),
                       encoding="utf-8")
    json_case = next(case for case in model["test_cases"] if case["input"] == "json")
    if json_case["accept"]:
        json_payload = json.loads(payload.read_text(encoding="utf-8"))
        json_payload["accept"] = json_case["accept"]
        payload.write_text(json.dumps(json_payload), encoding="utf-8")
    embedded = json.loads(payload.read_text())["oscar-files"]
    if len(embedded) != len(model["files"]):
        raise TestFailure("JSON payload has the wrong number of files")
    for entry, item in zip(embedded, model["files"]):
        if (entry["key"] != item["argument"] or
                entry["file_format"] != item["local_path"].suffix[1:].lower() or
                base64.b64decode(entry["data"], validate=True) != item["local_path"].read_bytes()):
            raise TestFailure("JSON payload does not contain the original file")

    passed = []
    failures = []
    for case in model["test_cases"]:
        kind = case["input"]
        source = model["files"][0]["local_path"] if kind in {"image", "audio"} else payload
        result = case["result"]
        extension = RESULTS[result["format"]][0]
        try:
            output = directory / (kind + "-sync" + extension)
            command([*cli, "service", "run", service, "--file-input", str(source),
                     "--output", str(output), "--decode-output", "--cluster", cluster],
                    timeout=job_timeout)
            validate_prediction(output, result)
            passed.append(kind + "-sync")
            print(f"  PASS {kind}-sync", flush=True)
        except (TestFailure, ValueError, json.JSONDecodeError) as exc:
            failures.append((kind + "-sync", str(exc)))
            print(f"  FAIL {kind}-sync: {exc}", flush=True)

        try:
            before = set(jobs(command([*cli, "service", "logs", "list", service,
                                       "--cluster", cluster])))
            stem = kind + "-" + uuid.uuid4().hex[:10]
            suffix = source.suffix.lower()
            command([*cli, "bucket", "put-file", service, str(source),
                     "inputs/" + stem + suffix, "--cluster", cluster], timeout=120)
            def completed():
                current = jobs(command([*cli, "service", "logs", "list", service,
                                        "--cluster", cluster]))
                new = set(current) - before
                failed = [name for name in new if current[name] == "Failed"]
                if failed:
                    raise TestFailure(f"Job failed: {failed[0]}")
                return next((name for name in new if current[name] == "Succeeded"), None)
            job = wait_for(completed, job_timeout, stem + " job")
            def output_exists():
                objects = json.loads(command([*cli, "bucket", "get", service, "--all",
                                              "--prefix", "outputs/" + stem + ".",
                                              "--output", "json", "--cluster", cluster]))
                return any(obj["Name"] == "outputs/" + stem + extension and obj["Size"] > 0
                           for obj in objects)
            wait_for(output_exists, job_timeout, stem + " result object")
            output = directory / (kind + "-async" + extension)
            command([*cli, "service", "get-file", service, "minio.default",
                     service + "/outputs/" + stem + extension, str(output),
                     "--cluster", cluster], timeout=120)
            validate_prediction(output, result)
            passed.append(kind + "-async")
            print(f"  PASS {kind}-async job={job}", flush=True)
        except (TestFailure, ValueError, json.JSONDecodeError) as exc:
            failures.append((kind + "-async", str(exc)))
            print(f"  FAIL {kind}-async: {exc}", flush=True)
    print(f"RESULT {model['id']}: {len(passed)}/{2 * len(model['test_cases'])} passed; "
          f"{len(failures)} failed", flush=True)
    if cleanup:
        # Only newly created, test-owned services reach this path; never delete resumed services.
        command([*cli, "service", "delete", service, "--cluster", cluster], timeout=120)
        def removed():
            listing = command([*cli, "service", "list", "--cluster", cluster])
            return not any(line.split()[:1] == [service] for line in listing.splitlines())
        wait_for(removed, 120, f"removal of {service}")
        print(f"  REMOVED service={service}", flush=True)
        time.sleep(10)  # Allow the deleted revision's pods time to release memory.
    else:
        print(f"  RETAINED service={service}", flush=True)
    return not failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="model id (default: all configured models)")
    parser.add_argument("--cluster", default="localhost-oidc-grycap")
    parser.add_argument("--resume", metavar="SERVICE", help="test an existing service created by this runner without applying it again")
    parser.add_argument("--keep-services", action="store_true", help="retain services when testing all models")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "tests" / "results")
    parser.add_argument("--ready-timeout", type=int, default=420)
    parser.add_argument("--job-timeout", type=int, default=420)
    args = parser.parse_args(argv)
    try:
        models = load_models()
        selected = [item for item in models if not args.model or item["id"] == args.model]
        if not selected:
            raise TestFailure(f"Unknown model: {args.model}")
        if args.resume and len(selected) != 1:
            raise TestFailure("--resume requires exactly one selected model")
        if args.ready_timeout <= 0 or args.job_timeout <= 0:
            raise TestFailure("Timeouts must be positive")
        results = args.results_dir.resolve()
        results.mkdir(parents=True, exist_ok=True)
        with development_cli(results) as cli:
            info = json.loads(command([*cli, "cluster", "status", "--cluster", args.cluster,
                                       "--output", "json"], timeout=60))
            if not info.get("oscar", {}).get("ready"):
                raise TestFailure("OSCAR cluster is not ready")
            successful = 0
            cleanup = len(selected) > 1 and not args.keep_services
            for model in selected:
                try:
                    passed = run_model(model, cli, args.cluster, results, args.ready_timeout,
                                       args.job_timeout, resume=args.resume, cleanup=cleanup)
                except (TestFailure, OSError, ValueError, KeyError, TypeError,
                        json.JSONDecodeError) as exc:
                    print(f"FAIL {model['id']}: {exc}", file=sys.stderr, flush=True)
                    passed = False
                    if cleanup:
                        print("Stopping: service may still occupy memory; inspect it before retrying.",
                              file=sys.stderr, flush=True)
                        break
                successful += passed
            print(f"MODELS: {successful}/{len(selected)} passed", flush=True)
            return 0 if successful == len(selected) else 1
    except (TestFailure, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

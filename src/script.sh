#!/bin/sh
# The supervisor provides one input file and collects files from TMP_OUTPUT_DIR.
python3 - <<'PY'
import base64
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

INPUT = Path(os.environ["INPUT_FILE_PATH"])
OUTPUT_DIR = Path(os.environ["TMP_OUTPUT_DIR"])
# /run/ inputs have no original filename; bucket events retain their object name.
SYNC = INPUT.name.startswith("event-file-") or INPUT.name == "api_event_file"
API_GATEWAY = INPUT.name == "api_event_file"
STEM = INPUT.name.split(".", 1)[0]
# DEEPaaS's common file option is --files; other models can override it.
FILE_ARG = os.environ.get("DEEPAAS_INPUT_FILE_ARG", "").strip() or "files"
DEFAULT_ACCEPT = os.environ.get("DEEPAAS_ACCEPT", "").strip()
MIN_VERSION = os.environ.get("DEEPAAS_MIN_VERSION", "").strip()


def detected_extension(data):
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if data.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):
        return ".tif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"BM"):
        return ".bmp"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ".mp4"
    return None


def model_option(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", key):
        raise ValueError("Invalid DEEPaaS option name")
    return "--" + key


def parameters(workdir):
    with INPUT.open("rb") as source:
        prefix = source.read(32)
    suffix = INPUT.suffix.lower()
    looks_like_json = suffix == ".json" or prefix.lstrip().startswith(b"{")
    if looks_like_json:
        try:
            params = json.loads(INPUT.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON input") from exc
        if not isinstance(params, dict):
            raise ValueError("The JSON input must be an object")
        args = []
        for key, value in params.items():
            if key == "oscar-files":
                if not isinstance(value, list):
                    raise ValueError("oscar-files must be an array")
                for index, item in enumerate(value):
                    if not isinstance(item, dict):
                        raise ValueError("Invalid oscar-files entry")
                    file_format = item["file_format"]
                    if not isinstance(file_format, str):
                        raise ValueError("Invalid oscar-files file_format")
                    ext = file_format.lower()
                    if not re.fullmatch(r"[a-z0-9]{1,10}", ext):
                        raise ValueError("Invalid oscar-files file_format")
                    filepath = workdir / f"file-{index}.{ext}"
                    filepath.write_bytes(base64.b64decode(item["data"], validate=True))
                    args.extend((model_option(item["key"]), str(filepath)))
            else:
                if not isinstance(value, (str, int, float, bool)):
                    raise ValueError("Invalid DEEPaaS option value")
                args.extend((model_option(key), str(value)))
        if DEFAULT_ACCEPT and "accept" not in params and "help" not in params:
            args.extend(("--accept", DEFAULT_ACCEPT))
        return args, "help" in params

    guessed = detected_extension(prefix)
    # A bucket object keeps its extension. Synchronous calls have no filename,
    # so only formats recognized from their bytes can be passed to the model.
    if SYNC and not guessed:
        raise ValueError("Cannot identify the format of a synchronous raw input")
    if not SYNC and not suffix:
        if not guessed:
            raise ValueError("Raw input without an extension has an unknown format")
        suffix = guessed
    if suffix and (not re.fullmatch(r"\.[a-zA-Z0-9]{1,10}", suffix)):
        raise ValueError("Invalid input file extension")
    # Bucket inputs are already staged as files; only /run/ loses the suffix.
    filepath = workdir / ("input" + guessed) if SYNC else INPUT
    if SYNC:
        shutil.copyfile(INPUT, filepath)
    args = [model_option(FILE_ARG), str(filepath)]
    if DEFAULT_ACCEPT:
        args.extend(("--accept", DEFAULT_ACCEPT))
    return args, False


def result_extension(result):
    with result.open("rb") as source:
        prefix = source.read(32)
    try:
        json.loads(result.read_text(encoding="utf-8"))
        return ".json"
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    detected = detected_extension(prefix)
    if DEFAULT_ACCEPT:
        mime = DEFAULT_ACCEPT.split(";", 1)[0].strip().lower()
        suffix = mimetypes.guess_extension(mime)
        if not suffix:
            raise ValueError("Cannot derive an extension from DEEPAAS_ACCEPT")
        if detected and mimetypes.guess_type("output" + detected)[0] != mime:
            raise ValueError("DEEPaaS output does not match DEEPAAS_ACCEPT")
        return suffix
    if detected:
        return detected
    raise ValueError("Unknown DEEPaaS output type; configure DEEPAAS_ACCEPT")


def main():
    # TMP_INPUT_DIR is not part of the portable OSCAR script contract.
    with tempfile.TemporaryDirectory(prefix="deepaas-") as temp:
        workdir = Path(temp)
        logpath = workdir / "service.log"
        result_dir = workdir / "result"
        result_dir.mkdir()
        result_base = result_dir / "prediction"
        success = False
        help_request = False
        failure_detail = None
        response_path = None
        try:
            args, help_request = parameters(workdir)
            with logpath.open("w", encoding="utf-8") as log:
                if MIN_VERSION:
                    if not re.fullmatch(r"\d+\.\d+\.\d+", MIN_VERSION):
                        raise ValueError("Invalid DEEPAAS_MIN_VERSION")
                    version = subprocess.run(["deepaas-cli", "--version"], stdout=subprocess.PIPE,
                                             stderr=log, text=True, check=True).stdout
                    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
                    if not match or tuple(map(int, match.groups())) < tuple(map(int, MIN_VERSION.split("."))):
                        raise ValueError(f"DEEPaaS does not satisfy minimum version {MIN_VERSION}")
                cmd = ["deepaas-cli", f"--deepaas_method_output={result_base}", "predict", *args]
                log.write("[*] Running DEEPaaS prediction\n")
                log.flush()
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            results = [path for path in result_dir.iterdir() if path.is_file()]
            if len(results) != 1 and not help_request:
                raise ValueError(f"Expected one DEEPaaS prediction file, found {len(results)}")
            if results:
                response_path = OUTPUT_DIR / (STEM + result_extension(results[0]))
                shutil.copyfile(results[0], response_path)
            success = True
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError,
                base64.binascii.Error, json.JSONDecodeError) as exc:
            with logpath.open("a", encoding="utf-8") as log:
                # CalledProcessError includes the command's argument values,
                # which may contain private model parameters: log only its code.
                detail = (f"DEEPaaS exited with status {exc.returncode}"
                          if isinstance(exc, subprocess.CalledProcessError) else str(exc))
                failure_detail = detail
                log.write(f"[!] Prediction failed: {detail}\n")
            # The supervisor may discard child stdout when the script fails.
            # Kubernetes keeps this short reason in the failed Pod status.
            try:
                with open("/dev/termination-log", "a", encoding="utf-8") as reason:
                    reason.write(f"DEEPaaS wrapper failed: {detail}\n")
            except OSError:
                pass
        # For ordinary /run/, exactly one output file makes the supervisor return
        # its base64 content; stdout is still captured in the supervisor's logs.
        # API Gateway returns stdout instead, so it must contain only JSON.
        if SYNC:
            if API_GATEWAY and success and not help_request:
                if response_path.suffix == ".json":
                    sys.stdout.write(response_path.read_text(encoding="utf-8"))
                else:
                    sys.stdout.write(base64.b64encode(response_path.read_bytes()).decode("ascii"))
            else:
                sys.stdout.write(logpath.read_text(encoding="utf-8"))
        else:
            shutil.copyfile(logpath, OUTPUT_DIR / f"{STEM}.log")
            if not success:
                # The supervisor can abort on a nonzero script exit before it
                # uploads output files: retain a safe diagnostic in job logs.
                print(f"[!] Prediction failed: {failure_detail}")
        return 0 if success else 1


sys.exit(main())
PY

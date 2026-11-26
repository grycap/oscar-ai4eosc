#!/usr/bin/env python3
"""Build the AI4EOSC/DEEPaaS JSON input accepted by the OSCAR wrapper."""

import argparse
import base64
import json
import math
from pathlib import Path
import re
import sys


OPTION_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")
FILE_FORMAT = re.compile(r"[a-z0-9]{1,10}\Z")


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def build_payload(params_path=None, file_specs=()):
    """Return a model-independent payload with optional base64-encoded files."""
    if not params_path and not file_specs:
        raise ValueError("provide --params and/or --file")

    params = {}
    if params_path:
        with open(params_path, encoding="utf-8") as source:
            params = json.load(source, parse_constant=lambda value: _invalid_constant(value))
        if not isinstance(params, dict):
            raise ValueError("parameters must be a JSON object")
        if "oscar-files" in params:
            raise ValueError("oscar-files is reserved; use --file")
        for key, value in params.items():
            if not OPTION_NAME.fullmatch(key):
                raise ValueError(f"invalid model parameter name: {key!r}")
            if not isinstance(value, (str, int, float, bool)) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError(f"model parameter {key!r} must be a finite string, number or boolean")

    files = []
    for spec in file_specs:
        key, separator, filename = spec.partition("=")
        if not separator or not OPTION_NAME.fullmatch(key) or not filename:
            raise ValueError("--file must be MODEL_ARGUMENT=PATH (valid model option name required)")
        path = Path(filename)
        file_format = path.suffix.removeprefix(".").lower()
        if not FILE_FORMAT.fullmatch(file_format):
            raise ValueError(f"file {filename!r} needs a supported alphanumeric extension (1-10 characters)")
        files.append({
            "key": key,
            "file_format": file_format,
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
        })

    if files:
        params["oscar-files"] = files
    return params


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, help="JSON object with model-specific non-file parameters")
    parser.add_argument("--file", action="append", default=[], metavar="MODEL_ARGUMENT=PATH",
                        help="local file for a model argument (repeatable)")
    args = parser.parse_args(argv)
    try:
        payload = build_payload(args.params, args.file)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    json.dump(payload, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

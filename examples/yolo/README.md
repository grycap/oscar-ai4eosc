# YOLOv8 example

`fdl.yml` configures `ai4oshub/ai4os-yolov8-torch:latest`, the shared `../../src/script.sh`, a `files` image argument and an annotated PNG response (`DEEPAAS_ACCEPT: image/png`). Apply it from the repository root with `oscar-cli apply examples/yolo/fdl.yml --cluster <cluster>`.

`input.json` is a complete example of the optional `oscar-files` request format, with a base64-encoded JPEG and `file_format: jpg`. Generate a payload for your own image instead of reusing these bytes:

```sh
python3 tools/ai4eosc_payload.py --file files=path/to/image.png > request.json
```

The repository README shows raw-file and JSON invocation examples. Do not treat this YOLO model configuration or example data as defaults for other AI4EOSC models.

# Generic AI4EOSC/DEEPaaS OSCAR script

Repository layout: `src/yolo/script.sh` contains the generic wrapper, `src/yolo/fdl.yml` the YOLO example, and `src/yolo/test_script.py` the offline tests. To deploy this example, apply `src/yolo/fdl.yml` from the repository root.

The service accepts either the existing JSON payload (`oscar-files` with base64 data and model option `key`, plus other predict options) or a staged raw file. The generic script does not require environment variables; JSON payloads and `{"help":""}` remain supported.

For raw files, the script uses the common DEEPaaS `--files` predict option by default. Models using another file-option name can override it with the **optional** `DEEPAAS_INPUT_FILE_ARG` environment variable (without `--`), or use JSON with an explicit `oscar-files[].key`. The raw file is passed as a local path to `deepaas-cli predict`. Bucket objects retain their extension; synchronous `/run/` inputs lose their original name, so the script recognizes JPEG, PNG, GIF, TIFF, WebP, BMP and MP4 by their signatures. Other suffixless formats are rejected; named bucket files can use their original extension. Do not send arbitrary bytes with a `.json` suffix: malformed JSON is an error.

Without `DEEPAAS_ACCEPT`, the model uses its own default response type; the wrapper detects JSON and known image/video signatures from the result. Models needing a particular MIME type can set this **optional** variable; JSON requests can instead supply `accept` directly. Set the optional `DEEPAAS_MIN_VERSION` only for services that require a particular DEEPaaS CLI version. The example FDL uses the OSCAR Hub YOLOv8 image (`ai4oshub/ai4os-yolov8-torch:latest`) and sets `DEEPAAS_ACCEPT: image/png` to request the annotated image rather than the model's default JSON detections. This setting is specific to the example, not a requirement of the generic wrapper.

For bucket-triggered executions, successful predictions yield separate `<input-stem>.<format>` (model result) and `<input-stem>.log` (DEEPaaS messages and warnings) objects in the configured output path. Failed predictions yield only a `.log` when the supervisor uploads output on failure; otherwise the Job log shows a sanitized failure reason. For synchronous invocations, the supervisor returns the single prediction file as the response; the diagnostic output is captured in supervisor logs instead of being mixed into the result. The legacy help request returns textual help. A direct API Gateway request for binary data returns base64 text, whereas OSCAR's normal `/run/` path returns the binary artifact via the supervisor.

On the local development cluster (`localhost-oidc-grycap`), the sample FDL deploys `ai4eosc-yolo-raw-local` with input path `ai4eosc-yolo-raw-local/inputs` and output path `ai4eosc-yolo-raw-local/outputs`. For example:

```sh
oscar-cli service put-file ai4eosc-yolo-raw-local ./bear.jpg --cluster localhost-oidc-grycap
oscar-cli service run ai4eosc-yolo-raw-local --file-input ./bear.jpg --cluster localhost-oidc-grycap
```

The upload triggers an **asynchronous** execution. Do not use `--decode-output` for the synchronous invocation: the normal `service run` path decodes the supervisor's single output file. To exercise the old JSON contract, use `--file-input request.json` instead.

Offline tests (mock `deepaas-cli`, no service invocations):

```sh
python3 -m unittest discover -s src/yolo -p 'test_*.py' -v
```

# AI4EOSC/DEEPaaS inference services on OSCAR

This repository provides a reusable wrapper for running AI4EOSC/DEEPaaS models as OSCAR services. It includes a model-independent script, a JSON payload builder for file-based model inputs, a YOLOv8 service example, and offline tests. The examples explain how to prepare a request and invoke the deployed service synchronously or through an asynchronous bucket trigger.

## Repository contents

- `src/yolo/script.sh` — generic wrapper that runs `deepaas-cli predict` and routes results to OSCAR.
- `src/yolo/fdl.yml` — YOLOv8 example service definition.
- `src/yolo/input.json` — prepared YOLOv8 request payload (generated; may need to be regenerated for a different image).
- `tools/ai4eosc_payload.py` — dependency-free CLI for building AI4EOSC JSON requests.
- `tests/` and `src/yolo/test_script.py` — offline tests for the payload builder and wrapper.

## How the wrapper handles inputs and results

The wrapper accepts either a raw staged file or a JSON object containing model options. For file inputs in JSON, `oscar-files` is an array of entries with `key`, `file_format` and base64-encoded `data`. The `key` identifies the model's file argument: YOLOv8 uses `files`, but other models may use a different argument or multiple file arguments. Check the model's help or schema rather than assuming its arguments.

For raw files, the wrapper uses the DEEPaaS `--files` option by default. Set the optional `DEEPAAS_INPUT_FILE_ARG` environment variable (without the leading `--`) for models that use another file argument. Bucket inputs retain their filename extension. Synchronous OSCAR `/run/` inputs do not retain the original filename, so the wrapper recognizes JPEG, PNG, GIF, TIFF, WebP, BMP and MP4 from their file signatures; unknown suffixless formats are rejected.

The optional `DEEPAAS_ACCEPT` variable requests a particular model response MIME type. In the YOLOv8 FDL it is set to `image/png`, so successful predictions produce an annotated PNG rather than the model's default JSON detections. `DEEPAAS_MIN_VERSION` is another optional setting and should only be set when a service requires a minimum DEEPaaS CLI version.

For synchronous calls, OSCAR returns the single prediction artifact; diagnostic output is kept separate from the result. For bucket-triggered calls, successful predictions produce `<input-stem>.<format>` and `<input-stem>.log` in the configured output path. A log by itself does not prove that prediction succeeded. The wrapper supports JSON requests and `{"help":""}` as well as raw-file inputs.

## Prepare a JSON request

Run the payload builder from the repository root. It embeds the image bytes in `oscar-files`; it does not require a cluster and does not guess model-specific arguments.

For example, generate a YOLO request from a PNG image:

```sh
python3 tools/ai4eosc_payload.py \
  --file files=PATH/TO/image.png \
  > src/yolo/input.json
```

The resulting JSON has this shape (the actual `data` field contains the image's base64 bytes):

```json
{"oscar-files":[{"key":"files","file_format":"png","data":"<base64 bytes>"}]}
```

`--file MODEL_ARGUMENT=PATH` can be repeated for models that accept multiple files; the filename extension becomes `file_format`. Paths containing `=` are supported. Additional model options can be supplied as a JSON object with `--params`:

```sh
printf '%s\n' '{"demo_str":"hi","demo_int":-3,"demo_bool":false,"demo_list_of_floats":"[1.2, -1.8]"}' > params.json
python3 tools/ai4eosc_payload.py \
  --params params.json \
  --file demo_image=./sample-image.png \
  --file demo_audio=./sample-audio.wav \
  > request.json
```

Parameter values must be strings, numbers or booleans. Some DEEPaaS options expect a string containing JSON rather than a JSON array, as illustrated by `demo_list_of_floats`. Do not provide `oscar-files` in `--params`; the builder creates it. A request without files can be built using `--params` alone. Keep payloads private if they contain sensitive data.

To ask a deployed model for its argument help, create a help request and invoke it. This starts a service invocation:

```sh
printf '%s\n' '{"help":""}' > help-params.json
python3 tools/ai4eosc_payload.py --params help-params.json > help.json
oscar-cli service run SERVICE_NAME \
  --file-input help.json \
  --cluster CLUSTER
```

## Deploy the YOLOv8 example

The example definition is `src/yolo/fdl.yml`. It deploys service `ai4eosc-yolov8` using the YOLOv8 image, requests 2 CPU and 4 GiB of memory, and configures the input and output paths in the `ai4eosc-yolov8` bucket. Before deploying, configure the target cluster in `oscar-cli`, make sure it is ready, and ensure the user has sufficient quota and the cluster has capacity for the requested resources.

```sh
CLUSTER=localhost-oidc-grycap
SERVICE=ai4eosc-yolov8

oscar-cli cluster status --cluster "$CLUSTER"
oscar-cli apply src/yolo/fdl.yml --cluster "$CLUSTER"
oscar-cli service deployment status "$SERVICE" --cluster "$CLUSTER"
```

`oscar-cli apply` creates the service if it does not exist, or updates the existing service with the same name. Check `service deployment status` until the service is `ready` before invoking it. Run the commands from the repository root; the remaining examples use the `CLUSTER` and `SERVICE` variables set above.

## Invoke the YOLOv8 example

The service accepts either a supported image file directly or a prepared JSON request. The examples below show both options; the JSON-specific commands use `src/yolo/input.json`.


### Synchronous invocation

Pass the JSON file directly to `service run`. Do not base64-encode it yourself: `oscar-cli` encodes the complete file for the `/run/` request. For the YOLO FDL, `--decode-output` extracts the base64-encoded PNG result from the response into the output file:

```sh
oscar-cli service run "$SERVICE" \
  --file-input src/yolo/input.json \
  --output src/yolo/prediction.png \
  --decode-output \
  --cluster "$CLUSTER"
```

The expected result for this FDL is `src/yolo/prediction.png`. Other models may return JSON or a different media type; choose the output filename and decoding behavior to match the deployed wrapper and actual response.

### Asynchronous bucket-triggered invocation

Upload the prepared JSON—not the original image—to the configured input path. Use a distinct input stem for each run; the wrapper uses that stem to name the output objects. Uploading the object triggers the service:

```sh
INPUT_STEM=prediction-json-001

oscar-cli bucket put-file ai4eosc-yolov8 src/yolo/input.json \
  "inputs/${INPUT_STEM}.json" \
  --cluster "$CLUSTER"
```

Check the service logs for the matching job and list its output objects. Wait until that job is `Succeeded` and the corresponding PNG is present before treating the prediction as successful:

```sh
oscar-cli service logs list "$SERVICE" --cluster "$CLUSTER"
oscar-cli bucket get ai4eosc-yolov8 \
  --prefix "outputs/${INPUT_STEM}." \
  --cluster "$CLUSTER"
```

For this YOLO FDL, a successful prediction produces `outputs/<INPUT_STEM>.png` and `outputs/<INPUT_STEM>.log`. The log contains DEEPaaS messages and warnings; a `.log` without the `.png` is not a successful prediction. Download a specific output object with `service get-file`, using the configured provider and bucket-qualified path:

```sh
oscar-cli service get-file "$SERVICE" minio.default \
  "ai4eosc-yolov8/outputs/${INPUT_STEM}.png" \
  "src/yolo/${INPUT_STEM}.png" \
  --cluster "$CLUSTER"
```

Uploading to the input bucket is a bucket-triggered asynchronous invocation. It is distinct from `oscar-cli service job --file-input`, which invokes the asynchronous job API directly.


### Invoke directly with an image file (without JSON)

Preparing a JSON payload is optional. The wrapper also accepts a supported image file directly: pass the image path to `--file-input` for a synchronous request, or upload the image itself to the service's input bucket for a bucket-triggered asynchronous request. For synchronous requests, the wrapper detects supported formats from the image bytes; for bucket-triggered requests, keep the image filename extension. The examples below use a PNG; the wrapper also recognizes JPEG, GIF, TIFF, WebP, BMP and MP4.

Synchronous invocation:

```sh
IMAGE=PATH/TO/image.png

oscar-cli service run "$SERVICE" \
  --file-input "$IMAGE" \
  --output src/yolo/prediction.png \
  --decode-output \
  --cluster "$CLUSTER"
```

Asynchronous bucket-triggered invocation:

```sh
IMAGE=PATH/TO/image.png
INPUT_STEM=prediction-image-001

oscar-cli bucket put-file ai4eosc-yolov8 "$IMAGE" \
  "inputs/${INPUT_STEM}.png" \
  --cluster "$CLUSTER"
oscar-cli service logs list "$SERVICE" --cluster "$CLUSTER"
oscar-cli bucket get ai4eosc-yolov8 \
  --prefix "outputs/${INPUT_STEM}." \
  --cluster "$CLUSTER"
```

Use a new input stem for each run. Wait for the matching job to succeed and check that `outputs/<INPUT_STEM>.png` exists; a `.log` alone does not confirm successful inference. The JSON examples below are an alternative for requests that need model parameters or the AI4EOSC `oscar-files` payload format.

## Run offline tests

The tests mock `deepaas-cli`; they validate payload construction and wrapper behavior without invoking a deployed service:

```sh
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m unittest discover -s src/yolo -p 'test_*.py' -v
```

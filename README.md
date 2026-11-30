# AI4EOSC/DEEPaaS inference services on OSCAR

This repository provides a reusable wrapper for running AI4EOSC/DEEPaaS models as OSCAR services. It includes a model-independent script, a JSON payload builder for file-based model inputs, a YOLOv8 service example, and offline tests. The examples explain how to prepare a request and invoke the deployed service synchronously or through an asynchronous bucket trigger.

## Repository contents

- `src/script.sh` — generic wrapper that runs `deepaas-cli predict` and routes results to OSCAR.
- `examples/yolo/fdl.yml` — YOLOv8 example service definition; it references the shared script relative to its own directory.
- `examples/yolo/input.json` — readable YOLO request example with embedded JPEG bytes and `file_format: jpg`; replace the image data for your own requests.
- `tools/ai4eosc_payload.py` — dependency-free CLI for building AI4EOSC JSON requests.
- `tests/` — offline wrapper/builder tests and opt-in live model acceptance tests.

## How the wrapper handles inputs and results

The wrapper accepts either a raw staged file or a JSON object containing model options. For file inputs in JSON, `oscar-files` is an array of entries with `key`, `file_format` and base64-encoded `data`. The `key` identifies the model's file argument: YOLOv8 uses `files`, but other models may use a different argument or multiple file arguments. Check the model's help or schema rather than assuming its arguments.

For raw files, the wrapper uses the DEEPaaS `--files` option by default. Set the optional `DEEPAAS_INPUT_FILE_ARG` environment variable (without the leading `--`) for models that use another file argument. Bucket inputs retain their filename extension. OSCAR Supervisor stages synchronous `/run/` inputs as `event-file-<uuid>` without the original filename and supplies `STORAGE_OBJECT_KEY` for bucket events. The wrapper recognizes JPEG, PNG, GIF, TIFF, WebP, BMP, MP4 and RIFF/WAVE audio from their file signatures for synchronous requests; unknown suffixless formats are rejected. The API Gateway event format is not a separate invocation mode of this wrapper.

The optional `DEEPAAS_ACCEPT` variable requests a particular model response MIME type. In the YOLOv8 FDL it is set to `image/png`, so successful predictions produce an annotated PNG rather than the model's default JSON detections. `DEEPAAS_MIN_VERSION` is another optional setting and should only be set when a service requires a minimum DEEPaaS CLI version.

For synchronous calls, OSCAR returns the single prediction artifact; diagnostic output is kept separate from the result. For bucket-triggered calls, successful predictions produce `<input-stem>.<format>` and `<input-stem>.log` in the configured output path. A log by itself does not prove that prediction succeeded. The wrapper supports JSON requests and `{"help":""}` as well as raw-file inputs.

## Prepare a JSON request

Run the payload builder from the repository root. It embeds the image bytes in `oscar-files`; it does not require a cluster and does not guess model-specific arguments.

For example, generate a YOLO request from a PNG image:

```sh
python3 tools/ai4eosc_payload.py \
  --file files=PATH/TO/image.png \
  > request.json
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

The example definition is `examples/yolo/fdl.yml`. It deploys service `ai4eosc-yolov8` using the YOLOv8 image, requests 2 CPU and 4 GiB of memory, and configures the input and output paths in the `ai4eosc-yolov8` bucket. Before deploying, configure the target cluster in `oscar-cli`, make sure it is ready, and ensure the user has sufficient quota and the cluster has capacity for the requested resources.

```sh
CLUSTER=localhost-oidc-grycap
SERVICE=ai4eosc-yolov8

oscar-cli cluster status --cluster "$CLUSTER"
oscar-cli apply examples/yolo/fdl.yml --cluster "$CLUSTER"
oscar-cli service deployment status "$SERVICE" --cluster "$CLUSTER"
```

`oscar-cli apply` creates the service if it does not exist, or updates the existing service with the same name. Check `service deployment status` until the service is `ready` before invoking it. Run the commands from the repository root; the remaining examples use the `CLUSTER` and `SERVICE` variables set above.

## Invoke the YOLOv8 example

The service accepts either a supported image file directly or a prepared JSON request. The examples below show both options; the JSON-specific commands use `examples/yolo/input.json`.


### Synchronous invocation

Pass the JSON file directly to `service run`. Do not base64-encode it yourself: `oscar-cli` encodes the complete file for the `/run/` request. For the YOLO FDL, `--decode-output` extracts the base64-encoded PNG result from the response into the output file:

```sh
oscar-cli service run "$SERVICE" \
  --file-input examples/yolo/input.json \
  --output examples/yolo/prediction.png \
  --decode-output \
  --cluster "$CLUSTER"
```

The expected result for this FDL is `examples/yolo/prediction.png`. Other models may return JSON or a different media type; choose the output filename and decoding behavior to match the deployed wrapper and actual response.

### Asynchronous bucket-triggered invocation

Upload the prepared JSON—not the original image—to the configured input path. Use a distinct input stem for each run; the wrapper uses that stem to name the output objects. Uploading the object triggers the service:

```sh
INPUT_STEM=prediction-json-001

oscar-cli bucket put-file ai4eosc-yolov8 examples/yolo/input.json \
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
  "examples/yolo/${INPUT_STEM}.png" \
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
  --output examples/yolo/prediction.png \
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
make test-unit
```

In contrast, **`make test`** runs live tests that change cluster state. Run `make` to list the available targets.

## Live model acceptance tests (opt-in)

`tests/models.json` lists Plants Classification, YOLOv8, OBSEA Fish Detection, AI4OS Demo App and Birds Audio Classification. Each entry has a `files` list (argument, local fixture path, source URL and SHA-256), resources and `test_cases` describing input mode, requested MIME type, output format and validation rules. The first three models use images from OSCAR Hub crates. The upstream YOLO fixture is named `input.png` but contains JPEG bytes, so it is stored as `tests/images/yolo.jpg` here. The demo app fixtures (`sample-image.png`, `sample-audio.wav`, `sample-video.mp4`) are copied from its upstream `data/` directory; their URLs are pinned to a source commit and the upstream MIT license is included at `tests/images/LICENSE.ai4os-demo-app`. The bird recording `birds2.wav` comes from the underlying audio-classification model's `data/samples/` directory (pinned source URL and SHA-256 in the manifest). Its [upstream attribution](https://github.com/ai4os-hub/ai4os-audio-classification-tf/blob/ed377fbfb537ed157a6744af7fd0c760d973cb03/data/README.md) credits [jmiddlesworth's Freesound recording](https://freesound.org/people/jmiddlesworth/sounds/364663/) under CC0; upstream converted its samples to 16-bit where necessary. The `examples/yolo/` FDL and JSON payload remain a separate, human-readable example.

Plants Classification has no requested MIME override: its predictions are JSON with `status: "OK"`, `labels` and `probabilities`. YOLOv8 requests `image/png` and is checked as a PNG. OBSEA Fish Detection requests `image/png` for direct image inputs and `application/json` for wrapped JSON inputs; its PNG image result and JSON detection array are validated separately. The shared OSCAR service script remains unchanged; these contracts are consumed by the test runner.

AI4OS Demo App requires **all three** media arguments (`demo_image`, `demo_audio`, `demo_video`) for prediction. A raw file cannot supply them together, so this model has only a JSON test case: one synchronous call and one bucket-triggered asynchronous call. Both must return JSON with nonempty, parallel labels/probabilities and base64 echoes matching the SHA-256 of each original file. The three image models retain their four raw-image/JSON checks. The demo image is `ai4oshub/ai4os-demo-app:latest`; its behavior may change with that tag, so a live run is required to confirm the current image implements the upstream contract.

Birds Audio Classification is built on the upstream TensorFlow audio-classification model. It accepts a WAV recording through the `files` argument and returns JSON with `status: "OK"` and nonempty, parallel `labels`/`probabilities` arrays. The raw `audio` case passes the WAV directly for one synchronous and one bucket-triggered invocation; the `json` case passes an `oscar-files` payload for the same two routes. The shared wrapper identifies RIFF/WAVE bytes when OSCAR stages a synchronous raw input without its `.wav` extension, while bucket inputs retain the extension. For a deployed birds service, the direct-file commands are:

```sh
CLUSTER=localhost-oidc-grycap
SERVICE=YOUR_DEPLOYED_BIRDS_SERVICE_NAME
mkdir -p tests/results
oscar-cli service run "$SERVICE" --file-input tests/images/birds2.wav \
  --output tests/results/birds-prediction.json --decode-output --cluster "$CLUSTER"
oscar-cli bucket put-file "$SERVICE" tests/images/birds2.wav \
  inputs/birds-001.wav --cluster "$CLUSTER"
```

The upload triggers an asynchronous job; check its successful job status and `outputs/birds-001.json`, not just the presence of a log. The 2 CPU / 4 GiB test allocation and floating image tag are not a guarantee of live readiness; verify available quota and the actual image behavior when running acceptance.

The runner builds and uses the sibling `../oscar-cli` development checkout automatically when present (Go required); otherwise it requires a sufficiently recent `oscar-cli` on `PATH` and checks its capabilities before touching the cluster. A single-model command creates a **new private service and bucket**, runs synchronous predictions, uploads each configured input (raw image/audio and/or freshly built JSON) to trigger asynchronous jobs, and retains the service, jobs, objects and local artifacts for inspection. Budget for image pulls and CPU/memory quota; do not run it from ordinary offline CI:

```sh
python3 tools/test_models.py --model plants-classification \
  --cluster localhost-oidc-grycap
```

For **all models** in `tests/models.json`, run `make test`; to select the birds classifier or a cluster, use `make test MODEL=birds-audio-classification CLUSTER=localhost-oidc-grycap`. The all-model run deletes each newly created service after its tests, waits until it disappears from the service list, and allows 10 seconds for its pods to release memory before starting the next model. It stops on a deployment or cleanup error so that any remaining resources can be inspected. Use `make test KEEP_SERVICES=1` to retain every service instead. Single-model tests and `RESUME` always retain the service. To repeat the invocations against an existing test-owned service without another deployment, use `make test MODEL=birds-audio-classification RESUME=<service-name>`. Previously retained services are never cleaned up automatically; inspect them separately before removing them. Service deletion may also affect associated bucket data, so download any outputs you need first; local results under `tests/results/` remain available.

The runner prints the configured case results (`image-sync`, `image-async`, `json-sync`, `json-async` for image models; `audio-sync`, `audio-async`, `json-sync`, `json-async` for birds; `json-sync` and `json-async` for the demo) and stores private FDL, payload and predictions in ignored `tests/results/<service>/`. A zero exit code requires every configured prediction to satisfy its model's contract: Plants and Birds must return `status: OK` and nonempty labels/probabilities, YOLO must return a complete PNG with image data, OBSEA Fish Detection must return a valid PNG for raw inputs and a nonempty JSON detection array for wrapped inputs, and the demo must echo all three original files. PNG validation checks the file structure, not whether the annotations are visually correct. Deployment readiness or a `.log` alone is insufficient. If an invocation fails after deployment, a retained service can be reused with `--resume <service-name> --model <model-id>`; the all-model run deletes services after completed invocations unless `--keep-services` is passed. CLI failures show a short redacted error rather than credentials or raw responses. Pass `--ready-timeout` and `--job-timeout` (seconds) to allow for cold starts. Clean up retained test-owned services and storage objects only after reviewing them, using the relevant OSCAR cluster profile and an explicit deletion decision.

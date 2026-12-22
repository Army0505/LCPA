# Corrected DroneVehicle independent test protocol

Protocol fixed before test evaluation (21 December 2026). The archive keeps the scripts, split lists, frozen weight hashes and per-run results for the corrected DroneVehicle experiment.

## Protocol

- **Splits:** 4,000 training pairs, 1,469 official validation pairs for checkpoint selection, and 8,980 official test pairs evaluated once after freezing all 27 detector checkpoints (9 inputs × 3 seeds). Corrected annotations use the infrared-side labels: polygons are converted to horizontal bounding boxes, bndbox annotations are retained, spelling variants of `freight car` are normalized, a 100-pixel border is removed, and boxes smaller than 3 pixels on either side are removed. The splits contain 73,066, 24,490 and 159,612 boxes, respectively; `splits/{train,val,test}_ids.txt` list the image stems and `splits.json` records the counts and digests.
- **Inputs:** Infrared only, RGB only, normalized sum, unit-gain fixed thresholds (UF), unit-gain learned thresholds (UL), learned-gain fixed thresholds (LF), full LCPA, PIAFusion and FreeFusion. The three learnable variants use their M3FD checkpoints (`ckpts/lcpa_clean.pth`, `ckpts/abl_2x2_UL.pth`, `ckpts/abl_2x2_LF.pth`, all fusion seed 1234); fusion weights are not fine-tuned on DroneVehicle. Detectors are trained on the corresponding fused DroneVehicle training images.
- **Detectors:** YOLOv5su (`yolov5su.pt`), Ultralytics 8.4.60, 50 epochs, imgsz 640, batch 16, SGD with lr0 = lrf = 0.01, warmup 3 epochs, training workers 8, seeds 0/1/2. Checkpoints are selected on the 1,469 validation pairs with the framework validation fitness and frozen before test evaluation. Test inference uses FP32 without TTA; metrics are five-class horizontal-box mAP@0.5 and mAP@0.5:0.95.
- **Evaluation:** The test split is used only once per frozen checkpoint. No test-based selection or tuning was performed. `frozen.json` records the SHA-256 of all 27 `best.pt` weights; `test/*.json` contain per-run test scores and per-class AP; `summary.csv`, `contrasts.csv`, `class_results.csv` and `paired_deltas.csv` contain the aggregated results.

## Result files

- `summary.csv`: per-method seed scores, mean and sample standard deviation (percent).
- `contrasts.csv`: paired differences of LCPA minus each control.
- `class_results.csv`, `paired_deltas.csv`: per-class AP and paired deltas (percent).
- `test/*.json`: per-run test scores, class AP and weight SHA-256.
- `detector_settings.csv`: settings and `args.yaml` SHA-256 for all 27 runs.
- `weight_sha256.json`: fusion checkpoint, baseline-weight and YOLOv5su SHA-256 values.
- `audit.txt`: retrospective file/log audit summary.

## Running the protocol

The scripts use environment variables instead of machine-specific paths. From the reproducibility archive root:

```bash
export DRONEVEHICLE_ROOT=/path/to/DroneVehicle   # contains test.zip, dv/{train,val}, extracted/{train,val}
export YOLOV5_WEIGHTS=/path/to/yolov5su.pt
export PIAFUSION_DIR=/path/to/PIAFusion_pytorch
export FREEFUSION_DIR=/path/to/FreeFusion
export LCPA_DV_OUT=/tmp/lcpa_dv_run/corrected
export LCPA_DV_TMP=/tmp/lcpa_dv_run
python dv_test/run_dv.py prepare
python dv_test/run_dv.py train
python dv_test/run_dv.py test
python dv_test/run_dv.py summary
```

`prepare.py` only unpacks and crops the official test archive (640x512 RGB/IR images) and keeps the original XML annotations under `$LCPA_DV_TMP/test`; it writes its manifest (`test/prepare_index.tsv`, `test/prepare_summary.json`) to the working directory and generates no labels. `run_dv.py prepare` is the single label-conversion entry: its `convert` routine converts the XML annotations of train, val and test with the same rules described above, skips `<point>` markers, boxes smaller than 3 pixels on either side and duplicate boxes, and checks the per-split totals of 73,066 (train), 24,490 (val) and 159,612 (test) written boxes. The skip counts per split are recorded in `splits.json`. `run_dv.py` contains the training, freezing, test-evaluation and summary entry points; it is resume-safe for completed runs. Its `summary` mode reads `<LCPA_DV_OUT>/test` of a completed local run, not the archived results in this directory.

To re-aggregate the archived results without running anything, use the offline summary entry point. It copies `dv_test/test/*.json` into a temporary working directory, never modifies the archived files, and writes `summary.csv` and `contrasts.csv` there (or to `--out-dir`):

```bash
python dv_test/offline_summary.py --out-dir /tmp/lcpa_dv_offline_summary
```

Old DroneVehicle validation-only detector records from the earlier polygon-only label conversion are archived separately under `../legacy_dv_validation/`; those numbers are superseded by the corrected test results here and must not be merged with them.

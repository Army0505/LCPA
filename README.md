# LCPA: Spatial Gain Modulation and Learned Range Allocation for Multisensor Image Fusion in Remote Sensing

Reproducibility material for the manuscript (22 December 2026).

## LCPA architecture

LCPA stands for Learned Complementarity-Preserving Allocator. Figure 2 and Section 3.2 describe the two stages in the forward pass.

- **Spatial Gain Modulation (SGM)**, Eq. (4). The trunk and head predict two gain maps and one bias map. They produce the full-resolution sum G. The tables use "LCPA w/o SGM" for the archived detector label "LCPA w/o spatial modulation". The --ablate_gains flag sets both gains to one and the bias to zero.
- **Learned Range Allocation (LRA)**, Eqs. (5) and (6). Two learned scalar thresholds bound the sum. Per-image min-max normalization produces the output luminance. The fixed-threshold control replaces the learned bounds while retaining normalization.

## Contents

- `ckpts/`: fusion checkpoints used in the experiments.
- `scripts/`: training, fusion, evaluation, bootstrap and benchmark scripts.
- `det/`: detector construction, training and evaluation utilities.
- `splits/`: scene, tile and stem lists for all splits used in the paper.
- `metrics/`: per-run evaluation outputs, detection records and summary statistics.
- `next_round/`: checkpoints, per-image metrics and configurations for the internal-validation comparisons.
- `dv_test/`: corrected DroneVehicle split lists, label-conversion scripts, frozen weight hashes and independent test results.
- `legacy_dv_validation/`: old DroneVehicle validation-only detector records (superseded; see its README).
- `sgm_diagnostic/`: summary attachment for the exploratory spatial-gain modulation diagnostic (aggregate CSVs and report; definitions and evidence scope in its README).
- `Supplementary_timing.md`: lists all per-run means, ranges and output conventions for the unified Table 11 benchmark.
- `test_metric/` and `fmi.py`: metric implementations used by `scripts/eval_six_metrics.py`.

Environment details are in `ENVIRONMENT.md` and `requirements.txt`. Detector weights and raw datasets are not included.

## Datasets

The raw datasets are not redistributed in this repository. Download them from the official provider links below (Baidu Netdisk links as published by the dataset authors; Potsdam has no Baidu mirror and is obtained from the ISPRS website) and follow their licenses and terms of use:

| Dataset | Source | Download |
|---|---|---|
| M3FD | TarDAL repository (Liu et al., CVPR 2022) | Baidu Netdisk: https://pan.baidu.com/s/1GoJrrl_mn2HNQVDSUdPCrw?pwd=M3FD (password: M3FD) |
| WHU-OPT-SAR | WHU-OPT-SAR-dataset (Li et al., MCANet, 2022) | Baidu Netdisk: https://pan.baidu.com/s/1sIGsD3lBEogSCqzbDOaclA (password: i51o) |
| Potsdam | ISPRS 2D Semantic Labeling Contest | Official page: https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx |
| DroneVehicle | VisDrone DroneVehicle (Sun et al., 2022) | Baidu Netdisk: train https://pan.baidu.com/s/1ptZCJ1mKYqFnMnsgqEyoGg (code: ngar); validation https://pan.baidu.com/s/1e6e9mESZecpME4IEdU8t3Q (code: jnj6); test https://pan.baidu.com/s/1JlXO4jEUQgkR1Vco1hfKhg (code: tqwc) |

After downloading, arrange the files as described in the next section. The split manifests in `splits/` and the preprocessing scripts in `scripts/` and `dv_test/` reproduce the exact evaluation splits used in the paper.

## Data layout and environment

The archive root is the directory containing this README. Dataset files are not bundled; by default scripts use paths relative to the archive root (`$LCPA_ROOT`) or an override root `LCPA_DATA_ROOT`:

- M3FD training pairs: `$LCPA_DATA_ROOT/train/M3FD/ir/target` and `$LCPA_DATA_ROOT/train/M3FD/rgb/target`; test pairs: `$LCPA_DATA_ROOT/test/M3FD/ir` and `$LCPA_DATA_ROOT/test/M3FD/rgb` (842 pairs).
- WHU-OPT-SAR test patches: `$LCPA_DATA_ROOT/test/whu/ir` and `$LCPA_DATA_ROOT/test/whu/rgb` (3,456); cropped training patches: `${WHU_CROP_DIR:-/tmp/whu_crop_clean}/{ir,vis}` (11,968).
- Potsdam crops: `${POTSDAM_CROP_DIR:-/tmp/potsdam_crop}/{train,test}/{ir,vis}`.

Optional environment variables: `LCPA_ROOT` (archive root), `LCPA_DATA_ROOT`, `PYTHON`, `CUDA_VISIBLE_DEVICES`, `LCPA_CKPT`, `LCPA_RUNS` (comma-separated detector run roots), `LCPA_DET_PROJECT`, `YOLOV5_WEIGHTS`, `M3FD_GT_LABELS`. The external baseline adapters in `scripts/adapters/` require the corresponding third-party source trees and weights through `PIAFUSION_DIR`, `FREEFUSION_DIR` (and optionally `FREEFUSION_WEIGHTS`), `CDDFUSE_DIR`, `YDTR_DIR`, `UPFUSION_DIR` (and `UPFUSION_WEIGHTS`) and `PCDFUSION_DIR`.

A runnable fusion example from the archive root using a bundled checkpoint is:

```bash
export LCPA_DATA_ROOT=/path/to/dataset
python scripts/rgcpf.py --mode fuse \
  --ckpt ckpts/lcpa_clean.pth \
  --ir_dir "$LCPA_DATA_ROOT/test/M3FD/ir" \
  --vis_dir "$LCPA_DATA_ROOT/test/M3FD/rgb" \
  --out /tmp/lcpa_fused
python scripts/eval_six_metrics.py --fused /tmp/lcpa_fused \
  --dataset "$LCPA_DATA_ROOT/test/M3FD" --normalize
```

## Splits

- M3FD: duplicates `00000` and `00016` are excluded from training (3,358 clean training pairs); the test split has 842 pairs. `m3fd_internal_{train,val}.txt` (every fifth stem) and `m3fd_grouped_{train,val}.txt` (91 connected-component groups linking consecutive stems that differ by at most two and pairs with thumbnail correlation >= 0.90; 2,686/672) are provided. `groups.txt` maps grouped validation stems to group indices.
- WHU-OPT-SAR: `scenes_train.txt` and `scenes_test.txt` list the 64 training and 16 held-out test scenes. Training patches: `/tmp/whu_crop_clean/{ir,vis}` (11,968); test patches: `dataset/test/whu/{ir,rgb}` (3,456).
- Potsdam: 30 training / 7 test tile identifiers are listed in the manuscript appendix.
- DroneVehicle: `dv_train_reference_only.txt` and `dv_val_reference_only.txt` list the reference image stems; `dv_corrected_{train,val,test}_ids.txt` list the corrected 4,000/1,469/8,980 splits used by `dv_test/`.

## Checkpoints (`ckpts/`)

| File | Meaning |
|---|---|
| `lcpa_clean.pth` | LCPA seed 1234 on the M3FD clean training split; representative head and zero-shot head for WHU/Potsdam/DroneVehicle |
| `lcpa_clean_seed0/1/2.pth` | Three independently trained M3FD fusion heads (Table 1 mean) |
| `lcpa_whu_clean.pth` | WHU in-domain head trained on the 64 training scenes |
| `lcpa_potsdam.pth` | Potsdam in-domain head |
| `abl_scdonly_clean.pth`, `abl_noscd_clean.pth` | Loss-component ablations |
| `abl_2x2_UL.pth`, `abl_2x2_LF.pth` | 2x2 ablation: unit gains + learned thresholds; learned gains + fixed thresholds |

The unit-gain fixed-threshold operator is obtained from any checkpoint with `--ablate_gains --fix_lo 0.35 --fix_hi 1.40`. All checkpoints in this archive use the three-channel, 10,949-parameter single-branch forward pass, and checkpoint loading rejects legacy knee-parameter or four-channel states instead of slicing them. On 20 December 2026, `lcpa_clean.pth`, `lcpa_clean_seed0/1/2.pth`, `lcpa_potsdam.pth`, `abl_scdonly_clean.pth` and `abl_noscd_clean.pth` were retrained with the current implementation and all fused-image and detection metrics were regenerated; `retrain_provenance_20261220.json` records the replaced files and hashes. The remaining checkpoints (`lcpa_whu_clean.pth`, `abl_2x2_UL.pth`, `abl_2x2_LF.pth` and `lcpa_ms_seed*.pth`) were unchanged, and retraining reproduced the WHU in-domain outputs pixel for pixel.

## External baseline weights

External baselines use the weights or outputs released by their authors. They were not fine-tuned on DroneVehicle or on WHU-OPT-SAR/Potsdam; only the in-domain LCPA heads were trained on those training partitions. The original pretraining data of the external weights were not independently verified in this study; file names are given as found in the third-party repositories.

| Method | Weight / output used | Source and version | Pretraining data (known?) | SHA-256 |
|---|---|---|---|---|
| PIAFusion | `pretrained/fusion_model_epoch_29.pth` | official PIAFusion repository | as released; filename epoch 29; not verified here | `bd164e9d3fad604fb7a597e43a8e8f453f3d357938a77169fd56ab5eef664f11` |
| FreeFusion | `checkpoints/whu/model_whu.pth` | official FreeFusion repository | as released; filename suggests WHU; not verified here | `7154b80d8c329928a50608dbfa0e50b1b1dc825e87af5744fef9c0bd68a10f36` |
| CDDFuse | `models/CDDFuse_IVF.pth` | official CDDFuse repository | as released; not verified here | not recorded |
| YDTR | `models/model_10.pth` | official YDTR repository | as released; not verified here | not recorded |
| UP-Fusion | `up_weights.pth` | `UPFUSION_DIR` / `UPFUSION_WEIGHTS` of the UP-Fusion code release | as released; not verified here | not recorded |
| PCDFusion | `weights/best.pth` and `weights/train_config.yaml` | `PCDFUSION_DIR` of the PCDFusion code release | as released; not verified here | not recorded |
| U2Fusion, PIAFusion, YDTR, CDDFuse, Text-IF (M3FD) | released M3FD test outputs | released by the respective authors for the 2020--2024 baselines | n/a (outputs, no training here) | not recorded |
| YOLOv5su detector | `yolov5su.pt` | Ultralytics 8.4.60 | as released by Ultralytics | `054272ddbbb3035cea7ff6b97e5becea63d2cc57a4f06a2a8133f4d1a56e74ed` |

The hashes of the PIAFusion and FreeFusion files used in the DroneVehicle run are also recorded in `dv_test/weight_sha256.json`. `U2Fusion` was evaluated for image fusion only; its reference implementation requires a separate TensorFlow 1 environment.

### Manuscript names and archived record labels

The manuscript renamed two controls after the archived records were written. Archived CSV columns, run names and weight hashes are unchanged; map them as follows.

| Manuscript name | Archived label / run name |
|---|---|
| Normalized sum (normalized addition) | `Convex sum`; run prefix `sumnorm_clean_s*`; script `scripts/fuse_convex_sum.py` |
| 2nd--98th percentiles | `Two-end clip`; run prefix `p98both*` |
| Upper 98th-percentile clipping | `Top-only knee`; run prefix `p98` |
| Fixed two-threshold | `Fixed two-threshold`; M3FD run prefix `abl2x2_UF_w8_s*`; DroneVehicle `UF` |
| LCPA w/o SGM | `LCPA w/o spatial modulation`; run prefix `abl_nogain_sb_s*` |
| LCPA (unit gains, learned thresholds) | `UL`; checkpoint `abl_2x2_UL.pth` |
| LCPA (learned gains, fixed thresholds) | `LF`; checkpoint `abl_2x2_LF.pth` |

## Key commands

```bash
# Fusion-head training
python scripts/rgcpf.py --mode train --out /tmp/lcpa_clean --seed 1234 --epochs 20 --batch 8 --crop 384 --exclude 00000,00016
python scripts/rgcpf.py --mode train --out /tmp/lcpa_whu_clean --epochs 20 --batch 8 --crop 320 --ir_dir /tmp/whu_crop_clean/ir --vis_dir /tmp/whu_crop_clean/vis
python scripts/rgcpf.py --mode train --out /tmp/lcpa_potsdam --epochs 20 --batch 8 --crop 320 --ir_dir /tmp/potsdam_crop/train/ir --vis_dir /tmp/potsdam_crop/train/vis
bash scripts/run_2x2_ablation.sh

# Fusion and evaluation
python scripts/rgcpf.py --mode fuse --ckpt /tmp/lcpa_clean/rgcpf.pth --split test --out /tmp/det/fused/test/lcpa_clean
python scripts/eval_six_metrics.py --fused /tmp/det/fused/test/lcpa_clean --dataset dataset/test/M3FD --normalize

# Grouped internal validation
python scripts/rgcpf.py --mode train --stems_file splits/m3fd_grouped_train.txt --out runs/global
python scripts/rgcpf.py --mode fuse --split train --ckpt next_round/ckpts/global.pth --stems_file splits/m3fd_grouped_val.txt --out runs/fused
python scripts/eval_grouped.py --fused runs/fused --csv runs/global_metrics.csv

# Additive controls (convex sum, upper-98th-percentile clipping, fixed thresholds)
python scripts/fuse_convex_sum.py --ir_dir dataset/test/M3FD/ir --vis_dir dataset/test/M3FD/rgb --out /tmp/det/fused/test/sumnorm_clean
python scripts/fuse_sum_variants.py --rule p98 --split test --out /tmp/det/fused/test/p98
python scripts/select_fixed_thresholds.py --n 120 --seed 0 --exclude 00000,00016
python scripts/eval_six_metrics.py --fused /tmp/det/fused/test/sumnorm_clean --dataset dataset/test/M3FD --normalize

# Convex-blend sweep and grouped bootstrap
python scripts/motivation_sweep.py --dataset dataset/test/M3FD --out results/lcpa_repro/metrics/sweep_m3fd.json
python scripts/grouped_bootstrap.py --dataset dataset/test/whu --fused /tmp/det/fused/test/lcpa_whu_clean --fused2 rs_downstream/fused/WHU/test/FreeFusion --group scene --n-boot 5000

# Latency (unified protocol for Table 11; write new records to a separate working directory
# so the archived metrics/bench_unified_*.json files are not overwritten)
for m in lcpa fixed pia ff cdd ydtr up pcd; do
  python scripts/bench_unified.py --method "$m" --out "/tmp/bench_unified_out/bench_unified_${m}.json"
done

# Legacy timing only. Excluded from Table 11.
python scripts/bench_lcpa.py --ckpt ckpts/lcpa_clean.pth
python scripts/bench_normalized_forward.py --out metrics/bench_normalized_forward.json
python scripts/bench_baselines.py --method pia   # also ff, cdd, ydtr
bash scripts/bench_adapters.sh
python scripts/bench_up_pcd_fwd.py   # UP-Fusion / PCDFusion forward
python scripts/bench_up_pcd_e2e.py   # UP-Fusion / PCDFusion end-to-end
python scripts/bench_fixed.py        # fixed two-threshold operator (forward and end-to-end)

# Paired spatial-mean control (frozen checkpoint and thresholds)
python scripts/rgcpf.py --mode fuse --ckpt ckpts/lcpa_clean.pth --split test --out /tmp/det/fused/test/lcpa_spatial_orig
python scripts/rgcpf.py --mode fuse --ckpt ckpts/lcpa_clean.pth --split test --spatial_mean --out /tmp/det/fused/test/lcpa_spatial_mean
python scripts/eval_pair_full.py --fused /tmp/det/fused/test/lcpa_spatial_orig --dataset dataset/test/M3FD --csv metrics/spatial_orig.csv
python scripts/eval_pair_full.py --fused /tmp/det/fused/test/lcpa_spatial_mean --dataset dataset/test/M3FD --csv metrics/spatial_mean.csv
python scripts/analyze_paired_diff.py --base metrics/spatial_orig.csv --variant metrics/spatial_mean.csv --out metrics/spatial_mean_paired.json
```

### Fixed-threshold selection protocol

`scripts/select_fixed_thresholds.py` draws 120 pairs without replacement from the clean M3FD training split (duplicates `00000` and `00016` excluded, `--seed 0`), sweeps the lower bound from 0.25 to 0.55 in steps of 0.05 and the upper bound from 1.00 to 1.60 in steps of 0.10 (49 combinations), and selects the pair maximizing mean 8-bit SCD. This rule is designed on training data only; the 842 test pairs are never used for selection. SCD is an explicit object of study, so independent fidelity metrics and downstream detection are reported alongside it.

`scripts/fuse_sum_variants.py --rule p98` hard-clips the normalized sum between the image minimum and its 98th percentile before per-image min-max normalization; this is the "Upper 98th-percentile clipping" control in the manuscript.

### Runtime benchmarks

All methods in Table 11 of the manuscript were timed with one protocol (`scripts/bench_unified.py`, one invocation per method with `--method lcpa|fixed|pia|ff|cdd|ydtr|up|pcd`): one RTX A6000, FP32, batch size 1, 1024 x 768 input pair, five runs each comprising 50 warm-up and 200 timed iterations. Forward times use CUDA events on synthetic GPU inputs and cover the fused output of each network (normalized luminance for LCPA and fixed two-threshold, the fused image otherwise). End-to-end times read one fixed 1024 x 768 M3FD test pair (stem 00008) from disk, preprocess, fuse, reconstruct the output image and write a PNG per iteration, with `torch.cuda.synchronize()` inside every timed iteration. The medians are 0.714 ms forward for LCPA and 0.140 ms for fixed two-threshold; end-to-end medians are 80.0 ms and 87.3 ms. Per-run means, ranges and protocol notes are in `Supplementary_timing.md`; raw records are in `metrics/bench_unified_<method>.json`. The end-to-end measurements include host processing, transfers, synchronization and PNG encoding. We did not time these components separately. The same M3FD pair was reused throughout, and each method retained its native output format. The ranges of the five run means overlap for LCPA and fixed clipping. UP-Fusion reused a precomputed text embedding in both timing loops. Older single-purpose scripts (`bench_normalized_forward.py`, `bench_lcpa.py`, `bench_fixed.py`, `bench_baselines.py`, `bench_up_pcd_fwd.py`, `bench_up_pcd_e2e.py`, `bench_adapters.sh`; archived outputs `metrics/bench_normalized_forward.json`, `metrics/bench_up_pcd_fwd.json`, `metrics/bench_up_pcd_e2e.json`, `metrics/bench_fixed_e2e.json`) used different warm-up schedules and are retained for provenance only; the manuscript table uses the unified records.

Optional modeling flags in `scripts/rgcpf.py` are disabled by default: `--local_thresh` (spatial threshold maps), `--w_opp`/`--opp_floor` (opposite-polarity edge penalty), and `--hf_mode mag|learn` (high-frequency selection). The `--spatial_mean` flag replaces the predicted gain and bias maps of a retained checkpoint with their per-image spatial means without retraining; it is used for the paired spatial-variation control. The paired frozen-threshold comparison is run from `next_round/frozen_pair/experiment.py`.

## Detection

On M3FD, each detector is initialized from `yolov5su.pt` (Ultralytics 8.4.60) and fine-tuned for 50 epochs on the fused training images. Fixed-epoch epoch-50 `last.pt` is the primary protocol; validation-selected `best.pt` is reported in Appendix Table A1. M3FD scores and statistics are in `metrics/detection_per_seed.csv`, `metrics/detection_eval_{last,best}.jsonl` and `metrics/detection_stats_{last,best}.{json,txt}`; run settings are in `metrics/detector_settings.csv`. `metrics/Table_A1_audit.csv` audits all 16 M3FD rows and all entries agree. On 20 December 2026 the single-branch fusion models were retrained and the affected M3FD detector runs were regenerated (`lcpa_clean_sb_s0`-`s2`, `abl_scdonly_clean_sb_s0`-`s2`, `abl_nogain_sb_s0`-`s2`, and the two-worker sensitivity run `lcpa_clean_sb_w2_s0`); the records in `metrics/` are M3FD-only after archiving the old DroneVehicle validation records.

`det/eval_suite.py` re-evaluates the archived M3FD detector runs for Appendix Table A1. Its default job list contains only M3FD runs; DroneVehicle test results are produced only by `dv_test/run_dv.py`, and the legacy DroneVehicle validation-only records in `legacy_dv_validation/` must not be merged into its outputs. The script requires the local detector run directories (each with `args.yaml` and `weights/`) and the YOLOv5su weights, which are not included in this archive; it cannot be rerun from the archive alone.

For DroneVehicle, the manuscript uses the corrected horizontal-box protocol documented in `dv_test/README.md`: 4,000 training pairs (73,066 boxes), 1,469 validation pairs (24,490 boxes) for checkpoint selection, and 8,980 official test pairs (159,612 boxes) evaluated once with 27 frozen detector checkpoints (9 inputs × 3 seeds). `dv_test/` contains the label-conversion scripts, split lists, trainer/tester entry point, environment notes, frozen weight hashes, per-run test JSONs, summary/contrast/class tables and an offline summary entry point (`dv_test/offline_summary.py`) that re-aggregates a temporary copy of the archived JSONs without modifying them. The earlier DroneVehicle validation-only detector records used a polygon-only label conversion and are archived separately under `legacy_dv_validation/`; they are superseded and must not be mixed with the corrected test results. DroneVehicle fusion-quality metrics in `metrics/eval_dv_lcpa_clean.log` and `metrics/eval_fixed_dv.log` still refer to the 1,469-pair validation split and remain valid for the quality tables.

## Metrics files

- `eval_clean_seed{0,1,2}.log`: M3FD LCPA three-seed fusion metrics.
- `eval_m3fd_LCPA.log`, `eval_m3fd_LCPA_nonorm.log`: M3FD seed-1234 metrics with and without the evaluator's per-image intensity stretch.
- `eval_m3fd_noscd.log`, `eval_m3fd_scdonly.log`, `eval_m3fd_nogain.log`: M3FD loss and no-gain ablations.
- `eval_whu_LCPA_clean.log`, `eval_zeroshot_whu.log`, `eval_pots_LCPA.log`, `eval_zeroshot_pots.log`, `eval_dv_lcpa_clean.log`, `eval_fixed_dv.log`: WHU/Potsdam and DroneVehicle validation fusion-quality rows.
- `eval_2x2_{UL,LF,UF}.log`: 2x2 ablation.
- `sweep_m3fd.json`, `sweep_pots.json`: convex-blend sweeps.
- `boot_*.log`, `decomp_*.log`: grouped bootstrap results.
- `clip_stats.log`, `clip_counts.csv`: clipped pixel fractions and active-bound counts.
- `win_counts_*.log`: per-scene/per-tile SCD win/loss counts against fixed clipping.
- `detection_eval_{last,best}.jsonl`, `detection_per_seed.csv`, `detector_settings.csv`, `detection_stats_{last,best}.{json,txt}`: M3FD detection records, run settings and summary statistics.
- `Table_A1_audit.csv`: row-by-row audit of the 16 M3FD rows of Appendix Table A1 (all OK).
- `abl_nogain_detection.json`: per-seed and mean detection scores for the inference-only no-spatial-modulation variant.
- `lcpa_clean_sb_w2_s0.log`: detector training log for the retrained M3FD two-worker sensitivity run.
- `lcpa_clean_sb_w2_{last,best}.{json,log}`, `w2_seed0_{last,best}.json`: two-worker M3FD LCPA detection sensitivity results.
- `detection_sensitivity_workers2.{csv,jsonl}` and `detection_RUN_logs.txt`: M3FD two-worker sensitivity records and M3FD training RESULT summaries.
- `spatial_orig.csv`, `spatial_mean.csv`, `spatial_mean_paired.json`: per-image metrics and paired differences for the frozen spatial-mean gain/bias control. The spatial-mean variant averages the final gain maps and bias map of each image (after the bounded nonlinearities) before addition.
- `train_sb_*.log`, `checkpoint_manifest.json`: fusion training logs and SHA-256 manifest for the retrained single-branch models; `retrain_provenance_20261220.json` (archive root) summarizes which checkpoints and metrics were replaced.
- `precision/m3fd_*.csv`: unrounded per-image metrics used to resolve rounding ties in the manuscript tables.
- `table8_ablation_unrounded.{csv,json}`: per-image SCD and VIF and unrounded means for the LF, UL and UF configurations in Table 8; LF SCD 1.96204492, LF VIF 0.57483486, UL SCD 1.95860987, UL VIF 0.57494419, UF SCD 1.96158063 and UF VIF 0.57896106.
- `bench_normalized_forward.json`: five interleaved runs of 50 warm-up and 200 timed iterations for normalized luminance output (LCPA median 0.72 ms; fixed clipping median 0.15 ms).
- `scripts/adapters/fuse_{piafusion,freefusion,cddfuse,ydtr}.py` and `scripts/merge_detection_eval.py`: external-baseline fusion adapters used for end-to-end timing and a deduplicating detection-record merger.

`test_metric/Evaluator.py` and `fmi.py` are bundled so `scripts/eval_six_metrics.py` can be imported with the archive root on `sys.path`.

`dv_test/README.md` and `legacy_dv_validation/README.md` document the corrected DroneVehicle test protocol and the archived old validation-only records, respectively.

The exploratory SGM diagnostic is documented in `sgm_diagnostic/REPORT.md`, with definitions and evidence scope in `sgm_diagnostic/README.md` (see the limitations/appendix discussion in the manuscript). That directory is an aggregate-only summary attachment: per-box records and statistics scripts are not included.

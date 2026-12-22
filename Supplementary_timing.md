# Supplementary timing records

All methods were timed with one protocol on one NVIDIA RTX A6000: FP32 inputs, batch size 1, 1024 x 768 image pair. Each of five runs comprised 50 warm-up iterations and 200 timed iterations. Forward times use CUDA events on synthetic GPU inputs and cover the fused output of each network (normalized luminance for LCPA and fixed two-threshold, the fused image otherwise). End-to-end times read one fixed 1024 x 768 M3FD test pair (stem 00008) from disk, preprocess, fuse, reconstruct the output image and write a PNG per iteration, with torch.cuda.synchronize() inside every timed iteration. The reported values are medians of the five per-run means; the range and the five per-run means are listed below. Raw records are in metrics/bench_unified_<method>.json.

| Method | Forward median (ms) | Forward range (ms) | End-to-end median (ms) | End-to-end range (ms) |
|---|---:|---:|---:|---:|
| LCPA (ours) | 0.714 | 0.710--0.719 | 80.0 | 79.1--80.4 |
| Fixed two-threshold | 0.140 | 0.139--0.142 | 87.3 | 79.4--90.6 |
| PIAFusion | 93.256 | 92.170--93.791 | 479.9 | 478.8--488.1 |
| FreeFusion | 227.933 | 227.292--229.252 | 698.4 | 697.2--700.1 |
| YDTR | 307.492 | 305.495--307.740 | 507.9 | 504.8--510.6 |
| CDDFuse | 712.441 | 711.748--712.682 | 938.8 | 938.3--941.0 |
| UP-Fusion | 1637.832 | 1637.732--1638.497 | 1731.8 | 1726.4--1735.6 |
| PCDFusion | 1840.124 | 1839.912--1840.799 | 2237.9 | 2231.1--2249.5 |

## Per-run means

| Method | Forward runs 1-5 (ms) | End-to-end runs 1-5 (ms) |
|---|---|---|
| LCPA (ours) | 0.714, 0.718, 0.719, 0.710, 0.712 | 79.1, 80.2, 80.0, 80.4, 80.0 |
| Fixed two-threshold | 0.142, 0.140, 0.139, 0.141, 0.140 | 90.6, 87.3, 83.4, 79.4, 89.6 |
| PIAFusion | 92.170, 92.732, 93.256, 93.608, 93.791 | 478.8, 479.0, 485.1, 488.1, 479.9 |
| FreeFusion | 227.292, 227.830, 227.933, 227.969, 229.252 | 697.2, 698.4, 698.0, 698.6, 700.1 |
| YDTR | 305.495, 307.117, 307.492, 307.740, 307.610 | 504.8, 505.9, 510.6, 508.6, 507.9 |
| CDDFuse | 711.748, 712.682, 712.524, 712.441, 712.378 | 938.8, 938.8, 939.8, 938.3, 941.0 |
| UP-Fusion | 1638.497, 1637.763, 1638.275, 1637.832, 1637.732 | 1733.3, 1726.4, 1730.3, 1735.6, 1731.8 |
| PCDFusion | 1840.102, 1839.912, 1840.124, 1840.799, 1840.416 | 2231.1, 2237.5, 2237.9, 2243.8, 2249.5 |

## Protocol notes

- Device: NVIDIA RTX A6000, PyTorch 2.6.0+cu124, CUDA 12.4, FP32, batch size 1, input size 1024 x 768.
- Forward: two synthetic uniform [0, 1] GPU tensors per method (3-channel RGB + 1-channel IR for UP-Fusion and PCDFusion). 50 warm-up iterations, then CUDA events around 200 timed iterations, torch.cuda.synchronize() before and after; five runs per method.
- End-to-end: fixed M3FD test pair 00008; each timed iteration reads the image pair, applies the preprocessing of the method adapter, runs the model, reconstructs the output image, writes a PNG to /tmp, and calls torch.cuda.synchronize() before stopping the clock. 50 warm-up and 200 timed iterations per run, five runs per method.
- Output conventions follow each implementation: LCPA and fixed two-threshold return normalized luminance recombined with the optical chrominance; PIAFusion, FreeFusion, UP-Fusion and PCDFusion write RGB PNGs; YDTR and CDDFuse write grayscale PNGs.
- The end-to-end measurements include host processing, transfers, synchronization and PNG encoding. We did not time these components separately. The same M3FD pair was reused throughout, and each method retained its native output format. The ranges of the five run means overlap for LCPA and fixed clipping. UP-Fusion reused a precomputed text embedding in both timing loops.
- Script: scripts/bench_unified.py (one invocation per method, --method lcpa|fixed|pia|ff|cdd|ydtr|up|pcd).

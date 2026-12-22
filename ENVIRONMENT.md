# Environment used for the reported numbers

- GPU: NVIDIA RTX A6000 (45 GB), driver 570.211.01
- Python 3.9.25 (anaconda env `SPD`)
- PyTorch 2.6.0+cu124, CUDA 12.4
- Ultralytics 8.4.60; detector weights `yolov5su.pt`
  ("Ultralytics YOLOv5su / YOLOv5u small")
- OpenCV 4.5.5, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.0.2, scikit-image 0.19.3
- LaTeX: pdfLaTeX (TeX Live 2022, MDPI `Definitions/mdpi.cls`)

Core scripts (`scripts/`) depend only on the packages above; metric
evaluation additionally needs `test_metric/Evaluator.py` and `fmi.py`
(both bundled in this archive).  Dataset symlinks used by the commands
are in the project root `dataset/` and `/tmp/{whu_crop_clean,potsdam_crop}`;
the split manifests in `splits/` identify them.

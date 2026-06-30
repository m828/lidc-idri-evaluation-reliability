# Evaluation Reliability in LIDC-IDRI Pulmonary Nodule Malignancy Classification

Code for preprocessing quality control, model training, and evaluation-definition
sensitivity analysis for LIDC-IDRI pulmonary nodule malignancy classification.

## Data

This repository does not include LIDC-IDRI images, DICOM files, ROI patches,
model checkpoints, or derived patient-level data. Users should obtain LIDC-IDRI
from The Cancer Imaging Archive and follow TCIA data-use requirements. Local
paths in commands should be replaced with paths on the user's machine, such as
`/path/to/LIDC-IDRI`.

## Environment

Install the Python dependencies in a clean environment:

```bash
pip install -r requirements.txt
```

The original experiments used PyTorch, NumPy, pandas, scikit-learn, and PyYAML.
GPU availability, CUDA versions, and deterministic settings can affect runtime
and exact reproducibility.

## Main Workflow

1. Inspect local LIDC-IDRI data and XML annotations.
2. Build consensus lesion manifests from multi-reader annotations.
3. Extract volumetric regions of interest and run preprocessing quality checks.
4. Train the fixed three-dimensional ResNet18 evaluation framework.
5. Evaluate primary, two-or-more-reader, strict clear-case, protocol-emulation,
   and protocol-matched settings.
6. Generate analysis tables and figures from prediction-level outputs.

Example commands:

```bash
python scripts/06_analyze_raw_lidc_xml.py --lidc-root /path/to/LIDC-IDRI --out-dir outputs/xml_audit
python scripts/11_extract_full_lidc_rois.py --lidc-root /path/to/LIDC-IDRI --out-dir outputs/roi_extraction
python train.py --dataset-config configs/templates/dataset_lidc_template.yaml --model-config configs/model/resnet3d18.yaml --training-config configs/training/default.yaml --loss-config configs/loss/classification.yaml
python scripts/23_threshold_sweep_v1.py --predictions /path/to/predictions.csv --out-dir outputs/threshold_sweeps
```

Command-line interfaces vary across scripts because the repository preserves the
analysis workflow used for the study. Review each script's `--help` output before
running it on a local copy of LIDC-IDRI.

## Reproducibility

Exact results depend on access to LIDC-IDRI, preprocessing configuration,
patient-level split definitions, random seed, and hardware/software environment.
The repository is intended to support transparent re-analysis rather than to
redistribute protected imaging data or trained weights.

## Citation

Paper citation will be added after publication.

## Questions

Questions and issues can be submitted through the GitHub Issues page.

## License

License information will be added before public release.

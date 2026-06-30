# MRI Diagnosis using CNN and Transfer Learning

Binary classification of T2-weighted MRI slices: **Multiple Sclerosis (MS)** vs **normal** controls, using transfer learning with a frozen **DenseNet121** backbone.

> **Disclaimer:** This is an academic course project. It is not validated for clinical use and must not be used for medical diagnosis.

## Project Overview

Graduate-level project implemented as a Jupyter notebook and refactored Python modules. The custom `Image_DB` dataset combines MS scans from non-OASIS sources with normal controls from the [OASIS](https://www.oasis-brains.org/) dataset.

### Methodology notes

- **Modality:** T2-weighted PNG slices (`T2_PNG`). T1 and FLAIR are inventoried but not used in the current pipeline.
- **Splits:** Subject-level train / validation / test splits (70% / 15% / 15%) with a fixed random seed to prevent slice-level leakage.
- **Class imbalance:** Handled with sklearn `compute_class_weight` (balanced).
- **Domain shift:** MS and normal images come from different sources. Reported metrics may reflect scanner/protocol differences in addition to pathology. Interpret results accordingly.

## Technologies

- **Google Colab** (optional GPU)
- **TensorFlow / Keras** — DenseNet121 transfer learning
- **scikit-learn** — class weights and evaluation metrics
- **matplotlib** — sample visualization

## Dataset setup

The dataset is **not included** in this repository. Expected layout after extraction:

```
Image_DB/
└── Image_DB/
    ├── <MS_subject_id>/
    │   ├── T1_PNG/
    │   ├── T2_PNG/
    │   └── F_PNG/
    └── OASIS_<subject_id>/
        ├── T1_PNG/
        ├── T2_PNG/
        └── F_PNG/
```

### Google Colab

1. Copy `Image_DB.tar.gz` into `/content/drive/MyDrive/Image_DB_Dir/` on Google Drive.
2. Open `MRI_Diagnosis.ipynb` in Colab.
3. Run all cells. The first cell mounts Drive and extracts the archive.

### Local execution

```bash
pip install -r requirements.txt
export MRI_DB_DIR=/path/to/Image_DB/Image_DB
export MRI_WORK_DIR=/path/to/work
python mri_diagnosis.py --db-dir "$MRI_DB_DIR" --work-dir "$MRI_WORK_DIR"
```

## Repository layout

```
src/mri_diagnosis/
  config.py      # paths and hyperparameters
  data.py        # inventory, subject-level splits, generators
  model.py       # DenseNet121 classifier
  evaluate.py    # test-set metrics (precision, recall, F1, ROC-AUC)
  train.py       # end-to-end pipeline
mri_diagnosis.py # CLI entry point
MRI_Diagnosis.ipynb
tests/test_data.py
```

## Evaluation

After training, the pipeline reports on a **held-out test set**:

- Accuracy, precision, recall, F1
- Confusion matrix
- ROC-AUC (when both classes are present)
- sklearn `classification_report`

## Tests

```bash
python -m unittest tests/test_data.py
```

## License

MIT — see [LICENSE](LICENSE).

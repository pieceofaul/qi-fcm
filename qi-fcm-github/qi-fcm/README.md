# QI-FCM: Quantum-Inspired Fuzzy Image Segmentation (code and results)

Code and per-run results for the paper *Quantum-Inspired Fuzzy Image Segmentation: A Single-Qubit
Infidelity Dissimilarity for Fuzzy C-Means in Medical and Natural Images*.

## Quick start (Google Colab)
Open `QI-FCM experiments.ipynb` in Colab and choose **Runtime > Run all** (about 30 minutes).
It installs `nilearn`, downloads the BSDS500 test set, runs all experiments, prints Tables I-II and draws Fig. 2.

## Local run
```
pip install -r requirements.txt
git clone --depth 1 --filter=blob:none --sparse https://github.com/BIDS/BSDS500 bsds_repo
cd bsds_repo && git sparse-checkout set BSDS500/data/images/test BSDS500/data/groundTruth/test && cd ..
python run_experiments.py results bsds_repo/BSDS500          # results.csv, shots.csv, convergence.csv
python analyze.py results                                    # summary.csv (Table I), wilcoxon.csv (Table II)
python make_figures.py results figures bsds_repo/BSDS500     # fig_segmentation.pdf/.png (Fig. 2)
```

## Files
| File | Content |
|---|---|
| `qifcm.py` | FCM / FCM_S1 (`fcm`), KFCM (`kfcm`), DBM baseline (`dbm_fcm`), QI-FCM / QI-FCM_S (`qifcm`, with `alpha` and `shots`) |
| `run_experiments.py` | image sets, noise, metrics (SA, Dice, PRI, VoI), all runs |
| `analyze.py` | mean ± std tables and paired Wilcoxon tests (unit = one image) |
| `make_figures.py` | Fig. 2 |
| `bsds500_ids.txt` | the 50 BSDS500 test images used (random sample, seed 0) |
| `results/*.csv` | per-run results reported in the paper |

## Settings
- Synthetic: 128x128 four-class phantom, 5 noise realizations per condition.
- MRI: MNI152 2009 T1 template (nilearn), axial slices z = 60, 65, ..., 130; labels = arg-max of CSF/GM/WM maps; scored inside the brain mask.
- Natural: the 50 images in `bsds500_ids.txt`, downsampled x2 with anti-aliasing; gray via `skimage.color.rgb2gray`.
- Noise: clean, Gaussian sigma = 0.05 and 0.10, salt-and-pepper 5%.
- All methods: m = 2, eps = 1e-5, t_max = 300, same K-Means++ seeding (seed 0); QI-FCM kappa = 1; spatial alpha = 1, 3x3 window; KFCM sigma = 2 std(X).
- Reported results were produced in Google Colab with Python 3.13, NumPy 2.4.6, SciPy 1.16.3, scikit-image 0.25.2.
  Shot-noise results can differ slightly across NumPy versions (random binomial generator).

# LungLab Prism

![Python](https://img.shields.io/badge/Python-NumPy-306998) ![Model](https://img.shields.io/badge/Model-Logistic_regression-205e50) ![Use](https://img.shields.io/badge/Use-Education_only-855214)

Explore 28 CT slices, guess a dataset rating, then open the confusion matrix to investigate mistakes. This AI-assisted classroom project predicts rating groups. It cannot diagnose cancer or locate nodules.

## Try it

Open index.html in a modern browser. Choose case 294 for a correct Higher prediction, 090 for a false alarm or 253 for a missed Higher case. Run the full-stack model and select Explain this result. Results lets you inspect each cell of the confusion matrix.

The page includes 310 benchmark volumes. Only use de-identified teaching examples. User-selected images stay in the browser. The app uses an offline explanation and has no AI service credentials, image upload backend or connection to a local model.

## How the model works

Each of seven concentric shells contributes nine intensity and directional statistics. A regularised logistic regression model uses 63 standardised features. The 2D version uses rings on the centre slice or a selected crop. The 0.28 cutoff was selected by balanced accuracy on validation data. Higher groups ratings 4 and 5. Lower groups 1 and 2. Rating 3 is excluded.

| Split | Lower | Higher |
|---|---:|---:|
| Training | 863 | 295 |
| Validation | 123 | 42 |
| Test | 246 | 64 |

| Model | Accuracy | Precision | Recall | False alarms | Missed Higher |
|---|---:|---:|---:|---:|---:|
| Full stack | 84.8% | 60.5% | 76.6% | 32 | 15 |
| Flexible 2D | 82.9% | 56.0% | 79.7% | 40 | 13 |
| Always Lower | 79.4% | Undefined | 0% | 0 | 64 |

The full stack correctly classified 214 Lower and 49 Higher cases. Compared with Flexible 2D it made eight fewer false alarms and missed two more Higher cases. The benchmark was reused. Earlier results were visible. The new weights and cutoffs were fixed before measuring their test results. Patient separation could not be verified and there is no clinical validation.

## Run and reproduce

GitHub Pages can serve index.html directly from the repository root. For Streamlit Community Cloud select app.py. For a local Streamlit environment use requirements.txt and run streamlit run app.py. The Python wrapper embeds the trusted repository page. Classification runs in browser JavaScript on both hosts.

For training only, use Python 3.13 and NumPy (tested with 2.5.3). Place the original nodulemnist3d.npz from the [MedMNIST archive](https://zenodo.org/records/10519195) in the repository root. It is excluded from Git. Run from that directory in a working copy.

~~~sh
python fit.py
python check.py
python build.py
~~~

Training writes frozen.json for the two new models. The audit reads the three older models from index.html and writes predictions.csv. The builder refreshes the weights within index.html. Recheck the README and explanatory copy if changing data or training. No training is required to run the published app.

## Attribution

Adapted NoduleMNIST3D volumes from [Yang et al., MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8), based on [Armato et al., LIDC-IDRI](https://doi.org/10.1118/1.3528204). The [MedMNIST data](https://zenodo.org/records/10519195) are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app displays resliced and rendered views and a practice montage. Dataset terms are distinct from the application code.

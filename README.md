# Solar Cell Defect Detection

An academic Computer Vision semester project exploring binary photovoltaic cell defect classification using electroluminescence images, MobileNetV2, PCA and Gaussian Naive Bayes.

## Historical results

The original MobileNetV2 experiment reported 87.06% test accuracy on 170 images (115 normal, 55 defective), with defective-class F1 of 0.80. The original run used 1,695 valid images and 10 epochs. These results have not been independently reproduced.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 0.91 | 0.90 | 0.90 |
| Defective | 0.79 | 0.82 | 0.80 |

## Repository contents

- `notebooks/original_binary_experiment.ipynb`: selected historical experiment with saved training output.
- `experiments/`: earlier exploratory Python implementations, not validated for deployment.

## Dataset and setup

The ELPV dataset is available from https://github.com/zae-bayern/elpv-dataset . Review its license before downloading or redistributing images. Data and trained weights are not bundled. The original notebook expects four Excel label files (Mono-Normal, Mono-cracked, Poly-Normal, Poly-cracked) and corresponding Mono/Poly and Normal/Cracked image directories. These custom files are not included; the original experiment cannot be reproduced directly from this package alone.

Create a Python virtual environment and install the indicative dependencies using `python -m pip install -r requirements.txt`. Open the notebook in Jupyter or VS Code. Adapt the dataset paths and label files before running. Dependency versions have not been verified.

## Limitations

- Historical code uses random augmentation for evaluation and lacks a fixed split seed.
- PCA/Naive Bayes was evaluated on training features, so its reported score is not an independent test result.
- The original notebook ends with a formatting TypeError after printing test metrics; the traceback is omitted from this portfolio copy.
- Earlier regression experiments use cell type rather than environmental measurements and reuse defect labels for power loss. They do not validate power loss, soiling or crack localization.
- This is an experimental academic repository, not a production inspection system.

## Credits

Computer Vision semester project, HITEC University, Taxila. Group members: Fatiha Arshad and Ahmed Azizk (as listed in the original report). Repository maintainer: Fatiha Arshad.

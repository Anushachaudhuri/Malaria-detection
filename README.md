# Malaria cell classification lab

An educational TensorFlow and Streamlit project for classifying a **single cropped red blood cell**. This prototype is not a clinically validated diagnostic system.

## Run on a laptop

The supplied run held out 4,147 cells from 30 patients. The baseline achieved 96.14% accuracy and 94.58% sensitivity. The optimized model achieved 95.68% accuracy and 96.06% sensitivity. At the fixed 0.5 threshold it missed 80 parasitized cells, compared with 110 for the baseline, while false positives rose from 50 to 99. [Full experimental report](results/experimental_report.md)

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the project folder. Installation, the initial 337 MiB archive download, and training take time. Allow several GB for the environment, extracted images and on-disk pixel cache.

```shell
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python experiment.py
python figures.py
python -m streamlit run app.py
```

To use an existing trained run, launch Streamlit directly after installing dependencies. Its upload page reads results/optimized.keras. The notebook is an alternative to the three Python scripts. Run its cells in order in the project directory. On Google Colab, upload the project scripts, REPORT.md and notebook together, change to their directory and install the requirements before importing TensorFlow. Select a GPU runtime for faster training.

## Download and reproduce

prepare.py automatically fetches cell_images.zip and the two patientid_cellmapping CSVs from NIH. For a manual download, place all three files next to prepare.py and leave the ZIP intact. The archive contains cell_images/Uninfected and cell_images/Parasitized. Use the NIH mappings even if you obtain identical crops from Kaggle. The original filenames are needed to match cells to patients. [Download the NIH files](https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html)

## Project layout

```text
Malaria.ipynb           guided experiment and figures
prepare.py             download, audit and patient split
experiment.py          CNNs, training, evaluation and Grad-CAM
figures.py             EDA, evaluation plots and experimental report
app.py                 Streamlit dashboard
.streamlit/config.toml  medical colour theme
requirements.txt       Python dependencies
workflow.svg           workflow diagram
REPORT.md              study design, layer guide and interpretation
data/                  extracted original images by class
results/               manifest, audit, histories, weights, figures and reports
```

Open results/experimental_report.md for measured outcomes, results/comparison.csv for machine-readable metrics and results/predictions.csv for individual test scores. The .keras files include preprocessing and accept RGB uint8 tensors with shape (batch, 128, 128, 3). The training-only augmentation layers automatically switch off during prediction. Re-running the experiment replaces generated outputs. The disk-backed pixel arrays can be regenerated from the PNGs.

![Project workflow](workflow.svg)


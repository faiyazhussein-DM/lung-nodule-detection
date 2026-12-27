# Lung CT Nodule Detection
Classifies CT patches as tumor/nodule or background. It does not diagnose cancer. Not for medical use.

## Run
1. Open `Lung_Cancer_Detection.ipynb` in Jupyter and run all cells.
2. Read `results/reports/Project_Report.html`.
3. Demo: `streamlit run app.py`

## Deploy through GitHub
    git init
    git add .
    git status        # no patient scans or CSV files should be listed
    git commit -m "Lung CT nodule detection"
    git branch -M main
    git remote add origin https://github.com/YOUR_NAME/YOUR_REPO.git
    git push -u origin main

Then at https://share.streamlit.io create an app with `app.py` as the main file (Python 3.12).
The notebook contains local folder paths; clear them and its outputs before publishing.
GitHub rejects files over 100 MB, so check the size of `models/model.keras`.

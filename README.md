# Pricing a New Airbnb Listing in Rio de Janeiro

Jennie Dai · DATASCI 507 Final Project

How accurately can a new host estimate a nightly asking price? This project compares citywide and neighbourhood medians, ridge regression and boosted trees. Each host appears in only one of the training, validation and test sets.

[Summary report](final_report_summary.pdf) · [Executed notebook](Final_Project_Airbnb.ipynb)

## Reproduce

Use Python 3.12. From the repository root, run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter-execute --inplace --timeout=600 Final_Project_Airbnb.ipynb
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. In Jupyter, select the same Python environment and choose **Restart Kernel and Run All Cells**. The notebook downloads the pinned listings file, verifies its SHA-256 and writes the result tables to `results/` and the two figures to `report/figures/`. To rebuild the PDF, run `latexmk -cd -pdf report/main.tex`. The LaTeX source also compiles in Overleaf.

## Results

| Validation experiment | MAE |
| --- | ---: |
| Boosted trees, full model | 399.29 |
| Same model without neighbourhood or coordinates | 450.39 |

The full model's test MAE was 374.07, compared with 467.32 for the local median. The executed notebook is the final experiment of record. The later validation checks use fixed predictions to examine expensive listings and guest capacity.

## Data

Inside Airbnb's March 2026 Rio release contains 39,816 listings with an observed positive asking price. The project uses Hugging Face revision `9bc77d03f2a6bc9df04f04d6bd692e2365624d24`. The source data are available under CC BY 4.0. [Inside Airbnb](https://insideairbnb.com/get-the-data/) · [Pinned Hugging Face dataset](https://huggingface.co/datasets/Trungdaik/Airbnb_price_prediction_Project/tree/9bc77d03f2a6bc9df04f04d6bd692e2365624d24)

## Canvas

Submit `summary.pdf` and a one-line `Code.txt` containing this repository's GitHub URL. After publishing, the **Canvas repository link** workflow generates `Code.txt` under **Actions → Artifacts → Canvas-Code**. If the repository is private, give course staff read access.

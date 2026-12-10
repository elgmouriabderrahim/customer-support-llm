# Customer Support LLM

## Step 1: data exploration and preprocessing

Step 1 is implemented in the notebook
[`notebooks/01_data_exploration_preprocessing.ipynb`](notebooks/01_data_exploration_preprocessing.ipynb).
Run its cells from top to bottom to download and explore the Bitext customer
support dataset, audit and clean the text, compare tokenization, apply the
Qwen chat template, and create stratified train/validation/test splits.

The notebook saves the processed Hugging Face `DatasetDict` under
`data/processed/`. It contains `train`, `validation`, and `test` splits.

Install the packages listed in `requirements.txt` before running the notebook.

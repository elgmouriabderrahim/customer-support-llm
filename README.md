# Customer Support LLM

An individual project to build an intelligent e-commerce customer-support
chatbot with a Large Language Model (LLM). The project prepares conversational
data, fine-tunes Qwen2.5-1.5B-Instruct with LoRA and QLoRA, evaluates the
resulting models, and provides a local Streamlit chat application.

The chatbot generates general support guidance. It is not connected to live
orders, payment systems, customer accounts, or a production service desk, so
it cannot look up or change a real customer's data.

## Screenshots

The screenshots show the Streamlit chat's welcome state and a sample refund
conversation.

![Customer-support chatbot welcome screen](screenshots/screenshot1.png)

![Example refund conversation](screenshots/screenshot2.png)

## Project at a glance

```text
Bitext support conversations
        |
        v
Preprocessing, chat template, and 80/10/10 data split
        |
        v
Qwen2.5-1.5B-Instruct baseline
        |
        +--> LoRA fine-tuning
        |
        +--> QLoRA 4-bit NF4 fine-tuning
        |
        v
Automatic evaluation and human-evaluation worksheet
        |
        v
Selected adapter merged into a local model
        |
        v
Streamlit + Transformers on CPU
```

The Streamlit app uses the local merged model. It does not use vLLM. The
separate Transformers-versus-vLLM benchmark is in the Step 5 notebook and
requires a compatible GPU environment for the planned measurements.

## Dataset and base model

- **Dataset:** [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), approximately 26,872 customer-support request/response examples.
- **Base model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- **Topics:** orders, payments, refunds, delivery, and account management.
- **Data splits:** train, validation, and test, prepared in Step 1.

## Repository structure

```text
.
├── app/
│   ├── streamlit_app.py       # Streamlit UI and local Transformers inference
│   └── requirements.txt       # App-only Python dependencies
├── data/
│   └── processed/             # Hugging Face DatasetDict: train/validation/test
├── docker/
│   ├── Dockerfile             # CPU-based Streamlit image
│   └── compose.yaml           # App service and read-only model mount
├── notebooks/
│   ├── 01_data_exploration_preprocessing.ipynb
│   ├── 02_transformers_and_base_model.ipynb
│   ├── 03_lora_finetuning.ipynb
│   ├── 04a_qlora_finetuning.ipynb
│   ├── 04b_evaluation.ipynb
│   └── 05a_vllm_deployment_and_benchmark.ipynb
├── outputs/
│   ├── baseline_responses.json
│   ├── lora_adapter/           # LoRA adapter files
│   ├── qlora_adapter/          # QLoRA adapter files
│   ├── final_model_merged/     # Local merged model used by the app
│   ├── *_training_stats.json   # Training settings, losses, and resource stats
│   ├── *_responses.json        # Saved model answers used in evaluation
│   ├── *_loss_curves.png       # Training and validation loss plots
│   ├── evaluation_summary.csv  # Automatic metric comparison
│   ├── human_eval_sheet.csv    # Evaluation worksheet / saved ratings
│   └── human_eval_key.json     # A/B/C-to-model mapping for blinded ratings
├── reports/
│   └── figures/                # Additional report figures
├── screenshots/
│   ├── screenshot1.png
│   └── screenshot2.png
├── requirements.txt            # Notebook/training dependencies
└── README.md
```

Large model weights and training checkpoints are local artifacts; they may not
be present in a fresh clone. The Docker image does not copy model weights.
Instead, Compose mounts `outputs/final_model_merged/` from the host.

## Notebook workflow

Run the notebooks in order when reproducing the project. Training notebooks
require the processed dataset and suitable hardware; fine-tuning and vLLM
benchmarking require a compatible GPU setup.

| Step | Notebook | What it does |
|---|---|---|
| 1 — Data preparation | [`01_data_exploration_preprocessing.ipynb`](notebooks/01_data_exploration_preprocessing.ipynb) | Loads and explores Bitext data, checks data quality, cleans examples, applies the model chat template, and creates the train/validation/test splits under `data/processed/`. |
| 2 — Transformers and baseline | [`02_transformers_and_base_model.ipynb`](notebooks/02_transformers_and_base_model.ipynb) | Introduces Transformer and LLM concepts, loads the base Qwen model, and saves initial-model responses. |
| 3 — LoRA | [`03_lora_finetuning.ipynb`](notebooks/03_lora_finetuning.ipynb) | Configures PEFT/LoRA and SFT training, tracks losses, saves the adapter, and generates test responses. Ten epochs is the maximum; early stopping ended the recorded run at epoch 7. |
| 4a — QLoRA | [`04a_qlora_finetuning.ipynb`](notebooks/04a_qlora_finetuning.ipynb) | Loads the base model in 4-bit NF4 with double quantization, trains a LoRA adapter, records resource use, and saves responses and adapter files. Ten epochs is the maximum; early stopping ended the recorded run at epoch 9. |
| 4b — Evaluation | [`04b_evaluation.ipynb`](notebooks/04b_evaluation.ipynb) | Compares Initial, LoRA, and QLoRA outputs with BLEU, ROUGE, BERTScore, and heuristic checks; includes the model-selection analysis and human-rating worksheet workflow. |
| 5 — Inference and deployment | [`05a_vllm_deployment_and_benchmark.ipynb`](notebooks/05a_vllm_deployment_and_benchmark.ipynb) | Selects an adapter, exports a merged model, and contains the Transformers/vLLM benchmark procedure. |

### Training and evaluation outputs

The main saved files under `outputs/` include:

- `baseline_responses.json`
- `lora_adapter/` and `qlora_adapter/`
- `lora_training_stats.json` and `qlora_training_stats.json`
- `lora_responses.json` and `qlora_responses.json`
- `lora_loss_curves.png`, `qlora_loss_curves.png`, `loss_comparison.png`,
  and `metrics_comparison.png`
- `evaluation_summary.csv`
- `final_model_merged/` for the Streamlit app

The Step 5 notebook currently sets `FINAL_METHOD = "lora"` and writes the
merged model to `outputs/final_model_merged/`. That is the model currently
selected by the app. Step 4's automatic metrics provisionally favor QLoRA, so
the Step 4 recommendation and Step 5 deployment selection should not be
treated as the same decision.

### Automatic results and evaluation limits

The recorded automatic scores are based on a 100-example test subset; all
examples in that subset are from the ORDER intent.

| Metric | Initial | LoRA | QLoRA |
|---|---:|---:|---:|
| BLEU (corpus) | 1.60 | 39.33 | 41.69 |
| ROUGE-1 | 33.01 | 65.26 | 67.96 |
| ROUGE-2 | 10.70 | 39.12 | 42.47 |
| ROUGE-L | 20.12 | 50.15 | 53.33 |
| BERTScore F1 | 85.84 | 92.89 | 93.30 |

The recorded LoRA run took 116.48 minutes and used 5.82 GB peak GPU memory;
the QLoRA run took 134.46 minutes and used 3.26 GB. QLoRA used activation
checkpointing while LoRA did not, so this is not a controlled comparison of
quantization alone. The values and caveats are recorded in the notebooks and
training-stat files.

`outputs/human_eval_sheet.csv` currently contains 30 ratings labeled
“AI-assisted review (not human evaluation).” These are not human-evaluation
results. `outputs/human_eval_key.json` maps the anonymous A/B/C answers to
their model names; keep that key separate from raters until blind scoring is
finished. Genuine human evaluation remains outstanding.

The saved QLoRA adapter tensors match its best checkpoint after accounting
for BF16-to-FP32 conversion. The notebook's saved reload check still records
different generated text; this runtime difference has not been resolved by a
GPU rerun.

## Run the Streamlit app on CPU

The app loads the merged model from `outputs/final_model_merged/` by default.
It uses the tokenizer's chat template and Transformers for local CPU
generation. The first model load can take a while.

### Requirements

- Python 3.11 for the documented Docker setup.
- A local merged model directory containing `config.json`, tokenizer files,
  and model weights.
- 16 GB system RAM is recommended for FP32 CPU inference.

### Install and run locally

From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
python -m pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

To select another merged model:

```bash
MODEL_PATH=/absolute/path/to/merged-model streamlit run app/streamlit_app.py
```

### App behavior and configuration

- Starts with a welcome message and quick-reply buttons.
- Keeps recent chat history in the current Streamlit session; it is not saved
  across sessions.
- The Options menu can start a new conversation or download the conversation
  as JSON or Markdown/text.
- Uses the model's chat template, keeps a bounded recent context, and trims
  old turns to fit the input-token budget.
- Uses internal generation defaults of temperature `0.3`, top-p `0.9`, and
  up to 192 new tokens. It displays the answer after generation is complete.
- Uses the CPU and a local model; it does not call vLLM or a hosted LLM API.

Environment variables supported by the app:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `outputs/final_model_merged/` | Local merged-model directory. |
| `MAX_INPUT_TOKENS` | `4096` | Maximum input prompt budget. |
| `MODEL_DTYPE` | `float32` | Model precision: `float32` or `bfloat16` (the CPU must support the selected dtype). |
| `NUM_THREADS` | `0` | PyTorch CPU threads; `0` keeps PyTorch's default. |

The app is a demonstration, not a production support integration. It does not
authenticate users, access order/payment records, or persist chat transcripts.
Generated guidance can be incorrect and should be checked before being used
for a real customer decision.

## Run with Docker Compose

From the repository root, build and start the CPU-only app:

```bash
docker compose -f docker/compose.yaml up --build
```

Open [http://localhost:8501](http://localhost:8501). The Compose service mounts
the local model directory read-only at `/models/final_model`; the model is
excluded from the image to avoid copying multi-gigabyte weights.

Use an alternate model or host port with:

```bash
FINAL_MODEL_PATH=/absolute/path/to/merged-model \
STREAMLIT_PORT=8502 \
docker compose -f docker/compose.yaml up --build
```

Useful commands:

```bash
docker compose -f docker/compose.yaml logs -f
docker compose -f docker/compose.yaml ps
docker compose -f docker/compose.yaml down
```

### Troubleshooting

- **Model config not found:** verify the selected model directory contains
  `config.json`, tokenizer files, and model weights. For Compose, check
  `FINAL_MODEL_PATH`; use an absolute path for a custom host directory.
- **Port already in use:** choose an unused `STREAMLIT_PORT`.
- **App does not show recent code:** rebuild with
  `docker compose -f docker/compose.yaml up --build`.
- **Slow startup or responses:** CPU generation is slower than GPU inference;
  allow sufficient RAM and wait for first-time model loading to finish.
- **Input is too long:** shorten the conversation or raise `MAX_INPUT_TOKENS`
  only if the model's context limit and available memory allow it.

## Dependencies

- `requirements.txt` contains the notebook/training and evaluation packages.
  Fine-tuning packages such as bitsandbytes and vLLM are platform- and
  hardware-dependent; install them in a compatible environment.
- `app/requirements.txt` contains Streamlit inference dependencies. CPU
  PyTorch is installed separately using the PyTorch CPU wheel index above.
- `.dockerignore` keeps datasets, notebooks, outputs, and other large local
  files out of the app image. Docker Compose mounts only the selected model.

For notebook work, install the root requirements in a separate environment
appropriate to the notebook and available hardware:

```bash
python -m pip install -r requirements.txt
```

## Step 5 benchmark status

The Streamlit application runs with Transformers on CPU and is independent of
vLLM. The notebook's Transformers-versus-vLLM comparison is a separate
benchmark; it measures latency/TTFT, throughput, and GPU memory under
concurrent requests. The current recorded run has Transformers GPU results
but no completed vLLM measurements. Completing that comparison requires
running the benchmark in a compatible vLLM/GPU environment; do not infer
vLLM performance from the CPU Streamlit app.

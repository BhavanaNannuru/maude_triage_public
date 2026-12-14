# Automated Triage of Medical Device Alarm Reports

**CS 441 Applied Machine Learning · Fall 2026 · University of Illinois Urbana-Champaign**
Bhavana Nannuru (nannuru2) · Jeesu Son (jeesus2)

This model reads the free-text narrative of an FDA MAUDE adverse event report about a medical device alarm and
sorts it into one of three classes, so safety reviewers can find real device problems first:

| Class | Meaning |
|---|---|
| `device_problem` | The device or its alarm failed (including false or nuisance alarms) |
| `no_device_problem` | The device worked correctly; the cause was clinical, or how the device was used or set up |
| `unclear` | The report does not give enough information |

## Results (test set: 200 reports from 2024, held out by time)

| Model | Test macro-F1 [95% CI] | Accuracy | Device recall |
|---|---|---|---|
| **Ensemble of 3 ModernBERT runs (final, chosen on validation)** | **0.576** [0.478, 0.664] | **0.770** | **0.859** |
| Fine-tuned ModernBERT-base | 0.560 [0.462, 0.648] | 0.735 | 0.799 |
| Fine-tuned RoBERTa-base | 0.531 [0.439, 0.613] | 0.710 | 0.812 |
| TF-IDF + Naive Bayes (baseline) | 0.381 [0.310, 0.456] | 0.650 | 0.819 |
| Always "device problem" (baseline) | 0.285 [0.271, 0.297] | 0.745 | 1.000 |

- **Significance:** the final model beats the Naive Bayes baseline; their confidence intervals do not overlap.
- **Targets:** it meets our device-recall target (≥ 0.85) and is well calibrated (ECE 0.061). It misses our macro-F1
  target of 0.75, because the `no_device_problem` class is rare.
- **Manual review:** sending the least-confident 50% of reports to a person gives 94% accuracy on the rest.

The full table covers 13 models and 17 metrics. It is in `results_v4/` of the Hugging Face dataset repo.

## Pipeline

```
openFDA API ──► filter + clean ──► 3 open LLMs pre-label ──► human review app ──► train / validation / test
(4,320 reports)  (2,738 reports)    (Qwen, Llama, Mistral)    (confirm / change)    (1,800 / 200 / 200)
                                                                                         │
                         best model + "needs review" flag ◄── 12 models, tuned on validation
```

## Notebooks

Run them in order on Google Colab. Use a T4 GPU where noted.

| Notebook | What it does | Runtime |
|---|---|---|
| `01_build_and_llm_label.ipynb` | Pulls reports from openFDA, filters, deduplicates and cleans them, and splits train/test by time. Runs three open LLMs (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, 4-bit) to pre-label every report with evidence quotes, then combines their votes. | CPU + T4 |
| `02_review_labels.ipynb` | Launches our labeling web app: highlighted evidence, the LLM's label and reason, confirm/change buttons, blind mode for the test set, plain-language summaries and a glossary, a labeling guide, and syncing to Hugging Face. Also computes Cohen's kappa. | CPU |
| `03_merge_and_finalize.ipynb` | Merges both reviewers' labels and resolves disagreements. | CPU |
| `04_train_and_evaluate.ipynb` | Development round 1: baselines, linear models, embeddings, DistilBERT, ablations and error analysis. | T4 |
| `05_production_model.ipynb` | Development round 2: text cleanup, RoBERTa, a calibrated ensemble, and a packaged `predict()` function. | T4 |
| `06_final_models.ipynb` | Builds the final train/test labels and runs further model comparisons. | T4 |
| **`07_all_models.ipynb`** | **Final evaluation:** 12 models on the final train/validation/test sets, learning-rate tuning, an ensemble, 17 metrics, figures, and the best model pushed to Hugging Face. Resumes after a disconnect. | T4, ~90 min |

## Data and models

- **Dataset:** [huggingface.co/datasets/maude-cs441/maude-alarm-triage](https://huggingface.co/datasets/maude-cs441/maude-alarm-triage)
  - `final_clean/`: final train, validation and test sets (`report_id`, `text`, `label`)
  - `results_v4/`: all metrics, figures and the final report tables
- **Final model:** [huggingface.co/maude-cs441/maude-alarm-triage-best](https://huggingface.co/maude-cs441/maude-alarm-triage-best)

**How the data was made:**
- **Source:** public FDA MAUDE reports from the openFDA device adverse event API. No ML benchmark dataset was used.
- **Labels:** three open LLMs produced first-pass labels. We confirmed or corrected them in our review app.
- **Test set:** both of us labeled every test report independently and blind (Cohen's kappa 0.32), then resolved
  disagreements by discussion.

## How to run

1. Open a notebook in Google Colab. For `04`–`07`, set the runtime to a T4 GPU.
2. Add a Hugging Face token as a Colab secret named `HF_TOKEN`, with notebook access turned on.
3. Run all. Each notebook reads its inputs from, and writes its outputs to, the Hugging Face dataset repo above.

Main libraries: PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, sentence-transformers, scikit-learn, pandas.

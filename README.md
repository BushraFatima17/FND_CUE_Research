# LLM Based Fake News Detection

FND Research is a multimodal fake-news detection project that combines headline, image, and LLM-based analysis. The repository trains separate text and visual experts, compares combined multimodal models, extracts interpretable evidence, and asks a local LLM to adjudicate or explain predictions.

The project is built around a three-way research pipeline:

1. **Text analysis** — extracts stylistic and sentiment features from headlines.
2. **Visual analysis** — extracts image statistics and CLIP-based text-image features.
3. **LLM analysis** — uses structured expert evidence to judge or explain whether a post is fake or real.


## Repository Structure

```text
FND_CUE_Research/
├── analyze_llm.py             # Compare LLM (adjudicate mode) decisions with expert baselines
├── audit_subreddits.py        # Audit predictions for subreddit-level shortcuts
├── check_explanations.py      # Check grounding and faithfulness of LLM explanations (for explain mode, both fusion tree and fusion logistic method)
├── check_images.py            # Diagnose missing or unreadable images
├── check_labels.py            # Verify label meanings
├── clip_features.py           # Extract CLIP similarity features
├── evaluate_all.py            # Evaluate forests and LLM (all the files saved in folder llm after running llm_adjudicate.py)
├── evidence_extract.py        # Extract SHAP and decision-path evidence
├── extract_images_vt.py       # extract image data from the downloaded fakeeddit compressed image folder
├── fusion.py                  # Train decision-tree and logistic fusion models
├── image_features.py          # Extract basic image and ELA features
├── llm_adjudicate.py          # Run a local Ollama LLM for adjudication or explanation
├── make_splits.py             # Create train, validation, and test splits
├── text_features.py           # Extract headline style and sentiment features
├── train_forests.py           # Train text, visual, and all-feature (forest with all the features) random forests
├── evidence/                  # Extracted expert and fusion evidence
├── features/                  # Text, image, and CLIP feature tables
├── llm/                       # Saved LLM adjudication and explanation runs
├── models/                    # Trained forests and fusion stackers
├── predictions/               # Validation and test predictions
└── splits/                    # Dataset splits
```

## Method Overview

### 1. Dataset Splits

`make_splits.py` reads Fakeddit TSV files and creates reproducible train, validation, and test CSV files.

- Training: 10,000 posts by default
- Validation: 2,000 posts by default
- Test: 600 posts by default, balanced across labels

### 2. Text Expert

`text_features.py` creates headline features including:

- Word count and average word length
- Capitalization and punctuation patterns
- Reading ease
- VADER sentiment
- First/second-person language
- Negation and absolutist language

### 3. Visual Expert

`image_features.py` extracts brightness, contrast, saturation, sharpness, edge density, noise, entropy, and JPEG error-level-analysis features.

`clip_features.py` uses `openai/clip-vit-base-patch32` to measure:

- Headline-image similarity
- Similarity relative to random headlines
- Probability of photo, screenshot, meme, illustration, or edited-image categories

### 4. Random-Forest Models

`train_forests.py` trains:

- A text-only random forest
- A visual random forest
- An all-feature random forest
- An average-of-experts baseline

The repository uses `_nometa` for runs that exclude image size and file-size metadata, which can lead to label leakage of the dataset.

### 5. Multimodal Fusion

`fusion.py` combines the two expert probabilities with CLIP headline-image similarity features using:

- A shallow decision tree
- A logistic regression stacker

Out-of-fold training predictions prevent the stackers from simply memorizing expert predictions on training posts.

### 6. Evidence and LLM Analysis

`evidence_extract.py` produces one JSONL record per post containing:

- Text-expert predictions and confidence
- Visual-expert predictions and confidence
- SHAP-style evidence
- Representative decision-tree paths
- Plain-language summaries

`llm_adjudicate.py` can run in either of two modes:

- **Adjudicate:** the LLM reads both experts and chooses fake, real, or uncertain.
- **Explain:** the LLM explains a fixed fusion-model verdict without changing it.

A local [Ollama](https://ollama.com/) server running Llama 3.1 is assumed by default.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/BushraFatima17/FND_CUE_Research.git
cd FND_CUE_Research
```

### 2. Create a Python Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

The project does not include a committed dependency file. Install the main libraries used by the scripts:

```bash
pip install pandas numpy scikit-learn joblib pillow shap transformers torch requests vaderSentiment
```

## Download Dataset

Download the Fakeeddit dataset from the link below
https://github.com/entitize/Fakeddit

Open this link go to readme, go to the section "Download Text & Metadata" and click the link and from there download the multimodal dataset.
For images, go to the section "Download image data" and download the data by clicking on the link.

## Data Preparation

Place the Fakeddit TSV files in the repository working directory:

```text
multimodal_train.tsv
multimodal_validate.tsv
multimodal_test_public.tsv
```

Then create splits:

```bash
cd FND_CUE_Research
python make_splits.py
```
For extracting images 
```bash
python extract_images_vt.py
```

## Running the Pipeline

### Extract Text Features

```bash
python text_features.py
```

### Extract Image Features

```bash
python image_features.py 
```

### Extract CLIP Features

```bash
python clip_features.py 
```

A CUDA-enabled PyTorch installation is recommended for CLIP extraction.

### Train the Expert Models

```bash
python train_forests.py --no-image-meta --tag _nometa
```

This writes models to `models/` and test and validation predictions to `predictions/`.

### Extract Expert Evidence

```bash
python evidence_extract.py --fake-label 0 --tag _nometa
```

The `0` label is confirmed as FAKE by `check_labels.py`.

### Train and Evaluate Fusion Models

```bash
python fusion.py  
python fusion.py --stacker logistic --tag _nometa
```

The default stacker is the decision tree.


## Using the Local LLM

Start Ollama and install the default model:

```bash
ollama pull llama3.1:8b
ollama serve
```

### Adjudication Mode

```bash
python llm_adjudicate.py 
```
The default mode is adjudicate.

Useful variants:

```bash
python llm_adjudicate.py --confidence hide
python llm_adjudicate.py --prompt calibrated
```

Analyze the adjudication results:

```bash
python analyze_llm.py --llm llm/<your-result-file>.jsonl --show 5
```

### Fusion Explanation Mode

For tree stacker
```bash
python llm_adjudicate.py --mode explain --evidence evidence/test_fusion_tree_nometa.jsonl
```

For Logistic stacker
```bash
python llm_adjudicate.py --mode explain --evidence evidence/test_fusion_logistic_nometa.jsonl
```

Check the quality of generated explanations:

```bash
python check_explanations.py  --show 5
```

### Evaluate All Available Models

```bash
python evaluate_all.py --tag _nometa
```

This evaluates text, visual, all-feature, average, fusion, and LLM predictions on the same posts where possible.


## Reproducibility

The scripts use fixed seeds where applicable, including:

- Split generation: seed `17`
- Random-forest and fusion training: seed `17`
- CLIP and LLM result ordering: seed `17`

For consistent runs, use the `_nometa` tag and keep the same split, feature, and model directories.


# Banking Intent and Slot Classification

This project implements a dual-model approach for banking domain natural language understanding, combining intent classification and slot tagging to process customer queries in the banking sector.

## Overview

The system uses two transformer-based models:
1. **Intent Classification** - Categorizes customer queries into 77 different banking intents
2. **Slot Tagging** - Extracts relevant entities (amounts, products) from the queries

The project is built using the Hugging Face Transformers library and trained on the Banking77 dataset.

## Project Structure

```
banking_data/
├── data/
│   ├── train.csv          # Training data with text and intent labels
│   ├── test.csv           # Test data for evaluation
│   └── categories.json    # List of all intent categories
├── artifacts/             # Trained models and checkpoints
│   ├── intent_model/      # Final intent classification model
│   ├── slot_model/        # Final slot tagging model
│   ├── intent_ckpt/       # Intent model training checkpoints
│   └── slot_ckpt/         # Slot model training checkpoints
├── train_intent_and_slots.py  # Training script for both models
├── inference.py           # Inference script for predictions
├── requirements.txt       # Project dependencies
└── README.md             # This file
```

## Installation

1. Clone the repository:
```bash
git clone <gh repo clone PolyAI-LDN/task-specific-datasets>
cd banking_data
```

2. Create a virtual environment (recommended):
```bash
python -m venv nlp_env
source nlp_env/bin/activate  # On Windows: nlp_env\Scripts\activate
```

3. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Models

To train both intent classification and slot tagging models:

```bash
python train_intent_and_slots.py
```

This will:
- Load the training and test data from the `data/` directory
- Train a DistilBERT model for intent classification
- Train a DistilBERT model for slot tagging with synthetic BIO labels
- Save the trained models to the `artifacts/` directory
- Display evaluation metrics on the test set

### Making Predictions

To use the trained models for inference:

```bash
python inference.py
```

This will run the inference on several example queries and display the results in JSON format.

You can also use the `predict()` function in your own code:

```python
from inference import predict

result = predict("I still haven't received my card, it's been a week.")
print(result)
```

Example output:
```json
{
  "intent": "card_arrival",
  "top_intents": [
    ["card_arrival", 0.95],
    ["lost_or_stolen_card", 0.03],
    ["card_delivery_estimate", 0.02]
  ],
  "slots": {
    "PRODUCT": ["card"]
  },
  "confidence": 0.95
}
```

## Model Details

### Intent Classification
- **Model**: DistilBERT-base-uncased
- **Task**: Multi-class classification (77 intents)
- **Output**: Intent category with confidence score and top-k alternatives

### Slot Tagging
- **Model**: DistilBERT-base-uncased
- **Task**: Token classification with BIO tagging
- **Slots**: AMOUNT (monetary values), PRODUCT (banking products)
- **Labels**: O, B-AMOUNT, I-AMOUNT, B-PRODUCT, I-PRODUCT

## Data

The project uses the Banking77 dataset which contains:
- 77 different banking intents
- Customer queries in English
- Training and test splits

The slot labels are generated synthetically using pattern matching:
- **AMOUNT**: Numbers and monetary values
- **PRODUCT**: Banking-related keywords (account, card, credit, loan, etc.)

## Features

- **Fallback Mechanism**: Automatically falls back to "fallback_to_human" when confidence is low
- **Confidence Thresholds**: Configurable thresholds for intent classification
- **Top-K Predictions**: Returns multiple intent predictions with confidence scores
- **BIO Tagging**: Proper handling of multi-word entities in slot extraction
- **Subword Tokenization**: Correct alignment of predictions with original text

## Configuration

Key parameters in `inference.py`:
- `DEFAULT_FALLBACK_THRESHOLD`: Minimum confidence to avoid fallback (default: 0.6)
- `DEFAULT_TOP_K`: Number of top intents to return (default: 3)
- `DEFAULT_CONFIDENCE_MARGIN`: Minimum margin between top intents (default: 0.15)

## Requirements

See `requirements.txt` for the complete list of dependencies. Key packages include:
# -----------------------------
# Core ML / NLP Libraries
# -----------------------------
transformers==4.40.1
datasets==2.19.1
tokenizers==0.19.1
seqeval==1.2.2

# -----------------------------
# PyTorch (CPU version - stable)
# -----------------------------
torch==2.2.0
torchaudio==2.2.0
torchvision==0.17.0

# -----------------------------
# Classical ML for Baseline Model
# -----------------------------
scikit-learn==1.4.2

# -----------------------------
# Data Processing
# -----------------------------
pandas==2.2.2
numpy==1.26.4
pyarrow==15.0.0

# -----------------------------
# Utility Libraries
# -----------------------------
tqdm==4.66.2
requests==2.31.0
fsspec==2023.10.0
aiohttp==3.9.3

# -----------------------------
# Fix protobuf issues (important)
# -----------------------------
protobuf==3.20.3

# -----------------------------
# Trainer dependency
# -----------------------------
accelerate==0.30.1


## Notes

- The models are trained on CPU-compatible versions of PyTorch for broader compatibility
- GPU acceleration will be automatically detected and used if available
- The slot tagging uses synthetic labels generated from patterns - for production use, consider using manually annotated slot data
- The fallback mechanism helps handle out-of-domain queries or low-confidence predictions


# Attention-Visualizer-for-Machine-Translation# Task 3 — English-to-French NMT with Bahdanau Attention

An English-to-French Neural Machine Translation (NMT) system built with TensorFlow/Keras using a Bidirectional GRU encoder, Bahdanau additive attention, and a GRU decoder, paired with a Flask web interface for interactive attention heatmap visualization.

## Project Structure

```text
task3/
├── data/                   # Downloaded Tatoeba/Anki English-French dataset (fra.txt)
├── models/                 # Saved weights, tokenizers, config, training history, and BLEU metrics
├── plots/                  # Generated loss curve and attention heatmap PNGs
├── static/                 # Frontend CSS and JavaScript for interactive attention heatmaps
├── templates/              # Flask HTML template
├── app.py                  # Flask server and /api/translate endpoint
├── train.py                # End-to-end download, preprocessing, training, evaluation, and plotting
├── requirements.txt        # Python dependencies
├── README.md               # Installation and execution instructions
└── report.md               # Technical report and actual experimental results
```

## Installation

1. Navigate to the `task3` directory:
   ```bash
   cd task3
   ```

2. (Optional) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Execution

### 1. Train & Evaluate the Model

`train.py` downloads `fra-eng.zip` into `data/` if `data/fra.txt` is not already present, splits the dataset into train/validation/test sets before fitting tokenizers, trains the Seq2Seq + Bahdanau Attention model, computes test-set BLEU scores, and saves artifacts to `models/` and plots to `plots/`.

```bash
python train.py
```

Key optional CLI flags supported by `train.py`:
- `--max-pairs` (default `20000`)
- `--batch-size` (default `128`)
- `--epochs` (default `20`)
- `--lr` (default `1.2e-3`)
- `--patience` (default `5`)
- `--resume` (resume from existing `models/seq2seq.weights.h5` and `models/history.json`)

### 2. Run the Interactive Web App

Start the Flask server using the saved artifacts in `models/`:

```bash
python app.py
```

Or with Gunicorn:

```bash
gunicorn -b 0.0.0.0:5000 app:app
```

Endpoints:
- `GET /`: Interactive web UI (`templates/index.html`) to translate English sentences and inspect token-level attention heatmaps.
- `GET /health`: Health check reporting model readiness and configured max sequence lengths.
- `POST /api/translate`: Accepts `{"text": "<English sentence>"}` and returns the French translation, source/target tokens, and attention weight matrix.

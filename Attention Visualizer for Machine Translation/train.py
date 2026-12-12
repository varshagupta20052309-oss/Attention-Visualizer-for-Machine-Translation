"""Training, evaluation, and shared model definitions for English-to-French NMT with Bahdanau Attention."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import requests
import tensorflow as tf
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json

# Reproducibility seed
SEED = 42

# Dataset configuration
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/fra-eng.zip"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
OOV_TOKEN = "<unk>"

# Default paths relative to task3/
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "plots"


def set_global_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def clean_text(text: str) -> str:
    """Normalize text while preserving French diacritics and separating punctuation."""
    text = unicodedata.normalize("NFC", text.strip().lower())
    text = (
        text.replace("\u202f", " ")
        .replace("\xa0", " ")
        .replace("’", "'")
        .replace("‘", "'")
    )
    text = re.sub(r"([?.!,;:])", r" \1 ", text)
    text = re.sub(r"(['])", r"\1 ", text)
    text = re.sub(r"[^a-zàâäçéèêëîïôöùûüÿœæ0-9?.!,;:'\- ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detokenize_french(tokens: List[str]) -> str:
    """Convert generated French token list back into readable text."""
    text = " ".join(tokens)
    text = re.sub(r"'\s+", "'", text)
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def download_dataset(data_dir: Path = DATA_DIR) -> Path:
    """Download and extract the English-French dataset if unavailable locally."""
    data_dir.mkdir(parents=True, exist_ok=True)
    txt_path = data_dir / "fra.txt"
    if txt_path.exists() and txt_path.stat().st_size > 0:
        return txt_path

    zip_path = data_dir / "fra-eng.zip"
    print(f"Downloading dataset from {DATA_URL} ...")
    response = requests.get(DATA_URL, stream=True, timeout=60)
    response.raise_for_status()
    with open(zip_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    if not txt_path.exists():
        raise FileNotFoundError(f"Expected extracted corpus at {txt_path}")
    return txt_path


def load_and_split_dataset(
    txt_path: Path,
    max_pairs: int = 20000,
    min_tokens: int = 2,
    max_src_tokens: int = 13,
    max_tgt_tokens: int = 15,
    seed: int = SEED,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    """Load, clean, deduplicate, filter, and split pairs into train/val/test BEFORE fitting tokenizers."""
    pairs: List[Tuple[str, str]] = []
    seen = set()

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            en = clean_text(parts[0])
            fr = clean_text(parts[1])
            if not en or not fr:
                continue
            en_tokens = en.split()
            fr_tokens = fr.split()
            if (
                min_tokens <= len(en_tokens) <= max_src_tokens
                and min_tokens <= len(fr_tokens) <= max_tgt_tokens
            ):
                pair = (en, fr)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)

    if len(pairs) < 10000:
        raise ValueError(f"Expected at least 10,000 valid pairs, found {len(pairs)}")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    if max_pairs and max_pairs < len(pairs):
        pairs = pairs[:max_pairs]

    en_all = [p[0] for p in pairs]
    fr_all = [f"{START_TOKEN} {p[1]} {END_TOKEN}" for p in pairs]

    # 80% train, 10% validation, 10% test
    train_en, temp_en, train_fr, temp_fr = train_test_split(
        en_all, fr_all, test_size=0.2, random_state=seed
    )
    val_en, test_en, val_fr, test_fr = train_test_split(
        temp_en, temp_fr, test_size=0.5, random_state=seed
    )
    return train_en, val_en, test_en, train_fr, val_fr, test_fr


def fit_tokenizers(
    train_en: List[str],
    train_fr: List[str],
    max_vocab_src: int = 5000,
    max_vocab_tgt: int = 6000,
) -> Tuple[Tokenizer, Tokenizer]:
    """Fit source and target tokenizers exclusively on the training split."""
    eng_tokenizer = Tokenizer(num_words=max_vocab_src, filters="", oov_token=OOV_TOKEN)
    eng_tokenizer.fit_on_texts(train_en)

    fra_tokenizer = Tokenizer(num_words=max_vocab_tgt, filters="", oov_token=OOV_TOKEN)
    fra_tokenizer.fit_on_texts(train_fr)
    return eng_tokenizer, fra_tokenizer


def encode_and_pad(
    texts: List[str], tokenizer: Tokenizer, max_len: int
) -> np.ndarray:
    """Convert text sentences to padded integer sequences."""
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


class Encoder(tf.keras.layers.Layer):
    """Bidirectional GRU encoder that masks padded source positions."""

    def __init__(
        self, vocab_size: int, embedding_dim: int, enc_units: int, dropout_rate: float = 0.2
    ):
        super().__init__()
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.bi_gru = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(
                enc_units // 2,
                return_sequences=True,
                return_state=True,
            )
        )
        self.state_proj = tf.keras.layers.Dense(enc_units, activation="tanh")

    def call(
        self, x: tf.Tensor, training: bool = False
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        src_mask = tf.cast(tf.not_equal(x, 0), tf.float32)
        emb = self.dropout(self.embedding(x), training=training)
        enc_out, fwd_state, bwd_state = self.bi_gru(emb, training=training)
        # Zero out padding positions so padded encoder steps carry no residual signal
        enc_out = enc_out * tf.expand_dims(src_mask, axis=-1)
        init_state = self.state_proj(tf.concat([fwd_state, bwd_state], axis=-1))
        return enc_out, init_state, src_mask


class BahdanauAttention(tf.keras.layers.Layer):
    """Additive Bahdanau attention with padding-token masking."""

    def __init__(self, attn_units: int):
        super().__init__()
        self.w_keys = tf.keras.layers.Dense(attn_units)
        self.w_query = tf.keras.layers.Dense(attn_units)
        self.v = tf.keras.layers.Dense(1)

    def project_keys(self, enc_outputs: tf.Tensor) -> tf.Tensor:
        """Precompute encoder key projections once per sequence."""
        return self.w_keys(enc_outputs)

    def call(
        self,
        query: tf.Tensor,
        enc_outputs: tf.Tensor,
        src_mask: tf.Tensor,
        projected_keys: tf.Tensor | None = None,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        keys = projected_keys if projected_keys is not None else self.w_keys(enc_outputs)
        query_expanded = tf.expand_dims(self.w_query(query), axis=1)
        scores = tf.squeeze(self.v(tf.nn.tanh(keys + query_expanded)), axis=-1)
        # Mask padding positions before softmax
        scores = scores + (1.0 - src_mask) * (-1e9)
        attention_weights = tf.nn.softmax(scores, axis=-1)
        context_vector = tf.einsum("bs,bsd->bd", attention_weights, enc_outputs)
        return context_vector, attention_weights


class Decoder(tf.keras.layers.Layer):
    """Attention-equipped GRU decoder with a Softmax vocabulary output layer."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        dec_units: int,
        attn_units: int,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.attention = BahdanauAttention(attn_units)
        self.gru_cell = tf.keras.layers.GRUCell(dec_units)
        self.bottleneck = tf.keras.layers.Dense(embedding_dim)
        self.out_proj = tf.keras.layers.Dense(vocab_size)
        self.softmax = tf.keras.layers.Softmax()

    def step(
        self,
        dec_token: tf.Tensor,
        prev_state: tf.Tensor,
        enc_outputs: tf.Tensor,
        src_mask: tf.Tensor,
        projected_keys: tf.Tensor | None = None,
        training: bool = False,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Run a single decoding step and return token probabilities, next state, and attention."""
        emb = self.dropout(self.embedding(dec_token), training=training)
        context_vector, attn_weights = self.attention(
            prev_state, enc_outputs, src_mask, projected_keys=projected_keys
        )
        rnn_input = tf.concat([emb, context_vector], axis=-1)
        rnn_out, [next_state] = self.gru_cell(
            rnn_input, [prev_state], training=training
        )
        combined = tf.concat([rnn_out, context_vector], axis=-1)
        hidden = self.dropout(self.bottleneck(combined), training=training)
        probs = self.softmax(self.out_proj(hidden))
        return probs, next_state, attn_weights

    def call_sequence(
        self,
        dec_inputs: tf.Tensor,
        init_state: tf.Tensor,
        enc_outputs: tf.Tensor,
        src_mask: tf.Tensor,
        training: bool = False,
    ) -> tf.Tensor:
        """Teacher-forced sequence decoding returning probabilities [batch, tgt_len, vocab]."""
        emb_seq = self.dropout(self.embedding(dec_inputs), training=training)
        projected_keys = self.attention.project_keys(enc_outputs)
        state = init_state
        seq_len = dec_inputs.shape[1]
        step_features = []

        for t in range(seq_len):
            context_vector, _ = self.attention(
                state, enc_outputs, src_mask, projected_keys=projected_keys
            )
            rnn_input = tf.concat([emb_seq[:, t, :], context_vector], axis=-1)
            rnn_out, [state] = self.gru_cell(rnn_input, [state], training=training)
            step_features.append(tf.concat([rnn_out, context_vector], axis=-1))

        stacked = tf.stack(step_features, axis=1)
        hidden = self.dropout(self.bottleneck(stacked), training=training)
        probs = self.softmax(self.out_proj(hidden))
        return probs


class Seq2SeqAttentionModel(tf.keras.Model):
    """Encoder-decoder sequence-to-sequence model with Bahdanau attention."""

    def __init__(self, config: Dict):
        super().__init__()
        self.config_dict = config
        self.encoder = Encoder(
            vocab_size=config["src_vocab_size"],
            embedding_dim=config["embedding_dim"],
            enc_units=config["units"],
            dropout_rate=config["dropout_rate"],
        )
        self.decoder = Decoder(
            vocab_size=config["tgt_vocab_size"],
            embedding_dim=config["embedding_dim"],
            dec_units=config["units"],
            attn_units=config["attn_units"],
            dropout_rate=config["dropout_rate"],
        )

    def build(self, input_shape) -> None:
        enc_shape, dec_shape = input_shape
        dummy_enc = tf.zeros((1, int(enc_shape[1])), dtype=tf.int32)
        dummy_dec = tf.zeros((1, int(dec_shape[1])), dtype=tf.int32)
        _ = self.call((dummy_enc, dummy_dec), training=False)
        super().build(input_shape)

    def call(
        self,
        inputs: Tuple[tf.Tensor, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        enc_in, dec_in = inputs
        enc_outputs, init_state, src_mask = self.encoder(enc_in, training=training)
        return self.decoder.call_sequence(
            dec_in, init_state, enc_outputs, src_mask, training=training
        )


def masked_loss(y_true: tf.Tensor, probs: tf.Tensor) -> tf.Tensor:
    """Compute cross-entropy loss while ignoring <pad> target tokens (index 0)."""
    per_token_loss = tf.keras.losses.sparse_categorical_crossentropy(
        y_true, probs, from_logits=False
    )
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    return tf.reduce_sum(per_token_loss * mask) / (tf.reduce_sum(mask) + 1e-8)


def build_and_init_model(config: Dict) -> Seq2SeqAttentionModel:
    """Construct the model and initialize its variables with a dummy forward pass."""
    model = Seq2SeqAttentionModel(config)
    dummy_src = tf.zeros((1, config["max_src_len"]), dtype=tf.int32)
    dummy_tgt = tf.zeros((1, config["max_tgt_len"] - 1), dtype=tf.int32)
    _ = model((dummy_src, dummy_tgt), training=False)
    return model


def translate_sentence(
    sentence: str,
    model: Seq2SeqAttentionModel,
    eng_tokenizer: Tokenizer,
    fra_tokenizer: Tokenizer,
    config: Dict,
) -> Dict:
    """Translate a single English sentence and return tokens and actual attention weights."""
    cleaned = clean_text(sentence)
    if not cleaned:
        return {
            "source_text": sentence,
            "cleaned_source": "",
            "translation": "",
            "source_tokens": [],
            "target_tokens": [],
            "attention": [],
        }

    max_src_len = config["max_src_len"]
    max_tgt_len = config["max_tgt_len"]
    start_id = config["start_id"]
    end_id = config["end_id"]

    raw_tokens = cleaned.split()[:max_src_len]
    oov_id = eng_tokenizer.word_index.get(OOV_TOKEN, 1)
    src_ids = [
        eng_tokenizer.word_index.get(tok, oov_id)
        if eng_tokenizer.word_index.get(tok, oov_id) < config["src_vocab_size"]
        else oov_id
        for tok in raw_tokens
    ]
    # Keep display source tokens matching what was encoded
    src_padded = pad_sequences([src_ids], maxlen=max_src_len, padding="post")
    enc_input = tf.convert_to_tensor(src_padded, dtype=tf.int32)

    enc_outputs, state, src_mask = model.encoder(enc_input, training=False)
    projected_keys = model.decoder.attention.project_keys(enc_outputs)

    index_word = {
        idx: word
        for word, idx in fra_tokenizer.word_index.items()
        if idx < config["tgt_vocab_size"]
    }

    dec_token = tf.constant([start_id], dtype=tf.int32)
    target_tokens: List[str] = []
    attention_rows: List[List[float]] = []
    n_src = len(raw_tokens)

    for _ in range(max_tgt_len - 1):
        probs, state, attn_weights = model.decoder.step(
            dec_token,
            state,
            enc_outputs,
            src_mask,
            projected_keys=projected_keys,
            training=False,
        )
        next_id = int(tf.argmax(probs[0], axis=-1).numpy())
        if next_id == end_id or next_id == 0:
            break
        word = index_word.get(next_id, OOV_TOKEN)
        target_tokens.append(word)
        row_weights = attn_weights[0, :n_src].numpy().tolist()
        attention_rows.append([round(float(w), 6) for w in row_weights])
        dec_token = tf.constant([next_id], dtype=tf.int32)

    return {
        "source_text": sentence,
        "cleaned_source": cleaned,
        "translation": detokenize_french(target_tokens),
        "source_tokens": raw_tokens,
        "target_tokens": target_tokens,
        "attention": attention_rows,
    }


def batch_greedy_translate(
    src_padded: np.ndarray,
    model: Seq2SeqAttentionModel,
    fra_tokenizer: Tokenizer,
    config: Dict,
    batch_size: int = 128,
) -> List[List[str]]:
    """Fast batched greedy decoding for test-set BLEU evaluation."""
    start_id = config["start_id"]
    end_id = config["end_id"]
    max_tgt_len = config["max_tgt_len"]
    index_word = {
        idx: word
        for word, idx in fra_tokenizer.word_index.items()
        if idx < config["tgt_vocab_size"]
    }

    predictions: List[List[str]] = []
    n_samples = len(src_padded)

    for start_idx in range(0, n_samples, batch_size):
        batch_src = tf.convert_to_tensor(
            src_padded[start_idx : start_idx + batch_size], dtype=tf.int32
        )
        cur_bs = int(batch_src.shape[0])
        enc_outputs, state, src_mask = model.encoder(batch_src, training=False)
        projected_keys = model.decoder.attention.project_keys(enc_outputs)

        dec_token = tf.fill([cur_bs], start_id)
        finished = np.zeros(cur_bs, dtype=bool)
        batch_tokens: List[List[str]] = [[] for _ in range(cur_bs)]

        for _ in range(max_tgt_len - 1):
            probs, state, _ = model.decoder.step(
                dec_token,
                state,
                enc_outputs,
                src_mask,
                projected_keys=projected_keys,
                training=False,
            )
            pred_ids = tf.argmax(probs, axis=-1).numpy()
            for i in range(cur_bs):
                if finished[i]:
                    continue
                pid = int(pred_ids[i])
                if pid == end_id or pid == 0:
                    finished[i] = True
                else:
                    batch_tokens[i].append(index_word.get(pid, OOV_TOKEN))
            if finished.all():
                break
            dec_token = tf.convert_to_tensor(pred_ids, dtype=tf.int32)

        predictions.extend(batch_tokens)

    return predictions


def save_artifacts(
    model: Seq2SeqAttentionModel,
    eng_tokenizer: Tokenizer,
    fra_tokenizer: Tokenizer,
    config: Dict,
    history: Dict[str, List[float]],
    models_dir: Path = MODELS_DIR,
) -> None:
    """Save trained weights, tokenizers, config, and training history."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(models_dir / "seq2seq.weights.h5"))

    with open(models_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with open(models_dir / "eng_tokenizer.json", "w", encoding="utf-8") as f:
        f.write(eng_tokenizer.to_json())

    with open(models_dir / "fra_tokenizer.json", "w", encoding="utf-8") as f:
        f.write(fra_tokenizer.to_json())

    with open(models_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def load_artifacts(
    models_dir: Path = MODELS_DIR,
) -> Tuple[Seq2SeqAttentionModel, Tokenizer, Tokenizer, Dict]:
    """Load saved config, tokenizers, and trained model weights."""
    with open(models_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(models_dir / "eng_tokenizer.json", "r", encoding="utf-8") as f:
        eng_tokenizer = tokenizer_from_json(f.read())

    with open(models_dir / "fra_tokenizer.json", "r", encoding="utf-8") as f:
        fra_tokenizer = tokenizer_from_json(f.read())

    model = build_and_init_model(config)
    model.load_weights(str(models_dir / "seq2seq.weights.h5"))
    return model, eng_tokenizer, fra_tokenizer, config


def plot_training_curves(
    history: Dict[str, List[float]], plots_dir: Path = PLOTS_DIR
) -> None:
    """Save training and validation loss curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Training Loss")
    ax.plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Validation Loss")
    ax.set_title("Seq2Seq + Bahdanau Attention Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked Sparse Categorical Cross-Entropy")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "loss_curve.png")
    plt.close(fig)


def plot_sample_heatmaps(
    samples: List[Dict], plots_dir: Path = PLOTS_DIR
) -> None:
    """Generate a multi-panel figure showing sample attention heatmaps on test sentences."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    valid = [s for s in samples if s["source_tokens"] and s["target_tokens"]]
    if not valid:
        return

    n = len(valid)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.8 * rows), dpi=150)
    axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        item = valid[idx]
        attn = np.array(item["attention"], dtype=np.float32)
        im = ax.imshow(attn, cmap="viridis", aspect="auto", vmin=0.0, vmax=max(0.5, float(attn.max())))
        ax.set_xticks(range(len(item["source_tokens"])))
        ax.set_xticklabels(item["source_tokens"], rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(len(item["target_tokens"])))
        ax.set_yticklabels(item["target_tokens"], fontsize=9)
        ax.set_xlabel("Source (English)")
        ax.set_ylabel("Generated Target (French)")
        ax.set_title(f"\"{item['source_text']}\" -> \"{item['translation']}\"", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Bahdanau Attention Heatmaps on Unseen Test Sentences", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(plots_dir / "sample_attention_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model: Seq2SeqAttentionModel,
    eng_tokenizer: Tokenizer,
    fra_tokenizer: Tokenizer,
    test_en: List[str],
    test_fr: List[str],
    config: Dict,
    plots_dir: Path = PLOTS_DIR,
    models_dir: Path = MODELS_DIR,
) -> Dict:
    """Compute corpus BLEU scores on unseen test sentences and generate sample heatmaps."""
    test_src = encode_and_pad(test_en, eng_tokenizer, config["max_src_len"])
    pred_tokens_list = batch_greedy_translate(test_src, model, fra_tokenizer, config)

    references = []
    hypotheses = []
    for ref_str, hyp_tokens in zip(test_fr, pred_tokens_list):
        ref_tokens = [
            tok for tok in ref_str.split() if tok not in (START_TOKEN, END_TOKEN)
        ]
        references.append([ref_tokens])
        hypotheses.append(hyp_tokens)

    smooth = SmoothingFunction().method1
    bleu1 = corpus_bleu(references, hypotheses, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = corpus_bleu(references, hypotheses, weights=(1 / 3, 1 / 3, 1 / 3, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    # Select 4 diverse unseen test examples (varying lengths)
    sorted_indices = sorted(range(len(test_en)), key=lambda i: len(test_en[i].split()))
    pick_positions = [
        int(0.15 * len(sorted_indices)),
        int(0.40 * len(sorted_indices)),
        int(0.65 * len(sorted_indices)),
        int(0.85 * len(sorted_indices)),
    ]
    sample_translations = []
    for pos in pick_positions:
        idx = sorted_indices[pos]
        ref_clean = detokenize_french(
            [t for t in test_fr[idx].split() if t not in (START_TOKEN, END_TOKEN)]
        )
        res = translate_sentence(test_en[idx], model, eng_tokenizer, fra_tokenizer, config)
        res["reference"] = ref_clean
        sample_translations.append(res)

    plot_sample_heatmaps(sample_translations, plots_dir=plots_dir)

    metrics = {
        "test_samples": len(test_en),
        "bleu_1": round(float(bleu1) * 100, 2),
        "bleu_2": round(float(bleu2) * 100, 2),
        "bleu_3": round(float(bleu3) * 100, 2),
        "bleu_4": round(float(bleu4) * 100, 2),
        "sample_translations": sample_translations,
    }
    with open(models_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def train(args: argparse.Namespace) -> None:
    """End-to-end data prep, training, evaluation, and artifact saving."""
    set_global_seed(SEED)
    txt_path = download_dataset(DATA_DIR)
    train_en, val_en, test_en, train_fr, val_fr, test_fr = load_and_split_dataset(
        txt_path,
        max_pairs=args.max_pairs,
        seed=SEED,
    )
    print(
        f"Dataset splits -> Train: {len(train_en)}, Val: {len(val_en)}, Test: {len(test_en)}"
    )

    eng_tokenizer, fra_tokenizer = fit_tokenizers(
        train_en,
        train_fr,
        max_vocab_src=args.max_vocab_src,
        max_vocab_tgt=args.max_vocab_tgt,
    )

    src_vocab_size = min(args.max_vocab_src, len(eng_tokenizer.word_index) + 1)
    tgt_vocab_size = min(args.max_vocab_tgt, len(fra_tokenizer.word_index) + 1)
    max_src_len = max(len(s.split()) for s in train_en)
    max_tgt_len = max(len(s.split()) for s in train_fr)

    config = {
        "seed": SEED,
        "max_pairs": args.max_pairs,
        "train_size": len(train_en),
        "val_size": len(val_en),
        "test_size": len(test_en),
        "src_vocab_size": src_vocab_size,
        "tgt_vocab_size": tgt_vocab_size,
        "max_src_len": max_src_len,
        "max_tgt_len": max_tgt_len,
        "embedding_dim": args.embedding_dim,
        "units": args.units,
        "attn_units": args.attn_units,
        "dropout_rate": args.dropout,
        "batch_size": args.batch_size,
        "start_id": fra_tokenizer.word_index[START_TOKEN],
        "end_id": fra_tokenizer.word_index[END_TOKEN],
    }
    print(
        f"Vocab -> EN: {src_vocab_size}, FR: {tgt_vocab_size} | "
        f"MaxLen -> EN: {max_src_len}, FR: {max_tgt_len}"
    )

    x_train = encode_and_pad(train_en, eng_tokenizer, max_src_len)
    y_train = encode_and_pad(train_fr, fra_tokenizer, max_tgt_len)
    x_val = encode_and_pad(val_en, eng_tokenizer, max_src_len)
    y_val = encode_and_pad(val_fr, fra_tokenizer, max_tgt_len)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train[:, :-1], y_train[:, 1:]))
        .shuffle(len(x_train), seed=SEED, reshuffle_each_iteration=True)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val[:, :-1], y_val[:, 1:]))
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_and_init_model(config)
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)

    @tf.function
    def train_step(enc_in: tf.Tensor, dec_in: tf.Tensor, dec_target: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            probs = model((enc_in, dec_in), training=True)
            loss = masked_loss(dec_target, probs)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 2.0)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def val_step(enc_in: tf.Tensor, dec_in: tf.Tensor, dec_target: tf.Tensor) -> tf.Tensor:
        probs = model((enc_in, dec_in), training=False)
        return masked_loss(dec_target, probs)

    history_path = MODELS_DIR / "history.json"
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    patience_lr = 0
    patience_stop = 0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_weights_path = MODELS_DIR / "seq2seq.weights.h5"

    if args.resume and best_weights_path.exists():
        model.load_weights(str(best_weights_path))
        best_val_loss = float(
            np.mean([float(val_step(a, b, c).numpy()) for a, b, c in val_ds])
        )
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                loaded_hist = json.load(f)
            if isinstance(loaded_hist, dict) and "train_loss" in loaded_hist:
                history = loaded_hist
        print(
            f"Resumed checkpoint from {best_weights_path} "
            f"(baseline val_loss={best_val_loss:.4f}, prior epochs={len(history['train_loss'])})"
        )

    start_epoch = len(history["train_loss"]) + 1
    total_epochs = start_epoch + args.epochs - 1

    for epoch in range(start_epoch, total_epochs + 1):
        t0 = time.time()
        train_losses = []
        for enc_b, dec_in_b, dec_tgt_b in train_ds:
            train_losses.append(float(train_step(enc_b, dec_in_b, dec_tgt_b).numpy()))

        val_losses = []
        for enc_b, dec_in_b, dec_tgt_b in val_ds:
            val_losses.append(float(val_step(enc_b, dec_in_b, dec_tgt_b).numpy()))

        epoch_train = float(np.mean(train_losses))
        epoch_val = float(np.mean(val_losses))
        history["train_loss"].append(round(epoch_train, 5))
        history["val_loss"].append(round(epoch_val, 5))

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        elapsed = time.time() - t0
        cur_lr = float(optimizer.learning_rate.numpy())
        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} ({elapsed:.1f}s) | "
            f"lr={cur_lr:.6f} | train_loss={epoch_train:.4f} | val_loss={epoch_val:.4f}"
        )

        if epoch_val < best_val_loss - 1e-4:
            best_val_loss = epoch_val
            patience_lr = 0
            patience_stop = 0
            model.save_weights(str(best_weights_path))
        else:
            patience_lr += 1
            patience_stop += 1
            if patience_lr >= 2:
                new_lr = max(cur_lr * 0.5, 1e-4)
                optimizer.learning_rate.assign(new_lr)
                patience_lr = 0
                print(f"  -> Reduced learning rate to {new_lr:.6f}")
            if patience_stop >= args.patience:
                print(f"  -> Early stopping triggered at epoch {epoch}")
                break

    # Restore best checkpoint before saving final artifacts and evaluating
    model.load_weights(str(best_weights_path))
    save_artifacts(model, eng_tokenizer, fra_tokenizer, config, history, MODELS_DIR)
    plot_training_curves(history, PLOTS_DIR)

    print("Evaluating best model on unseen test set...")
    metrics = evaluate_model(
        model, eng_tokenizer, fra_tokenizer, test_en, test_fr, config, PLOTS_DIR, MODELS_DIR
    )
    print(
        f"Test BLEU-1: {metrics['bleu_1']:.2f} | BLEU-2: {metrics['bleu_2']:.2f} | "
        f"BLEU-3: {metrics['bleu_3']:.2f} | BLEU-4: {metrics['bleu_4']:.2f}"
    )
    for item in metrics["sample_translations"]:
        print(
            f"  EN: {item['source_text']}\n"
            f"  REF: {item['reference']}\n"
            f"  PRED: {item['translation']}\n"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train English-French Attention Seq2Seq model.")
    parser.add_argument("--max-pairs", type=int, default=20000)
    parser.add_argument("--max-vocab-src", type=int, default=5000)
    parser.add_argument("--max-vocab-tgt", type=int, default=6000)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--units", type=int, default=192)
    parser.add_argument("--attn-units", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

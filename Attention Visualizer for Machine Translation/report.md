# Task 3 Report — English-to-French NMT with Bahdanau Attention

## 1. Dataset and Preprocessing

This project uses the **English–French (`fra-eng.zip` / `fra.txt`)** parallel sentence dataset from `https://storage.googleapis.com/download.tensorflow.org/data/fra-eng.zip`.

In `train.py`, sentence pairs are preprocessed and split **before** fitting tokenizers to prevent vocabulary leakage:

1. **Text Cleaning (`clean_text`)**: Lowercases text, applies Unicode NFC normalization, normalizes spaces/apostrophes, separates punctuation (`?.!,;:`) and apostrophes with spaces, and preserves French diacritics (`àâäçéèêëîïôöùûüÿœæ`).
2. **Filtering & Deduplication**: Retains unique pairs with `2 <= len(en_tokens) <= 13` and `2 <= len(fr_tokens) <= 15`, shuffles with fixed seed `42`, and caps at `max_pairs = 20,000`.
3. **Splitting (`80% / 10% / 10%`)**:
   - **Train**: `16,000` sentence pairs
   - **Validation**: `2,000` sentence pairs
   - **Test**: `2,000` sentence pairs
4. **Tokenization & Padding**: Separate Keras `Tokenizer` instances (`filters=""`, `oov_token="<unk>"`) are fitted exclusively on the training split with vocabulary caps `src_vocab_size = 5,000` (English) and `tgt_vocab_size = 6,000` (French). Target sequences are wrapped with `<start>` (id `2`) and `<end>` (id `3`), and padded to `max_src_len = 13` and `max_tgt_len = 17`.

## 2. Model Architecture

The `Seq2SeqAttentionModel` in `train.py` has **2,731,729 trainable parameters** (`10.42 MB`):

- **Encoder (`Encoder`)**:
  - `Embedding(5000, 128)` + `Dropout(0.15)`
  - `Bidirectional(GRU(96, return_sequences=True, return_state=True))` (total `units = 192`, `96` per direction)
  - Padding positions (`x == 0`) are masked to zero in `enc_out`
  - Concatenated forward/backward final states projected via `Dense(192, activation="tanh")` to initialize the decoder state
- **Bahdanau Additive Attention (`BahdanauAttention`)**:
  - `w_keys = Dense(96)`, `w_query = Dense(96)`, `v = Dense(1)`
  - Additive score `v(tanh(keys + query))` with `-1e9` masking on padded source tokens prior to `softmax`
- **Decoder (`Decoder`)**:
  - `Embedding(6000, 128)` + `Dropout(0.15)`
  - Single-layer `GRUCell(192)` receiving concatenated `[embedding, context_vector]`
  - Output projection: `[rnn_out, context_vector]` → `Dense(128)` (`bottleneck`) + `Dropout(0.15)` → `Dense(6000)` → `Softmax`

## 3. Training Configuration and Loss Progression

The saved model artifacts in `models/` were trained using teacher forcing and masked sparse categorical cross-entropy (`masked_loss`, ignoring `<pad>` token ID `0`) with Adam and gradient norm clipping (`2.0`) under the following configuration (`models/config.json`):

- **Batch size**: `128`
- **Embedding dim / Hidden units / Attention units**: `128` / `192` / `96`
- **Dropout rate**: `0.15`
- **Completed epochs**: `10` (recorded in `models/history.json`)

| Epoch | Training Loss | Validation Loss |
| :---: | :---: | :---: |
| 1 | 5.4354 | 4.2561 |
| 2 | 4.1485 | 3.7139 |
| 3 | 3.6591 | 3.3422 |
| 4 | 3.2356 | 2.9972 |
| 5 | 2.8290 | 2.6991 |
| 6 | 2.4862 | 2.5315 |
| 7 | 2.2740 | 2.4265 |
| 8 | 2.0600 | 2.3520 |
| 9 | 1.8838 | 2.2710 |
| 10 | 1.7232 | 2.2574 |

Training loss decreased steadily from `5.4354` to `1.7232` and validation loss decreased monotonically from `4.2561` to `2.2574` across all 10 epochs.

![Training and Validation Loss Curve](plots/loss_curve.png)

## 4. Unseen Test Evaluation & Attention Visualization

Evaluated on the `2,000` unseen test sentences (`models/evaluation_metrics.json`) using batched greedy decoding and NLTK `corpus_bleu` with `SmoothingFunction().method1`:

| Metric | Score |
| :--- | ---: |
| **Test Samples** | 2,000 |
| **BLEU-1** | **48.46** |
| **BLEU-2** | **32.45** |
| **BLEU-3** | **23.18** |
| **BLEU-4** | **16.91** |

### Sample Unseen Test Translations

| Source (English) | Reference (French) | Model Prediction |
| :--- | :--- | :--- |
| `we' re under attack .` | `nous sommes attaquées.` | `nous sommes inquiètes.` |
| `that was a beautiful speech .` | `c'était un beau discours.` | `ce fut une grande décision.` |
| `they accused me of being a liar .` | `ils m'accusèrent d'être un menteur.` | `ils m'a donné une menteuse.` |
| `i hope that what you are eating is healthy .` | `j'espère que ce que tu manges est sain.` | `j'espère que ce que tu as en train de vous en <unk>.` |

The attention heatmaps below (`plots/sample_attention_heatmaps.png`) show meaningful token alignments (e.g., `"we'"` → `"nous"`, `"speech"` → `"décision"`, `"liar"` → `"menteuse"`, `"hope"` → `"espère"`), while also illustrating semantic substitutions and `<unk>` generation on less frequent words.

![Sample Bahdanau Attention Heatmaps](plots/sample_attention_heatmaps.png)

## 5. Interactive Web Application

`app.py` serves the saved model and tokenizers via Flask (`GET /`, `GET /health`, `POST /api/translate`). Verified with Flask's test client against the saved artifacts in `models/`:
- `GET /health` returned HTTP `200` (`{"status": "ok", "model_loaded": true, "max_src_len": 13, "max_tgt_len": 17}`).
- `GET /` returned HTTP `200` (`3,233` bytes).
- `POST /api/translate` with `{"text": "We are under attack."}` returned HTTP `200` with translation `"nous sommes inquiètes."` and per-token attention weights.

## 6. Limitations and Conclusion

- **Vocabulary & Dataset Cap**: Capping the training subset at `20,000` pairs and vocabularies at `5,000` / `6,000` tokens causes out-of-vocabulary `<unk>` tokens on rarer words (e.g., `"healthy"` in the fourth test example) and occasional lexical substitutions (`"inquiètes"` instead of `"attaquées"`).
- **Greedy Decoding**: Inference uses greedy argmax decoding rather than beam search, which limits fluency and BLEU-4 (`16.91`) on longer sentences.
- **Conclusion**: The Bidirectional GRU + Bahdanau Attention Seq2Seq model trained cleanly over 10 epochs (`val_loss = 2.2574`), achieved `48.46` BLEU-1 and `16.91` BLEU-4 on 2,000 unseen test sentences, produced interpretable source-target attention alignments, and integrates directly with the Flask attention visualizer.

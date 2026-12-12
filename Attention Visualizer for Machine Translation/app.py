"""Flask API and web server for English-to-French translation and attention visualization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from flask import Flask, jsonify, render_template, request

from train import MODELS_DIR, load_artifacts, translate_sentence

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

_MODEL_BUNDLE: Optional[Tuple[Any, Any, Any, Dict]] = None


def get_model_bundle() -> Tuple[Any, Any, Any, Dict]:
    """Lazily load and cache the trained model, tokenizers, and configuration."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        _MODEL_BUNDLE = load_artifacts(MODELS_DIR)
    return _MODEL_BUNDLE


@app.route("/", methods=["GET"])
def index():
    """Render the interactive attention visualizer web page."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint reporting model readiness."""
    try:
        _, _, _, config = get_model_bundle()
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "max_src_len": config["max_src_len"],
                "max_tgt_len": config["max_tgt_len"],
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "model_loaded": False, "detail": str(exc)}), 500


@app.route("/api/translate", methods=["POST"])
def api_translate():
    """Translate an English sentence and return French tokens with attention weights."""
    payload = request.get_json(silent=True) or {}
    raw_text = payload.get("text", "")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return jsonify({"error": "Please enter a non-empty English sentence."}), 400

    text = raw_text.strip()[:500]
    model, eng_tokenizer, fra_tokenizer, config = get_model_bundle()
    result = translate_sentence(text, model, eng_tokenizer, fra_tokenizer, config)

    if not result["source_tokens"]:
        return jsonify(
            {"error": "Input contained no valid translatable tokens after cleaning."}
        ), 400

    return jsonify(result)


if __name__ == "__main__":
    # Preload model before serving requests
    get_model_bundle()
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)

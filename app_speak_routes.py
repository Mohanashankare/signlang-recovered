"""
app_speak_routes.py
--------------------
ADD-ON routes for the new "Speak" (Text/Speech -> Sign Avatar) module.

WHERE TO PUT THIS: copy the imports and route functions below into your
existing app.py -- do NOT replace your whole app.py with this file, it's
only the new pieces.

HOW "LOADING THE DATASET" WORKS FOR THIS MODULE
------------------------------------------------
This module has NO separate training step and NO separate dataset format.
It reads directly from the exact same dataset/ folder your LSTM training
already uses:

    dataset/
      help_me/
        sample_001.npy   <-- real recorded hand-motion data
        sample_002.npy
      congratulations/
        sample_001.npy
      ...

Every time you run utils.prepare_isl_csltr_subset.py, or add an example
through the Teach page, you are ALSO growing the vocabulary this new
module can speak -- there is nothing extra to "train". More words in
dataset/ = more words the avatar can sign. That's the entire pipeline.
"""

import os
import random

import numpy as np
from flask import jsonify, render_template, request
from h5py._hl import dataset

import app


# --- Add near your other route definitions in app.py ----------------------


@app.route("/speak")
def speak_page():
    return render_template("speak.html")


def _load_trained_vocabulary():
    """
    Scans dataset/ (the SAME folder used for LSTM training) and returns
    {slug: display_phrase} for every word/phrase that has at least one
    real recorded .npy sample. This *is* the "loading" step for this
    module -- no separate load/train pipeline exists.
    """
    vocab = {}
    if not os.path.isdir(dataset):
        return vocab

    for slug in os.listdir(dataset):
        folder = os.path.join(dataset, slug)
        if not os.path.isdir(folder):
            continue
        has_sample = any(f.endswith(".npy") for f in os.listdir(folder))
        if has_sample:
            vocab[slug] = slug.replace("_", " ")
    return vocab


def _load_landmark_frames(slug):
    """
    Picks one real recorded sample for `slug` and reshapes it from the
    flat (30, 126) array used everywhere else in this project into
    (30 frames, 2 hands, 21 points, [x, y]) -- ready for the browser to
    animate frame-by-frame.
    """
    folder = os.path.join(dataset, slug)
    samples = [f for f in os.listdir(folder) if f.endswith(".npy")]
    if not samples:
        return []

    chosen = random.choice(samples)  # vary which real recording plays each time
    sequence = np.load(os.path.join(folder, chosen))  # shape (30, 126)

    frames = []
    for frame_vec in sequence:
        hands = frame_vec.reshape(2, 21, 3)      # 2 hands x 21 landmarks x (x,y,z)
        frame_points = hands[:, :, :2].tolist()  # drop z, keep (x, y) for 2D drawing
        frames.append(frame_points)
    return frames


@app.route("/api/vocabulary")
def vocabulary():
    """Lists every word/phrase currently available to the Speak module."""
    vocab = _load_trained_vocabulary()
    words = sorted(vocab.values())
    return jsonify({"success": True, "words": words})


@app.route("/api/text-to-sign", methods=["POST"])
def text_to_sign():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400

    vocab = _load_trained_vocabulary()
    if not vocab:
        return jsonify({
            "success": False,
            "error": "No trained vocabulary found. Add examples via the Teach page "
                     "or utils.prepare_isl_csltr_subset first.",
        }), 422

    # Greedy longest-phrase-first matching, so multi-word signs like
    # "thank you so much" are matched as ONE sign instead of being broken
    # into four separate (and likely unknown) single words.
    phrases = sorted(vocab.items(), key=lambda kv: -len(kv[1].split()))
    words = text.lower().split()

    clips = []
    i = 0
    while i < len(words):
        matched = False
        for slug, phrase in phrases:
            plen = len(phrase.split())
            if i + plen <= len(words) and " ".join(words[i:i + plen]) == phrase:
                clips.append({
                    "label": phrase,
                    "found": True,
                    "frames": _load_landmark_frames(slug),
                })
                i += plen
                matched = True
                break
        if not matched:
            clips.append({"label": words[i], "found": False, "frames": None})
            i += 1

    return jsonify({"success": True, "clips": clips})

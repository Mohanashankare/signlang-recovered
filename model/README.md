# model/

This folder holds the trained artifacts the Flask app loads at startup:

| File            | Purpose                                                       |
|------------------|----------------------------------------------------------------|
| `sign_model.h5`  | Trained Keras LSTM model (produced by `utils/train_model.py`)  |
| `labels.pkl`     | Python list of class labels, index-aligned with the model's output layer |

## Demo mode

`sign_model.h5` is **not included** in this repository (trained weights are
project-specific and often too large for version control). Until you add
your own trained model file here, `utils/prediction.py` automatically runs
in **demo mode**: it uses the bundled `labels.pkl` and returns a
deterministic, realistic-looking simulated prediction so the entire
application — UI, video/webcam pipeline, TTS, downloads — works end-to-end
out of the box.

A `badge-demo` indicator appears on the results page whenever the app is
running in demo mode.

## Using your own trained model

1. Prepare a dataset of landmark sequences (see `dataset/README.md`).
2. Run `python -m utils.train_model --dataset dataset/ --epochs 100`.
3. Copy the resulting `sign_model.h5` and `labels.pkl` into this folder.
4. Restart the Flask app — it will detect and load the real model
   automatically (check `GET /api/health` to confirm `"mode": "trained-model"`).

No application code needs to change.

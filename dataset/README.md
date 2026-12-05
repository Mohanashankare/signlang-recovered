# dataset/

This folder is where you place **prepared** training data for
`utils/train_model.py`. It is not the raw video files themselves — it's the
landmark sequences extracted from them.

## Expected layout

```
dataset/
  hello/
    sample_001.npy
    sample_002.npy
  thank_you/
    sample_001.npy
    ...
  please/
    ...
```

- Each **sub-folder name** is a class label (a word or phrase).
- Each **.npy file** inside it is one training example: a NumPy array of
  shape `(30, 126)` — 30 sampled frames × 126 landmark features
  (2 hands × 21 landmarks × 3 coordinates).

## Generating samples from raw videos

If you have raw clips (e.g. from **WLASL** or **ASLLVD**, or your own
recordings), convert each clip to a `.npy` sequence with the same
preprocessing the live app uses:

```python
from utils.video_processing import extract_landmark_sequence_from_video
import numpy as np

sequence, _ = extract_landmark_sequence_from_video("raw_clips/hello/clip_01.mp4")
np.save("dataset/hello/sample_001.npy", sequence)
```

Repeat for every clip, organized by label folder, then run:

```
python -m utils.train_model --dataset dataset/ --epochs 100
```

## Public dataset options

- **WLASL** (Word-Level American Sign Language) — thousands of words, several
  clips per word.
- **ASLLVD** (ASL Lexicon Video Dataset) — Boston University's lexicon corpus.
- **Custom** — record your own signers for the exact vocabulary you need;
  usually gives the best accuracy for a small, specific vocabulary.

Respect each dataset's license and usage terms before training on it.

"""
train_model.py
--------------

Train the sign-language LSTM model using prepared
normalized landmark sequences.

Dataset structure:

dataset/
    congratulations/
        sample_001.npy
        sample_002.npy

    help_me/
        sample_001.npy
        sample_002.npy

Each .npy file must have shape:

    (30, 126)

The same preprocessing used for prediction MUST be used
when creating these .npy files.
"""

import argparse
import os
import pickle
import random

import numpy as np

from sklearn.model_selection import train_test_split

import tensorflow as tf

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    Input,
)

from tensorflow.keras.models import Sequential

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.utils import to_categorical

from utils.hand_tracking import (
    FEATURE_VECTOR_SIZE,
)

from utils.video_processing import (
    SEQUENCE_LENGTH,
)


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

MODEL_FILENAME = "sign_model.keras"

RANDOM_SEED = 42


# -------------------------------------------------------------------
# Reproducibility
# -------------------------------------------------------------------

def set_seed(seed=RANDOM_SEED):
    """
    Make training more reproducible.
    """

    random.seed(seed)

    np.random.seed(seed)

    tf.random.set_seed(seed)


# -------------------------------------------------------------------
# Load dataset
# -------------------------------------------------------------------

def load_dataset(dataset_dir: str):
    """
    Load all valid .npy sequences.

    Each folder is treated as one class.

    Returns:

        X:
            (samples, 30, 126)

        y:
            integer labels

        labels:
            class names
    """

    if not os.path.isdir(dataset_dir):

        raise RuntimeError(
            f"Dataset directory does not exist: "
            f"{dataset_dir}"
        )

    labels = sorted(
        d
        for d in os.listdir(dataset_dir)
        if os.path.isdir(
            os.path.join(
                dataset_dir,
                d,
            )
        )
    )

    if not labels:

        raise RuntimeError(
            f"No class folders found in "
            f"{dataset_dir}"
        )

    X = []
    y = []

    print("\nDataset classes:")

    for label_idx, label in enumerate(labels):

        label_dir = os.path.join(
            dataset_dir,
            label,
        )

        valid_count = 0

        for fname in sorted(
            os.listdir(label_dir)
        ):

            if not fname.lower().endswith(
                ".npy"
            ):
                continue

            path = os.path.join(
                label_dir,
                fname,
            )

            try:

                sequence = np.load(
                    path
                )

            except Exception as exc:

                print(
                    f"[skip] {path}: "
                    f"could not load ({exc})"
                )

                continue

            expected_shape = (
                SEQUENCE_LENGTH,
                FEATURE_VECTOR_SIZE,
            )

            if sequence.shape != expected_shape:

                print(
                    f"[skip] {path}: "
                    f"shape={sequence.shape}, "
                    f"expected={expected_shape}"
                )

                continue

            if not np.all(
                np.isfinite(sequence)
            ):

                print(
                    f"[skip] {path}: "
                    "contains NaN or infinity"
                )

                continue

            X.append(
                sequence.astype(
                    np.float32
                )
            )

            y.append(
                label_idx
            )

            valid_count += 1

        print(
            f"  {label}: "
            f"{valid_count} samples"
        )

    if not X:

        raise RuntimeError(
            "No valid .npy samples were found."
        )

    X = np.array(
        X,
        dtype=np.float32,
    )

    y = np.array(
        y,
        dtype=np.int32,
    )

    print(
        f"\nTotal samples: {len(X)}"
    )

    print(
        f"Input shape: {X.shape}"
    )

    return X, y, labels


# -------------------------------------------------------------------
# Build LSTM
# -------------------------------------------------------------------

def build_model(num_classes: int):

    model = Sequential(
        [
            Input(
                shape=(
                    SEQUENCE_LENGTH,
                    FEATURE_VECTOR_SIZE,
                )
            ),

            LSTM(
                128,
                return_sequences=True,
                activation="tanh",
            ),

            Dropout(0.30),

            LSTM(
                64,
                return_sequences=False,
                activation="tanh",
            ),

            Dropout(0.30),

            Dense(
                64,
                activation="relu",
            ),

            Dropout(0.20),

            Dense(
                num_classes,
                activation="softmax",
            ),
        ]
    )

    model.compile(
        optimizer=Adam(
            learning_rate=0.001
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# -------------------------------------------------------------------
# Training
# -------------------------------------------------------------------

def train(
    dataset_dir="dataset",
    epochs=100,
    batch_size=16,
    val_split=0.20,
    output_dir="model",
    verbose=1,
):

    set_seed()

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------

    X, y, labels = load_dataset(
        dataset_dir
    )

    num_classes = len(labels)

    if num_classes < 2:

        raise RuntimeError(
            "At least 2 classes are required."
        )

    # ---------------------------------------------------------------
    # Class counts
    # ---------------------------------------------------------------

    counts = {
        label: int(
            np.sum(y == idx)
        )
        for idx, label in enumerate(labels)
    }

    print("\nSamples per class:")

    for label, count in counts.items():

        print(
            f"  {label}: {count}"
        )

    minimum_samples = min(
        counts.values()
    )

    if minimum_samples < 2:

        thin = [
            label
            for label, count
            in counts.items()
            if count < 2
        ]

        raise RuntimeError(
            "These labels need at least "
            f"2 examples each: {thin}"
        )

    # ---------------------------------------------------------------
    # Convert labels
    # ---------------------------------------------------------------

    y_cat = to_categorical(
        y,
        num_classes=num_classes,
    )

    # ---------------------------------------------------------------
    # Train / validation split
    # ---------------------------------------------------------------

    use_validation = (
        minimum_samples >= 3
        and val_split > 0
    )

    if use_validation:

        X_train, X_val, y_train, y_val = (
            train_test_split(
                X,
                y_cat,
                test_size=val_split,
                random_state=RANDOM_SEED,
                stratify=y,
            )
        )

        print(
            f"\nTraining samples: "
            f"{len(X_train)}"
        )

        print(
            f"Validation samples: "
            f"{len(X_val)}"
        )

    else:

        print(
            "\nWARNING:"
        )

        print(
            "Not enough samples for a "
            "reliable validation split."
        )

        X_train = X
        y_train = y_cat

        X_val = X
        y_val = y_cat

    # ---------------------------------------------------------------
    # Build model
    # ---------------------------------------------------------------

    model = build_model(
        num_classes
    )

    if verbose:

        model.summary()

    # ---------------------------------------------------------------
    # Output directory
    # ---------------------------------------------------------------

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    model_path = os.path.join(
        output_dir,
        MODEL_FILENAME,
    )

    labels_path = os.path.join(
        output_dir,
        "labels.pkl",
    )

    # ---------------------------------------------------------------
    # Callbacks
    # ---------------------------------------------------------------

    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),

        ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ---------------------------------------------------------------
    # Train
    # ---------------------------------------------------------------

    print(
        "\nStarting training...\n"
    )

    history = model.fit(
        X_train,
        y_train,

        validation_data=(
            X_val,
            y_val,
        ),

        epochs=epochs,

        batch_size=min(
            batch_size,
            len(X_train),
        ),

        callbacks=callbacks,

        verbose=verbose,

        shuffle=True,
    )

    # ---------------------------------------------------------------
    # Ensure model exists
    # ---------------------------------------------------------------

    if not os.path.exists(
        model_path
    ):

        model.save(
            model_path
        )

    # ---------------------------------------------------------------
    # Save labels
    # ---------------------------------------------------------------

    with open(
        labels_path,
        "wb",
    ) as f:

        pickle.dump(
            labels,
            f,
        )

    # ---------------------------------------------------------------
    # Evaluate
    # ---------------------------------------------------------------

    evaluation = model.evaluate(
        X_val,
        y_val,
        verbose=0,
    )

    eval_loss = float(
        evaluation[0]
    )

    eval_accuracy = float(
        evaluation[1]
    )

    # ---------------------------------------------------------------
    # Final result
    # ---------------------------------------------------------------

    result = {

        "labels": labels,

        "num_classes": num_classes,

        "num_samples": len(X),

        "train_samples": len(
            X_train
        ),

        "validation_samples": len(
            X_val
        ),

        "val_accuracy": round(
            eval_accuracy * 100,
            2,
        ),

        "val_loss": round(
            eval_loss,
            4,
        ),

        "model_path": model_path,

        "labels_path": labels_path,

        "used_validation_split":
            use_validation,
    }

    return result


# -------------------------------------------------------------------
# Command line
# -------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train the Sign Language "
            "LSTM model."
        )
    )

    parser.add_argument(
        "--dataset",
        default="dataset",
        help="Dataset directory",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--val-split",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--output-dir",
        default="model",
    )

    args = parser.parse_args()

    print(
        "================================================"
    )

    print(
        "        SIGN LANGUAGE MODEL TRAINING"
    )

    print(
        "================================================"
    )

    print(
        f"\nLoading dataset from: "
        f"{args.dataset}"
    )

    result = train(
        dataset_dir=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
        output_dir=args.output_dir,
        verbose=1,
    )

    print(
        "\n================================================"
    )

    print(
        "             TRAINING COMPLETE"
    )

    print(
        "================================================"
    )

    print(
        f"\nClasses: "
        f"{result['num_classes']}"
    )

    print(
        f"Total samples: "
        f"{result['num_samples']}"
    )

    print(
        f"Training samples: "
        f"{result['train_samples']}"
    )

    print(
        f"Validation samples: "
        f"{result['validation_samples']}"
    )

    print(
        f"Validation accuracy: "
        f"{result['val_accuracy']}%"
    )

    print(
        f"Validation loss: "
        f"{result['val_loss']}"
    )

    print(
        f"\nModel saved to:"
        f"\n  {result['model_path']}"
    )

    print(
        f"\nLabels saved to:"
        f"\n  {result['labels_path']}"
    )

    print(
        "\n================================================"
    )


if __name__ == "__main__":
    main()
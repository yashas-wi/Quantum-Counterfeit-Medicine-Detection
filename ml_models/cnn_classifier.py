"""
ml_models/cnn_classifier.py
-----------------------------------------------------------------
Classical CNN Baseline (ResNet-inspired) for Counterfeit Medicine
Detection.

Purpose:
  This serves as the CLASSICAL BASELINE against which the VQC
  (Variational Quantum Classifier) is benchmarked.

  The comparison: VQC vs. CNN vs. SVM is the core contribution
  table in the IEEE paper (Table I).

Architecture:
  Input (64643) -> Conv blocks -> GlobalAvgPool -> Dense -> Sigmoid
-----------------------------------------------------------------
"""

import numpy as np
import os, time, pickle
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Lazy TF import so module loads even without GPU
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[CNN] Warning: TensorFlow not installed. CNN baseline unavailable.")


def build_cnn_model(input_shape=(64, 64, 3), n_classes=2) -> "Model":
    """
    Build a lightweight ResNet-inspired CNN for binary classification.
    
    Architecture:
      Conv2D(32) -> BN -> ReLU -> MaxPool
      Conv2D(64) -> BN -> ReLU -> MaxPool
      Conv2D(128)-> BN -> ReLU -> GlobalAvgPool
      Dense(256) -> Dropout(0.5) -> Dense(2) -> Softmax
    
    Args:
        input_shape: Image dimensions (H, W, C)
        n_classes:   Number of output classes
        
    Returns:
        Compiled Keras model
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow required for CNN model.")

    inputs = keras.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)

    # Head
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="MedicineCNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print(f"\n[CNN] Model built: {model.count_params():,} parameters")
    return model


class CNNClassifier:
    """
    Wrapper class for CNN training, evaluation, and benchmarking.
    
    Args:
        input_shape: Image dimensions (H, W, C)
        epochs:      Training epochs
        batch_size:  Mini-batch size
        model_path:  Path to save/load model
    """

    def __init__(self, input_shape=(64, 64, 3),
                 epochs=30,
                 batch_size=32,
                 model_path="results/cnn_model.h5"):
        self.input_shape = input_shape
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.model_path  = model_path
        self.model       = None
        self.history     = None
        self.is_trained  = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            verbose: int = 1):
        """
        Train CNN on image data.
        
        Args:
            X_train: Images (N, H, W, C) float32 in [0, 1]
            y_train: Labels (N,) integer {0, 1}
        """
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow required.")

        self.model = build_cnn_model(self.input_shape)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=7,
                restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4,
                min_lr=1e-6, verbose=1),
            keras.callbacks.ModelCheckpoint(
                filepath=self.model_path,
                monitor="val_accuracy", save_best_only=True, verbose=0),
        ]

        val_data = (X_val, y_val) if X_val is not None else None
        print(f"\n[CNN] Starting training: {self.epochs} epochs, "
              f"batch size {self.batch_size}")

        start = time.time()
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=val_data,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )
        elapsed = time.time() - start
        self.is_trained = True
        print(f"\n[CNN] Training complete in {elapsed:.2f}s")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.model.predict(X, verbose=0)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.model.predict(X, verbose=0)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                  verbose: bool = True) -> dict:
        """Full evaluation: Accuracy, Precision, Recall, F1, AUC-ROC."""
        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy":   accuracy_score(y_test, y_pred),
            "precision":  precision_score(y_test, y_pred, zero_division=0),
            "recall":     recall_score(y_test, y_pred, zero_division=0),
            "f1_score":   f1_score(y_test, y_pred, zero_division=0),
            "roc_auc":    roc_auc_score(y_test, y_proba),
            "conf_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        if verbose:
            print(f"\n{'='*40}")
            print(f"  CNN Baseline Evaluation")
            print(f"{'='*40}")
            print(f"  Accuracy  : {metrics['accuracy']:.4f}")
            print(f"  Precision : {metrics['precision']:.4f}")
            print(f"  Recall    : {metrics['recall']:.4f}")
            print(f"  F1-Score  : {metrics['f1_score']:.4f}")
            print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
            print(f"{'='*40}")

        return metrics

    def plot_training_history(self, save_path: str = None):
        """Plot CNN training curves."""
        if self.history is None:
            print("[CNN] No training history available.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.history.history["loss"],     "b-",  label="Train Loss")
        axes[0].plot(self.history.history["val_loss"], "r--", label="Val Loss")
        axes[0].set_title("CNN Training Loss", fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(self.history.history["accuracy"],     "b-",  label="Train Acc")
        axes[1].plot(self.history.history["val_accuracy"], "r--", label="Val Acc")
        axes[1].set_title("CNN Training Accuracy", fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_ylim(0, 1)
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle("CNN Baseline Training History", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    def plot_confusion_matrix(self, X_test, y_test,
                               labels=["Genuine", "Counterfeit"],
                               save_path=None):
        """Plot confusion matrix."""
        y_pred = self.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                    xticklabels=labels, yticklabels=labels)
        plt.title("CNN Confusion Matrix", fontweight="bold")
        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    def save(self, path: str = None):
        """Save Keras model."""
        path = path or self.model_path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save(path)
        print(f"[CNN] Model saved to {path}")

    def load(self, path: str = None):
        """Load Keras model."""
        path = path or self.model_path
        self.model = keras.models.load_model(path)
        self.is_trained = True
        print(f"[CNN] Model loaded from {path}")
        return self

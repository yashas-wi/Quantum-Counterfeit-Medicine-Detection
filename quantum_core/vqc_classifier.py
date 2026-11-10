"""
quantum_core/vqc_classifier.py
-----------------------------------------------------------------
Variational Quantum Classifier (VQC) for Genuine/Counterfeit
medicine classification.

Architecture:
  1. Data encoding layer   AngleEncoding of classical features
  2. Variational layers    Parameterized Ry/Rz/CNOT ansatz
  3. Measurement           Pauli-Z expectation on qubit 0
  4. Classical post-proc   Sigmoid -> Binary prediction

Training: Classical optimizer (COBYLA / Adam) minimizes 
          Binary Cross-Entropy loss via gradient-free or 
          parameter-shift gradient estimates.
-----------------------------------------------------------------
"""

import numpy as np
import pennylane as qml
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, roc_auc_score,
                              roc_curve)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import pickle, os, time
import warnings
warnings.filterwarnings("ignore")


class VQCClassifier:
    """
    Variational Quantum Classifier for counterfeit medicine detection.
    
    Args:
        n_qubits  (int): Number of qubits (= feature dimensionality after PCA)
        n_layers  (int): Number of variational ansatz layers
        device    (str): PennyLane device ('default.qubit' or 'qiskit.aer')
        optimizer (str): 'cobyla' | 'adam' | 'spsa'
        max_iter  (int): Maximum training iterations
        random_seed (int): For reproducibility
    """

    def __init__(self, n_qubits: int = 4, n_layers: int = 3,
                 device: str = "default.qubit",
                 optimizer: str = "cobyla",
                 max_iter: int = 200,
                 random_seed: int = 42):

        self.n_qubits    = n_qubits
        self.n_layers    = n_layers
        self.optimizer   = optimizer.lower()
        self.max_iter    = max_iter
        self.random_seed = random_seed
        self.scaler      = MinMaxScaler(feature_range=(0, np.pi))
        self.is_trained  = False
        self.history     = {"loss": [], "val_loss": [], "accuracy": []}

        # PennyLane device
        self.dev = qml.device(device, wires=self.n_qubits)

        # Initialize random weights for variational circuit
        np.random.seed(random_seed)
        self.weights = np.random.uniform(
            low  = -np.pi,
            high =  np.pi,
            size = (n_layers, n_qubits, 3)   # 3 rotation angles per qubit per layer
        )

        # Build quantum node
        self._build_qnode()

    # --- Quantum Circuit --------------------------------------

    def _ansatz(self, weights: np.ndarray):
        """
        Hardware-efficient variational ansatz.
        
        Layer structure:
          [RY(theta) -> RZ(phi) -> RY(lambda) -> CNOT entanglement]  n_layers
        """
        for layer in range(self.n_layers):
            # Rotation gates (PennyLane 0.45+: uppercase gate names)
            for qubit in range(self.n_qubits):
                qml.RY(weights[layer, qubit, 0], wires=qubit)
                qml.RZ(weights[layer, qubit, 1], wires=qubit)
                qml.RY(weights[layer, qubit, 2], wires=qubit)

            # Circular CNOT entanglement
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            if self.n_qubits > 1:
                qml.CNOT(wires=[self.n_qubits - 1, 0])

    def _build_qnode(self):
        """Build the PennyLane QNode (quantum function)."""

        @qml.qnode(self.dev, interface="numpy")
        def circuit(weights, x):
            # Angle encoding: map each feature to a qubit rotation
            for i in range(self.n_qubits):
                qml.RX(x[i], wires=i)   # Encode feature i on qubit i

            # Variational ansatz
            self._ansatz(weights)

            # Measure Pauli-Z expectation on qubit 0  [-1, +1]
            return qml.expval(qml.PauliZ(0))

        self.circuit = circuit

    # --- Prediction -------------------------------------------

    def _predict_single(self, x: np.ndarray) -> float:
        """
        Forward pass: raw expectation value  [-1, 1]
        """
        return float(self.circuit(self.weights, x))

    def _sigmoid(self, z: float) -> float:
        """Map <Z>  [-1,1] -> probability  [0,1]."""
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Returns:
            np.ndarray shape (N, 2): [[P(genuine), P(counterfeit)], ...]
        """
        X_scaled = self.scaler.transform(X)
        probs = []
        for x in X_scaled:
            raw   = self._predict_single(x)
            p_fake = self._sigmoid(raw)
            probs.append([1 - p_fake, p_fake])
        return np.array(probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary class labels (0 = Genuine, 1 = Counterfeit).
        """
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # --- Loss Function ----------------------------------------

    def _loss(self, weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """
        Binary Cross-Entropy loss over a mini-batch.
        
        L = -1/N Sigma [y log() + (1-y) log(1-)]
        """
        total_loss = 0.0
        for xi, yi in zip(X, y):
            raw  = float(self.circuit(weights, xi))
            prob = self._sigmoid(raw)
            prob = np.clip(prob, 1e-7, 1 - 1e-7)
            total_loss -= yi * np.log(prob) + (1 - yi) * np.log(1 - prob)
        return total_loss / len(y)

    # --- Training ---------------------------------------------

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            verbose: bool = True):
        """
        Train the VQC using the specified optimizer.
        
        Args:
            X_train: Feature matrix (N  n_qubits)
            y_train: Binary labels (0 = genuine, 1 = counterfeit)
            X_val:   Validation features (optional)
            y_val:   Validation labels (optional)
            verbose: Print training progress
        """
        # Scale features to [0, pi]
        self.scaler.fit(X_train)
        X_tr = self.scaler.transform(X_train)
        X_v  = self.scaler.transform(X_val) if X_val is not None else None

        weights_flat = self.weights.flatten()
        n_params     = len(weights_flat)

        print(f"\n{'='*55}")
        print(f"  VQC Training Configuration")
        print(f"{'='*55}")
        print(f"  Qubits     : {self.n_qubits}")
        print(f"  Layers     : {self.n_layers}")
        print(f"  Parameters : {n_params}")
        print(f"  Optimizer  : {self.optimizer.upper()}")
        print(f"  Max Iter   : {self.max_iter}")
        print(f"  Train size : {len(X_tr)}")
        print(f"{'='*55}\n")

        iteration = [0]
        start_time = time.time()

        def objective(params):
            w      = params.reshape(self.n_layers, self.n_qubits, 3)
            loss   = self._loss(w, X_tr, y_train)
            it     = iteration[0]

            # Validation loss
            val_loss = None
            if X_v is not None:
                val_loss = self._loss(w, X_v, y_val)

            # Accuracy on training set
            preds = [(self._sigmoid(float(self.circuit(w, x))) >= 0.5)
                     for x in X_tr]
            acc = accuracy_score(y_train, preds)

            self.history["loss"].append(float(loss))
            self.history["accuracy"].append(float(acc))
            if val_loss is not None:
                self.history["val_loss"].append(float(val_loss))

            if verbose and it % 10 == 0:
                val_str = f"  val_loss={val_loss:.4f}" if val_loss else ""
                elapsed = time.time() - start_time
                print(f"  Iter {it:4d}/{self.max_iter}"
                      f"  loss={loss:.4f}  acc={acc:.4f}{val_str}"
                      f"  ({elapsed:.1f}s)")
            iteration[0] += 1
            return float(loss)

        # -- COBYLA Optimizer --
        if self.optimizer == "cobyla":
            from scipy.optimize import minimize
            result = minimize(
                objective,
                weights_flat,
                method  = "COBYLA",
                options = {"maxiter": self.max_iter, "rhobeg": 0.5}
            )
            self.weights = result.x.reshape(self.n_layers, self.n_qubits, 3)

        # -- SPSA Optimizer --
        elif self.optimizer == "spsa":
            a, c = 0.1, 0.1
            alpha, gamma = 0.602, 0.101
            params = weights_flat.copy()
            for k in range(1, self.max_iter + 1):
                ak = a / k ** alpha
                ck = c / k ** gamma
                delta = np.random.choice([-1, 1], size=len(params))
                loss_plus  = objective(params + ck * delta)
                loss_minus = objective(params - ck * delta)
                grad = (loss_plus - loss_minus) / (2 * ck * delta)
                params -= ak * grad
            self.weights = params.reshape(self.n_layers, self.n_qubits, 3)

        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

        self.is_trained = True
        total_time = time.time() - start_time
        print(f"\n[VQC] Training complete in {total_time:.2f}s")
        return self

    # --- Evaluation -------------------------------------------

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                  verbose: bool = True) -> dict:
        """
        Full evaluation: Accuracy, Precision, Recall, F1, AUC-ROC.
        
        Returns:
            dict of all metrics
        """
        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "f1_score":  f1_score(y_test, y_pred, zero_division=0),
            "roc_auc":   roc_auc_score(y_test, y_proba),
            "conf_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        if verbose:
            print(f"\n{'='*40}")
            print(f"  VQC Evaluation Results")
            print(f"{'='*40}")
            print(f"  Accuracy  : {metrics['accuracy']:.4f}")
            print(f"  Precision : {metrics['precision']:.4f}")
            print(f"  Recall    : {metrics['recall']:.4f}")
            print(f"  F1-Score  : {metrics['f1_score']:.4f}")
            print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
            print(f"{'='*40}")

        return metrics

    def plot_training_history(self, save_path: str = None):
        """Plot training loss and accuracy curves."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.history["loss"],     "b-", label="Train Loss", linewidth=2)
        if self.history["val_loss"]:
            axes[0].plot(self.history["val_loss"], "r--", label="Val Loss", linewidth=2)
        axes[0].set_title("VQC Training Loss", fontweight="bold")
        axes[0].set_xlabel("Iteration")
        axes[0].set_ylabel("BCE Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(self.history["accuracy"], "g-", label="Train Accuracy", linewidth=2)
        axes[1].set_title("VQC Training Accuracy", fontweight="bold")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_ylim(0, 1)
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle("VQC Training History", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    def plot_confusion_matrix(self, X_test, y_test,
                               labels=["Genuine", "Counterfeit"],
                               save_path=None):
        """Plot confusion matrix heatmap."""
        y_pred = self.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels,
                    linewidths=0.5)
        plt.title("VQC Confusion Matrix", fontweight="bold")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    def plot_roc_curve(self, X_test, y_test, save_path=None):
        """Plot ROC curve."""
        y_proba = self.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)

        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, "b-", linewidth=2.5,
                 label=f"VQC (AUC = {auc:.4f})")
        plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - VQC Classifier", fontweight="bold")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    # --- Save / Load ------------------------------------------

    def save(self, path: str):
        """Save trained model weights and scaler."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "weights":     self.weights,
                "scaler":      self.scaler,
                "n_qubits":    self.n_qubits,
                "n_layers":    self.n_layers,
                "history":     self.history,
                "is_trained":  self.is_trained,
            }, f)
        print(f"[VQC] Model saved to {path}")

    def load(self, path: str):
        """Load trained model weights and scaler."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.weights    = data["weights"]
        self.scaler     = data["scaler"]
        self.history    = data["history"]
        self.is_trained = data["is_trained"]
        self._build_qnode()
        print(f"[VQC] Model loaded from {path}")
        return self


# ---------------------------------------------
# Quick test / demo
# ---------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("  VQC Classifier Demo  Synthetic Dataset")
    print("=" * 55)

    np.random.seed(42)
    N = 60
    # Genuine: centered around (1,1,1,1) direction
    X_gen  = np.random.randn(N // 2, 4) + 1.5
    y_gen  = np.zeros(N // 2, dtype=int)
    # Counterfeit: centered around (-1,-1,-1,-1)
    X_fake = np.random.randn(N // 2, 4) - 1.5
    y_fake = np.ones(N // 2, dtype=int)

    X = np.vstack([X_gen, X_fake])
    y = np.concatenate([y_gen, y_fake])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    X_tr, X_v,  y_tr, y_v  = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)

    vqc = VQCClassifier(n_qubits=4, n_layers=2, optimizer="cobyla", max_iter=50)
    vqc.fit(X_tr, y_tr, X_val=X_v, y_val=y_v)

    metrics = vqc.evaluate(X_te, y_te)
    print("\n[[OK]] VQC demo complete.")

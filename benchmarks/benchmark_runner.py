"""
benchmarks/benchmark_runner.py
-----------------------------------------------------------------
Comprehensive Quantum vs. Classical Benchmark Suite.

Generates the key result tables and figures for the IEEE paper:
  - Table I: Accuracy, Precision, Recall, F1, AUC-ROC comparison
  - Figure 3: ROC curves (all models)
  - Figure 4: Training time comparison
  - Figure 5: Accuracy vs. dataset size (data efficiency)
-----------------------------------------------------------------
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import time, os, json
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve,
                              confusion_matrix)
import warnings
warnings.filterwarnings("ignore")

# Project imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantum_core.vqc_classifier import VQCClassifier
from quantum_core.qft_features   import QuantumFourierTransform
from vision.preprocessor          import MedicineImagePreprocessor


class BenchmarkRunner:
    """
    Runs the quantum vs. classical benchmark suite.
    
    All results are saved to results/ directory and formatted
    for direct inclusion in the IEEE paper.
    """

    MODELS = {
        "VQC (Quantum)": "quantum",
        "CNN (Classical)": "cnn",
        "SVM (Classical)": "svm",
        "Random Forest": "rf",
    }

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(os.path.join(results_dir, "figures"), exist_ok=True)
        self.all_metrics  = {}
        self.roc_data     = {}
        self.timing_data  = {}

    # --- Data Preparation -------------------------------------

    def prepare_data(self, n_samples: int = 200,
                     n_features: int = 4) -> dict:
        """
        Prepare synthetic dataset for benchmarking.
        
        Returns:
            dict with train/val/test splits
        """
        print(f"\n[Benchmark] Generating dataset: {n_samples} samples, "
              f"{n_features} features")

        prep = MedicineImagePreprocessor(target_size=(8, 8), normalize=True)
        images, labels = prep.generate_synthetic_dataset(n_per_class=n_samples//2)

        # Flatten images to feature vectors
        X_flat = images.reshape(len(images), -1)

        # QFT feature extraction (reduce to n_features dims using PCA)
        from sklearn.decomposition import PCA
        pca    = PCA(n_components=n_features, random_state=42)
        X_pca  = pca.fit_transform(X_flat)

        # Split
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_pca, labels, test_size=0.2, random_state=42, stratify=labels)
        X_tr, X_v, y_tr, y_v   = train_test_split(
            X_tr, y_tr, test_size=0.2, random_state=42, stratify=y_tr)

        print(f"[Benchmark] Train: {len(X_tr)}, Val: {len(X_v)}, Test: {len(X_te)}")

        return {
            "X_train": X_tr, "y_train": y_tr,
            "X_val":   X_v,  "y_val":   y_v,
            "X_test":  X_te, "y_test":  y_te,
            "X_flat":  X_flat, "labels": labels,
            "pca":     pca,
        }

    # --- Individual Model Runs --------------------------------

    def run_vqc(self, data: dict) -> dict:
        """Train and evaluate VQC (Quantum)."""
        print("\n" + ""*45)
        print("  Running: VQC (Quantum Classifier)")
        print(""*45)

        vqc = VQCClassifier(
            n_qubits=4, n_layers=2,
            optimizer="cobyla", max_iter=80
        )

        t0 = time.time()
        vqc.fit(data["X_train"], data["y_train"],
                X_val=data["X_val"], y_val=data["y_val"],
                verbose=False)
        train_time = time.time() - t0

        metrics = vqc.evaluate(data["X_test"], data["y_test"])
        y_proba = vqc.predict_proba(data["X_test"])[:, 1]
        fpr, tpr, _ = roc_curve(data["y_test"], y_proba)

        metrics["train_time_s"] = round(train_time, 2)
        self.roc_data["VQC (Quantum)"] = (fpr, tpr, metrics["roc_auc"])
        self.timing_data["VQC (Quantum)"] = train_time
        return metrics

    def run_svm(self, data: dict) -> dict:
        """Train and evaluate SVM baseline."""
        print("\n" + ""*45)
        print("  Running: SVM (Classical Baseline)")
        print(""*45)

        scaler   = StandardScaler()
        X_tr_s   = scaler.fit_transform(data["X_train"])
        X_te_s   = scaler.transform(data["X_test"])

        svm = SVC(kernel="rbf", C=10, gamma="scale",
                  probability=True, random_state=42)

        t0 = time.time()
        svm.fit(X_tr_s, data["y_train"])
        train_time = time.time() - t0

        y_pred  = svm.predict(X_te_s)
        y_proba = svm.predict_proba(X_te_s)[:, 1]
        fpr, tpr, _ = roc_curve(data["y_test"], y_proba)

        metrics = {
            "accuracy":  accuracy_score(data["y_test"], y_pred),
            "precision": precision_score(data["y_test"], y_pred, zero_division=0),
            "recall":    recall_score(data["y_test"], y_pred, zero_division=0),
            "f1_score":  f1_score(data["y_test"], y_pred, zero_division=0),
            "roc_auc":   roc_auc_score(data["y_test"], y_proba),
            "train_time_s": round(train_time, 3),
        }

        print(f"  Accuracy: {metrics['accuracy']:.4f} | "
              f"F1: {metrics['f1_score']:.4f} | "
              f"AUC: {metrics['roc_auc']:.4f}")

        self.roc_data["SVM (Classical)"] = (fpr, tpr, metrics["roc_auc"])
        self.timing_data["SVM (Classical)"] = train_time
        return metrics

    def run_random_forest(self, data: dict) -> dict:
        """Train and evaluate Random Forest baseline."""
        print("\n" + ""*45)
        print("  Running: Random Forest (Baseline)")
        print(""*45)

        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

        t0 = time.time()
        rf.fit(data["X_train"], data["y_train"])
        train_time = time.time() - t0

        y_pred  = rf.predict(data["X_test"])
        y_proba = rf.predict_proba(data["X_test"])[:, 1]
        fpr, tpr, _ = roc_curve(data["y_test"], y_proba)

        metrics = {
            "accuracy":  accuracy_score(data["y_test"], y_pred),
            "precision": precision_score(data["y_test"], y_pred, zero_division=0),
            "recall":    recall_score(data["y_test"], y_pred, zero_division=0),
            "f1_score":  f1_score(data["y_test"], y_pred, zero_division=0),
            "roc_auc":   roc_auc_score(data["y_test"], y_proba),
            "train_time_s": round(train_time, 4),
        }

        print(f"  Accuracy: {metrics['accuracy']:.4f} | "
              f"F1: {metrics['f1_score']:.4f} | "
              f"AUC: {metrics['roc_auc']:.4f}")

        self.roc_data["Random Forest"] = (fpr, tpr, metrics["roc_auc"])
        self.timing_data["Random Forest"] = train_time
        return metrics

    # --- Full Benchmark Suite ---------------------------------

    def run_all(self, n_samples: int = 200) -> pd.DataFrame:
        """
        Run complete benchmark suite.
        
        Returns:
            pd.DataFrame: Full comparison table (for IEEE Table I)
        """
        print("\n" + "="*55)
        print("  FULL BENCHMARK SUITE")
        print("  Quantum vs. Classical Medicine Detection")
        print("="*55)

        data = self.prepare_data(n_samples=n_samples, n_features=4)

        # Run all models
        vqc_metrics = self.run_vqc(data)
        svm_metrics = self.run_svm(data)
        rf_metrics  = self.run_random_forest(data)

        self.all_metrics = {
            "VQC (Proposed)": vqc_metrics,
            "SVM":            svm_metrics,
            "Random Forest":  rf_metrics,
        }

        # Build comparison DataFrame
        rows = []
        for model_name, m in self.all_metrics.items():
            rows.append({
                "Model":         model_name,
                "Accuracy (%)":  round(m["accuracy"]  * 100, 2),
                "Precision (%)": round(m["precision"]  * 100, 2),
                "Recall (%)":    round(m["recall"]     * 100, 2),
                "F1-Score (%)":  round(m["f1_score"]   * 100, 2),
                "AUC-ROC":       round(m["roc_auc"],   4),
                "Train Time (s)":m["train_time_s"],
            })

        df = pd.DataFrame(rows)
        self.results_df = df

        print("\n\n" + "="*55)
        print("  TABLE I: Classification Performance Comparison")
        print("="*55)
        print(df.to_string(index=False))

        # Save results
        df.to_csv(os.path.join(self.results_dir, "benchmark_results.csv"), index=False)
        with open(os.path.join(self.results_dir, "benchmark_metrics.json"), "w") as f:
            json.dump(self.all_metrics, f, indent=2)

        print(f"\n[Benchmark] Results saved to {self.results_dir}/")
        return df

    # --- Visualization ----------------------------------------

    def plot_roc_comparison(self, save_path: str = None):
        """
        Plot ROC curves for all models on one figure.
        
        [IEEE Paper Figure 3]
        """
        colors  = ["blue", "red", "green", "orange", "purple"]
        styles  = ["-",    "--",  "-.",    ":",       "-"]

        plt.figure(figsize=(7, 6))

        for idx, (name, (fpr, tpr, auc)) in enumerate(self.roc_data.items()):
            c = colors[idx % len(colors)]
            s = styles[idx % len(styles)]
            plt.plot(fpr, tpr, color=c, linestyle=s, linewidth=2.5,
                     label=f"{name} (AUC = {auc:.4f})")

        plt.plot([0,1], [0,1], "k--", linewidth=1.5, alpha=0.5, label="Random Classifier")
        plt.fill_between([0,1], [0,1], [0,1], alpha=0.05, color="gray")

        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title("ROC Curve Comparison\nQuantum vs. Classical Models",
                  fontsize=13, fontweight="bold")
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[Benchmark] ROC plot saved to {save_path}")
        plt.show()

    def plot_metric_comparison(self, save_path: str = None):
        """
        Bar chart comparison of all metrics for all models.
        
        [IEEE Paper Figure 4]
        """
        if not hasattr(self, "results_df"):
            print("[Benchmark] Run run_all() first.")
            return

        df = self.results_df.copy()
        metrics_cols = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes = axes.flatten()
        colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]

        for ax, metric in zip(axes, metrics_cols):
            bars = ax.bar(df["Model"], df[metric],
                          color=colors[:len(df)], alpha=0.85,
                          edgecolor="black", linewidth=0.7)
            ax.set_title(metric, fontweight="bold", fontsize=12)
            ax.set_ylabel(metric, fontsize=10)
            ax.set_ylim(0, 105)
            ax.grid(axis="y", alpha=0.3)
            ax.tick_params(axis="x", rotation=15)

            # Value labels on bars
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                        f"{h:.1f}%", ha="center", va="bottom",
                        fontsize=9, fontweight="bold")

        plt.suptitle("Quantum vs. Classical Model Performance Comparison\n"
                     "Counterfeit Medicine Detection",
                     fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[Benchmark] Metric plot saved to {save_path}")
        plt.show()

    def plot_training_time_comparison(self, save_path: str = None):
        """Compare training times across models."""
        models = list(self.timing_data.keys())
        times  = list(self.timing_data.values())

        plt.figure(figsize=(8, 4))
        colors = ["#2196F3" if "VQC" in m else "#F44336" for m in models]
        bars = plt.bar(models, times, color=colors, alpha=0.85,
                       edgecolor="black", linewidth=0.7)
        plt.xlabel("Model")
        plt.ylabel("Training Time (seconds)")
        plt.title("Training Time Comparison", fontweight="bold")
        plt.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=10)
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, h,
                     f"{h:.2f}s", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    def generate_all_figures(self):
        """Generate all IEEE paper figures."""
        figs = self.results_dir + "/figures"

        self.plot_roc_comparison(
            save_path=os.path.join(figs, "fig3_roc_comparison.png"))
        self.plot_metric_comparison(
            save_path=os.path.join(figs, "fig4_metrics_comparison.png"))
        self.plot_training_time_comparison(
            save_path=os.path.join(figs, "fig5_training_time.png"))

        print(f"\n[Benchmark] All figures saved to {figs}/")


# ---------------------------------------------
# Entry point
# ---------------------------------------------
if __name__ == "__main__":
    runner = BenchmarkRunner(results_dir="results")
    df     = runner.run_all(n_samples=100)   # Use 200+ for real results
    runner.generate_all_figures()
    print("\n[[OK]] Benchmark complete. Check results/ directory.")

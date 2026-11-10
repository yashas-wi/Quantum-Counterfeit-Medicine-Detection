"""
main.py
-----------------------------------------------------------------
Main entry point for the Quantum Medicine Detection Pipeline.

Modes:
  detect      -> Detect a single medicine image
  benchmark   -> Run full quantum vs. classical benchmark suite
  train       -> Train the VQC classifier on dataset
  server      -> Launch FastAPI server
  demo        -> Run a full demonstration with synthetic data

Usage:
  python main.py --mode demo
  python main.py --mode detect --image path/to/medicine.jpg
  python main.py --mode benchmark
  python main.py --mode server
-----------------------------------------------------------------
"""

import argparse
import numpy as np
import os, sys, time

# --- Argument Parser ------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantum Image Processing for Counterfeit Medicine Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode demo
  python main.py --mode detect --image medicine.jpg
  python main.py --mode train  --dataset dataset/raw
  python main.py --mode benchmark
  python main.py --mode server --port 8000
        """
    )
    parser.add_argument("--mode",    type=str, default="demo",
                        choices=["demo", "detect", "train", "benchmark", "server"],
                        help="Run mode")
    parser.add_argument("--image",   type=str, default=None,
                        help="Path to medicine image (for --mode detect)")
    parser.add_argument("--dataset", type=str, default="dataset/raw",
                        help="Dataset directory path")
    parser.add_argument("--port",    type=int, default=8000,
                        help="API server port")
    parser.add_argument("--n_qubits", type=int, default=4,
                        help="Number of VQC qubits")
    parser.add_argument("--n_layers", type=int, default=2,
                        help="Number of VQC ansatz layers")
    parser.add_argument("--shots",   type=int, default=1024,
                        help="Quantum measurement shots")
    return parser.parse_args()


# --- Demo Mode ------------------------------------------------

def run_demo():
    """
    Full end-to-end demonstration with synthetic data.
    Shows all pipeline components working together.
    """
    print("\n" + "="*60)
    print("  QUANTUM MEDICINE DETECTION - FULL DEMO")
    print("  IEEE Publication Pipeline Demonstration")
    print("="*60)

    # 1. Synthetic Dataset Generation
    print("\n[STEP 1] Dataset Generation")
    print("-"*40)
    from vision.preprocessor import MedicineImagePreprocessor
    prep = MedicineImagePreprocessor(target_size=(32, 32), normalize=True)
    images, labels = prep.generate_synthetic_dataset(n_per_class=60)
    print(f"  Generated: {len(images)} images")
    print(f"  Genuine:   {(labels==0).sum()}")
    print(f"  Counterfeit: {(labels==1).sum()}")

    # 2. QFT Feature Extraction
    print("\n STEP 2: Quantum Feature Extraction (QFT)")
    print("-"*40)
    from quantum_core.qft_features import QuantumFourierTransform
    qft = QuantumFourierTransform(n_qubits=4)

    features = []
    for img in images:
        gray = (img.mean(axis=2) * 255).astype(np.float32)
        feat = qft.extract_image_features(gray)
        features.append(feat[:4])   # Use first 4 dims
    X = np.array(features)
    y = labels
    print(f"  Feature matrix: {X.shape}")
    print(f"  Feature range : [{X.min():.4f}, {X.max():.4f}]")

    # 3. VQC Training
    print("\n  STEP 3: VQC Training (Quantum Classifier)")
    print("-"*40)
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    X_tr, X_v, y_tr, y_v   = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)

    from quantum_core.vqc_classifier import VQCClassifier
    vqc = VQCClassifier(n_qubits=4, n_layers=2, optimizer="cobyla", max_iter=60)
    vqc.fit(X_tr, y_tr, X_val=X_v, y_val=y_v)

    # 4. Evaluation
    print("\n STEP 4: Model Evaluation")
    print("-"*40)
    metrics = vqc.evaluate(X_te, y_te)

    # 5. Grover Authentication
    print("\n STEP 5: Barcode Authentication (Grover's Algorithm)")
    print("-"*40)
    from quantum_core.grover_search import GroverBarcodeAuthenticator
    auth = GroverBarcodeAuthenticator(n_qubits=3)
    auth.register_medicine("MED-2024-DEMO-001", "Paracetamol 500mg",
                            "Demo Pharma", "B2024-001", "2026-12-31")

    # Authentic barcode
    r1 = auth.authenticate_barcode("MED-2024-DEMO-001")
    # Fake barcode
    r2 = auth.authenticate_barcode("FAKE-9999-XXX")

    # 6. Noise Analysis
    print("\n STEP 6: NISQ Noise Robustness Analysis")
    print("-"*40)
    from quantum_core.noise_analysis import NISQNoiseAnalyzer
    analyzer = NISQNoiseAnalyzer(n_qubits=4)
    zne_result = analyzer.demonstrate_zne()

    noise_results = analyzer.accuracy_vs_depolarizing_noise(
        vqc_weights = vqc.weights,
        X_test      = X_te,
        y_test      = y_te,
        error_rates = [0.0, 0.01, 0.05, 0.10, 0.20],
        n_layers    = 2,
    )

    # 7. Summary
    print("\n" + "="*60)
    print("  DEMO COMPLETE - PIPELINE SUMMARY")
    print("="*60)
    print(f"\n  VQC Results:")
    print(f"    Accuracy  : {metrics['accuracy']*100:.2f}%")
    print(f"    F1-Score  : {metrics['f1_score']*100:.2f}%")
    print(f"    AUC-ROC   : {metrics['roc_auc']:.4f}")
    print(f"\n  Barcode Auth:")
    print(f"    Genuine   : {r1['status'][:9]}... ({r1['confidence']*100:.1f}% conf)")
    print(f"    Counterfeit: {r2['status'][:9]}...")
    print(f"\n  Noise Analysis:")
    print(f"    Ideal Acc : {noise_results['accuracies'][0]*100:.2f}%")
    print(f"    Noisy Acc : {noise_results['accuracies'][-1]*100:.2f}%")
    print(f"    ZNE Mitigation: {abs(zne_result['noisy_values'][0]-zne_result['true_value']):.4f}"
          f" -> {abs(zne_result['mitigated']-zne_result['true_value']):.4f} error")
    print("\n[] Full pipeline demo complete!")
    print(f"\n  Next steps:")
    print(f"    1. python main.py --mode benchmark  (full comparison)")
    print(f"    2. python main.py --mode server     (launch API)")
    print(f"    3. Add real medicine images to dataset/raw/genuine/")
    print("="*60)


# --- Detect Mode ----------------------------------------------

def run_detect(image_path: str, n_qubits: int = 4, shots: int = 1024):
    """Detect authenticity of a single medicine image."""
    if not os.path.exists(image_path):
        print(f"[Error] Image not found: {image_path}")
        return

    print(f"\n Detecting: {image_path}")

    from vision.preprocessor   import MedicineImagePreprocessor
    from quantum_core.qft_features import QuantumFourierTransform

    prep = MedicineImagePreprocessor(target_size=(64, 64), normalize=True)
    qft  = QuantumFourierTransform(n_qubits=4)

    img  = prep.preprocess_from_path(image_path)
    gray = (img.mean(axis=2) * 255).astype(np.float32)

    print("  Extracting quantum features...")
    feats = qft.extract_image_features(gray)
    holo  = qft.detect_hologram_signature(gray)

    print(f"\n  Feature vector: {feats[:4].round(4)}")
    print(f"  HF Ratio      : {holo['hf_ratio']:.4f}")
    print(f"  Hologram      : {holo['hologram_detected']}")
    print(f"\n  [Note] Train VQC model for accurate classification.")


# --- Benchmark Mode -------------------------------------------

def run_benchmark():
    """Run full quantum vs. classical benchmark."""
    from benchmarks.benchmark_runner import BenchmarkRunner
    runner = BenchmarkRunner(results_dir="results")
    df = runner.run_all(n_samples=150)
    runner.generate_all_figures()
    print("\n[] Benchmark complete. Check results/ directory.")


# --- Train Mode -----------------------------------------------

def run_train(dataset_dir: str, n_qubits: int = 4, n_layers: int = 2):
    """Train VQC on the medicine dataset."""
    from vision.preprocessor      import MedicineImagePreprocessor
    from quantum_core.qft_features import QuantumFourierTransform
    from quantum_core.vqc_classifier import VQCClassifier
    from sklearn.model_selection   import train_test_split
    from sklearn.decomposition     import PCA

    prep   = MedicineImagePreprocessor(target_size=(64, 64), normalize=True)
    qft    = QuantumFourierTransform(n_qubits=4)

    images, labels, _ = prep.load_dataset(dataset_dir)
    if len(images) == 0:
        print("[Train] No images found. Generating synthetic dataset...")
        images, labels = prep.generate_synthetic_dataset(n_per_class=80)

    X_flat = images.reshape(len(images), -1)
    pca    = PCA(n_components=n_qubits, random_state=42)
    X_pca  = pca.fit_transform(X_flat)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_pca, labels, test_size=0.2, random_state=42)

    vqc = VQCClassifier(n_qubits=n_qubits, n_layers=n_layers,
                         optimizer="cobyla", max_iter=150)
    vqc.fit(X_tr, y_tr)
    vqc.evaluate(X_te, y_te)
    vqc.save("results/vqc_model.pkl")
    print("\n[] Training complete.")


# --- Server Mode ----------------------------------------------

def run_server(port: int = 8000):
    """Launch FastAPI server."""
    import uvicorn
    print(f"\n Starting Quantum Medicine Detector API on port {port}")
    print(f"   Docs: http://localhost:{port}/docs")
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, reload=True)


# --- Entry Point ----------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    print(f"\n{'='*55}")
    print(f"  Quantum Medicine Detection System v1.0.0")
    print(f"  Mode: {args.mode.upper()}")
    print(f"{'='*55}")

    if args.mode == "demo":
        run_demo()
    elif args.mode == "detect":
        if not args.image:
            print("[Error] Provide --image path for detect mode.")
        else:
            run_detect(args.image, args.n_qubits, args.shots)
    elif args.mode == "benchmark":
        run_benchmark()
    elif args.mode == "train":
        run_train(args.dataset, args.n_qubits, args.n_layers)
    elif args.mode == "server":
        run_server(args.port)

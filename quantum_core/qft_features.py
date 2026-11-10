"""
quantum_core/qft_features.py
-----------------------------------------------------------------
Quantum Fourier Transform (QFT) based feature extraction for
medicine packaging images.

The QFT transforms pixel data from the spatial domain to the
frequency domain, enabling detection of:
  - Hologram texture patterns
  - Watermark frequency signatures
  - Embossed text periodicity
  - Color gradient anomalies

Reference:
  - Coppersmith, D. "An approximate Fourier transform useful in
    quantum factoring" (1994), IBM Research Report.
-----------------------------------------------------------------
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


class QuantumFourierTransform:
    """
    QFT circuit builder and frequency-domain feature extractor.
    
    Args:
        n_qubits (int): Number of qubits (2^n frequency bins)
    """

    def __init__(self, n_qubits: int = 4):
        self.n_qubits  = n_qubits
        self.n_bins    = 2 ** n_qubits
        self.simulator = AerSimulator()

    # --- QFT Circuit Construction -----------------------------

    def qft_circuit(self, inverse: bool = False) -> QuantumCircuit:
        """
        Build QFT or inverse-QFT circuit.
        
        Args:
            inverse (bool): If True, build QFTT
            
        Returns:
            QuantumCircuit: QFT circuit
        """
        qc = QuantumCircuit(self.n_qubits, name="QFT" if not inverse else "QFT")

        def _add_qft(circuit, n):
            if n == 0:
                return
            n -= 1
            circuit.h(n)
            for qubit in range(n):
                k = n - qubit
                circuit.cp(np.pi / (2 ** k), qubit, n)
            _add_qft(circuit, n)

        _add_qft(qc, self.n_qubits)

        # Swap qubits for correct bit ordering
        for i in range(self.n_qubits // 2):
            qc.swap(i, self.n_qubits - i - 1)

        if inverse:
            qc = qc.inverse()

        return qc

    # --- Signal Encoding --------------------------------------

    def encode_signal(self, signal: np.ndarray) -> QuantumCircuit:
        """
        Encode a normalized signal (1D) into a quantum state.
        
        The signal amplitudes become quantum state amplitudes via
        amplitude encoding: |> = Sigma a|i>, where Sigma|a|^2 = 1
        
        Args:
            signal: 1D numpy array (length must be 2^n_qubits)
            
        Returns:
            QuantumCircuit: State preparation circuit
        """
        assert len(signal) == self.n_bins, \
            f"Signal length must be {self.n_bins} (= 2^{self.n_qubits})"

        # Normalize to unit norm for valid quantum state
        norm = np.linalg.norm(signal.astype(complex))
        if norm < 1e-9:
            norm = 1.0
        norm_signal = signal.astype(complex) / norm

        qc = QuantumCircuit(self.n_qubits, name="Encode")
        qc.initialize(norm_signal.tolist(), range(self.n_qubits))
        return qc

    # --- Full QFT Pipeline ------------------------------------

    def apply_qft_to_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Encode signal -> apply QFT -> extract frequency amplitudes.
        
        Args:
            signal: 1D numpy array (image row/column projection)
            
        Returns:
            np.ndarray: Frequency-domain amplitudes |F(k)|
        """
        enc_qc  = self.encode_signal(signal)
        qft_qc  = self.qft_circuit()
        full_qc = enc_qc.compose(qft_qc)

        sv      = Statevector(full_qc)
        freq_amps = np.abs(sv.data)   # |amplitude| of each frequency bin
        return freq_amps

    # --- Image Feature Extraction -----------------------------

    def extract_image_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract quantum QFT features from a grayscale image.
        
        Strategy:
          1. Compute row-wise and column-wise projections
          2. Apply QFT to each projection
          3. Concatenate as feature vector
        
        Args:
            image: 2D grayscale numpy array (H  W)
            
        Returns:
            np.ndarray: Concatenated QFT feature vector
        """
        img = image.astype(np.float32)

        # Row projection: mean of each row
        row_proj = img.mean(axis=1)
        # Column projection: mean of each column
        col_proj = img.mean(axis=0)

        # Resize projections to 2^n_qubits using interpolation
        from scipy.interpolate import interp1d

        def resize_signal(sig, target_len):
            x_old = np.linspace(0, 1, len(sig))
            x_new = np.linspace(0, 1, target_len)
            f     = interp1d(x_old, sig, kind="linear")
            return f(x_new)

        row_proj_r = resize_signal(row_proj, self.n_bins)
        col_proj_r = resize_signal(col_proj, self.n_bins)

        # Apply QFT to each projection
        row_freq = self.apply_qft_to_signal(row_proj_r)
        col_freq = self.apply_qft_to_signal(col_proj_r)

        # Diagonal projection (captures texture diagonally)
        diag_proj = np.array([img[min(i, img.shape[0]-1),
                                   min(i, img.shape[1]-1)]
                               for i in range(min(img.shape))])
        diag_proj_r = resize_signal(diag_proj, self.n_bins)
        diag_freq   = self.apply_qft_to_signal(diag_proj_r)

        features = np.concatenate([row_freq, col_freq, diag_freq])
        return features

    def extract_multi_channel_features(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Extract QFT features from all 3 RGB channels separately.
        
        Args:
            image_rgb: H  W  3 RGB numpy array
            
        Returns:
            np.ndarray: Concatenated features from R, G, B channels
        """
        all_features = []
        channel_names = ["Red", "Green", "Blue"]

        for ch_idx, ch_name in enumerate(channel_names):
            channel = image_rgb[:, :, ch_idx]
            feats   = self.extract_image_features(channel)
            all_features.append(feats)
            print(f"[QFT] {ch_name} channel features: {feats.shape[0]} dims")

        return np.concatenate(all_features)

    # --- Hologram Detection -----------------------------------

    def detect_hologram_signature(self, image: np.ndarray,
                                   threshold: float = 0.15) -> dict:
        """
        Detect hologram frequency signatures.
        
        Holograms produce characteristic high-frequency peaks.
        We analyze the frequency spectrum for such patterns.
        
        Args:
            image: Grayscale image array
            threshold: Power threshold for peak detection
            
        Returns:
            dict with hologram_detected, peak_frequencies, spectrum
        """
        features = self.extract_image_features(image)
        spectrum = features[:self.n_bins]   # Row frequency spectrum

        # Detect peaks in frequency domain
        from scipy.signal import find_peaks
        peaks, props = find_peaks(spectrum, height=threshold)

        # High-frequency content ratio (hologram = many high-freq peaks)
        mid = self.n_bins // 2
        hf_ratio = spectrum[mid:].sum() / (spectrum.sum() + 1e-9)

        return {
            "hologram_detected": bool(hf_ratio > 0.35),
            "hf_ratio":          float(hf_ratio),
            "peak_count":        int(len(peaks)),
            "peak_frequencies":  peaks.tolist(),
            "spectrum":          spectrum,
        }

    # --- Visualization ----------------------------------------

    def plot_frequency_spectrum(self, image: np.ndarray,
                                 title: str = "QFT Frequency Spectrum",
                                 save_path: str = None):
        """Plot frequency spectrum of the image."""
        features = self.extract_image_features(image)
        row_spec  = features[:self.n_bins]
        col_spec  = features[self.n_bins:2*self.n_bins]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].bar(range(self.n_bins), row_spec, color="steelblue", alpha=0.8)
        axes[0].set_title("Row Frequency Spectrum (QFT)")
        axes[0].set_xlabel("Frequency Bin")
        axes[0].set_ylabel("Amplitude |F(k)|")
        axes[0].grid(alpha=0.3)

        axes[1].bar(range(self.n_bins), col_spec, color="coral", alpha=0.8)
        axes[1].set_title("Column Frequency Spectrum (QFT)")
        axes[1].set_xlabel("Frequency Bin")
        axes[1].set_ylabel("Amplitude |F(k)|")
        axes[1].grid(alpha=0.3)

        plt.suptitle(title, fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[QFT] Spectrum saved to {save_path}")
        plt.show()

    def compare_spectra(self, image1: np.ndarray, image2: np.ndarray,
                        label1: str = "Genuine", label2: str = "Counterfeit",
                        save_path: str = None):
        """
        Compare QFT spectra of two images (genuine vs. counterfeit).
        """
        f1 = self.extract_image_features(image1)[:self.n_bins]
        f2 = self.extract_image_features(image2)[:self.n_bins]

        # Spectral similarity (cosine distance)
        similarity = float(np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-9))

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(self.n_bins)
        ax.plot(x, f1, "b-o", label=label1, markersize=5, linewidth=1.5)
        ax.plot(x, f2, "r-s", label=label2, markersize=5, linewidth=1.5, alpha=0.8)
        ax.fill_between(x, f1, f2, alpha=0.15, color="purple", label="Difference")
        ax.set_title(f"QFT Spectral Comparison\n(Cosine Similarity = {similarity:.4f})")
        ax.set_xlabel("Frequency Bin k")
        ax.set_ylabel("Amplitude |F(k)|")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        return similarity


# ---------------------------------------------
# Quick test / demo
# ---------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Quantum Fourier Transform Feature Extraction - Demo")
    print("=" * 60)

    qft = QuantumFourierTransform(n_qubits=4)   # 16 frequency bins

    # Synthetic genuine image (smooth texture)
    np.random.seed(42)
    genuine_img    = np.random.normal(128, 20, (32, 32)).clip(0, 255).astype(np.float32)

    # Synthetic counterfeit image (noisy texture)
    counterfeit_img = np.random.normal(128, 60, (32, 32)).clip(0, 255).astype(np.float32)

    # Extract features
    gen_feats  = qft.extract_image_features(genuine_img)
    fake_feats = qft.extract_image_features(counterfeit_img)

    print(f"\n[QFT] Genuine feature vector shape    : {gen_feats.shape}")
    print(f"[QFT] Counterfeit feature vector shape: {fake_feats.shape}")

    # Hologram detection
    holo_result = qft.detect_hologram_signature(genuine_img)
    print(f"\n[Hologram Detection]")
    print(f"  Detected : {holo_result['hologram_detected']}")
    print(f"  HF Ratio : {holo_result['hf_ratio']:.4f}")
    print(f"  Peaks    : {holo_result['peak_count']}")

    print("\n[[OK]] QFT feature extraction complete.")

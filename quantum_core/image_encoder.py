"""
quantum_core/image_encoder.py
-----------------------------------------------------------------
Quantum Image Encoding using NEQR and FRQI representations.

References:
  - NEQR: Zhang et al., "NEQR: A novel enhanced quantum 
    representation of digital images" (2013)
  - FRQI: Le et al., "A flexible representation of quantum 
    images for polynomial preparation, image compression, 
    and processing operations" (2011)
-----------------------------------------------------------------
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.visualization import circuit_drawer
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings("ignore")


class NEQREncoder:
    """
    Novel Enhanced Quantum Representation (NEQR) Image Encoder.
    
    Encodes a grayscale image of size 2^n x 2^n into a quantum state
    using 2n position qubits and 8 color qubits (for 8-bit grayscale).
    
    Quantum State: |I> = (1/2^n) Sigma|C(Y,X)>|YX>
    
    Args:
        n_pos_qubits (int): Number of position qubits per axis (image = 2^n x 2^n)
        n_color_qubits (int): Color depth qubits (default 8 for 256 gray levels)
    """

    def __init__(self, n_pos_qubits: int = 2, n_color_qubits: int = 8):
        self.n_pos_qubits = n_pos_qubits
        self.n_color_qubits = n_color_qubits
        self.image_size = 2 ** n_pos_qubits           # e.g., 4x4 for n=2
        self.total_qubits = 2 * n_pos_qubits + n_color_qubits
        self.simulator = AerSimulator()

    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Load and resize image to quantum-compatible size."""
        img = Image.open(image_path).convert("L")     # Grayscale
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        pixels = np.array(img, dtype=np.uint8)
        print(f"[NEQR] Image loaded: {pixels.shape}, range [{pixels.min()}, {pixels.max()}]")
        return pixels

    def preprocess_array(self, image_array: np.ndarray) -> np.ndarray:
        """Resize a numpy array image to quantum-compatible size."""
        img = Image.fromarray(image_array.astype(np.uint8))
        img = img.convert("L").resize((self.image_size, self.image_size), Image.LANCZOS)
        return np.array(img, dtype=np.uint8)

    def encode(self, pixels: np.ndarray) -> QuantumCircuit:
        """
        Build NEQR quantum circuit for the given pixel array.
        
        Returns:
            QuantumCircuit: The encoded NEQR circuit
        """
        # Registers: color | Y-position | X-position
        color_reg  = QuantumRegister(self.n_color_qubits, name="color")
        y_reg      = QuantumRegister(self.n_pos_qubits,   name="Y")
        x_reg      = QuantumRegister(self.n_pos_qubits,   name="X")
        qc         = QuantumCircuit(color_reg, y_reg, x_reg)

        # Step 1: Superposition over all pixel positions
        qc.h(y_reg)
        qc.h(x_reg)
        qc.barrier(label="Superposition")

        # Step 2: Encode color (grayscale value) for each pixel
        for y in range(self.image_size):
            for x in range(self.image_size):
                gray_val = int(pixels[y, x])
                # Convert to 8-bit binary
                bits = format(gray_val, f"0{self.n_color_qubits}b")

                # Encode Y-position using X gates + control
                y_bits = format(y, f"0{self.n_pos_qubits}b")
                x_bits = format(x, f"0{self.n_pos_qubits}b")

                # Flip position bits where bit == '0' (for multi-controlled gate)
                for i, bit in enumerate(y_bits):
                    if bit == "0":
                        qc.x(y_reg[i])
                for i, bit in enumerate(x_bits):
                    if bit == "0":
                        qc.x(x_reg[i])

                # Apply MCX gate for each color bit that is '1'
                controls = list(y_reg) + list(x_reg)
                for i, bit in enumerate(bits):
                    if bit == "1":
                        qc.mcx(controls, color_reg[i])

                # Undo position flips
                for i, bit in enumerate(y_bits):
                    if bit == "0":
                        qc.x(y_reg[i])
                for i, bit in enumerate(x_bits):
                    if bit == "0":
                        qc.x(x_reg[i])

        qc.barrier(label="NEQR Encoded")
        return qc

    def encode_from_path(self, image_path: str) -> tuple[QuantumCircuit, np.ndarray]:
        """Full pipeline: load image -> return (circuit, pixels)."""
        pixels = self.preprocess_image(image_path)
        circuit = self.encode(pixels)
        print(f"[NEQR] Circuit depth: {circuit.depth()}, Qubits: {circuit.num_qubits}")
        return circuit, pixels

    def get_statevector_features(self, circuit: QuantumCircuit) -> np.ndarray:
        """
        Simulate the circuit and extract statevector as feature vector.
        
        Returns:
            np.ndarray: Real-valued amplitude vector (2^n features)
        """
        from qiskit.quantum_info import Statevector
        sv = Statevector(circuit)
        amplitudes = np.abs(sv.data)   # Magnitude of complex amplitudes
        return amplitudes

    def visualize_circuit(self, circuit: QuantumCircuit, save_path: str = None):
        """Draw the quantum circuit."""
        fig = circuit.draw("mpl", fold=80)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[NEQR] Circuit saved to {save_path}")
        plt.show()


class FRQIEncoder:
    """
    Flexible Representation of Quantum Images (FRQI) Encoder.
    
    Encodes a 2^n  2^n image as:
      |I> = (1/2^n) Sigma (cos(theta_i)|0> + sin(theta_i)|1>) x |i>
    
    where theta_i = pi.c_i / 2  maps pixel value c_i  [0,255] -> angle.
    Uses only 1 color qubit (memory-efficient, good for NISQ devices).
    
    Args:
        n_pos_qubits (int): Position qubits (image = 2^n  2^n)
    """

    def __init__(self, n_pos_qubits: int = 2):
        self.n_pos_qubits    = n_pos_qubits
        self.image_size      = 2 ** n_pos_qubits
        self.total_pos_qubits = 2 * n_pos_qubits
        self.total_qubits    = self.total_pos_qubits + 1  # +1 for color qubit
        self.simulator       = AerSimulator()

    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Load and normalize image pixels to [0, 1]."""
        img = Image.open(image_path).convert("L")
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        pixels = np.array(img, dtype=np.float32) / 255.0
        return pixels

    def _pixel_to_angle(self, pixel_value: float) -> float:
        """Map pixel  [0,1] -> rotation angle theta  [0, pi/2]."""
        return np.pi * pixel_value / 2.0

    def encode(self, pixels: np.ndarray) -> QuantumCircuit:
        """
        Build FRQI circuit for the given normalized pixel array.
        
        Returns:
            QuantumCircuit: The FRQI encoded circuit
        """
        n_pos  = self.total_pos_qubits
        color  = QuantumRegister(1, name="color")
        pos    = QuantumRegister(n_pos, name="pos")
        qc     = QuantumCircuit(color, pos)

        # Step 1: Uniform superposition over all positions
        qc.h(pos)
        qc.barrier(label="Superposition")

        # Step 2: Encode each pixel's color as controlled-Ry rotation
        flat_pixels = pixels.flatten()
        for idx, pval in enumerate(flat_pixels):
            theta = self._pixel_to_angle(float(pval))
            if abs(theta) < 1e-9:
                continue   # Skip zero-angle rotations

            pos_bits = format(idx, f"0{n_pos}b")

            # Flip 0-bits for controlled gate
            for i, bit in enumerate(pos_bits):
                if bit == "0":
                    qc.x(pos[i])

            # Controlled-Ry on color qubit
            controls = list(pos)
            qc.mcx(controls, color[0])        # Ancilla trick for small circuits
            qc.ry(2 * theta, color[0])        # Ry(2theta)
            qc.mcx(controls, color[0])

            # Undo flips
            for i, bit in enumerate(pos_bits):
                if bit == "0":
                    qc.x(pos[i])

        qc.barrier(label="FRQI Encoded")
        print(f"[FRQI] Circuit depth: {qc.depth()}, Qubits: {qc.num_qubits}")
        return qc

    def encode_from_path(self, image_path: str) -> tuple[QuantumCircuit, np.ndarray]:
        """Full pipeline: load -> encode -> return (circuit, pixels)."""
        pixels  = self.preprocess_image(image_path)
        circuit = self.encode(pixels)
        return circuit, pixels


class QuantumImageFidelity:
    """
    Compute quantum state fidelity between two encoded images.
    
    Fidelity F = |<|>|^2 measures how similar two quantum image 
    states are. High fidelity -> similar images -> likely genuine.
    Low fidelity -> different images -> potentially counterfeit.
    """

    def compute_fidelity(self, circuit1: QuantumCircuit, circuit2: QuantumCircuit) -> float:
        """
        Compute fidelity between two quantum image circuits.
        
        Returns:
            float: Fidelity score  [0, 1]
        """
        from qiskit.quantum_info import Statevector, state_fidelity

        sv1 = Statevector(circuit1)
        sv2 = Statevector(circuit2)
        fidelity = state_fidelity(sv1, sv2)
        return float(fidelity)

    def fidelity_score(self, f: float) -> str:
        """Interpret fidelity score as authenticity label."""
        if f >= 0.90:
            return "[OK] GENUINE (High Fidelity)"
        elif f >= 0.70:
            return "  SUSPICIOUS (Medium Fidelity)"
        else:
            return "[FAIL] COUNTERFEIT (Low Fidelity)"


# ---------------------------------------------
# Quick test / demo
# ---------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  NEQR Quantum Image Encoder - Demo")
    print("=" * 60)

    # Create a synthetic 44 test image (grayscale)
    test_pixels = np.array([
        [0,   64,  128, 192],
        [32,  96,  160, 224],
        [16,  80,  144, 208],
        [48,  112, 176, 240],
    ], dtype=np.uint8)

    encoder = NEQREncoder(n_pos_qubits=2, n_color_qubits=8)
    circuit = encoder.encode(test_pixels)

    print(f"\nCircuit Summary:")
    print(f"  Total Qubits : {circuit.num_qubits}")
    print(f"  Circuit Depth: {circuit.depth()}")
    print(f"  Gate Count   : {circuit.size()}")

    features = encoder.get_statevector_features(circuit)
    print(f"\nStatevector features shape: {features.shape}")
    print(f"Feature vector (first 8):   {features[:8].round(4)}")

    print("\n" + "=" * 60)
    print("  FRQI Quantum Image Encoder - Demo")
    print("=" * 60)

    frqi = FRQIEncoder(n_pos_qubits=2)
    norm_pixels = test_pixels.astype(np.float32) / 255.0
    frqi_circuit = frqi.encode(norm_pixels)
    print(f"  FRQI Qubits: {frqi_circuit.num_qubits}")

    print("\n[[OK]] Image encoding complete.")

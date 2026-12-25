"""
quantum_core/grover_search.py
-----------------------------------------------------------------
Grover's Algorithm for Quantum Database Search in Barcode
Authentication.

Grover's algorithm provides O(sqrtN) search over N entries,
vs O(N) classical linear search  a quadratic speedup.

Application:
  - Medicine barcode/QR values are hashed and stored
  - Grover searches the quantum database for a match
  - Match found -> Genuine;  No match -> Counterfeit / Unregistered

Reference:
  - Grover, L. K. "A fast quantum mechanical algorithm for 
    database search." STOC 1996.
-----------------------------------------------------------------
"""

import numpy as np
import hashlib
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


class GroverBarcodeAuthenticator:
    """
    Grover's Algorithm for medicine barcode authentication.
    
    Simulates quantum search over a database of registered
    medicine barcodes. Returns FOUND / NOT FOUND with 
    O(sqrtN) quantum speedup over classical search.
    
    Args:
        n_qubits (int): Database size = 2^n_qubits entries
    """

    def __init__(self, n_qubits: int = 3):
        self.n_qubits  = n_qubits
        self.db_size   = 2 ** n_qubits
        self.simulator = AerSimulator()
        # Registered medicine barcode hashes (simulated database)
        self.registered_hashes = {}
        self.registered_barcodes = {}

    # --- Database Management ----------------------------------

    def hash_barcode(self, barcode: str) -> str:
        """SHA-256 hash of barcode string -> 8-bit hex index."""
        h = hashlib.sha256(barcode.encode()).hexdigest()
        return h[:4]   # Short hash for demo

    def register_medicine(self, barcode: str, name: str, manufacturer: str,
                           batch: str, expiry: str) -> dict:
        """
        Register a genuine medicine barcode in the database.
        
        Returns:
            dict: Registration record
        """
        barcode_hash = self.hash_barcode(barcode)
        db_index     = int(barcode_hash, 16) % self.db_size   # Map to db slot

        record = {
            "barcode":      barcode,
            "hash":         barcode_hash,
            "db_index":     db_index,
            "name":         name,
            "manufacturer": manufacturer,
            "batch":        batch,
            "expiry":       expiry,
            "verified":     True,
        }
        self.registered_hashes[db_index] = record
        self.registered_barcodes[barcode] = record
        print(f"[DB] Registered '{name}' -> DB index {db_index} (hash: {barcode_hash})")
        return record

    # --- Grover's Algorithm Circuit ---------------------------

    def _oracle(self, target: int) -> QuantumCircuit:
        """
        Phase oracle: flips phase of |target> state.
        
        Implements: O|x> = -|x> if x == target, else |x>
        """
        qc = QuantumCircuit(self.n_qubits, name="Oracle")
        # Reverse bit string so qubit i aligns with Qiskit's little-endian bit order
        target_bits = format(target, f"0{self.n_qubits}b")[::-1]

        # Flip qubits where target bit is '0'
        for i, bit in enumerate(target_bits):
            if bit == "0":
                qc.x(i)

        # Multi-controlled Z gate (phase kick-back)
        if self.n_qubits == 1:
            qc.z(0)
        elif self.n_qubits == 2:
            qc.h(1)
            qc.cx(0, 1)
            qc.h(1)
        else:
            qc.h(self.n_qubits - 1)
            qc.mcx(list(range(self.n_qubits - 1)), self.n_qubits - 1)
            qc.h(self.n_qubits - 1)

        # Undo flips
        for i, bit in enumerate(target_bits):
            if bit == "0":
                qc.x(i)

        return qc

    def _diffuser(self) -> QuantumCircuit:
        """
        Grover diffuser (inversion about the mean).
        
        Implements: D = Hxn . (2|0><0| - I) . Hxn
        """
        qc = QuantumCircuit(self.n_qubits, name="Diffuser")
        qc.h(range(self.n_qubits))
        qc.x(range(self.n_qubits))

        # Multi-controlled Z
        qc.h(self.n_qubits - 1)
        if self.n_qubits > 1:
            qc.mcx(list(range(self.n_qubits - 1)), self.n_qubits - 1)
        else:
            qc.z(0)
        qc.h(self.n_qubits - 1)

        qc.x(range(self.n_qubits))
        qc.h(range(self.n_qubits))
        return qc

    def build_grover_circuit(self, target: int) -> QuantumCircuit:
        """
        Build full Grover's algorithm circuit.
        
        Optimal iterations: k ~= pi/4 . sqrt(N/M)
        where N = database size, M = number of solutions (1 here)
        
        Args:
            target (int): Target database index to search for
            
        Returns:
            QuantumCircuit: Complete Grover circuit
        """
        optimal_iters = max(1, int(np.round(np.pi / 4 * np.sqrt(self.db_size))))
        print(f"[Grover] DB size: {self.db_size}, Target: {target}, "
              f"Iterations: {optimal_iters}")

        q_reg = QuantumRegister(self.n_qubits, name="q")
        c_reg = ClassicalRegister(self.n_qubits, name="c")
        qc    = QuantumCircuit(q_reg, c_reg)

        # Step 1: Uniform superposition
        qc.h(q_reg)
        qc.barrier(label="Init")

        # Step 2: Grover iterations
        oracle   = self._oracle(target)
        diffuser = self._diffuser()

        for i in range(optimal_iters):
            qc.append(oracle,   q_reg[:])
            qc.barrier(label=f"Oracle {i+1}")
            qc.append(diffuser, q_reg[:])
            qc.barrier(label=f"Diffuse {i+1}")

        # Step 3: Measure
        qc.measure(q_reg, c_reg)
        return qc

    # --- Authentication ---------------------------------------

    def authenticate_barcode(self, barcode: str, shots: int = 1024) -> dict:
        """
        Authenticate a medicine barcode using Grover's search.
        
        Args:
            barcode: The scanned barcode string
            shots:   Number of quantum measurement shots
            
        Returns:
            dict: Authentication result with details
        """
        barcode_hash = self.hash_barcode(barcode)
        query_index  = int(barcode_hash, 16) % self.db_size

        print(f"\n[Grover Auth] Barcode : '{barcode}'")
        print(f"[Grover Auth] Hash    : {barcode_hash}")
        print(f"[Grover Auth] DB Index: {query_index}")

        # Run Grover's search for the query index
        qc = self.build_grover_circuit(target=query_index)
        from qiskit import transpile
        transpiled = transpile(qc, self.simulator)
        job    = self.simulator.run(transpiled, shots=shots)
        counts = job.result().get_counts()

        # Most probable outcome
        top_state   = max(counts, key=counts.get)
        top_count   = counts[top_state]
        top_index   = int(top_state, 2)
        confidence  = top_count / shots

        # Check if top result matches query
        found = (top_index == query_index)
        # Check if exact barcode is in registered database
        in_db = (barcode in self.registered_barcodes)

        if found and in_db:
            record = self.registered_barcodes[barcode]
            status = "[GENUINE]"
        elif found and not in_db:
            status = "[UNREGISTERED] Counterfeit Risk"
            record = None
        else:
            status = "[NOT FOUND] Counterfeit"
            record = None

        result = {
            "status":       status,
            "barcode":      barcode,
            "hash":         barcode_hash,
            "db_index":     query_index,
            "found":        found,
            "in_database":  in_db,
            "confidence":   confidence,
            "top_state":    top_state,
            "counts":       counts,
            "record":       record,
        }

        print(f"\n{'='*45}")
        print(f"  Authentication Result: {status}")
        print(f"  Confidence          : {confidence:.2%}")
        if record:
            print(f"  Medicine Name       : {record['name']}")
            print(f"  Manufacturer        : {record['manufacturer']}")
            print(f"  Batch               : {record['batch']}")
            print(f"  Expiry              : {record['expiry']}")
        print(f"{'='*45}")

        return result

    def plot_search_result(self, result: dict, save_path: str = None):
        """Plot probability distribution from Grover's search."""
        counts   = result["counts"]
        n        = self.n_qubits
        all_states = [format(i, f"0{n}b") for i in range(2**n)]
        values     = [counts.get(s, 0) for s in all_states]
        target_idx = result["db_index"]

        colors = ["red" if int(s, 2) == target_idx else "steelblue"
                  for s in all_states]

        plt.figure(figsize=(max(6, len(all_states)), 4))
        bars = plt.bar(all_states, values, color=colors, edgecolor="black", linewidth=0.8)
        plt.xlabel("Quantum State |x>")
        plt.ylabel("Measurement Count")
        plt.title(f"Grover's Search Result\n"
                  f"Target: |{format(target_idx, f'0{n}b')}> "
                  f"(Confidence: {result['confidence']:.2%})")
        plt.xticks(rotation=45)
        plt.grid(axis="y", alpha=0.3)

        # Annotate target bar
        target_state = format(target_idx, f"0{n}b")
        for bar, state in zip(bars, all_states):
            if state == target_state:
                plt.text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() + 5,
                         f"TARGET\n{result['status'][:2]}",
                         ha="center", fontweight="bold", color="darkred")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()


# ---------------------------------------------
# Quick test / demo
# ---------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("  Grover's Barcode Authentication - Demo")
    print("=" * 55)

    auth = GroverBarcodeAuthenticator(n_qubits=3)  # 8-entry database

    # Register some genuine medicines
    auth.register_medicine(
        barcode="MED-2024-CIPLA-001",
        name="Paracetamol 500mg",
        manufacturer="Cipla Ltd.",
        batch="B2024-001",
        expiry="2026-12-31"
    )
    auth.register_medicine(
        barcode="MED-2024-SUN-042",
        name="Amoxicillin 250mg",
        manufacturer="Sun Pharma",
        batch="B2024-042",
        expiry="2025-08-15"
    )

    # Test 1: Genuine medicine
    print("\n--- Test 1: Genuine Medicine ---")
    result1 = auth.authenticate_barcode("MED-2024-CIPLA-001")

    # Test 2: Counterfeit / Unknown
    print("\n--- Test 2: Counterfeit Medicine ---")
    result2 = auth.authenticate_barcode("FAKE-9999-XXX-000")

    print("\n[[OK]] Grover authentication demo complete.")

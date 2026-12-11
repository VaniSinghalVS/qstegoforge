"""
neqr.py — NEQR Quantum Image Encoding & Decoding
Converts classical images into NEQR quantum circuit representations
and back, enabling quantum gate operations on pixel values.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
import cv2
import config


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load an image, convert to grayscale.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    return img


def image_to_neqr(img: np.ndarray) -> QuantumCircuit:
    """
    Encode a grayscale image into an NEQR quantum circuit.

    NEQR uses two quantum registers:
      - color register  : 8 qubits → stores pixel intensity (0–255)
      - position register: 12 qubits → stores (row, col) as binary (64x64)

    For each pixel, an X gate flips the qubit if the corresponding
    bit in the pixel value or position is 1.
    """
    height, width = img.shape
    n_position = config.NEQR_POSITION_QUBITS   # 12 qubits for position
    n_color    = config.NEQR_COLOR_QUBITS       # 8 qubits for color

    color_reg    = QuantumRegister(n_color,    name='color')
    position_reg = QuantumRegister(n_position, name='position')
    qc = QuantumCircuit(color_reg, position_reg)

    # Put position register in superposition (represents all pixels)
    qc.h(position_reg)

    for row in range(height):
        for col in range(width):
            pixel_value = int(img[row, col])
            position    = row * width + col  # flatten 2D →  1D index

            # To condition on the position register being exactly `position`,
            # we must flip (X-gate) the control qubits that correspond to '0' in `position`.
            for i in range(n_position):
                if not ((position >> i) & 1):
                    qc.x(position_reg[i])

            # Encode pixel color value as binary on color register
            # Apply mcx controlled by the entire position_reg
            for i in range(n_color):
                if (pixel_value >> i) & 1:
                    qc.mcx(position_reg, color_reg[i])
            
            # Uncompute the position register X-gates
            for i in range(n_position):
                if not ((position >> i) & 1):
                    qc.x(position_reg[i])

    return qc


def neqr_to_image(qc: QuantumCircuit, height: int, width: int, simulator_mode="shots", shots=2048) -> np.ndarray:
    """
    Decode an NEQR quantum circuit back to a classical image.
    Supports "shots" mode (shot noise) and "statevector" mode (perfect reconstruction).
    """
    from qiskit_aer import AerSimulator
    from qiskit import transpile

    img = np.zeros((height, width), dtype=np.uint8)
    n_color    = config.NEQR_COLOR_QUBITS
    n_position = config.NEQR_POSITION_QUBITS

    if simulator_mode == "statevector":
        # Extract the exact statevector without shot noise
        qc_sv = qc.copy()
        qc_sv.save_statevector()
        simulator = AerSimulator(method='statevector')
        compiled = transpile(qc_sv, simulator)
        job = simulator.run(compiled)
        result = job.result()
        sv = result.get_statevector()
        
        # In a superposition of 4096 states, each amplitude is 1/sqrt(4096).
        # Probability is 1/4096. We find states with non-zero probability.
        probs = sv.probabilities_dict()
        for bitstring, prob in probs.items():
            if prob > 1e-6:  # effectively > 0
                bits = bitstring.replace(" ", "")
                position_bits = bits[:n_position]
                color_bits    = bits[n_position:]

                pixel_value = int(color_bits, 2)
                position    = int(position_bits, 2)

                row = position // width
                col = position % width

                if row < height and col < width:
                    img[row, col] = pixel_value
    else:
        # Shot-based simulation (will have noise/missing pixels if shots are too low)
        qc_measured = qc.copy()
        qc_measured.measure_all()

        simulator = AerSimulator()
        compiled  = transpile(qc_measured, simulator)
        job       = simulator.run(compiled, shots=shots)
        counts    = job.result().get_counts()

        for bitstring, count in counts.items():
            bits = bitstring.replace(" ", "")
            position_bits = bits[:n_position]
            color_bits    = bits[n_position:]

            pixel_value = int(color_bits, 2)
            position    = int(position_bits, 2)

            row = position // width
            col = position % width

            # If there are multiple color values measured for a position (due to noise/superposition),
            # the last one wins, but ideally we'd take the most frequent.
            # To handle this properly, one would use majority voting, but for simplicity we overwrite.
            if row < height and col < width:
                img[row, col] = pixel_value

    return img


if __name__ == "__main__":
    import os

    # Quick smoke test with a synthetic image
    test_img = np.random.randint(0, 256, config.IMAGE_SIZE, dtype=np.uint8)
    print("Original image shape:", test_img.shape)
    print("Sample pixel [0,0]:", test_img[0, 0])

    qc = image_to_neqr(test_img)
    print(f"NEQR circuit created: {qc.num_qubits} qubits, {qc.depth()} depth")
    print("NEQR encoding: OK")
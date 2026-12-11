import time
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

print("Starting benchmark...")
h, w = 64, 64
n_position = 12
n_color = 8

color_reg = QuantumRegister(n_color, name='color')
position_reg = QuantumRegister(n_position, name='position')
qc = QuantumCircuit(color_reg, position_reg)

qc.h(position_reg)

# Generate a random 64x64 image
rng = np.random.default_rng(42)
img = rng.integers(0, 256, (h, w), dtype=np.uint8)

t0 = time.perf_counter()
for row in range(h):
    for col in range(w):
        pixel_value = int(img[row, col])
        position = row * w + col
        
        # open control MCX logic
        # For position qubits that should be 0, apply X before and after
        zero_qubits = []
        for i in range(n_position):
            bit = (position >> i) & 1
            if bit == 0:
                zero_qubits.append(i)
        
        if zero_qubits:
            for q_idx in zero_qubits:
                qc.x(position_reg[q_idx])
                
        # Apply MCX for each color bit that is 1
        for j in range(n_color):
            c_bit = (pixel_value >> j) & 1
            if c_bit == 1:
                qc.mcx(position_reg, color_reg[j])
                
        if zero_qubits:
            for q_idx in zero_qubits:
                qc.x(position_reg[q_idx])

t1 = time.perf_counter()
print(f"Circuit construction took: {t1 - t0:.2f} seconds")
print(f"Number of qubits: {qc.num_qubits}, depth: {qc.depth()}, gates: {len(qc)}")

# Simulate
t2 = time.perf_counter()
qc_measured = qc.copy()
qc_measured.measure_all()
simulator = AerSimulator(method='statevector')
compiled = transpile(qc_measured, simulator)
t3 = time.perf_counter()
print(f"Compilation took: {t3 - t2:.2f} seconds")

t4 = time.perf_counter()
job = simulator.run(compiled, shots=1)
counts = job.result().get_counts()
t5 = time.perf_counter()
print(f"Simulation took: {t5 - t4:.2f} seconds")

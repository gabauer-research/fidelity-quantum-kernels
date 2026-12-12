"""Exact fidelity-feature ranks for q = d = 4.

The separable map uses one RY layer (L = 0). The interleaved maps place
a nearest-neighbour CNOT or CZ chain between two RY layers (L = 1).

The 16 real amplitudes give 136 distinct quadratic products. In each
projective pair [u:v], these features are homogeneous of degree two
(separable) or four (interleaved). Five distinct projective nodes per
coordinate suffice for interpolation, so the 625 grid points capture
all linear dependencies among the features.

Omitting state normalisation rescales rows, and omitting the off-diagonal
sqrt(2) weights rescales columns. Both preserve rank. The resulting integer
matrix has the same rank over the rationals and the reals.
"""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix


QUBITS = 4
INPUT_DIMENSION = 4
DEPTH = 1

# Homogeneous coordinates [u:v] with x = 2*atan2(v,u) in [0, pi].
NODES = ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1))

CIRCUIT_VARIANTS = (
    ("Separable", None, 0),
    ("CNOT", "cnot", DEPTH),
    ("CZ", "cz", DEPTH),
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "analytical"
SUMMARY_FILE = RESULTS_DIR / "exact_ranks.csv"


# The upper triangle indexes the 136 distinct entries of a(x) a(x)^T.
UPPER_I, UPPER_J = np.triu_indices(2**QUBITS)


def local_rotation_numerator(u: int, v: int) -> np.ndarray:
    """Return the integer numerator of a single-qubit RY rotation.

    The physical rotation is RY(x) = [[u, -v], [v, u]] / sqrt(u**2 + v**2),
    where x = 2*atan2(v,u). Python integer objects avoid fixed-width overflow.
    """
    return np.array([[u, -v], [v, u]], dtype=object)


def encoding_matrix(nodes: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Build the four-qubit encoding numerator in Qiskit basis order.

    Qiskit numbers qubit 0 as the least significant computational-basis bit.
    The reversed Kronecker order therefore represents the same RY layer as
    ``qfk.circuits.add_encoding_layer``.
    """
    matrix = np.array([[1]], dtype=object)
    for u, v in reversed(nodes):
        matrix = np.kron(matrix, local_rotation_numerator(u, v))
    return matrix


def apply_entangling_layer(amplitudes: np.ndarray, entangler: str) -> np.ndarray:
    """Apply the ordered nearest-neighbour CNOT or CZ chain exactly.

    Gate pairs are (0, 1), (1, 2), (2, 3), matching ``qfk.circuits``.
    Each CNOT acts on the already-updated basis index, so gate order is
    respected. CZ signs follow from the adjacent-bit parity.
    """
    if entangler == "cnot":
        output = np.zeros(2**QUBITS, dtype=object)
        for basis_index, coefficient in enumerate(amplitudes):
            target_index = basis_index
            for control in range(QUBITS - 1):
                if (target_index >> control) & 1:
                    target_index ^= 1 << (control + 1)
            output[target_index] = coefficient
        return output

    if entangler == "cz":
        output = amplitudes.copy()
        for basis_index in range(2**QUBITS):
            parity = sum(
                ((basis_index >> j) & 1) * ((basis_index >> (j + 1)) & 1)
                for j in range(QUBITS - 1)
            )
            if parity % 2:
                output[basis_index] *= -1
        return output

    raise ValueError("entangler must be 'cnot' or 'cz'")


def unnormalised_amplitudes(
    nodes: tuple[tuple[int, int], ...],
    entangler: str | None,
) -> np.ndarray:
    """Compute state amplitudes without irrational normalisation factors.

    For the separable reference, one encoding layer is applied. For CNOT
    and CZ, the same encoding layer surrounds the entangling chain.
    """
    encoding = encoding_matrix(nodes)
    first_layer = encoding[:, 0]  # Encoding applied to |0000>.

    if entangler is None:
        return first_layer

    return encoding @ apply_entangling_layer(first_layer, entangler)


def exact_feature_rank(entangler: str | None) -> int:
    """Return the rank of the integer feature matrix over the rationals."""
    rows = []
    for nodes in product(NODES, repeat=INPUT_DIMENSION):
        amplitudes = unnormalised_amplitudes(nodes, entangler)
        rows.append((amplitudes[UPPER_I] * amplitudes[UPPER_J]).tolist())

    feature_matrix = sp.Matrix(rows)
    assert feature_matrix.shape == (len(NODES) ** INPUT_DIMENSION, len(UPPER_I))
    return int(DomainMatrix.from_Matrix(feature_matrix).to_field().rank())


def main() -> None:
    """Write exact ranks and dependency counts to exact_ranks.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    grid_points = len(NODES) ** INPUT_DIMENSION
    quadratic_features = len(UPPER_I)
    print("Running exact four-qubit fidelity-feature rank calculation")
    print("---------------------------------------------------------")
    print(f"Qubits:                 q = {QUBITS}")
    print(f"Input dimension:        d = {INPUT_DIMENSION}")
    print(f"Entangling depth:       L = {DEPTH} (CNOT and CZ)")
    print(f"Grid points:            {grid_points}")
    print(f"Quadratic features:     {quadratic_features}")
    print("Arithmetic:             exact rational rank (SymPy)")
    print(f"Python version:         {sys.version.split()[0]}")
    print(f"NumPy version:          {np.__version__}")
    print(f"SymPy version:          {sp.__version__}")

    results = []
    for name, entangler, depth in CIRCUIT_VARIANTS:
        rank = exact_feature_rank(entangler)
        print(f"{name:<10} exact feature-span rank = {rank}")
        results.append(
            {
                "feature_map": name,
                "qubits": QUBITS,
                "input_dimension": INPUT_DIMENSION,
                "depth": depth,
                "grid_points": grid_points,
                "quadratic_features": quadratic_features,
                "exact_rank": rank,
                "linear_dependencies": quadratic_features - rank,
            }
        )

    fieldnames = list(results[0])
    with SUMMARY_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSummary saved to: {SUMMARY_FILE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

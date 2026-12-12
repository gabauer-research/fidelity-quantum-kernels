"""Fidelity kernels and Gram matrices from ideal state-vector simulations."""

import numpy as np
from qiskit.quantum_info import Statevector

from .circuits import feature_map_circuit


def compute_statevectors(X, entangler=None, depth=0):
    """Evaluate feature-map states using ideal state-vector simulation.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input angles, one per qubit.
    entangler : {'cnot', 'cz', None}, optional
        Nearest-neighbour entangling gate; ``None`` skips the gate chain.
    depth : int, optional
        Number of repetitions after the initial encoding layer.

    Returns
    -------
    numpy.ndarray of complex, shape (n_samples, 2**n_features)
        Encoded pure-state vectors, one per row.
    """
    states = []

    for x in X:
        qc = feature_map_circuit(
            x,
            entangler=entangler,
            depth=depth,
        )

        state = Statevector.from_instruction(qc)
        states.append(state.data)

    return np.asarray(states)


def fidelity_gram_matrix(X, entangler=None, depth=0):
    """Compute the fidelity Gram matrix for the inputs and circuit settings
    described in ``compute_statevectors``.

    Entry (i, j) is the squared magnitude of the overlap between states
    i and j. The result has shape (n_samples, n_samples) and unit diagonal.
    """
    states = compute_statevectors(
        X,
        entangler=entangler,
        depth=depth,
    )

    overlaps = states @ states.conj().T
    K = np.abs(overlaps) ** 2

    # Symmetrise to remove floating-point asymmetries.
    K = (K + K.T) / 2.0

    return K

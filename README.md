# Spectral and Effective Complexity of Fidelity Quantum Kernels

How do different quantum circuits measure similarity between classical inputs? How do the circuit and the input distribution shape the spectrum of the resulting kernel matrix?

This repository accompanies a master's thesis on fidelity quantum kernels. It contains an exact four-qubit rank calculation, six numerical studies and their [results](results/).

[Installation](#installation) · [Run individual studies](#reproduce-individual-results)

## From inputs to quantum states

A single rotation encodes an angle $x$ in the amplitudes of a qubit. The fidelity between two encoded states is the squared magnitude of their overlap.

```math
\begin{aligned}
\lvert\psi(x)\rangle &= R_y(x)\lvert 0\rangle
= \cos(x/2)\lvert 0\rangle + \sin(x/2)\lvert 1\rangle,\\
k_1(x,y) &= \left|\langle\psi(x)\mid\psi(y)\rangle\right|^2
= \cos^2\!\left(\frac{x-y}{2}\right).
\end{aligned}
```

Equal angles give fidelity one. Angles separated by $\pi$ produce orthogonal states and give fidelity zero.

For $q$ qubits, the encoding layer $S(\mathbf{x})$ applies one rotation per qubit. The [circuits](qfk/circuits.py) use either a single encoding layer or repeated encodings interleaved with a nearest-neighbour gate chain $V_c$.

```math
\begin{aligned}
U_{\mathrm{sep}}(\mathbf{x}) &= S(\mathbf{x}),\\
U_{c,L}(\mathbf{x}) &= S(\mathbf{x})[V_c S(\mathbf{x})]^L,
\quad c\in\{\mathrm{CNOT},\mathrm{CZ}\}.
\end{aligned}
```

Increasing $L$ adds both an entangling layer and another encoding of the same input.

## Kernel spectrum

For each circuit, the fidelity Gram matrix collects the squared magnitudes of pairwise overlaps of states prepared by that circuit.

```math
K_{ij}=\left|\langle\psi(\mathbf{x}_i)\mid\psi(\mathbf{x}_j)\rangle\right|^2.
```

For the separable circuit, the fidelity factors into single-qubit kernels. On the two-qubit [reference grid](experiments/reference_grid.py), both coordinates use the same five angles in Cartesian-product order. The resulting Gram matrix satisfies

```math
K_{\mathrm{sep}}=K_{\mathrm{1D}}\otimes K_{\mathrm{1D}}.
```

For eigenvalues $\lambda_1\geq\cdots\geq\lambda_n$, the effective rank (participation ratio) measures how evenly the spectral weight is distributed. The relative Frobenius error quantifies the loss from retaining only the leading $r$ eigenvalues.

```math
r_{\mathrm{eff}}(K)=\frac{(\sum_i\lambda_i)^2}{\sum_i\lambda_i^2},
\qquad
\varepsilon_r=\sqrt{\frac{\sum_{i>r}\lambda_i^2}{\sum_i\lambda_i^2}}.
```

The [input geometry study](results/input_geometry/geometry_summary.csv) illustrates the distinction between numerical and effective rank. For the four-qubit interleaved CNOT map with 25 inputs, every Gram matrix had numerical rank 25. Across 20 seeds, the mean effective rank was **11.36 for uniform inputs** and **3.10 for clustered inputs**.

## Exact feature ranks

With four qubits and four independent input coordinates, the 16 real amplitudes yield 136 quadratic features, including squares. The script evaluates these features on a grid of 625 points using integer rotation numerators. SymPy computes the matrix rank over the rationals.

| Feature map | Entangling layers | Encoding layers | Exact feature-span rank |
| --- | ---: | ---: | ---: |
| Separable | 0 | 1 | 81 |
| Interleaved CNOT | 1 | 2 | 120 |
| Interleaved CZ | 1 | 2 | 113 |

In each pair of projective coordinates, the features are homogeneous polynomials of degree two (separable) or four (interleaved). Five distinct projective nodes per coordinate suffice to recover all linear dependencies by interpolation.

The [rank script](analytical/four_qubit_rank.py) applies CNOT and CZ gates using bit operations on basis indices. This implements the same operators as the Kronecker products in the thesis appendix.

## Numerical protocol

The [core functions](qfk/) use Qiskit for ideal state-vector simulation. In the scaling controls, inactive qubits receive the fixed angle $\pi/2$.

The experiments check symmetry, unit diagonal and positive semidefiniteness within numerical tolerances. For the unnormalised matrix, eigenvalues with magnitude below $10^{-10}$ are set to zero. Numerical rank counts eigenvalues strictly greater than $10^{-10}$.

Randomised parameter studies use seeds 0–19. Each circuit comparison uses the same inputs for a given seed. Summaries report means and sample standard deviations across seeds. The representative spectral diagnostics use seed 42. Floating-point results may vary slightly across platforms.

## Installation

Clone the repository or extract the ZIP. Open a terminal in the project root and create a Python 3.11 environment.

**Windows (Git Bash)**

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Install and run**

```bash
python -m pip install -c constraints.txt -e .
python run_all.py
```

Each study runs in a separate process and saves figures without opening plot windows. The run stops if a study fails.

**Rerunning a study overwrites its CSV and PDF files in `results/`.** Use a separate copy to compare runs with the original results.

For a quick installation check, run `python -m experiments.reference_grid`. The expected numerical ranks are 9 (separable), 10 (CNOT) and 10 (CZ). The script also checks the separable Kronecker identity.

### Spyder

Select the project environment in Spyder. For an existing environment with all dependencies installed, run `python -m pip install --no-deps -e .` once from the project root in that environment's terminal. Restart the Spyder kernel, then open [run_all.py](run_all.py) or an individual script and press F5.

## Reproduce individual results

Each command runs independently from the project root.

| Study | Command | Results |
| --- | --- | --- |
| [Exact four-qubit ranks](analytical/four_qubit_rank.py) | `python -m analytical.four_qubit_rank` | [Exact ranks](results/analytical/exact_ranks.csv) |
| [Two-qubit reference grid](experiments/reference_grid.py) | `python -m experiments.reference_grid` | [Ranks and Kronecker errors](results/reference_grid/) |
| [Entangling depth](experiments/depth.py) | `python -m experiments.depth` | [Grid and random inputs](results/depth/) |
| [Qubit and input-dimension scaling](experiments/scaling.py) | `python -m experiments.scaling` | [Joint and controlled comparisons](results/scaling/) |
| [Input geometry](experiments/input_geometry.py) | `python -m experiments.input_geometry` | [Four input distributions](results/input_geometry/) |
| [Sample size](experiments/sample_size.py) | `python -m experiments.sample_size` | [Numerical and effective ranks](results/sample_size/) |
| [Spectral diagnostics](experiments/diagnostics.py) | `python -m experiments.diagnostics` | [Gram matrices, spectra, fidelities and approximation errors](results/diagnostics/) |

## Software versions

The numerical experiments and exact rank calculations use Python 3.11.17. The package versions in [constraints.txt](constraints.txt) are listed below.

| NumPy | SciPy | pandas | Matplotlib | Qiskit | SymPy |
| --- | --- | --- | --- | --- | --- |
| 2.4.6 | 1.17.1 | 3.1.0 | 3.11.2 | 2.6.1 | 1.11.1 |

For other compatible environments, `python -m pip install -e .` uses the broader requirements in [pyproject.toml](pyproject.toml).

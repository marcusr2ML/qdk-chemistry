# QDK/Chemistry → ALPS DMRG → QDK MPS → circuit

Hands a QDK molecular-orbital Hamiltonian to the [ALPS](https://github.com/ALPSim/ALPS) `dmrg` application, without truncating it, and brings the ground state back into QDK as an `MPSContainer`. That MPS can then be loaded onto qubits with QDK's `matrix_product_state` state prep and used for time evolution.

```python
from qdk_alps_dmrg import run_dmrg

res = run_dmrg(hamiltonian, n_alpha, n_beta, maxstates=128, sweeps=8)
res.energy          # DMRG energy, core energy included
res.wavefunction    # QDK Wavefunction(MPSContainer) on the Hamiltonian's orbitals
res.mps             # raw ALPS tensors, A_i[left bond, local state, right bond]
```

`res.wavefunction` supports QDK's own `get_coefficient`, `norm`, `overlap` and JSON/HDF5 round trips, and goes straight into the state prep:

```python
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import AlgorithmRef

circuit = create("state_prep", "matrix_product_state", rotation_bit_precision=10,
                 unitary_synthesis=AlgorithmRef("circuit_mapper", "unitary_synthesis_block_sparse")
                 ).run(res.wavefunction)
```

## How the Hamiltonian is mapped

Each MO is one ALPS site, in QDK's orbital order. Nothing is dropped:

- each orbital has its own site term, h<sub>pp</sub> n + (pp|pp) n<sub>↑</sub>n<sub>↓</sub>;
- each orbital pair has its own bond term, holding h<sub>pq</sub> and every two-body element over exactly those two orbitals;
- each set of 3 or 4 orbitals has an ALPS n-site term (`NSITETERM`) holding every two-body element over that set.

## How the MPS is handed to QDK

The ALPS tensors are put in QDK's local basis order (0, ↑, ↓, ↑↓), then compressed:

- a left-to-right QR sweep, then a right-to-left SVD in each particle-number sector, so every bond ends up at its exact Schmidt rank;
- each site is stored block-sparse, blocked by the total particle number on its bonds;
- the result is right-canonical with orthogonality center 0, which is what the state prep expects.

Both steps matter for the state prep. Without them, Hubbard L=6 (3↑3↓, 10-bit rotations) never finished; with them it takes 46 s. Running `compression_report.py` produces the details (`ablation.py` makes the numbers it reads).

[`QDK_PR_INTEGRATION_NOTES.pdf`](QDK_PR_INTEGRATION_NOTES.pdf) lists what this plugin had to add to use #814 and #540.

## Requirements

- **qdk-chemistry** with `MPSContainer` and its sign convention ([microsoft/qdk-chemistry#814](https://github.com/microsoft/qdk-chemistry/pull/814)). The state-prep check and the examples also need [#540](https://github.com/microsoft/qdk-chemistry/pull/540) merged on top.
- **ALPS** master (n-site terms #216/#263, full-precision couplings #221), built with `dmrg` and `parameter2xml`.
- Environment:
  - `ALPS_SOURCE`: the ALPS checkout (default `~/ALPS`).
  - `ALPS_BIN`: its build's `bin` directory (default `$ALPS_SOURCE/build/bin`).
- `h5py`; `qiskit-aer` and `matplotlib` for the examples.

## Checks

```bash
export ALPS_SOURCE=<ALPS checkout> ALPS_BIN=<ALPS build>/bin
python check_dmrg_mps.py        # DMRG energy and MPS vs dense ED and QDK CASCI
python check_mps_container.py   # MPSContainer vs CASCI: overlap, coefficients, norm, JSON round trip
python check_mps_state_prep.py  # #540 circuit reproduces the DMRG state (SSH L=4, 6; Hubbard L=6)
python time_dmrg.py             # wall time: QDK CASCI vs ALPS dmrg
```

The cases are a Hubbard chain and STO-3G H<sub>4</sub>, LiH, H<sub>6</sub> and H<sub>8</sub>, all with the full Hamiltonian.

## Examples

- [`ssh_edge_release.py`](ssh_edge_release.py) runs an SSH–Hubbard chain (default L=12, 24 qubits). The DMRG ground state in a trap is loaded by the #540 circuit, the trap is released, and Trotter evolution is checked against exact propagation. In the topological phase, part of the density stays on the edge site; in the trivial phase it drains away.
- [`release_from_trap.py`](release_from_trap.py) is the same release for a plain Hubbard chain.
- [`pair_state_prep.py`](pair_state_prep.py) prepares a 1↑1↓ state directly from its L² amplitudes, used as the alternative prep (`SSH_PREP=pair`).

# QDK/Chemistry → ALPS DMRG

Hands a QDK molecular-orbital Hamiltonian to the [ALPS](https://github.com/ALPSim/ALPS) `dmrg` application and reads back the ground state as a matrix product state (MPS). Importing `qdk_alps_dmrg` registers `alps_dmrg` as a QDK multi-configuration calculator, used like QDK's own CASCI:

```python
import qdk_alps_dmrg                      # registers "alps_dmrg"
from qdk_chemistry.algorithms import create

dmrg = create("multi_configuration_calculator", "alps_dmrg", max_states=256, sweeps=8)
energy, wavefunction = dmrg.run(hamiltonian, n_alpha, n_beta)

res = dmrg.last_result
res.mps           # [A_0, ..., A_{L-1}], A_i[left bond, local state, right bond]
res.site_basis    # Nup / Ndown of each local state, per site type
res.dropped       # the (pq|rs) elements that were truncated
```

Settings: `max_states`, `sweeps`, `lanczos_tolerance` (default 1e-12), `dropped_terms` (`"drop"` or `"fold"`, see below), `orbital_order` (`"given"` or `"fiedler"`, see below). The returned `wavefunction` is the MPS expanded in determinants, so it suits small active spaces.

## How the Hamiltonian is mapped

Each MO is one ALPS site, by default in QDK's orbital order. With `orbital_order="fiedler"` the sites follow `fiedler_order(hamiltonian)`: orbitals sorted by the Fiedler vector of the exchange graph K<sub>pq</sub> = |(pq|qp)|, which puts strongly coupled orbitals next to each other on the DMRG chain. The returned wavefunction is always in QDK's orbital order. The lattice is built from the integrals:

- one vertex type per orbital, carrying h<sub>pp</sub> and (pp|pp);
- one edge per orbital pair with a nonzero h<sub>pq</sub> or two-body element over exactly those two orbitals (density, exchange, pair hopping, correlated hopping), each edge its own bond type with numeric coefficients.

Two-body elements over three or four distinct orbitals are **dropped** and listed in `res.dropped`. `truncated_hamiltonian(hamiltonian)` returns the same truncation as a QDK `Hamiltonian`, so QDK solvers can be run on exactly what DMRG solved.

With `dropped_terms="fold"` they are instead replaced by their Hartree-Fock mean field, which is one-body and so fits on the lattice; `folded_hamiltonian(hamiltonian, n_alpha, n_beta)` is the corresponding QDK `Hamiltonian`. Folding is most effective in localized orbitals (e.g. QDK's `qdk_pipek_mezey` localizer), where the dropped elements are small.

## Requirements

- An ALPS `dmrg` with `SAVE_MPS` (branch `dmrg-save-mps-upstream` of [marcusr2ML/ALPS](https://github.com/marcusr2ML/ALPS)) that also includes [ALPSim/ALPS#221](https://github.com/ALPSim/ALPS/pull/221). Without #221, ALPS keeps 6 significant digits of every coupling.
- `ALPS_BIN` pointing at the directory holding `dmrg` and `parameter2xml`, or both on `PATH`.
- From a build tree rather than an install: `ALPS_XML_PATH=<ALPS source>/src/alps/resources`.
- `h5py`; `qiskit` for `check_mps_qpe.py`.

[`TESTING_GUIDE.pdf`](TESTING_GUIDE.pdf) walks through the ALPS build, the Python setup and both checks step by step, with expected output. [`QDK_ALPS_DMRG_DECK.pdf`](QDK_ALPS_DMRG_DECK.pdf) is a short slide overview of the pipeline and its results.

## Checks

```bash
export ALPS_BIN=<ALPS build>/bin ALPS_XML_PATH=<ALPS source>/src/alps/resources
python check_dmrg_mps.py     # about 1 minute
python check_mps_qpe.py      # about 22 minutes
python check_dmrg_fold.py    # about 2 minutes
python check_dmrg_order.py   # about 7 minutes
python check_qpe_scaled.py   # about 2.5 hours
```

For a Hubbard chain and STO-3G H<sub>4</sub>, LiH, H<sub>6</sub> and H<sub>8</sub>, [`check_dmrg_mps.py`](check_dmrg_mps.py) compares the DMRG energy and the saved MPS against dense exact diagonalization and QDK CASCI of the truncated Hamiltonian, and reports the truncation error against CASCI of the full Hamiltonian.

For STO-3G H<sub>4</sub> at two bond lengths, [`check_mps_qpe.py`](check_mps_qpe.py) prepares the MPS as a QDK circuit and runs iterative QPE with the full Jordan-Wigner Hamiltonian. The QPE energy matches QDK CASCI of the full Hamiltonian to within one phase bin, not the DMRG energy of the truncated one.

[`check_dmrg_fold.py`](check_dmrg_fold.py) compares dropping and folding in canonical and Pipek-Mezey orbitals: the DMRG error against full CASCI and the overlap of the MPS with the full ground state.

[`check_dmrg_order.py`](check_dmrg_order.py) runs H<sub>8</sub> and H<sub>10</sub> chains in canonical and Pipek-Mezey orbitals with both orders. Without truncation both reproduce CASCI with overlap 1; at MAXSTATES 16-32 in localized orbitals the Fiedler order cuts the DMRG error from 0.26-0.51 Eh to 3e-5-1.3e-3 Eh.

[`check_qpe_scaled.py`](check_qpe_scaled.py) runs QPE on H<sub>λ</sub> = H<sub>trunc</sub> + λ·(3/4-orbital terms), λ = 0.1, from the MPS of H<sub>trunc</sub>: a nearby target with overlap ≈ 0.999, still several phase bins from the DMRG energy. Every run lands within one bin of CASCI(H<sub>λ</sub>) (14 bits, 2 Trotter divisions).

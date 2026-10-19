# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

"""QPE test with a nearby target: H_lam = H_trunc + lam * D, D = the 3/4-orbital (pq|rs).

    ALPS_BIN=<ALPS build>/bin ALPS_XML_PATH=<ALPS source>/src/alps/resources python check_qpe_scaled.py

H_lam is treated as the full Hamiltonian. DMRG solves H_trunc (lam = 0), so
its MPS is close to the H_lam ground state (p ~ 0.998 at lam = 0.1) while
E_dmrg is still ~8e-3 Eh, several QPE bins, from E_casci(H_lam). QPE with
H_lam started from the MPS must return E_casci(H_lam), not E_dmrg.

Per case: the MPS -> circuit state gives <H_trunc> = E_dmrg; then iterative
QPE (14 bits, 2 Trotter divisions, 3 shots per bit) lands within one bin of
E_casci(H_lam) for every seed, and the predicted Trotter-plus-rounding error
is printed alongside. About 25 minutes.
"""

import os
import sys
import time

import numpy as np
from qiskit.quantum_info import Statevector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qdk_alps_dmrg  # noqa: F401  registers "alps_dmrg"
from check_dmrg_mps import molecule
from qdk_alps_dmrg import _rebuild, integrals, truncated_hamiltonian
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import AlgorithmRef, Element, MajoranaMapping

LAM = 0.1
NUM_BITS = 14
DIVISIONS = 2
SHOTS_PER_BIT = 3
SEEDS = (11, 12, 13)


def scaled_hamiltonian(ham, lam):
    """H_trunc + lam * (3/4-orbital part)."""
    h1, g, core = integrals(ham)
    gt = integrals(truncated_hamiltonian(ham))[1]
    return _rebuild(ham, h1, gt + lam * (g - gt), core)


def qpe(circuit, qh, t, seed):
    run = create("phase_estimation", "qdk_iterative", shots_per_bit=SHOTS_PER_BIT)
    run.settings().set(
        "qpe_circuit_builder",
        AlgorithmRef(
            "qpe_circuit_builder",
            "qdk_iterative",
            num_bits=NUM_BITS,
            unitary_builder=AlgorithmRef(
                "hamiltonian_unitary_builder",
                "trotter",
                time=t,
                num_divisions=DIVISIONS,
            ),
            controlled_circuit_mapper=AlgorithmRef(
                "controlled_circuit_mapper", "pauli_sequence"
            ),
        ),
    )
    run.settings().set(
        "circuit_executor",
        AlgorithmRef("circuit_executor", "qdk_full_state_simulator", seed=seed),
    )
    return run.run(state_preparation=circuit, qubit_hamiltonian=qh)


def main():
    casci = create("multi_configuration_calculator")
    dmrg = create(
        "multi_configuration_calculator", "alps_dmrg", max_states=256, sweeps=8
    )
    mapper = create("qubit_mapper", "qdk")
    bad = 0
    for d in (0.9, 1.5):
        ham = molecule([[0, 0, d * i] for i in range(4)], [Element.H] * 4)
        h_lam = scaled_hamiltonian(ham, LAM)
        core = ham.get_core_energy()
        jw = MajoranaMapping.jordan_wigner(8)

        e_dmrg, wf_mps = dmrg.run(ham, 2, 2)  # DMRG on H_trunc
        e_ci, _ = casci.run(h_lam, 2, 2)  # target: CASCI on H_lam
        circ = create("state_prep", "sparse_isometry_gf2x").run(wf_mps)
        q = circ.get_qiskit_circuit()
        q.remove_final_measurements()
        psi = Statevector(q).data

        qh = mapper.run(h_lam, jw)
        h_t = np.asarray(mapper.run(truncated_hamiltonian(ham), jw).to_matrix())
        w, v = np.linalg.eigh(np.asarray(qh.to_matrix()))
        k = int(np.argmin(np.abs(w + core - e_ci)))
        p = abs(v[:, k].conj() @ psi) ** 2
        e_handoff = (psi.conj() @ h_t @ psi).real + core
        t = np.pi / qh.schatten_norm
        bin_width = 2 * np.pi / (t * 2**NUM_BITS)

        print(
            f"\n== H4 chain {d} A, lam = {LAM}:  CASCI(H_lam) {e_ci:.6f}  "
            f"DMRG(H_trunc) {e_dmrg:.6f}  gap {e_dmrg - e_ci:+.1e} = "
            f"{abs(e_dmrg - e_ci) / bin_width:.1f} bins  p = {p:.5f}"
        )
        checks = [
            (
                "handoff  <MPS|H_trunc|MPS> = E_dmrg",
                abs(e_handoff - e_dmrg) < 1e-9,
                f"{abs(e_handoff - e_dmrg):.1e}",
            ),
            (
                "QPE      E_dmrg >= 3 bins from E_casci",
                abs(e_dmrg - e_ci) > 3 * bin_width,
                f"bin {bin_width:.2e}",
            ),
        ]
        for seed in SEEDS:
            t0 = time.time()
            e_qpe = qpe(circ, qh, t, seed).raw_energy + core
            ok = abs(e_qpe - e_ci) <= bin_width
            checks.append(
                (
                    f"QPE seed {seed}: within 1 bin of E_casci(H_lam)",
                    ok,
                    (
                        f"E {e_qpe:.6f}  dE {e_qpe - e_ci:+.2e}  "
                        f"(E_dmrg off by {e_qpe - e_dmrg:+.2e})  [{time.time() - t0:.0f}s]"
                    ),
                )
            )
            print(
                f"   seed {seed}: E_qpe {e_qpe:.6f}  dE {e_qpe - e_ci:+.2e}", flush=True
            )
        for name, ok, info in checks:
            bad += not ok
            print(f"   {'ok  ' if ok else 'FAIL'} {name:46} {info}")
    print("\nALL PASS" if not bad else f"\n{bad} FAILURE(S)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

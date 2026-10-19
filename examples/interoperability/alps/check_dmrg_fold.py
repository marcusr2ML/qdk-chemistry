# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

"""Folding the dropped 3/4-orbital terms, in canonical and localized orbitals.

    ALPS_BIN=<ALPS build>/bin ALPS_XML_PATH=<ALPS source>/src/alps/resources python check_dmrg_fold.py

DMRG keeps only (pq|rs) over <= 2 distinct orbitals. ``dropped_terms="drop"``
deletes the rest; ``dropped_terms="fold"`` replaces them by their HF mean field
(one-body terms), see ``folded_hamiltonian``. Pipek-Mezey orbitals (QDK's
``qdk_pipek_mezey`` localizer, all orbitals) make the 3/4-orbital elements
small to begin with. Full-space CASCI is invariant under the rotation, so
CASCI(full H) is the same reference in both bases.

Per case and basis:
  [solver]  DMRG(fold) = CASCI on folded_hamiltonian  (what DMRG solved)
  [report]  E_dmrg - E_casci(full H) and p = |<GS_full|MPS>|^2, drop vs fold
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qdk_alps_dmrg  # noqa: F401  registers "alps_dmrg"
from check_dmrg_mps import ANG
from qdk_alps_dmrg import folded_hamiltonian
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import Element, Structure


def hamiltonians(coords_ang, elements, basis="sto-3g"):
    """Canonical and Pipek-Mezey MO Hamiltonians over all orbitals."""
    s = Structure(np.asarray(coords_ang, float) * ANG, elements)
    with open(os.devnull, "w") as null:  # SCF prints a report
        fd = os.dup(1)
        os.dup2(null.fileno(), 1)
        try:
            _, wf = create("scf_solver").run(s, 0, 1, basis)
            n = wf.get_orbitals().get_num_molecular_orbitals()
            loc = create("orbital_localizer", "qdk_pipek_mezey").run(
                wf, list(range(n)), list(range(n))
            )
            build = create("hamiltonian_constructor")
            out = {
                "canonical": build.run(wf.get_orbitals()),
                "localized": build.run(loc.get_orbitals()),
            }
        finally:
            os.dup2(fd, 1)
            os.close(fd)
    return out


def cases():
    H = Element.H
    yield "H4 chain 0.9 A", [[0, 0, 0.9 * i] for i in range(4)], [H] * 4, (2, 2)
    yield "H4 chain 1.5 A", [[0, 0, 1.5 * i] for i in range(4)], [H] * 4, (2, 2)
    yield "LiH 1.6 A", [[0, 0, 0], [0, 0, 1.6]], [Element.Li, H], (2, 2)
    yield (
        "H6 ring 1.0 A",
        [[np.cos(k * np.pi / 3), np.sin(k * np.pi / 3), 0] for k in range(6)],
        [H] * 6,
        (3, 3),
    )
    yield "H8 chain 1.0 A", [[0, 0, 1.0 * i] for i in range(8)], [H] * 8, (4, 4)


def overlap2(wf_a, wf_b):
    """|<a|b>|^2 for two determinant-expansion wavefunctions on the same orbitals."""
    a = dict(
        zip(
            (d.to_string() for d in wf_a.get_active_determinants()),
            np.ravel(wf_a.get_coefficients()),
        )
    )
    return (
        abs(
            sum(
                a.get(d.to_string(), 0.0) * c
                for d, c in zip(
                    wf_b.get_active_determinants(), np.ravel(wf_b.get_coefficients())
                )
            )
        )
        ** 2
    )


def main():
    casci = create("multi_configuration_calculator")
    drop = create(
        "multi_configuration_calculator", "alps_dmrg", max_states=256, sweeps=8
    )
    fold = create(
        "multi_configuration_calculator",
        "alps_dmrg",
        max_states=256,
        sweeps=8,
        dropped_terms="fold",
    )
    bad = 0
    for label, coords, elements, (na, nb) in cases():
        print(f"\n== {label}")
        for basis, ham in hamiltonians(coords, elements).items():
            e_full, wf_full = casci.run(ham, na, nb)
            e_drop, wf_drop = drop.run(ham, na, nb)
            e_fold, wf_fold = fold.run(ham, na, nb)
            e_ref, _ = casci.run(folded_hamiltonian(ham, na, nb), na, nb)
            ok = abs(e_fold - e_ref) < 1e-9
            bad += not ok
            print(
                f"   {basis:9}  CASCI(full) {e_full:.6f} | "
                f"drop: dE {e_drop - e_full:+.2e} p {overlap2(wf_full, wf_drop):.5f} | "
                f"fold: dE {e_fold - e_full:+.2e} p {overlap2(wf_full, wf_fold):.5f} | "
                f"{'ok  ' if ok else 'FAIL'} DMRG(fold) = CASCI(folded H) ({abs(e_fold - e_ref):.1e})",
                flush=True,
            )
    print("\nALL PASS" if not bad else f"\n{bad} FAILURE(S)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

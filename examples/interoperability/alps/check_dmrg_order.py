# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

"""DMRG orbital order: QDK's order vs the Fiedler order (``orbital_order="fiedler"``).

    ALPS_BIN=<ALPS build>/bin ALPS_XML_PATH=<ALPS source>/src/alps/resources python check_dmrg_order.py

STO-3G H8 and H10 chains, canonical and Pipek-Mezey orbitals, truncated H.

  [order]   at MAXSTATES = 256 (no truncation) both orders give CASCI's energy
            and |<CI|MPS>| = 1: the reordered MPS maps back to QDK's orbital
            order and fermion signs correctly
  [report]  at MAXSTATES = 16, 24, 32 the error against CASCI per order

In canonical orbitals the Fiedler order is QDK's own (energy order already
follows the exchange graph). Pipek-Mezey returns the orbitals in no spatial
order, and there the Fiedler order restores the chain.

MAXSTATES below 16 (two 4-state sites) crashes ALPS dmrg itself. About 7 minutes.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qdk_alps_dmrg  # noqa: F401  registers "alps_dmrg"
from check_dmrg_fold import hamiltonians, overlap2
from qdk_alps_dmrg import fiedler_order, truncated_hamiltonian
from qdk_chemistry.algorithms import create
from qdk_chemistry.data import Element

ORDERS = ("given", "fiedler")


def main():
    casci = create("multi_configuration_calculator")
    bad = 0
    for n in (8, 10):
        coords = [[0, 0, 1.0 * i] for i in range(n)]
        for basis, ham in hamiltonians(coords, [Element.H] * n).items():
            e_ci, wf_ci = casci.run(truncated_hamiltonian(ham), n // 2, n // 2)
            print(
                f"\n== H{n} chain 1.0 A, {basis}  CASCI(trunc) {e_ci:.6f}  "
                f"fiedler order {fiedler_order(ham)}"
            )
            for m in (16, 24, 32, 256):
                line = f"   m={m:3}"
                for ordering in ORDERS:
                    dmrg = create(
                        "multi_configuration_calculator",
                        "alps_dmrg",
                        max_states=m,
                        sweeps=8,
                        orbital_order=ordering,
                    )
                    e, wf = dmrg.run(ham, n // 2, n // 2)
                    ov = np.sqrt(overlap2(wf_ci, wf))
                    line += f" | {ordering}: dE {e - e_ci:+.2e} |<CI|MPS>| {ov:.10f}"
                    if m == 256:
                        ok = abs(e - e_ci) < 1e-9 and ov > 1 - 1e-9
                        bad += not ok
                        line += " ok" if ok else " FAIL"
                print(line, flush=True)
    print("\nALL PASS" if not bad else f"\n{bad} FAILURE(S)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

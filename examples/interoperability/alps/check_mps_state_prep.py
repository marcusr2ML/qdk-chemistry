"""ALPS dmrg MPS -> QDK "matrix_product_state" state prep (#540), checked exactly.

    python check_mps_state_prep.py   (needs #540 on top of #814)

Per case: run_dmrg -> res.wavefunction (right-canonical, center 0, bonds minimal)
-> create("state_prep", "matrix_product_state").run(wf). The prepared register is
read with Q# DumpMachine (bond and phase-gradient ancillas are released by then)
and compared with
  |<target|prep>|  target = MPSContainer.get_coefficient on every determinant of the
                   sector, placed at its Jordan-Wigner qubit index (qubit p = alpha p,
                   L + p = beta p)
  <H0>             of the prepared register, against E_dmrg
"""
import itertools
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from qdk_alps_dmrg import run_dmrg                                            # noqa: E402
from qdk_chemistry.algorithms import create                                   # noqa: E402
from qdk_chemistry.data import AlgorithmRef, Configuration, LatticeGraph, MajoranaMapping  # noqa: E402
from qdk_chemistry.utils import Logger                                        # noqa: E402
from qdk_chemistry.utils.model_hamiltonians import create_hubbard_hamiltonian  # noqa: E402
from qdk_chemistry.utils.qsharp import get_qsharp_context                     # noqa: E402

Logger.set_global_level(Logger.LogLevel.off)


def ssh(L, eps=0.0, U=4.0, w=0.4, v=1.0):
    bonds = {(i, i + 1): (w if i % 2 == 0 else v) for i in range(L - 1)}
    return create_hubbard_hamiltonian(LatticeGraph({**bonds, **{(j, i): x for (i, j), x in bonds.items()}}, L),
                                      eps, 1.0, U)


def cases():
    yield "SSH trap L=4 1u1d", ssh(4, np.array([0.0] * 2 + [4.0] * 2)), 1, 1
    yield "SSH trap L=6 1u1d", ssh(6, np.array([0.0] * 4 + [4.0] * 2)), 1, 1
    yield "Hubbard L=6 3u3d", create_hubbard_hamiltonian(LatticeGraph.chain(6, periodic=False), 0.0, 1.0, 4.0), 3, 3


def dump(op, n):
    ctx = get_qsharp_context()
    if not hasattr(ctx.code, "_DumpPrepared"):
        ctx.eval("operation _DumpPrepared(op : Qubit[] => Unit is Adj, n : Int) : Unit {"
                 " use qs = Qubit[n]; op(qs); Std.Diagnostics.DumpMachine(); ResetAll(qs); }")
    run = ctx.run(ctx.code._DumpPrepared, 1, op, n, save_events=True)
    out = np.zeros(1 << n, complex)
    for k, a in run[0]["events"][-1].state_dump().get_dict().items():
        out[k] = a
    return out


def target(wf, L, na, nb):
    n = 2 * L
    t = np.zeros(1 << n)
    for A in itertools.combinations(range(L), na):
        for B in itertools.combinations(range(L), nb):
            s = "".join("2" if p in A and p in B else "u" if p in A else "d" if p in B else "0" for p in range(L))
            qubits = list(A) + [L + p for p in B]
            t[sum(1 << q for q in qubits)] = float(wf.get_coefficient(Configuration.from_spin_half_string(s)))
    return t


def reverse_bits(v, n):
    idx = np.arange(1 << n)
    rev = np.zeros_like(idx)
    for b in range(n):
        rev |= ((idx >> b) & 1) << (n - 1 - b)
    return v[rev]


def main():
    print(f"{'case':26}{'chi':>5}{'bond q':>8}{'E_dmrg':>16}{'<H0> prep':>16}{'|dE|':>9}{'|<t|prep>|':>12}"
          f"{'prep s':>8}{'sim s':>8}", flush=True)
    bad = 0
    for label, H0, na, nb in cases():
        L = H0.get_orbitals().get_num_molecular_orbitals()
        n = 2 * L
        res = run_dmrg(H0, na, nb, maxstates=128, sweeps=8)
        wf = res.wavefunction
        chi = wf.get_container().max_bond_dimension()
        tgt = target(wf, L, na, nb)
        qh0 = create("qubit_mapper", "qdk").run(H0, MajoranaMapping.jordan_wigner(n))
        for bits in (6, 10):
            bad += check(label + f" b={bits}", wf, H0, res, tgt, qh0, n, chi, bits)
    print("MPS state prep reproduces the DMRG state" if not bad else f"{bad} MISMATCH(ES)")
    return 1 if bad else 0


def check(label, wf, H0, res, tgt, qh0, n, chi, bits):
        t0 = time.perf_counter()
        circ = create("state_prep", "matrix_product_state", rotation_bit_precision=bits,
                      unitary_synthesis=AlgorithmRef("circuit_mapper", "unitary_synthesis_block_sparse")).run(wf)
        t_prep = time.perf_counter() - t0
        t0 = time.perf_counter()
        prep = dump(circ._qsharp_op, n)
        t_sim = time.perf_counter() - t0
        ov = abs(np.vdot(tgt, prep)) / np.linalg.norm(tgt)
        ov_rev = abs(np.vdot(tgt, reverse_bits(prep, n))) / np.linalg.norm(tgt)
        if ov_rev > ov:                          # other bit order: report and use it
            print(f"  (dump is big-endian for {label})")
            prep, ov = reverse_bits(prep, n), ov_rev
        e = float((prep.conj() @ (qh0.to_matrix(sparse=True) @ prep)).real)
        ok = ov > 1 - (1e-1 if bits < 8 else 1e-2)
        print(f"{label:26}{chi:5d}{max(1, (chi - 1).bit_length()):8d}{res.energy:16.10f}{e:16.10f}"
              f"{abs(e - res.energy):9.1e}{ov:12.8f}{t_prep:8.1f}{t_sim:8.1f}" + ("" if ok else "  <-- MISMATCH"), flush=True)
        return not ok


if __name__ == "__main__":
    sys.exit(main())

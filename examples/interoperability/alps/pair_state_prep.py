"""State-prep circuit for one up + one down electron, O(L^2) gates.

QDK's sparse_isometry compresses the determinant bit matrix, but for a sector
state where every site appears in some determinant nothing compresses and it
falls back to a dense 2^(2L) preparation (2.1M CX at L = 10). This circuit
uses the structure instead:

    psi = sum_ij psi_ij |up on i>|down on j>      (JW: qubit i = (i, up), L + j = (j, down))

1. up block: one-hot state sum_i |psi_i| |e_i>    (cascade of CRy + CX)
2. for each i, controlled on up qubit i: one-hot state psi_i / |psi_i| on the down block.

Real amplitudes only (DMRG ground states here are real).
"""
import numpy as np
from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.circuit.library import RYGate


def _one_hot(qc, qubits, amps, ctrl=None):
    """|0..0> -> sum_k amps[k] |e_k> on `qubits` (normalized real amps), optionally controlled."""
    amps = np.asarray(amps, float)
    m = len(qubits)
    rest = np.sqrt(np.cumsum((amps ** 2)[::-1])[::-1])        # rest[k] = |amps[k:]|
    if ctrl is None:
        qc.x(qubits[0])
    else:
        qc.cx(ctrl, qubits[0])
    for k in range(m - 1):
        if rest[k + 1] < 1e-14:                                # nothing left to move on
            if amps[k] < 0:
                (qc.z(qubits[k]) if ctrl is None else qc.cz(ctrl, qubits[k]))
            break
        theta = 2 * np.arctan2(rest[k + 1], amps[k])           # keeps amps[k], moves the rest to k + 1
        if ctrl is None:
            qc.cry(theta, qubits[k], qubits[k + 1])
        else:
            qc.append(RYGate(theta).control(2), [ctrl, qubits[k], qubits[k + 1]])
        (qc.cx(qubits[k + 1], qubits[k]) if ctrl is None else qc.ccx(ctrl, qubits[k + 1], qubits[k]))
    else:
        if amps[m - 1] < 0:
            (qc.z(qubits[m - 1]) if ctrl is None else qc.cz(ctrl, qubits[m - 1]))


def pair_state_circuit(psi):
    """QuantumCircuit on 2L qubits for psi[i, j] = amplitude of (up on i, down on j)."""
    psi = np.asarray(psi, float)
    L = psi.shape[0]
    up, dn = list(range(L)), list(range(L, 2 * L))
    row = np.linalg.norm(psi, axis=1)
    qc = QuantumCircuit(2 * L)
    _one_hot(qc, up, row / np.linalg.norm(row))
    for i in range(L):
        if row[i] > 1e-14:
            _one_hot(qc, dn, psi[i] / row[i], ctrl=up[i])
    return qc


_QS = {"cx": "CNOT({0}, {1});", "ry": "Ry({p}, {0});", "rz": "Rz({p}, {0});", "x": "X({0});",
       "h": "H({0});", "s": "S({0});", "sdg": "Adjoint S({0});"}
_count = [0]


def pair_state_qdk_circuit(psi):
    """The same circuit as a QDK Circuit carrying a Q# operation, so QDK's
    evolution builders can compose it (they require a Q# op on the state prep)."""
    from qdk_chemistry.data import Circuit
    from qdk_chemistry.utils.qsharp import get_qsharp_context
    qc = transpile(pair_state_circuit(psi), basis_gates=list(_QS), optimization_level=1)
    body = []
    for ins in qc.data:
        q = [f"qs[{qc.find_bit(b).index}]" for b in ins.qubits]
        p = f"{float(ins.operation.params[0]):.17g}" if ins.operation.params else ""
        body.append(_QS[ins.operation.name].format(*q, p=p))
    name = f"PairStatePrep{_count[0]}"
    _count[0] += 1
    ctx = get_qsharp_context()
    ctx.eval(f"operation {name}(qs : Qubit[]) : Unit is Adj {{\n" + "\n".join(body) + "\n}")
    return Circuit(qasm=qasm3.dumps(qc), qsharp_op=getattr(ctx.code, name), encoding="jordan-wigner",
                   num_qubits=qc.num_qubits), qc

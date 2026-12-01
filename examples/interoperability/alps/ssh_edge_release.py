"""SSH-Hubbard chain: does a released pair stay on the edge? DMRG -> QDK MPS -> circuit.

    python ssh_edge_release.py [out.pdf]

Open chain, L sites, alternating bonds; Hubbard U; 1 up + 1 down electron.
  topological: bonds w, v, w, ..., w (weak bond at both ends) -> zero modes on the end sites
  trivial:     bonds v, w, v, ..., v (strong bond at the ends) -> no edge modes
1. H0 = chain + potential V on sites >= N_TRAP. ALPS dmrg gives the trapped ground
   state; run_dmrg returns it as a QDK Wavefunction(MPSContainer).
2. The MPS amplitudes psi[i, j] (up on i, down on j) come from
   MPSContainer.get_coefficient; pair_state_prep turns them into an O(L^2) Q#
   state-prep operation (QDK's sparse_isometry is dense here: 2M CX at L = 10).
3. At t = 0 the trap is removed. QDK euler_integrator: Trotter circuit for H1,
   state prep prepended, qiskit_aer_simulator, shots; one Z-basis measurement
   per time point gives every <Z_k>.
4. Exact reference: the same qubit Hamiltonian restricted to the 1up-1down
   sector (L^2 states), propagated exactly.
"""
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import matplotlib                                                             # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages                          # noqa: E402
from scipy.linalg import eigh, expm                                           # noqa: E402

from pair_state_prep import pair_state_qdk_circuit                           # noqa: E402
from qdk_alps_dmrg import integrals, run_dmrg                                 # noqa: E402
from qdk_chemistry.algorithms import create                                   # noqa: E402
from qdk_chemistry.data import (AlgorithmRef, Configuration, DrivenQubitHamiltonian,  # noqa: E402
                                LatticeGraph, MajoranaMapping, QubitOperator)
from qdk_chemistry.utils import Logger                                        # noqa: E402
from qdk_chemistry.utils.model_hamiltonians import create_hubbard_hamiltonian  # noqa: E402
from qdk_chemistry.utils.qsharp import get_qsharp_context                     # noqa: E402

Logger.set_global_level(Logger.LogLevel.off)

L = int(os.environ.get("SSH_L", 12))     # 12: 6 unit cells, 24 qubits
PREP = os.environ.get("SSH_PREP", "mps")  # mps: QDK "matrix_product_state" (#540); pair: pair_state_prep
MPS_BITS = 10                            # rotation_bit_precision of the MPS state prep
W, V_STRONG = 0.4, 1.0                   # weak / strong hopping
U, V_TRAP, N_TRAP = 4.0, 4.0, 4          # trap: potential V_TRAP on sites >= N_TRAP
T_MAX, T_POINTS, T_EXACT = 12.0, 17, 20.0   # the phases separate between t ~ 6 and 12
DT, TROTTER_ORDER, SHOTS = 0.1, 2, 2000
MAXSTATES, SWEEPS = 128, 8
PHASES = (("topological", (W, V_STRONG)), ("trivial", (V_STRONG, W)))


def chain(first, second, eps=0.0):
    bonds = {(i, i + 1): (first if i % 2 == 0 else second) for i in range(L - 1)}
    lat = LatticeGraph({**bonds, **{(j, i): w for (i, j), w in bonds.items()}}, L)
    return create_hubbard_hamiltonian(lat, eps, 1.0, U)


def det(i, j):
    return Configuration.from_spin_half_string("".join(
        "2" if p == i == j else "u" if p == i else "d" if p == j else "0" for p in range(L)))


def sector_matrix(qop):
    """qop restricted to {up on i, down on j}: basis index i * L + j, qubit i up, L + j down."""
    n = 2 * L
    states = [(1 << i) | (1 << (L + j)) for i in range(L) for j in range(L)]
    index = {s: k for k, s in enumerate(states)}
    M = np.zeros((len(states), len(states)), complex)
    for label, coef in zip(qop.pauli_strings, qop.coefficients):
        xmask = sum(1 << (n - 1 - p) for p, ch in enumerate(label) if ch in "XY")
        for col, s in enumerate(states):
            ph = complex(coef)
            for p, ch in enumerate(label):
                b = (s >> (n - 1 - p)) & 1
                if ch == "Z":
                    ph *= -1 if b else 1
                elif ch == "Y":
                    ph *= -1j if b else 1j
            t = s ^ xmask
            if t in index:
                M[index[t], col] += ph
    return M


def mps_prepared_state(wf, n):
    """Run QDK's "matrix_product_state" circuit (#540, block-sparse sites) once in Q#.

    Returns the prepared register (qubit q = bit q), the circuit, and its resource
    estimate. The bond and phase-gradient ancillas are released by then.
    """
    circ = create("state_prep", "matrix_product_state", rotation_bit_precision=MPS_BITS,
                  unitary_synthesis=AlgorithmRef("circuit_mapper", "unitary_synthesis_block_sparse")).run(wf)
    ctx = get_qsharp_context()
    if not hasattr(ctx.code, "_DumpPrepared"):
        ctx.eval("operation _DumpPrepared(op : Qubit[] => Unit is Adj, n : Int) : Unit {"
                 " use qs = Qubit[n]; op(qs); Std.Diagnostics.DumpMachine(); ResetAll(qs); }")
    run = ctx.run(ctx.code._DumpPrepared, 1, circ._qsharp_op, n, save_events=True)
    big = np.zeros(1 << n, complex)
    for k, a in run[0]["events"][-1].state_dump().get_dict().items():
        big[k] = a                                    # DumpMachine: qubit 0 is the top bit
    idx = np.arange(1 << n)
    rev = np.zeros_like(idx)
    for b in range(n):
        rev |= ((idx >> b) & 1) << (n - 1 - b)
    return big[rev], circ


def identity_prep(n):
    """Empty state prep, so the euler builder returns the bare evolution circuit."""
    from qdk_chemistry.data import Circuit
    ctx = get_qsharp_context()
    name = f"_NoPrep{n}"
    if not hasattr(ctx.code, name):
        ctx.eval(f"operation {name}(qs : Qubit[]) : Unit is Adj {{}}")
    return Circuit(qasm=f'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[{n}] q;\n',
                   qsharp_op=getattr(ctx.code, name), encoding="jordan-wigner", num_qubits=n)


def sample_z(vec, evolution, shots, seed):
    """Aer: start from vec, apply the QDK evolution circuit (or nothing), sample every Z."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    n = int(np.log2(len(vec)))
    qc = QuantumCircuit(n)
    qc.set_statevector(vec)
    if evolution is not None:
        ev = evolution.get_qiskit_circuit()
        ev.remove_final_measurements()
        qc.compose(ev, qubits=range(n), inplace=True)
    qc.measure_all()
    sim = AerSimulator(method="statevector", seed_simulator=seed)
    counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
    z = np.zeros(n)
    for bits, c in counts.items():
        b = np.array([int(x) for x in bits.replace(" ", "")[::-1]])   # qubit q = bit q
        z += c * (1 - 2 * b)
    z /= shots
    return z, (1 - z ** 2) / shots


def run_phase(name, bonds):
    n = 2 * L
    H0 = chain(*bonds, eps=np.array([0.0] * N_TRAP + [V_TRAP] * (L - N_TRAP)))
    H1 = chain(*bonds)

    t0 = time.perf_counter()
    res = run_dmrg(H0, 1, 1, maxstates=MAXSTATES, sweeps=SWEEPS)
    t_dmrg = time.perf_counter() - t0
    psi = np.array([[float(res.wavefunction.get_coefficient(det(i, j))) for j in range(L)] for i in range(L)])
    if PREP == "mps":
        t0 = time.perf_counter()
        prepared, circ = mps_prepared_state(res.wavefunction, n)
        t_prep = time.perf_counter() - t0
        states = [(1 << i) | (1 << (L + j)) for i in range(L) for j in range(L)]
        v_prep = prepared[states]
        leak = 1 - float(np.sum(np.abs(v_prep) ** 2))
        fid = abs(np.vdot(psi.reshape(-1), v_prep)) ** 2 / np.sum(psi ** 2)
        prep_info = (f"QDK matrix_product_state, block-sparse, {MPS_BITS}-bit rotations; "
                     f"chi {res.wavefunction.get_container().max_bond_dimension()}, "
                     f"|<dmrg|prep>|^2 {fid:.6f}, weight outside 1u1d {leak:.1e}, Q# run once {t_prep:.0f} s")
        cx = None
    else:
        circ, qc = pair_state_qdk_circuit(psi)
        v_prep, cx = psi.reshape(-1), qc.count_ops().get("cx", 0)
        prep_info = f"pair_state_prep, {cx} CX"
    print(f"{name}: prep {prep_info}", flush=True)

    jw = MajoranaMapping.jordan_wigner(n)
    mapper = create("qubit_mapper", "qdk")
    qh0, qh1 = mapper.run(H0, jw), mapper.run(H1, jw)
    S0, S1 = sector_matrix(qh0), sector_matrix(qh1)
    v0 = psi.reshape(-1).astype(complex)
    vp = np.asarray(v_prep, complex)
    e_circ = float((vp.conj() @ S0 @ vp).real)
    e_exact = float(eigh(S0, eigvals_only=True)[0])

    # exact densities in the sector, out to T_EXACT
    t_fine = np.linspace(0, T_EXACT, 801)
    step = expm(-1j * S1 * (t_fine[1] - t_fine[0]))
    n_ex, v = [], v0.copy()
    for _ in t_fine:
        p = np.abs(v.reshape(L, L)) ** 2
        n_ex.append(p.sum(1) + p.sum(0))      # up density + down density
        v = step @ v
    n_ex = np.array(n_ex)

    # circuit: one Z-basis measurement per time point
    terms = ["I" * (n - 1 - k) + "Z" + "I" * k for k in range(n)]
    obs = create("term_grouper", "qubit_wise_commuting").run(QubitOperator(terms, np.ones(n)))
    t_circ = np.linspace(0, T_MAX, T_POINTS)
    z, zvar, t_run = [], [], 0.0
    noprep = identity_prep(n) if PREP == "mps" else None
    for k, t in enumerate(t_circ):
        t0 = time.perf_counter()
        if PREP == "mps":
            # the #540 circuit ran once in Q#; Aer starts from its output (the Q# program
            # branches on measured values, which QDK's QIR -> QASM export refuses)
            ev = None
            if t > 0:
                sim = create("hamiltonian_simulation", "euler_integrator")
                sim.settings().set("evolution_circuit_builder", AlgorithmRef(
                    "evolution_circuit_builder", "euler",
                    evolution_builder=AlgorithmRef("hamiltonian_unitary_builder", "trotter",
                                                   num_divisions=1, order=TROTTER_ORDER),
                    propagator=AlgorithmRef("propagator", "magnus", order=1),
                    total_time=float(t), dt=min(DT, float(t))))
                ev = sim._build_evolution_circuit(DrivenQubitHamiltonian(qh1, qh1, drive=lambda _t: 0.0), noprep)
            zk, vk = sample_z(prepared, ev, SHOTS, seed=k)
            z.append(zk)
            zvar.append(vk)
            t_run += time.perf_counter() - t0
            print(f"{name:12} t = {t:4.2f}  ({time.perf_counter() - t0:5.1f} s)", flush=True)
            continue
        if t == 0:
            est = create("expectation_estimator", "qdk")
            est.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qiskit_aer_simulator"))
            r, _ = est.run(circ, obs, total_shots=SHOTS)
        else:
            sim = create("hamiltonian_simulation", "euler_integrator")
            sim.settings().set("evolution_circuit_builder", AlgorithmRef(
                "evolution_circuit_builder", "euler",
                evolution_builder=AlgorithmRef("hamiltonian_unitary_builder", "trotter",
                                               num_divisions=1, order=TROTTER_ORDER),
                propagator=AlgorithmRef("propagator", "magnus", order=1),
                total_time=float(t), dt=min(DT, float(t))))
            sim.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qiskit_aer_simulator"))
            r = sim.run(DrivenQubitHamiltonian(qh1, qh1, drive=lambda _t: 0.0),
                        observables=[obs], state_prep=circ, shots=SHOTS)[0][0]
        t_run += time.perf_counter() - t0
        z.append(np.real(np.asarray(r.expvals_each_term, dtype=complex)).ravel())
        zvar.append(np.real(np.asarray(r.variances_each_term, dtype=complex)).ravel())
        print(f"{name:12} t = {t:4.2f}  ({time.perf_counter() - t0:5.1f} s)", flush=True)
    z, zvar = np.array(z), np.array(zvar)
    n_c = 1 - (z[:, :L] + z[:, L:]) / 2
    n_err = np.sqrt(zvar[:, :L] + zvar[:, L:]) / 2

    h1, _, _ = integrals(H1)
    eps1, vec1 = np.linalg.eigh(h1)
    idx = [int(np.argmin(np.abs(t_fine - t))) for t in t_circ]
    out = dict(name=name, bonds=bonds, t_dmrg=t_dmrg, e_dmrg=res.energy, e_circ=e_circ, e_exact=e_exact,
               cx=cx, prep_info=prep_info, t_run=t_run, t_fine=t_fine, n_ex=n_ex, t_circ=t_circ,
               n_c=n_c, n_err=n_err, dev=np.abs(n_c - n_ex[idx]).max(), eps1=eps1, vec1=vec1)
    print(f"{name}: E_dmrg {res.energy:.10f}  <H0> circuit state {e_circ:.10f}  E_exact {e_exact:.10f}  "
          f"max|dn| {out['dev']:.3f}  median sigma {np.median(n_err):.3f}", flush=True)
    return out


def plots(runs, out_pdf):
    sites = np.arange(L)
    colors = {"topological": "tab:blue", "trivial": "tab:orange"}
    with PdfPages(out_pdf) as pdf:
        # page 1: setup, checks, initial state
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.95, "Edge mode after release: DMRG → QDK MPS → circuit", fontsize=14, weight="bold")
        lines = [
            f"SSH–Hubbard chain, L = {L} ({L // 2} cells, {2 * L} qubits), U = {U:g}, 1↑ + 1↓ electron.",
            f"Bonds alternate {W:g} / {V_STRONG:g}.",
            f"  topological: weak bond ({W:g}) at both ends  → zero-energy modes on the end sites",
            f"  trivial:     strong bond ({V_STRONG:g}) at both ends → no edge modes",
            f"Before t = 0: potential {V_TRAP:g} on sites {N_TRAP}–{L - 1}; at t = 0 it is removed.",
            "",
            "Pipeline (same for both phases):",
            "  1. ALPS dmrg ground state of the trapped chain → QDK Wavefunction(MPSContainer)",
            *(["  2. QDK state_prep \"matrix_product_state\" (PR #540) on the MPS itself,",
               f"     block-sparse sites, {MPS_BITS}-bit rotations; its circuit is run once in Q#",
               "  3. QDK euler Trotter circuit for the released chain, run in Aer from that state,",
               f"     order {TROTTER_ORDER}, dt = {DT:g}, {SHOTS} shots per time point"] if PREP == "mps" else
              ["  2. MPS amplitudes ψ(i↑, j↓) from MPSContainer.get_coefficient → Q# state-prep op",
               "  3. QDK euler_integrator: Trotter circuit for the released chain,",
               f"     order {TROTTER_ORDER}, dt = {DT:g}, qiskit_aer_simulator, {SHOTS} shots per time point"]),
            "  4. Exact reference: same qubit Hamiltonian in the 1↑1↓ sector",
            "",
            "Checks                     topological      trivial",
        ]
        a, b = runs
        for lab, key, fmt in (("E dmrg", "e_dmrg", ".8f"), ("<H0> of circuit state", "e_circ", ".8f"),
                              ("E exact (1↑1↓)", "e_exact", ".8f"),
                              ("max |n_circ − n_exact|", "dev", ".3f"), ("circuit time (s)", "t_run", ".0f")):
            lines.append(f"  {lab:24} {a[key]:{'>13' + fmt}}  {b[key]:{'>13' + fmt}}")
        lines += ["", "State prep:"] + [f"  {r['name']}: {r['prep_info']}" for r in runs]
        fig.text(0.08, 0.90, "\n".join(lines), fontsize=9, family="monospace", va="top")
        ax = fig.add_axes([0.12, 0.08, 0.78, 0.30])
        wbar = 0.38
        for k, r in enumerate(runs):
            ax.bar(sites + (k - 0.5) * wbar, r["n_ex"][0], wbar, color=colors[r["name"]], label=r["name"])
        ax.axvspan(N_TRAP - 0.5, L - 0.5, color="0.5", alpha=0.1, label="trap potential")
        ax.set_xticks(sites)
        ax.set_xlabel("site")
        ax.set_ylabel("⟨nᵢ⟩")
        ax.set_title("Initial state (DMRG)")
        ax.legend(frameon=False)
        pdf.savefig(fig)
        plt.close(fig)

        # page 2: single-particle spectrum and the edge mode
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
        for k, r in enumerate(runs):
            axs[0].plot(np.full(L, k), r["eps1"], "_", ms=30, mew=2, color=colors[r["name"]])
        axs[0].set_xticks([0, 1], [r["name"] for r in runs])
        axs[0].set_xlim(-0.6, 1.6)
        axs[0].set_ylabel("single-particle energy")
        axs[0].set_title("Released chain, U = 0 levels")
        top = runs[0]
        zero = np.argsort(np.abs(top["eps1"]))[:2]
        for m in zero:
            axs[1].plot(sites, top["vec1"][:, m] ** 2, "o-", label=f"ε = {top['eps1'][m]:+.1e}")
        axs[1].set_xticks(sites)
        axs[1].set_xlabel("site")
        axs[1].set_ylabel("|φ(i)|²")
        axs[1].set_title("Topological: the two near-zero modes (bonding / antibonding of the ends)")
        axs[1].legend(frameon=False)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # page 3: density heatmaps
        fig, axs = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)
        vmax = max(r["n_ex"][: len(r["t_fine"])].max() for r in runs)
        dtc = runs[0]["t_circ"][1] - runs[0]["t_circ"][0]
        for row, r in enumerate(runs):
            mask = r["t_fine"] <= T_MAX
            axs[row, 0].imshow(r["n_ex"][mask], origin="lower", aspect="auto", vmin=0, vmax=vmax,
                               extent=[-0.5, L - 0.5, 0, T_MAX])
            im = axs[row, 1].imshow(r["n_c"], origin="lower", aspect="auto", vmin=0, vmax=vmax,
                                    extent=[-0.5, L - 0.5, -dtc / 2, T_MAX + dtc / 2])
            axs[row, 0].set_title(f"{r['name']}: exact")
            axs[row, 1].set_title(f"{r['name']}: circuit")
            axs[row, 0].set_ylabel("time")
        for ax in axs[1]:
            ax.set_xlabel("site")
        fig.colorbar(im, ax=axs, label="⟨nᵢ(t)⟩")
        fig.suptitle("Density after release")
        pdf.savefig(fig)
        plt.close(fig)

        # page 4: the edge site
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
        for r in runs:
            c = colors[r["name"]]
            axs[0].plot(r["t_fine"], r["n_ex"][:, 0], color=c, lw=1.2, label=f"{r['name']}, exact")
            axs[0].errorbar(r["t_circ"], r["n_c"][:, 0], yerr=r["n_err"][:, 0], fmt="o", ms=4, color=c,
                            capsize=2, label=f"{r['name']}, circuit")
            axs[1].plot(r["t_fine"], r["n_ex"][:, : N_TRAP].sum(1), color=c, lw=1.2, label=f"{r['name']}, exact")
            axs[1].errorbar(r["t_circ"], r["n_c"][:, : N_TRAP].sum(1),
                            yerr=np.sqrt((r["n_err"][:, : N_TRAP] ** 2).sum(1)), fmt="o", ms=4, color=c,
                            capsize=2, label=f"{r['name']}, circuit")
        for ax in axs:
            ax.axvspan(T_MAX, T_EXACT, color="0.5", alpha=0.08)
            ax.set_xlabel(f"time  (circuit up to t = {T_MAX:g}, exact beyond)")
        axs[0].set_ylabel("⟨n₀(t)⟩")
        axs[0].set_title("Edge site 0")
        axs[1].set_ylabel(f"electrons on sites 0–{N_TRAP - 1}")
        axs[1].set_title("Former trap region")
        axs[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", out_pdf)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else (
        f"ssh_edge_release{'_mps540' if PREP == 'mps' else ''}_L{L}.pdf")
    plots([run_phase(name, bonds) for name, bonds in PHASES], out)

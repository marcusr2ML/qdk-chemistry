"""DMRG ground state -> QDK MPS -> quantum-circuit time evolution: release from a trap.

    python release_from_trap.py [out.pdf]

1. H0 = open Hubbard chain (L sites, t = 1, U) with a potential V on the right
   half, so the electrons sit in the left half. ALPS dmrg finds its ground
   state; run_dmrg hands it back as a QDK Wavefunction(MPSContainer).
2. QDK's state preparation does not take an MPS yet (it needs a determinant
   expansion), so the MPS is expanded over its particle-number sector with
   QDK's own MPSContainer.get_coefficient (no sign code here) and passed to
   state_prep "sparse_isometry". Fine for small L only.
3. At t = 0 the potential is switched off. QDK's euler_integrator builds the
   Trotter circuit for H1 (same chain, V = 0) after the state preparation,
   runs it on qdk_full_state_simulator and measures with shots.
4. Reference: exact e^{-i H1 t} on the same initial vector.
"""
import itertools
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
from qiskit.quantum_info import Statevector                                   # noqa: E402
from scipy.sparse.linalg import expm_multiply                                 # noqa: E402

from qdk_alps_dmrg import run_dmrg                                            # noqa: E402
from qdk_chemistry.algorithms import create                                   # noqa: E402
from qdk_chemistry.data import (AlgorithmRef, Configuration, DrivenQubitHamiltonian,  # noqa: E402
                                LatticeGraph, MajoranaMapping, QubitOperator,
                                StateVectorContainer, Wavefunction)
from qdk_chemistry.utils import Logger                                        # noqa: E402
from qdk_chemistry.utils.model_hamiltonians import create_hubbard_hamiltonian  # noqa: E402

Logger.set_global_level(Logger.LogLevel.off)

L, N_UP, N_DN = 6, 2, 2           # 12 qubits; sparse_isometry at L = 8 is 65k CX, too slow per shot
T_HOP, U, V = 1.0, 4.0, 4.0
T_MAX, T_POINTS = 4.0, 17          # circuit time points 0, 0.25, ..., 4
DT, TROTTER_ORDER = 0.1, 2
SHOTS = 2000
MAXSTATES, SWEEPS = 256, 10


def mps_to_determinants(mps, orbitals):
    """Sector expansion of an MPS through QDK's get_coefficient."""
    dets, coeffs = [], []
    for A in itertools.combinations(range(L), N_UP):
        for B in itertools.combinations(range(L), N_DN):
            s = "".join("2" if p in A and p in B else "u" if p in A else "d" if p in B else "0"
                        for p in range(L))
            d = Configuration.from_spin_half_string(s)
            dets.append(d)
            coeffs.append(float(mps.get_coefficient(d)))
    c = np.asarray(coeffs)
    return Wavefunction(StateVectorContainer(c.reshape(-1, 1), dets, orbitals)), c


def z_string(qubits, n):
    s = ["I"] * n
    for k in qubits:
        s[n - 1 - k] = "Z"              # little-endian: qubit 0 is the rightmost character
    return "".join(s)


def main(out_pdf):
    n = 2 * L                            # qubit p = (site p, up), qubit L + p = (site p, down)
    lat = LatticeGraph.chain(L, periodic=False)
    eps = np.array([0.0] * (L // 2) + [V] * (L // 2))
    H0 = create_hubbard_hamiltonian(lat, eps, T_HOP, U)
    H1 = create_hubbard_hamiltonian(lat, 0.0, T_HOP, U)

    # 1. DMRG -> QDK MPS
    t0 = time.perf_counter()
    res = run_dmrg(H0, N_UP, N_DN, maxstates=MAXSTATES, sweeps=SWEEPS)
    t_dmrg = time.perf_counter() - t0
    mps = res.wavefunction

    # 2. MPS -> circuit
    wf_det, c = mps_to_determinants(mps, H0.get_orbitals())
    circ = create("state_prep", "sparse_isometry").run(wf_det)
    q = circ.get_qiskit_circuit()
    q.remove_final_measurements()
    psi0 = Statevector(q).data

    mapper = create("qubit_mapper", "qdk")
    jw = MajoranaMapping.jordan_wigner(n)
    qh0, qh1 = mapper.run(H0, jw), mapper.run(H1, jw)
    e_circ = float((psi0.conj() @ (qh0.to_matrix(sparse=True) @ psi0)).real)
    sector = [s for s in range(1 << n) if bin(s & ((1 << L) - 1)).count("1") == N_UP
              and bin(s >> L).count("1") == N_DN]       # qubits 0..L-1 up, L..2L-1 down
    H0q = qh0.to_matrix(sparse=True).tocsr()
    e_exact = float(np.linalg.eigvalsh(H0q[sector][:, sector].toarray().real)[0]) if n <= 16 else None

    # one observable whose terms are Z_k and Z_{p,up} Z_{p,down}: expvals_each_term gives them all
    terms = [z_string([k], n) for k in range(n)] + [z_string([p, L + p], n) for p in range(L)]
    # all terms are diagonal: group them so one Z-basis circuit per time point measures every term
    observable = create("term_grouper", "qubit_wise_commuting").run(QubitOperator(terms, np.ones(len(terms))))
    term_mats = [QubitOperator([s], np.array([1.0])).to_matrix(sparse=True) for s in terms]

    def from_z(z):
        """Densities n_p and double occupancies d_p from <Z_k> and <Z_up Z_dn>."""
        z = np.asarray(z)
        za, zb, zz = z[:L], z[L:2 * L], z[2 * L:]
        return 1 - (za + zb) / 2, (1 - za - zb + zz) / 4

    # 4. exact reference on a fine grid
    t_fine = np.linspace(0, T_MAX, 161)
    H1s = qh1.to_matrix(sparse=True)
    states = expm_multiply(-1j * H1s, psi0, start=0, stop=T_MAX, num=len(t_fine), endpoint=True)
    ex = np.array([[float((s.conj() @ (m @ s)).real) for m in term_mats] for s in states])
    n_ex, d_ex = zip(*(from_z(z) for z in ex))
    n_ex, d_ex = np.array(n_ex), np.array(d_ex)

    # 3. circuit time evolution, one circuit per time point
    t_circ = np.linspace(0, T_MAX, T_POINTS)
    z_c, z_var, depth, t_run = [], [], [], 0.0
    for t in t_circ:
        t0 = time.perf_counter()
        if t == 0:      # euler_integrator refuses total_time = 0: measure the prepared state itself
            est = create("expectation_estimator", "qdk")
            est.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_full_state_simulator"))
            r, _ = est.run(circ, observable, total_shots=SHOTS)
        else:
            sim = create("hamiltonian_simulation", "euler_integrator")
            sim.settings().set("evolution_circuit_builder", AlgorithmRef(
                "evolution_circuit_builder", "euler",
                evolution_builder=AlgorithmRef("hamiltonian_unitary_builder", "trotter",
                                               num_divisions=1, order=TROTTER_ORDER),
                propagator=AlgorithmRef("propagator", "magnus", order=1),
                total_time=float(t), dt=min(DT, float(t))))
            sim.settings().set("circuit_executor", AlgorithmRef("circuit_executor", "qdk_full_state_simulator"))
            out = sim.run(DrivenQubitHamiltonian(qh1, qh1, drive=lambda _t: 0.0),
                          observables=[observable], state_prep=circ, shots=SHOTS)
            r = out[0][0]
        t_run += time.perf_counter() - t0
        z_c.append(np.real(np.asarray(r.expvals_each_term, dtype=complex)).ravel())
        z_var.append(np.real(np.asarray(r.variances_each_term, dtype=complex)).ravel())
        print(f"t = {t:4.2f}  ({time.perf_counter() - t0:5.1f} s)", flush=True)
    z_c, z_var = np.array(z_c), np.array(z_var)
    n_c, d_c = zip(*(from_z(z) for z in z_c))
    n_c, d_c = np.array(n_c), np.array(d_c)
    # error bar on n_p: var(n_p) = (var Z_up + var Z_dn) / 4 (shots on each term independent enough)
    n_err = np.sqrt((z_var[:, :L] + z_var[:, L:2 * L]) / 4)

    # exact at the circuit times, for the deviation
    idx = [int(np.argmin(np.abs(t_fine - t))) for t in t_circ]
    dev = np.abs(n_c - n_ex[idx])

    print(f"E_dmrg {res.energy:.10f}  <H0>_circuit-state {e_circ:.10f}"
          + (f"  E_exact {e_exact:.10f}" if e_exact is not None else ""))
    print(f"max |n_circuit - n_exact| = {dev.max():.3f}, median sigma = {np.median(n_err):.3f}")

    # ---------------------------------------------------------------- plots
    sites = np.arange(L)
    with PdfPages(out_pdf) as pdf:
        # page 1: what was done + the initial state
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.95, "Release from a trap: DMRG → QDK MPS → circuit time evolution",
                 fontsize=14, weight="bold")
        lines = [
            f"Model: open Hubbard chain, L = {L}, t = {T_HOP:g}, U = {U:g}, {N_UP}↑ + {N_DN}↓ electrons.",
            f"Before t = 0: potential V = {V:g} on sites {L // 2}–{L - 1}, so the electrons sit on the left.",
            "At t = 0 the potential is switched off and the electrons spread.",
            "",
            "Pipeline:",
            f"  1. ALPS dmrg (MAXSTATES = {MAXSTATES}, {SWEEPS} sweeps) finds the trapped ground state ({t_dmrg:.1f} s).",
            "  2. run_dmrg returns it as a QDK Wavefunction(MPSContainer).",
            "  3. QDK state prep needs determinants, so the MPS is expanded with MPSContainer.get_coefficient",
            f"     ({len(c)} determinants) and prepared by state_prep 'sparse_isometry'.",
            f"  4. QDK euler_integrator: order-{TROTTER_ORDER} Trotter steps of dt = {DT:g} under the released H,",
            f"     qdk_full_state_simulator, {SHOTS} shots per time point ({T_POINTS} points, {t_run:.0f} s total).",
            "  5. Reference: exact exp(-iHt) on the same initial vector.",
            "",
            "Checks:",
            f"  DMRG energy                     {res.energy: .10f}",
            f"  <H0> of the circuit-prepared state {e_circ: .10f}",
        ]
        if e_exact is not None:
            lines.append(f"  exact ground energy ({N_UP}↑{N_DN}↓)    {e_exact: .10f}")
        lines += [f"  max |n_circuit − n_exact| over all sites and times: {dev.max():.3f}"
                  f"  (shot noise σ ≈ {np.median(n_err):.3f})"]
        fig.text(0.08, 0.90, "\n".join(lines), fontsize=9.5, family="monospace", va="top")
        ax = fig.add_axes([0.12, 0.08, 0.78, 0.33])
        ax.bar(sites, n_ex[0], color="0.6", label="initial density (DMRG MPS)")
        ax.axvspan(L / 2 - 0.5, L - 0.5, color="tab:red", alpha=0.08, label=f"potential V = {V:g}")
        ax.set_xlabel("site")
        ax.set_ylabel("density  ⟨nᵢ⟩")
        ax.set_xticks(sites)
        ax.set_title("Initial state: trapped in the left half")
        ax.legend(frameon=False)
        pdf.savefig(fig)
        plt.close(fig)

        # page 2: density heatmaps
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
        ext = [-0.5, L - 0.5, 0, T_MAX]
        dt_c = t_circ[1] - t_circ[0]
        vmax = max(n_ex.max(), n_c.max())
        for ax, data, ttl, e in ((axs[0], n_ex, "exact", ext),
                                 (axs[1], n_c, "quantum circuit (Trotter, shots)",
                                  [-0.5, L - 0.5, -dt_c / 2, T_MAX + dt_c / 2])):
            im = ax.imshow(data, origin="lower", aspect="auto", extent=e, vmin=0, vmax=vmax, cmap="viridis")
            ax.set_title(ttl)
            ax.set_xlabel("site")
            ax.set_xticks(sites)
        axs[0].set_ylabel("time  (1/t)")
        fig.colorbar(im, ax=axs, label="density  ⟨nᵢ(t)⟩")
        fig.suptitle("Density after release: the electrons spread into the right half")
        pdf.savefig(fig)
        plt.close(fig)

        # page 3: n_i(t) per site
        fig, axs = plt.subplots(2, L // 2, figsize=(11, 6.5), sharex=True, sharey=True)
        for p, ax in zip(sites, axs.ravel()):
            ax.plot(t_fine, n_ex[:, p], color="0.3", lw=1.2, label="exact")
            ax.errorbar(t_circ, n_c[:, p], yerr=n_err[:, p], fmt="o", ms=3.5, color="tab:blue",
                        capsize=2, lw=0.8, label="circuit")
            ax.set_title(f"site {p}" + (" (trap)" if p < L // 2 else " (released)"), fontsize=10)
            ax.set_ylim(-0.05, 1.05)
        for ax in axs[-1]:
            ax.set_xlabel("time  (1/t)")
        for ax in axs[:, 0]:
            ax.set_ylabel("⟨nᵢ(t)⟩")
        axs[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle("Site densities: circuit (points, ±1σ shot noise) vs exact (line)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # page 4: left/right populations and double occupancy
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
        left_ex, left_c = n_ex[:, :L // 2].sum(1), n_c[:, :L // 2].sum(1)
        left_err = np.sqrt((n_err[:, :L // 2] ** 2).sum(1))
        axs[0].plot(t_fine, left_ex, color="0.3", label="left half, exact")
        axs[0].plot(t_fine, n_ex.sum(1) - left_ex, color="0.3", ls="--", label="right half, exact")
        axs[0].errorbar(t_circ, left_c, yerr=left_err, fmt="o", ms=3.5, color="tab:blue", capsize=2,
                        label="left half, circuit")
        axs[0].errorbar(t_circ, n_c.sum(1) - left_c, yerr=left_err, fmt="s", ms=3.5, color="tab:orange",
                        capsize=2, label="right half, circuit")
        axs[0].set_xlabel("time  (1/t)")
        axs[0].set_ylabel("electrons")
        axs[0].set_title(f"Electrons in each half (total {N_UP + N_DN})")
        axs[0].legend(frameon=False, fontsize=8)
        d_err = np.sqrt(np.clip(z_var[:, 2 * L:], 0, None).sum(1)) / 4
        axs[1].plot(t_fine, d_ex.sum(1), color="0.3", label="exact")
        axs[1].errorbar(t_circ, d_c.sum(1), yerr=d_err, fmt="o", ms=3.5, color="tab:blue", capsize=2,
                        label="circuit")
        axs[1].set_xlabel("time  (1/t)")
        axs[1].set_ylabel("Σᵢ ⟨nᵢ↑ nᵢ↓⟩")
        axs[1].set_title(f"Double occupancy (U = {U:g})")
        axs[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", out_pdf)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hubbard_release_dmrg_mps_circuit.pdf")

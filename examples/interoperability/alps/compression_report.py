"""PDF: why the MPS state-prep run stalled, and what compression + block-sparse synthesis changed.

    python compression_report.py [out.pdf]

Numbers: ablation.json (ablation.py, 6-bit rotations) and the 10-bit runs of
check_mps_state_prep.py, typed below as measured.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, "ablation.json")))
CONFIGS = [("old", "dense", "before:\nold converter,\ndense synthesis"),
           ("old", "block_sparse", "old converter,\nblock-sparse"),
           ("new", "dense", "new converter,\ndense"),
           ("new", "block_sparse", "after:\nnew converter,\nblock-sparse")]
CASES = ["SSH L=6 1u1d", "Hubbard L=6 3u3d"]
GREY, ACCENT = "0.70", "tab:blue"


def row(case, conv, method):
    return next(r for r in ROWS if r["case"] == case and r["conv"] == conv and r["method"] == method)


def text_page(pdf, title, blocks):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.95, title, fontsize=15, weight="bold", va="top")
    y = 0.90
    for kind, body in blocks:
        if kind == "h":
            y -= 0.012
            fig.text(0.08, y, body, fontsize=11.5, weight="bold", va="top")
            y -= 0.032
        else:
            fig.text(0.08, y, body, fontsize=9.6, va="top", family="DejaVu Sans", linespacing=1.45)
            y -= 0.0205 * (body.count("\n") + 1) + 0.014
    pdf.savefig(fig)
    plt.close(fig)


def table_page(pdf):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.95, "Before vs after, at the precision that stalled (10 bits)", fontsize=15,
             weight="bold", va="top")
    fig.text(0.08, 0.91, "The real check: DMRG MPS → #540 circuit → Q# readback of the prepared state.\n"
             "Before = what ran when the Hubbard case stalled. After = compressed MPS + block-sparse synthesis.",
             fontsize=9.6, va="top", linespacing=1.45)
    cols = ["case", "", "χ", "bond\nqubits", "|ΔE|", "overlap", "readback"]
    data = [["SSH L=6, 1↑1↓", "before", "16", "4", "1.1e-4", "0.99998", "63 s"],
            ["", "after", "8", "3", "6.9e-5", "0.99999", "0.8 s"],
            ["Hubbard L=6, 3↑3↓", "before", "64", "6", "—", "—", "> 1 h, stopped"],
            ["", "after", "64", "6", "5.6e-4", "0.99995", "46 s"]]
    ax = fig.add_axes([0.06, 0.60, 0.88, 0.25])
    ax.axis("off")
    t = ax.table(cellText=data, colLabels=cols, loc="upper center", cellLoc="center",
                 colWidths=[0.24, 0.10, 0.07, 0.10, 0.11, 0.12, 0.18])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 2.0)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("0.85")
        if r == 0:
            cell.set_text_props(weight="bold")
        if r in (2, 4):
            cell.set_facecolor("#e8f0fa")
    fig.text(0.08, 0.55,
             "• |ΔE| = |⟨H0⟩ of the prepared state − E_dmrg|; overlap = |⟨DMRG|prepared⟩|.\n"
             "• Hubbard χ = 64 is its exact Schmidt rank, so the bond register did not shrink there:\n"
             "   all of its speed-up came from the gate count (next pages).\n"
             "• The leftover error is the 10-bit rotation angles; it falls from ~1e-1 at 6 bits to ~5e-4 at 10.",
             fontsize=9.6, va="top", linespacing=1.5)
    pdf.savefig(fig)
    plt.close(fig)


def bars_page(pdf, key, title, ylabel, note, log=False, fmt="{:,.0f}"):
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.2))
    for ax, case in zip(axs, CASES):
        vals = [row(case, c, m)[key] for c, m, _ in CONFIGS]
        colors = [GREY, GREY, GREY, ACCENT]
        x = np.arange(len(vals))
        ax.bar(x, vals, color=colors, width=0.62)
        for xi, v in zip(x, vals):
            ax.text(xi, v * (1.08 if log else 1.0) + (0 if log else max(vals) * 0.015), fmt.format(v),
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, [lab for _, _, lab in CONFIGS], fontsize=8)
        ax.set_title(case.replace("1u1d", "1↑1↓").replace("3u3d", "3↑3↓"), fontsize=11)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(min(vals) / 3, max(vals) * 6)
        else:
            ax.set_ylim(0, max(vals) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=13, weight="bold", x=0.06, ha="left")
    fig.text(0.06, 0.015, note, fontsize=8.5, color="0.35")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def main(out):
    s_before, s_after = row(CASES[0], "old", "dense"), row(CASES[0], "new", "block_sparse")
    h = {k: row(CASES[1], *k) for k in [("old", "dense"), ("old", "block_sparse"),
                                         ("new", "dense"), ("new", "block_sparse")]}
    with PdfPages(out) as pdf:
        text_page(pdf, "MPS state prep: before and after compression", [
            ("p", "PR #540 (MPS state prep) on PR #814 (MPSContainer), fed by the ALPS DMRG converter. 2026-11-27."),
            ("h", "The answer"),
            ("p", "The Hubbard L=6 (3↑3↓) state-prep check never finished on the dense path: still in the\n"
                  "Q# simulator after more than an hour. With the MPS compressed and PR #540's block-sparse\n"
                  "synthesis it finishes in 46 s, overlap 0.99995 with the DMRG state.\n"
                  f"Gate count (CCZ) for that state: {h[('old', 'dense')]['ccz']:,} before → "
                  f"{h[('new', 'block_sparse')]['ccz']:,} after "
                  f"({h[('old', 'dense')]['ccz'] / h[('new', 'block_sparse')]['ccz']:.1f}× fewer)."),
            ("h", "Hubbard needs both changes"),
            ("p", "Its χ = 64 is already the exact Schmidt rank, so only the zeros can help:\n"
                  "• Compressing the MPS alone puts exact zeros in the sites (8,433 → 875 nonzeros) but the\n"
                  f"   dense synthesis ignores them: {h[('new', 'dense')]['ccz']:,} CCZ, no saving.\n"
                  "• Block-sparse synthesis alone has nothing to skip in an uncompressed MPS:\n"
                  f"   {h[('old', 'block_sparse')]['ccz']:,} CCZ, no saving.\n"
                  f"• Together: {h[('new', 'block_sparse')]['ccz']:,} CCZ.\n"
                  f"SSH L=6 also gains from compression alone (χ 16 → 8): {s_before['ccz']:,} → "
                  f"{row(CASES[0], 'new', 'dense')['ccz']:,} → {s_after['ccz']:,} CCZ."),
            ("h", "Why the run stalled"),
            ("p", "Three costs multiplied in the simulator:\n"
                  "1. Qubits: 12 system + 6 bond + 10 phase-gradient. The phase-gradient register is in a\n"
                  "    uniform superposition, so the simulated state is 2^10 times bigger than the physical one.\n"
                  "2. Gates: dense synthesis builds every site as a full unitary, zeros or not.\n"
                  "3. Input: each site was one unlabeled block from one plain SVD sweep, so there was no\n"
                  "    structure to skip, and bonds were not cut to the Schmidt rank."),
            ("h", "What changed"),
            ("p", "Converter (qdk_alps_dmrg.py):\n"
                  "• QR sweep first, then one SVD per (N↑, N↓) sector → bonds = exact Schmidt rank,\n"
                  "   symmetry-forbidden entries exactly zero.\n"
                  "• Sites stored as particle-number blocks (#814 cannot hold (N↑, N↓) labels; last page).\n"
                  "#540 setting: unitary_synthesis = unitary_synthesis_block_sparse.\n"
                  "Still exact: overlap with CASCI 1.0000000000 on Hubbard L=6, H4 ×2, LiH, H6 ring, H8."),
        ])
        table_page(pdf)
        bars_page(pdf, "ccz", "Gate count: only the combination cuts it", "CCZ gates (logical)",
                  "Logical counts from Circuit.estimate(), 6-bit rotations (ablation.py). "
                  "SSH: compression also halves χ (16 → 8), so it helps even with dense synthesis.")
        bars_page(pdf, "sim_s", "Simulator time follows the gate count", "Q# state readback (s, log scale)",
                  "Same runs, 6-bit rotations (2^6 phase-gradient states). At 10 bits the register is 16× larger: "
                  "that is the run that stalled (> 1 h).", log=True, fmt="{:,.1f} s")
        bars_page(pdf, "nnz", "Where the zeros come from: the compressed MPS", "nonzeros in the site matrices",
                  "Sum over sites 1…L−1 of the matrices #540 synthesizes. The old converter's plain SVD mixes "
                  "symmetry sectors, so its entries are not zero.")
        text_page(pdf, "Time evolution with the #540 circuit", [
            ("h", "What works"),
            ("p", "QDK's euler integrator accepts the #540 circuit as its state prep.\n"
                  "SSH L=12 (24 qubits): #540 state fidelity with DMRG 0.99998 (topological) and 0.99994 (trivial),\n"
                  "no weight outside 1↑1↓; the Q# run takes 16–19 s. Topological phase: circuit densities match the\n"
                  "exact evolution to 0.034 (median σ 0.009). Plots: ssh_edge_release_mps540_L12.pdf."),
            ("h", "What blocks the all-QDK route"),
            ("p", "• qdk_sparse_state_simulator re-runs the whole circuit per shot: ~1 s per shot at L=6,\n"
                  "   almost all of it the state prep → ~10 h for one curve.\n"
                  "• qiskit_aer_simulator refuses the circuit: its Q# program branches on measurement-derived\n"
                  "   values, and QDK's QIR → QASM export rejects that (UnsupportedQIROperationError).\n"
                  "So the #540 circuit runs once in Q#, and Aer starts from its output and applies QDK's\n"
                  "Trotter circuit: the same circuits, without re-running the prep per shot."),
        ])
        text_page(pdf, "What the PRs need", [
            ("h", "#540 (MPS state prep)"),
            ("p", "• Document unitary_synthesis_block_sparse for a symmetry-blocked MPS; the dense default made\n"
                  "   Hubbard L=6 unusable.\n"
                  "• The bond register is sized from the χ the producer gives. Compress to the Schmidt rank, or\n"
                  "   document that producers must (ALPS gave 16 where 6 suffices).\n"
                  "• Canonical form: right-canonical, center 0 is required but only asserted; a wrong claim shows\n"
                  "   up later as a UnitaryMatrixContainer error. Canonicalize, or accept any center.\n"
                  "• Physical order: refuses anything but (0, u, d, 2); ALPS uses (0, d, u, 2). Permute instead.\n"
                  "• Testability: the 10-bit phase-gradient register makes a statevector check 2^10 larger. A\n"
                  "   gradient-free exact-rotation mode, or a system+bond readout, would let people check real\n"
                  "   DMRG states, not only 4–6 site fixtures.\n"
                  "• Its program branches on measurement-derived values, so the QASM export and the Aer/Qiskit\n"
                  "   executors cannot run it.\n"
                  "• Block-sparse uses more logical qubits than dense (Hubbard: 72 vs 55): worth stating."),
            ("h", "#814 (MPSContainer)"),
            ("p", "• spin(two_s) admits 2Ms of one parity only, so (N↑, N↓) bond labels cannot be stored; only\n"
                  "   total N. Needs an Ms (U(1)) axis, or two particle-number axes.\n"
                  "• Binds get_coefficient with pybind11 py::arg; #540's base (#792) is nanobind, so the merge\n"
                  "   breaks the build. Fix: nb::arg(\"det\")."),
            ("h", "QDK, outside these PRs"),
            ("p", "• qdk_sparse_state_simulator re-runs the whole circuit for every shot."),
        ])
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "mps_state_prep_compression.pdf")

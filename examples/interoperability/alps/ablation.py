"""Before/after compression: old converter (plain SVD, one trivial block) vs new (sector-blocked,
Schmidt-rank bonds), each with dense and block-sparse #540 synthesis. Resource counts for all; the
Q# state readback is run in a child process with a time cap."""
import json, multiprocessing as mp, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qdk_alps_dmrg as q
from check_mps_state_prep import ssh, target, dump, reverse_bits
from qdk_chemistry.algorithms import create
from qdk_chemistry.algorithms.state_preparation.matrix_product_state import MatrixProductStatePreparation
from qdk_chemistry.data import (AlgorithmRef, Configuration, LatticeGraph, MPSContainer, MPSSite,
                                Wavefunction)
from qdk_chemistry.data import symmetry as sym
from qdk_chemistry.utils import Logger
from qdk_chemistry.utils.model_hamiltonians import create_hubbard_hamiltonian
Logger.set_global_level(Logger.LogLevel.off)
BITS = 6
CAP = 900   # s per state readback


def old_wavefunction(res, orbitals, na, nb):
    """The converter before compression: one plain right-to-left SVD sweep, one trivial block per site."""
    out = [np.asarray(q._to_qdk_order(A, res.site_basis[res.site_type[i]]), float) for i, A in enumerate(res.mps)]
    for i in range(len(out) - 1, 0, -1):
        l, p, r = out[i].shape
        U, s, Vh = np.linalg.svd(out[i].reshape(l, p * r), full_matrices=False)
        k = max(1, int(np.sum(s > 1e-13 * s[0])))
        out[i] = Vh[:k].reshape(k, p, r)
        out[i - 1] = np.einsum("apb,bk->apk", out[i - 1], U[:, :k] * s[:k])
    basis = [Configuration.from_spin_half_string(c) for c in q._QDK_ORDER]
    prod, lab = sym.SymmetryProduct([]), sym.SymmetryLabel([])
    sites = []
    for A in out:
        l, p, r = A.shape
        t = sym.SymmetryBlockedTensorRank3([prod] * 3, [{lab: l}, {lab: p}, {lab: r}],
                                           [((lab,) * 3, np.ascontiguousarray(A).reshape(l * p, r))])
        sites.append(MPSSite(t, [lab], [lab], [lab], basis))
    return Wavefunction(MPSContainer(sites, orbitals, active_num_particles=q._particle_count(orbitals, na, nb),
                                     orthogonality_center=0))


def readback(conn, wf_json, method, n):
    try:
        wf = Wavefunction.from_json(wf_json)
        circ = make(wf, method)
        t0 = time.perf_counter()
        st = reverse_bits(dump(circ._qsharp_op, n), n)
        conn.send((time.perf_counter() - t0, st))
    except Exception as e:
        conn.send((None, repr(e)))


def make(wf, method):
    return create("state_prep", "matrix_product_state", rotation_bit_precision=BITS,
                  unitary_synthesis=AlgorithmRef("circuit_mapper", f"unitary_synthesis_{method}")).run(wf)


def site_stats(wf):
    c = wf.get_container()
    anc = 1 << max(1, (c.max_bond_dimension() - 1).bit_length())
    nnz = dense = 0
    for s in c.sites()[1:]:
        m = MatrixProductStatePreparation._sparse_site_isometry(s, anc)
        nnz += m.nnz
        dense += np.count_nonzero(np.abs(MatrixProductStatePreparation._site_isometry(s, anc)) > 0)
    return c.max_bond_dimension(), [s.right_bond_dimension() for s in c.sites()[:-1]], nnz, dense


def _j(o):
    return o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    rows = []
    cases = [("SSH L=6 1u1d", ssh(6, np.array([0.0] * 4 + [4.0] * 2)), 1, 1),
             ("Hubbard L=6 3u3d", create_hubbard_hamiltonian(LatticeGraph.chain(6, periodic=False), 0.0, 1.0, 4.0), 3, 3)]
    for label, H, na, nb in cases:
        L = H.get_orbitals().get_num_molecular_orbitals()
        n = 2 * L
        res = q.run_dmrg(H, na, nb, maxstates=128, sweeps=8)
        wfs = {"old": old_wavefunction(res, H.get_orbitals(), na, nb), "new": res.wavefunction}
        tgt = target(res.wavefunction, L, na, nb)
        for conv, wf in wfs.items():
            chi, bonds, nnz, dense_nnz = site_stats(wf)
            for method in ("dense", "block_sparse"):
                t0 = time.perf_counter()
                circ = make(wf, method)
                t_build = time.perf_counter() - t0
                lc = circ.estimate().logical_counts
                a, b = mp.Pipe()
                p = mp.Process(target=readback, args=(b, wf.to_json(), method, n))
                p.start()
                sim, ov = None, None
                if a.poll(CAP):
                    t_sim, st = a.recv()
                    if t_sim is not None:
                        sim, ov = t_sim, float(abs(np.vdot(tgt, st)) / np.linalg.norm(tgt))
                p.terminate(); p.join()
                row = dict(case=label, conv=conv, method=method, chi=chi, bonds=bonds,
                           bond_qubits=max(1, (chi - 1).bit_length()), nnz=nnz, nnz_padded=dense_nnz,
                           qubits=lc["numQubits"], ccz=lc["cczCount"], ccix=lc["ccixCount"],
                           rot=lc.get("rotationCount"), t=lc.get("tCount"), meas=lc.get("measurementCount"),
                           build_s=round(t_build, 2), sim_s=None if sim is None else round(sim, 1),
                           overlap=ov)
                print(json.dumps(row, default=_j), flush=True)
                rows.append(row)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablation.json"), "w"), indent=1, default=_j)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()

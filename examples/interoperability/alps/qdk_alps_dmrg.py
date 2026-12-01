"""QDK MO Hamiltonian -> ALPS dmrg -> matrix product state.

    from qdk_alps_dmrg import run_dmrg
    res = run_dmrg(ham, n_alpha, n_beta, maxstates=64, sweeps=6)
    res.energy          # DMRG energy, core energy included
    res.wavefunction    # QDK Wavefunction(MPSContainer) on ham's orbitals
    res.mps             # [A_0, ..., A_{L-1}], A_i[left bond, local state, right bond]
    res.site_basis      # {"Nup": [...], "Ndown": [...]} per local state index
    res.dropped         # always empty: the full Hamiltonian is solved

res.wavefunction is what QDK works with: get_coefficient(det), norm(),
overlap(other) and to_hdf5_file/to_json, all from qdk-chemistry. It needs a
qdk-chemistry with MPSContainer (#751) and its sign convention (#814).

Model (ALPS master with SAVE_MPS and n-site terms, ALPSim/ALPS#216, #263):

* one vertex type per orbital, with SITETERM  h_pp n + (pp|pp) n_up n_down;
* one edge type per orbital pair, with a numeric BONDTERM holding the
  hopping h_pq and every two-body element over exactly those two orbitals
  (density, exchange, pair hopping, correlated hopping);
* one NSITE type per set of 3 or 4 distinct orbitals, with an NSITETERM
  holding every two-body element over exactly that set. Nothing is dropped;
  ``res.dropped`` is always empty.

Orbital p is ALPS site p (0-based here, 1-based in the XML), so the MPS
runs over the MO order QDK hands in.

ALPS: $ALPS_SOURCE is an ALPS checkout (master: #216, #221 full-precision
couplings, #263), $ALPS_BIN its build's bin directory (dmrg, parameter2xml).
$ALPS_DMRG, $ALPS_PARAMETER2XML and $ALPS_XML_PATH override single paths.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import h5py
import numpy as np

ALPS_SOURCE = os.path.expanduser(os.environ.get("ALPS_SOURCE", "~/ALPS"))  # ALPS checkout
ALPS_BIN = os.path.expanduser(os.environ.get("ALPS_BIN", os.path.join(ALPS_SOURCE, "build", "bin")))
sys.path.insert(0, os.path.join(ALPS_SOURCE, "src", "alps", "model", "docs", "n_body_terms",
                                "benchmarks", "casci"))
from qdk2alps import _nsite_term, nsite_groups, parm_text  # noqa: E402

TOL = 1e-10
ALPS_DMRG = os.environ.get("ALPS_DMRG", os.path.join(ALPS_BIN, "dmrg"))
ALPS_PARAMETER2XML = os.environ.get("ALPS_PARAMETER2XML", os.path.join(ALPS_BIN, "parameter2xml"))
ALPS_XML_PATH = os.environ.get("ALPS_XML_PATH", os.path.join(ALPS_SOURCE, "src", "alps", "resources"))
STOCK_MODELS = os.path.join(ALPS_XML_PATH, "models.xml")
MODEL = "qdk dmrg fermion"


@dataclass
class DmrgResult:
    energy: float
    mps: list
    site_basis: dict
    site_type: list
    dropped: list = field(default_factory=list)
    workdir: str | None = None
    wavefunction: object = None     # qdk_chemistry.data.Wavefunction(MPSContainer)


def integrals(ham):
    """(h1, g, E_core) for a restricted Hamiltonian, g in chemist's order."""
    if ham.has_orbitals() and not ham.get_orbitals().is_restricted():
        raise NotImplementedError("unrestricted Hamiltonian: one set of couplings per spin only")
    h1a, h1b = ham.get_one_body_integrals()
    h1 = np.asarray(h1a, dtype=float)
    if not np.allclose(h1, np.asarray(h1b, dtype=float), atol=TOL):
        raise NotImplementedError("alpha and beta one-body integrals differ")
    n = h1.shape[0]
    g = (np.asarray(ham.get_two_body_integrals()[0], dtype=float).reshape(n, n, n, n)
         if ham.has_two_body_integrals() else np.zeros((n,) * 4))
    return h1, g, float(ham.get_core_energy())


def split_by_arity(ham, n):
    """nsite_groups split into 2-orbital groups (bond terms) and 3/4 (n-site terms)."""
    groups = nsite_groups(ham, n)
    pairs = {k: v for k, v in groups.items() if len(k) == 2}
    nsite = {k: v for k, v in groups.items() if len(k) > 2}
    return pairs, nsite


def truncated_hamiltonian(ham):
    """The Hamiltonian dmrg actually sees: ``ham`` itself, since nothing is dropped."""
    return ham


def _bond_term(p, q, h1, elements):
    """Numeric BONDTERM body on roles r0 = p, r1 = q."""
    h1 = np.asarray(h1, dtype=float).tolist()      # plain floats: repr must parse in ALPS
    out = []
    for a in ("up", "down"):
        if abs(h1[p][q]) > TOL:
            out.append(f"({h1[p][q]!r})*cdag_{a}(r0)*c_{a}(r1)")
        if abs(h1[q][p]) > TOL:
            out.append(f"({h1[q][p]!r})*cdag_{a}(r1)*c_{a}(r0)")
    if elements:
        out.append(_nsite_term((p, q), elements))
    return "\n    + ".join(out) if out else "0"


def write_inputs(ham, outdir, name="qdk-dmrg"):
    """lattices.xml + models.xml for the full Hamiltonian.

    Returns (params, dropped elements), the latter always empty.
    """
    h1, g, _ = integrals(ham)
    n = h1.shape[0]
    kept, nsite = split_by_arity(ham, n)

    pairs = sorted(set(kept) | {(p, q) for p in range(n) for q in range(p + 1, n)
                                if abs(h1[p, q]) > TOL or abs(h1[q, p]) > TOL})
    lat = [f'<GRAPH name="{name}" vertices="{n}">']
    lat += [f'  <VERTEX id="{p + 1}" type="{p}"/>' for p in range(n)]
    lat += [f'  <EDGE type="{k}" source="{p + 1}" target="{q + 1}"/>'
            for k, (p, q) in enumerate(pairs)]
    lat += [f'  <NSITE type="{k}">' + "".join(f'<SITE id="{s + 1}"/>' for s in sites) + "</NSITE>"
            for k, sites in enumerate(nsite)]
    lat.append("</GRAPH>")

    terms = [f'  <SITETERM type="{p}" site="i">\n    '
             f'({float(h1[p, p])!r})*n(i) + ({float(g[p, p, p, p])!r})*n_up(i)*n_down(i)\n  </SITETERM>'
             for p in range(n)]
    terms += [f'  <BONDTERM type="{k}" source="r0" target="r1">\n    '
              + _bond_term(p, q, h1, kept.get((p, q), [])) + "\n  </BONDTERM>"
              for k, (p, q) in enumerate(pairs)]
    terms += [f'  <NSITETERM type="{k}" sites="{" ".join(f"r{j}" for j in range(len(sites)))}">\n    '
              + _nsite_term(sites, elements) + "\n  </NSITETERM>"
              for k, (sites, elements) in enumerate(nsite.items())]
    model = (f'<HAMILTONIAN name="{MODEL}">\n  <BASIS ref="fermion"/>\n'
             + "\n".join(terms) + "\n</HAMILTONIAN>")

    with open(STOCK_MODELS) as fh:
        body = fh.read()
    body = body[body.index("<MODELS>") + len("<MODELS>"):body.rindex("</MODELS>")]

    os.makedirs(outdir, exist_ok=True)
    lat_path = os.path.join(outdir, "lattices.xml")
    mod_path = os.path.join(outdir, "models.xml")
    with open(lat_path, "w") as fh:
        fh.write("<LATTICES>\n" + "\n".join(lat) + "\n</LATTICES>\n")
    with open(mod_path, "w") as fh:
        fh.write("<MODELS>\n" + body + "\n" + model + "\n</MODELS>\n")
    params = {"LATTICE_LIBRARY": lat_path, "LATTICE": name,
              "MODEL_LIBRARY": mod_path, "MODEL": MODEL}
    return params, []


def run_dmrg(ham, n_alpha, n_beta, maxstates=64, sweeps=6, workdir=None, keep=False,
             lanczos_tol=1e-12, extra=None):
    """Run ALPS dmrg with SAVE_MPS on the full Hamiltonian.

    ``lanczos_tol`` replaces dmtk's default of 1e-7, which leaves ~1e-9 Eh in
    the energy of small systems. ``extra`` adds further ALPS parameters.
    """
    tmp = workdir or tempfile.mkdtemp(prefix="alps_dmrg_")
    try:
        params, dropped = write_inputs(ham, tmp)
        n = int(np.asarray(ham.get_one_body_integrals()[0]).shape[0])
        if n < 4:
            raise ValueError("SAVE_MPS needs at least 4 orbitals")
        os.makedirs(os.path.join(tmp, "tmp"), exist_ok=True)
        params.update({"CONSERVED_QUANTUMNUMBERS": "Nup,Ndown",
                       "Nup_total": int(n_alpha), "Ndown_total": int(n_beta),
                       "NUMBER_EIGENVALUES": 1, "SAVE_MPS": 1,
                       "TEMP_DIRECTORY": os.path.join(tmp, "tmp"),
                       "SWEEPS": int(sweeps), "MAXSTATES": int(maxstates),
                       "LANCZOS_TOLERANCE": float(lanczos_tol)})
        params.update(extra or {})
        with open(os.path.join(tmp, "parm"), "w") as fh:
            fh.write(parm_text(params) + "{ }\n")

        env = dict(os.environ, ALPS_XML_PATH=ALPS_XML_PATH)
        subprocess.run([ALPS_PARAMETER2XML, "parm"], cwd=tmp, env=env,
                       check=True, capture_output=True)
        proc = subprocess.run([ALPS_DMRG, "--write-xml", "parm.in.xml"], cwd=tmp, env=env,
                              capture_output=True, text=True)
        with open(os.path.join(tmp, "dmrg.log"), "w") as fh:
            fh.write(proc.stdout + proc.stderr)
        # dmrg exits 0 when it rejects the task files; the missing h5 is the signal
        if proc.returncode or not os.path.exists(os.path.join(tmp, "parm.task1.out.h5")):
            raise RuntimeError(f"dmrg failed ({proc.returncode}); see {tmp}/dmrg.log")

        with h5py.File(os.path.join(tmp, "parm.task1.out.h5"), "r") as f:
            if "mps" not in f:
                raise RuntimeError("no /mps in the result; is this dmrg built with SAVE_MPS?")
            energy = float(np.ravel(f["spectrum/results/Energy/mean/value"][()])[0])
            m = f["mps"]
            mps = [np.asarray(m[f"tensors/{i}/values"]).reshape(tuple(m[f"tensors/{i}/shape"]))
                   for i in range(int(m["length"][()]))]
            site_type = [int(t) for t in m["site_type"]]
            site_basis = {int(t): {q: np.asarray(m[f"site_basis/{t}/{q}"])
                                   for q in m[f"site_basis/{t}"]}
                          for t in m["site_basis"]}
        res = DmrgResult(energy + float(ham.get_core_energy()), mps, site_basis,
                         site_type, dropped, tmp if keep else None)
        # ham's own Orbitals object: QDK's overlap() matches orbitals by pointer
        res.wavefunction = mps_to_wavefunction(res, ham.get_orbitals(), n_alpha, n_beta)
        return res
    finally:
        if not keep and workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)


def mps_to_dense(res):
    """Contract the MPS to psi[occupation] over the 4^L Fock space.

    Returned as a dict {(nup_0, ndn_0, nup_1, ...): amplitude}, nonzero only.
    """
    psi = res.mps[0]
    for A in res.mps[1:]:
        psi = np.tensordot(psi, A, axes=([-1], [0]))
    psi = psi.reshape(psi.shape[1:-1])
    out = {}
    for idx in zip(*np.nonzero(np.abs(psi) > 1e-12)):
        occ = []
        for site, s in enumerate(idx):
            b = res.site_basis[res.site_type[site]]
            occ += [int(b["Nup"][s]), int(b["Ndown"][s])]
        out[tuple(occ)] = float(psi[idx])
    return out


# ---------------------------------------------------- MPS -> QDK MPSContainer
#
# The ALPS tensors go in unchanged: ALPS orders modes by site, up before down
# within a site, and its |2> is c+_up c+_down |0>, which is the chain-ordered
# product basis MPSContainer defines (#814); get_coefficient() applies the sign
# to QDK's all-alpha-then-all-beta determinants. ALPS's local state order (for
# the fermion basis (0, d, u, 2)) comes from res.site_basis and is permuted to
# ('0', 'u', 'd', '2'). Chain site p = orbital p. Each site is
# blocked by the total particle number of its bond states (see _site).

_OCC = {(0, 0): "0", (1, 0): "u", (0, 1): "d", (1, 1): "2"}


def _physical_basis(basis):
    from qdk_chemistry.data import Configuration
    nup, ndn = np.asarray(basis["Nup"]), np.asarray(basis["Ndown"])
    return [Configuration.from_spin_half_string(_OCC[(int(u), int(d))]) for u, d in zip(nup, ndn)]


def _site(values, left_q, right_q, physical_basis, n_max):
    """MPSSite blocked by total particle number N of the bond states.

    left_q / right_q are the (N_up, N_dn) of each bond state, contiguous in N.
    Blocks are labeled by N only: QDK's spin axis admits 2Ms of one parity only
    (spin(two_s) has 2Ms = -two_s, ..., two_s in steps of 2), so the
    (N_up, N_dn) labels of a bond, which mix parities, cannot be stored. Zeros
    between Ms sectors inside an N block stay exact zeros.
    """
    from qdk_chemistry.data import MPSSite
    from qdk_chemistry.data import symmetry as sym
    prod = sym.SymmetryProduct([sym.axes.particle_number(n_max)])
    lab = {n: sym.SymmetryLabel([sym.axes.particle_number_value(n)]) for n in range(n_max + 1)}
    phys_n = [sum(_QN[c]) for c in _QDK_ORDER]
    slots = [[sum(q) for q in left_q], phys_n, [sum(q) for q in right_q]]
    orders = [list(dict.fromkeys(ns)) for ns in slots]
    idx = [{n: [i for i, x in enumerate(ns) if x == n] for n in order} for ns, order in zip(slots, orders)]
    extents = [{lab[n]: len(idx[k][n]) for n in orders[k]} for k in range(3)]
    blocks = []
    for nl in orders[0]:
        for npy in orders[1]:
            nr = nl - npy
            if nr not in idx[2]:
                continue
            b = values[np.ix_(idx[0][nl], idx[1][npy], idx[2][nr])]
            if np.any(b):
                blocks.append(((lab[nl], lab[npy], lab[nr]),
                               np.ascontiguousarray(b).reshape(b.shape[0] * b.shape[1], b.shape[2])))
    kind = (sym.SymmetryBlockedTensorRank3Complex if np.iscomplexobj(values)
            else sym.SymmetryBlockedTensorRank3)
    tensor = kind([prod] * 3, extents, blocks)
    return MPSSite(tensor, *[[lab[n] for n in o] for o in orders], physical_basis)


def _particle_count(orbitals, n_alpha, n_beta):
    """Active counts blocked as QDK's own containers block them.

    Spin-carrying orbitals take alpha/beta blocks on a NON-equivalent spin axis
    (as WavefunctionContainer::_make_particle_count); the orbitals' own,
    equivalent axis is refused for restricted orbitals ("must share block
    storage"). Spinless orbitals take one trivial block.
    """
    from qdk_chemistry.data import symmetry as sym
    syms = orbitals.symmetries()
    if syms is not None and "spin" in repr(syms):
        prod = sym.SymmetryProduct([sym.axes.spin(1, False)])
        a, b = sym.SymmetryLabel([sym.axes.alpha()]), sym.SymmetryLabel([sym.axes.beta()])
        return sym.SymmetryBlockedScalarCount([prod], [((a,), int(n_alpha)), ((b,), int(n_beta))])
    return sym.SymmetryBlockedScalarCount([sym.SymmetryProduct([])],
                                          [((sym.SymmetryLabel([]),), int(n_alpha + n_beta))])


_QDK_ORDER = ("0", "u", "d", "2")       # physical order QDK's MPS state prep (#540) requires


def _to_qdk_order(A, basis):
    """Permute the physical index of A from ALPS's local order to ('0', 'u', 'd', '2')."""
    labels = [_OCC[(int(u), int(d))] for u, d in zip(basis["Nup"], basis["Ndown"])]
    return A[:, [labels.index(s) for s in _QDK_ORDER], :]


_QN = {"0": (0, 0), "u": (1, 0), "d": (0, 1), "2": (1, 1)}


def right_canonical(tensors, rel_cutoff=1e-13):
    """Right-canonical MPS with the orthogonality center (and the norm) on site 0.

    One right-to-left sweep, with one SVD per (N_up, N_dn) sector of each site's
    (physical, right) columns, so every new bond state has definite (N_up, N_dn)
    and symmetry-forbidden entries stay exactly zero. Only singular values below
    rel_cutoff * max are dropped: numerical zeros, e.g. ALPS's bonds padded up
    to MAXSTATES. Tensors are in ('0', 'u', 'd', '2') order. Returns the
    tensors and, per site, the (N_up, N_dn) of its left and right bond states,
    contiguous in N.
    """
    out = [np.asarray(A, float) for A in tensors]
    # Left-canonical first, so the sweep below sees an orthonormal left block and
    # its per-sector singular values are the Schmidt values: ALPS bonds carry
    # states the left block never reaches (e.g. 16 where the Schmidt rank is 6).
    for i in range(len(out) - 1):
        left, phys, right = out[i].shape
        Q, R = np.linalg.qr(out[i].reshape(left * phys, right))
        out[i] = Q.reshape(left, phys, Q.shape[1])
        out[i + 1] = np.einsum("ka,apb->kpb", R, out[i + 1])
    phys_q = [_QN[c] for c in _QDK_ORDER]
    right_q = [(0, 0)]
    bonds = [None] * len(out)
    for i in range(len(out) - 1, 0, -1):
        left, phys, right = out[i].shape
        M = out[i].reshape(left, phys * right)
        col_q = [(phys_q[p][0] + q[0], phys_q[p][1] + q[1]) for p in range(phys) for q in right_q]
        parts = []
        for q in sorted(set(col_q), key=lambda q: (q[0] + q[1], q)):
            cols = [c for c, x in enumerate(col_q) if x == q]
            U, sv, Vh = np.linalg.svd(M[:, cols], full_matrices=False)
            parts.append((q, cols, U, sv, Vh))
        smax = max(p[3][0] for p in parts if p[3].size)
        rows, us, new_q = [], [], []
        for q, cols, U, sv, Vh in parts:
            k = int(np.sum(sv > rel_cutoff * smax))
            for j in range(k):
                row = np.zeros(phys * right)
                row[cols] = Vh[j]
                rows.append(row)
                us.append(U[:, j] * sv[j])
                new_q.append(q)
        bonds[i] = (new_q, right_q)
        out[i] = np.array(rows).reshape(len(rows), phys, right)
        out[i - 1] = np.einsum("apb,bk->apk", out[i - 1], np.array(us).T)
        right_q = new_q
    weight = {}
    for p in range(out[0].shape[1]):
        for r, q in enumerate(right_q):
            t = (phys_q[p][0] + q[0], phys_q[p][1] + q[1])
            weight[t] = weight.get(t, 0.0) + out[0][0, p, r] ** 2
    total = max(weight, key=weight.get)
    noise = sum(w for t, w in weight.items() if t != total) / weight[total]
    if noise > 1e-20:
        raise ValueError(f"MPS mixes particle-number sectors: weights {weight}")
    for p in range(out[0].shape[1]):          # drop the round-off outside the sector
        for r, q in enumerate(right_q):
            if (phys_q[p][0] + q[0], phys_q[p][1] + q[1]) != total:
                out[0][0, p, r] = 0.0
    bonds[0] = ([total], right_q)
    return out, bonds


def mps_to_wavefunction(res, orbitals, n_alpha=None, n_beta=None):
    """ALPS MPS -> QDK Wavefunction(MPSContainer), any size.

    Sites are put in the ('0', 'u', 'd', '2') physical order and right-canonical
    form with center 0 (exact; see right_canonical), which is what QDK's
    "matrix_product_state" state prep takes. Pass the Hamiltonian's own orbitals
    (overlap() matches them by pointer). With n_alpha and n_beta the container
    carries active particle counts.
    """
    from qdk_chemistry.data import Configuration, MPSContainer, Wavefunction
    basis = [Configuration.from_spin_half_string(s) for s in _QDK_ORDER]
    tensors, bonds = right_canonical([_to_qdk_order(A, res.site_basis[res.site_type[i]])
                                      for i, A in enumerate(res.mps)])
    sites = [_site(A, lq, rq, basis, 2 * len(tensors)) for A, (lq, rq) in zip(tensors, bonds)]
    counts = None if n_alpha is None else _particle_count(orbitals, n_alpha, n_beta)
    return Wavefunction(MPSContainer(sites, orbitals, active_num_particles=counts, orthogonality_center=0))

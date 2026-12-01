"""ALPS dmrg MPS in QDK's MPSContainer (#814), checked against QDK CASCI.

    python check_mps_container.py

Per case (full Hamiltonian, nothing dropped):
  |<CASCI|MPS>|   MPSContainer.overlap against the CASCI wave function
  max|dc|         largest |get_coefficient(det) - phase * c_CASCI(det)| over
                  CASCI's determinants (phase = overall sign, fixed once)
  norm            MPSContainer.norm()
  rt              max change of get_coefficient over a JSON round trip
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from check_dmrg_mps import cases                  # noqa: E402
from qdk_alps_dmrg import run_dmrg                # noqa: E402
from qdk_chemistry.algorithms import create       # noqa: E402
from qdk_chemistry.data import Wavefunction       # noqa: E402


def main():
    casci = create("multi_configuration_calculator")
    print(f"{'case':18}{'E_dmrg':>16}{'E_casci':>16}{'|dE|':>9}{'|<CI|MPS>|':>14}"
          f"{'max|dc|':>10}{'norm':>14}{'rt':>14}")
    bad = 0
    for label, ham, (na, nb) in cases():
        res = run_dmrg(ham, na, nb, maxstates=256, sweeps=8)
        e_ci, wf_ci = casci.run(ham, na, nb)
        wf = res.wavefunction
        assert repr(wf.total_num_particles()) == repr(wf_ci.total_num_particles())
        ov = abs(complex(wf.overlap(wf_ci)))
        dets = wf_ci.get_active_determinants()
        c_ci = np.ravel(wf_ci.get_coefficients())
        c_mps = np.array([complex(wf.get_coefficient(d)).real for d in dets])
        phase = np.sign(np.dot(c_ci, c_mps))
        dc = np.max(np.abs(c_mps - phase * c_ci))
        nrm = wf.norm()
        # overlap() matches orbitals by pointer, so a reloaded state cannot be
        # overlapped with wf_ci; compare its coefficients instead
        wf_rt = Wavefunction.from_json(wf.to_json())
        rt = np.max(np.abs(np.array([complex(wf_rt.get_coefficient(d)).real for d in dets]) - c_mps))
        ok = (abs(res.energy - e_ci) < 1e-7 and ov > 1 - 1e-8 and dc < 1e-6
              and abs(nrm - 1) < 1e-8 and rt < 1e-14)
        bad += not ok
        print(f"{label:18}{res.energy:16.10f}{e_ci:16.10f}{abs(res.energy - e_ci):9.1e}"
              f"{ov:14.10f}{dc:10.1e}{nrm:14.10f}{rt:14.1e}" + ("" if ok else "  <-- MISMATCH"))
    print("ALPS MPS = CASCI state through MPSContainer" if not bad else f"{bad} MISMATCH(ES)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

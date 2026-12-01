"""Wall time, full (non-truncated) Hamiltonian: QDK CASCI vs ALPS dmrg (#361 build).

    python time_dmrg.py [repeats]

  casci     QDK multi_configuration_calculator .run(ham, na, nb)
  dmrg      the dmrg subprocess alone (MAXSTATES=256, SWEEPS=8, as check_dmrg_mps.py)
  handoff   run_dmrg end to end: XML, parameter2xml, dmrg, reading the MPS

Best of `repeats` runs.
"""
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from check_dmrg_mps import cases                 # noqa: E402
from qdk_alps_dmrg import run_dmrg               # noqa: E402
from qdk_chemistry.algorithms import create      # noqa: E402

REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

_dmrg_t = []
_real_run = subprocess.run


def _timed_run(args, *a, **kw):
    t0 = time.perf_counter()
    out = _real_run(args, *a, **kw)
    if os.path.basename(str(args[0])) == "dmrg":
        _dmrg_t.append(time.perf_counter() - t0)
    return out


subprocess.run = _timed_run


def main():
    casci = create("multi_configuration_calculator")
    print(f"best of {REPEATS}; seconds; full Hamiltonian, nothing dropped")
    print(f"{'case':18}{'casci':>9}{'dmrg':>9}{'handoff':>9}{'dmrg/casci':>12}"
          f"{'E_casci':>17}{'|E_dmrg-E_casci|':>18}")
    print("-" * 92)
    for label, ham, (na, nb) in cases():
        tc, td, th = [], [], []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            e_ci, _ = casci.run(ham, na, nb)
            tc.append(time.perf_counter() - t0)
            _dmrg_t.clear()
            t0 = time.perf_counter()
            res = run_dmrg(ham, na, nb, maxstates=256, sweeps=8)
            th.append(time.perf_counter() - t0)
            td.append(_dmrg_t[-1])
            assert not res.dropped
        print(f"{label:18}{min(tc):9.3f}{min(td):9.3f}{min(th):9.3f}{min(td) / min(tc):12.1f}"
              f"{e_ci:17.10f}{abs(res.energy - e_ci):18.1e}")


if __name__ == "__main__":
    main()

"""v0.5 specification alignment tests: the spec text (re-implemented in scripts/v05_reference_check.py)
must reproduce the frozen implementation; sign table and bounds must hold."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from v05_plasticity_sign import LAM, identity_check, pulses, run  # noqa: E402
from v05_reference_check import compare  # noqa: E402
from v05_rest_state import analyse  # noqa: E402

from neurogenesis.exp001b import GROUPS, network_config  # noqa: E402
from neurogenesis.experiment_runner import rng_for  # noqa: E402
from neurogenesis.network import Network  # noqa: E402


def test_reference_implementation_matches_code():
    by = {g.name: g for g in GROUPS}
    for name, eta, sigma in (("C_three_factor", 0.8, 0.6), ("C_v03_orientation", 0.8, 0.6),
                             ("D_dual_memory", 0.8, 0.3), ("B_pairwise", 0.08, 0.0)):
        c = compare(1, replace(by[name], eta=eta, sigma=sigma), n_trials=40)
        assert c["reward_mismatches"] == 0 and c["eval_mismatches"] == 0
        assert c["max_weight_diff"] < 1e-12 and c["rest_max_diff"] < 1e-12 and c["R_bar_diff"] < 1e-12


def test_sign_table():
    for lag in (1, 2, 3):
        x, r = pulses(5, 5 + lag)              # pre before post
        assert run(x, r, "causal")[0] > 0 and run(x, r, "v03")[0] < 0
        assert math.isclose(run(x, r, "causal")[0], (1 - LAM) * LAM ** (lag - 1), rel_tol=1e-12)
        x, r = pulses(5 + lag, 5)              # post before pre
        assert run(x, r, "causal")[0] < 0 and run(x, r, "v03")[0] > 0
    x, r = pulses(5, 5)
    assert run(x, r, "causal")[0] == 0 and run(x, r, "v03")[0] == 0
    x, r = pulses(5, 7)
    assert round(run(x, r, "v03")[0], 4) == -0.2031    # v0.3 review P2


def test_bounds_under_noise():
    net = Network(network_config("dual"), rng_for(3, 0))
    g = np.random.default_rng(0)
    for k in range(2000):
        net.step(g.random(6), g.normal(0, 3.0, net.cfg.n))
        s = net.state
        for a in (s.r, s.Mf, s.Ms, s.I):
            assert np.all(np.isfinite(a)) and a.min() >= 0 and a.max() <= 1


def test_rest_state_analysis():
    a = analyse(1, "dual")
    assert a["fp_residual"] < 1e-14
    assert 1e-6 < a["burnin_minus_fp_r_inf"] < 1e-4      # documented residual, dual memory
    assert a["rho"] < 1 and a["U_terms_mean"]["inhibition"] < -0.05
    b = analyse(1, "none")
    assert b["burnin_minus_fp_r_inf"] < 1e-12
    assert math.isclose(b["rho"], math.exp(-1 / 24), rel_tol=1e-9)


def test_timing_identity():
    assert identity_check(n_seq=50) < 1e-14

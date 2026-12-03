"""Checks for the optimizer, the worker pool, the reports and the catalog caches.
Run from design/:   .venv/bin/python -m pytest conceptual-design/tests -q
"""
import json
import math
import os
import pickle
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import requirements  # noqa: E402,F401
import sizing  # noqa: E402
from catalog import props, real_batteries  # noqa: E402
from parameters import P  # noqa: E402

JSON = os.path.join(HERE, "outputs", "design_point.json")


def _cheap_combo(**kw):
    b = {x.name: x for x in real_batteries()}["3S1P Molicel P45B (21700)"]
    return sizing.Combo("sd7062", "printed_lwpla", "Cobra C-2204/32", "APC 6x6E", battery=b,
                        controls="none", washout=4.1, **kw)


def _sleepy(t):          # module level: picklable for the spawn pool
    time.sleep(t)
    return t


# ---------------------------------------------------------------- Result / convergence
def test_score_is_inf_without_a_stall_speed():
    r = sizing.Result(True, 1.0, (0.1, 7.0, 2.5), None, vs=float("nan"))
    assert r.score == math.inf
    assert sizing.Result(True, 1.0, (), None, vs=9.0).score == pytest.approx(
        1.0 + P.stall_speed_weight_g_per_ms / 1000 * 9.0)


def test_limit_cycle_inside_tolerance_counts_as_converged():
    base = dict(m=0.937, E=40.0, sv=0.0154, sh=0.020, cap=0.6, x=0.15, band=0.1, dih=2.0)
    small = [dict(base, m=base["m"] + 2e-5 * (-1) ** i) for i in range(sizing.CONV_WINDOW)]   # +/-0.02 g
    large = [dict(base, m=base["m"] + 2e-4 * (-1) ** i) for i in range(sizing.CONV_WINDOW)]
    assert sizing.converged_cycle(small)
    assert not sizing.converged_cycle(large)
    assert not sizing.converged_cycle(small[:-1])               # window not filled yet


# ---------------------------------------------------------------- optimizer
@pytest.fixture(scope="module")
def optimized():
    return sizing.optimize(_cheap_combo(), (0.13, 7.0, 2.4), maxiter=15)


def test_optimize_cheap_combo_feasible_with_fixed_picks(optimized):
    r = optimized
    assert r.feasible, {k: v for k, v in r.cons.items() if v < -1e-4}
    pk = r.combo.picks
    assert pk and pk["rudder_cf"] in P.rudder_cf_grid and pk["tail"]["technique"] in ("rotate", "stance")
    # re-evaluating with the stored picks reproduces the optimizer's result exactly
    again = sizing.evaluate(r.x, r.combo)
    assert again.detail["picks"] == pk
    assert again.m == pytest.approx(r.m, abs=1e-9) and again.feasible


def test_stripped_results_pickle(optimized):
    s = sizing._strip(optimized)
    back = pickle.loads(pickle.dumps(s))
    assert back.m == s.m and back.x == s.x and back.combo.picks == optimized.combo.picks
    assert back.feasible and back.score == pytest.approx(optimized.score)


def test_fixed_picks_are_held():
    c = _cheap_combo()
    free = sizing.evaluate((0.13, 7.0, 2.4), c)
    forced = dict(free.detail["picks"], rudder_cf=0.30)
    r = sizing.evaluate((0.13, 7.0, 2.4), _cheap_combo(picks=forced))
    assert r.detail["picks"]["rudder_cf"] == 0.30 and r.detail["lateral"]["rudder_cf"] == 0.30


# ---------------------------------------------------------------- pool
def test_pool_survives_a_job_that_raises():
    logs = []
    with sizing.Pool(2, timeout=120, log=logs.append) as pool:
        out = pool.map(math.sqrt, [4.0, -1.0, 9.0], "sqrt")
        assert out == [2.0, None, 3.0]
        assert any("raised" in m and "ValueError" in m for m in logs)
        assert pool.map(math.sqrt, [16.0]) == [4.0]                  # the same pool is reused


def test_pool_skips_a_stuck_job_and_recycles():
    logs = []
    t0 = time.time()
    with sizing.Pool(2, timeout=3, log=logs.append) as pool:
        out = pool.map(_sleepy, [0.1, 60.0, 0.2], "sleepy")
        assert out == [0.1, None, 0.2]
        assert any("exceeded" in m for m in logs)
        assert pool.map(_sleepy, [0.05]) == [0.05]                   # recycled pool still works
    assert time.time() - t0 < 45


def test_inline_pool_and_screen_job_guard():
    assert sizing.Pool(0).map(math.sqrt, [1.0, -1.0]) == [1.0, None]
    fam = sizing.battery_families()[0]
    assert sizing._screen_job(("no-such-airfoil", "printed_lwpla", "x", "y", fam)) is None


# ---------------------------------------------------------------- caches + overrides
def test_overrides_reach_cached_catalogs():
    p = props()["APC 6x6E"]
    m0 = p.mass_kg
    with P.override(prop_mass_10in_kg=2 * P.prop_mass_10in_kg):
        assert props()["APC 6x6E"].mass_kg == pytest.approx(2 * m0)
    lipo = next(b for b in real_batteries() if b.chemistry == "LiPo")
    r0 = lipo.r_int
    with P.override(lipo_sag_at_rated_v=2 * P.lipo_sag_at_rated_v):
        assert lipo.r_int == pytest.approx(2 * r0)                   # pack built BEFORE the override


def test_sensitivity_overrides_change_a_lipo_design():
    lipo = next(b for b in real_batteries() if b.chemistry == "LiPo" and b.s == 3)
    c = sizing.Combo("sd7062", "printed_lwpla", "Cobra C-2204/32", "APC 6x6E", battery=lipo, controls="none")
    x = (0.13, 7.0, 2.4)
    base = sizing.evaluate(x, c)
    with P.override(prop_mass_10in_kg=0.030):
        heavy = sizing.evaluate(x, c)
    with P.override(lipo_sag_at_rated_v=0.6):
        sag = sizing.evaluate(x, c)
    assert heavy.m > base.m + 1e-4
    assert sag.detail["bmf"]["loiter_max_min"] != pytest.approx(base.detail["bmf"]["loiter_max_min"], abs=1e-6)


# ---------------------------------------------------------------- reports
def test_report_renderers_run_on_committed_json(tmp_path):
    import print_design
    import print_parts
    import print_performance
    t = print_design.write(JSON, str(tmp_path / "d.txt"))
    assert "VERDICT" in t
    t = print_performance.write(JSON, str(tmp_path / "p.txt"))
    assert "V_s (14 CFR 23.149" in t and "mid-span, not at the tip" not in t
    print_parts.write(JSON, str(tmp_path / "parts.txt"), str(tmp_path / "parts.csv"))
    assert (tmp_path / "parts.csv").stat().st_size > 0


def test_endurance_tags_distinguish_target_and_requirement():
    import conceptual
    tgt = conceptual.endurance_target()
    assert conceptual.endurance_status(tgt + 1) == ""
    assert "design target" in conceptual.endurance_status(0.5 * (tgt + P.endurance_min))
    assert "MISSES" in conceptual.endurance_status(P.endurance_min - 1)


def test_evaluate_writes_report_and_exit_status(tmp_path):
    import conceptual
    code = conceptual.main(["--evaluate", "--out", str(tmp_path)])
    rep = (tmp_path / "report.txt").read_text()
    j = json.loads((tmp_path / "design_point.json").read_text())
    assert "VERDICT: " in rep and ("FEASIBLE" in rep)
    assert code == (0 if j["feasible"] else 1)
    for k in sizing.CONS_KEYS:                      # every constraint is in the table / JSON
        assert k in j["constraint_margins"]
    assert all(r.get("ok") is not None for r in (j.get("twist_study") or []))

from dataclasses import replace
from src.model import Params, build, solve, CROPS, MONTHS
from src.pareto import anchors


def test_balances_hold_at_optimum():
    m = build(Params())
    s = solve(m, "profit")
    x, L, p = s["x"], m["L"], m["p"]
    for t in range(MONTHS):
        heat = sum(p.heat_kwh_base[c] * p.heat_season[t] * x[L.a(c, t)] for c in range(len(CROPS)))
        assert abs(x[L.v("g", t)] + x[L.v("b", t)] - heat) < 1e-4
        water = sum(p.water_m3[c] * x[L.a(c, t)] for c in range(len(CROPS)))
        assert abs(x[L.v("m", t)] + x[L.v("s", t)] + x[L.v("r", t)] - water) < 1e-4
        assert sum(x[L.a(c, t)] for c in range(len(CROPS))) <= p.area_m2 + 1e-6


def test_tighter_ghg_cap_never_raises_profit():
    m = build(Params())
    bp, mg, _ = anchors(m)
    caps = [bp["ghg"], 0.5 * (bp["ghg"] + mg["ghg"]), mg["ghg"] * 1.0001]
    profits = [solve(m, "profit", ghg_cap=c)["profit"] for c in caps]
    assert profits[0] >= profits[1] - 1e-6
    assert profits[1] >= profits[2] - 1e-6


def test_cap_below_minimum_is_infeasible():
    m = build(Params())
    _, mg, _ = anchors(m)
    assert solve(m, "profit", ghg_cap=mg["ghg"] * 0.9) is None


def test_circular_options_do_not_raise_minimum_ghg():
    with_c = anchors(build(Params()))[1]["ghg"]
    without = anchors(build(replace(Params(), allow_digester=False, allow_recirc=False)))[1]["ghg"]
    assert with_c <= without + 1e-6


def test_service_level_is_met():
    m = build(Params())
    s = solve(m, "ghg")
    x, L, p = s["x"], m["L"], m["p"]
    for c in range(len(CROPS)):
        produced = sum(p.yield_kg[c] * x[L.a(c, t)] for t in range(MONTHS))
        assert produced >= p.min_service * p.demand_kg[c] * MONTHS - 1e-4

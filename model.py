"""Annual planning model for a small greenhouse with circular options.

One mixed-integer linear program (MILP). All data are SYNTHETIC but chosen to be
plausible in order of magnitude. See README for limits.

Decisions
  a[c,t]  area (m2) planted with crop c in month t
  g[t]    heat from natural gas (kWh)
  b[t]    heat from on-site biogas (kWh)
  w[t]    external organic waste bought for the digester (kg)
  fu[t]   feed actually put into the digester (kg)
  s[t]    water saved by recirculation (m3)
  r[t]    harvested rainwater used (m3)
  m[t]    mains water drawn (m3)
  z_dig   1 if the digester is built            (binary)
  z_rec   1 if the recirculation unit is built  (binary)

Objectives (per year)
  profit (maximise), GHG emissions in kg CO2e (minimise), mains water in m3 (minimise)
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

MONTHS = 12
CROPS = ["tomato", "cucumber", "lettuce"]


@dataclass
class Params:
    area_m2: float = 10_000.0
    # per-crop data, per m2 of planted area and month
    yield_kg: tuple = (4.5, 5.0, 3.0)
    heat_kwh_base: tuple = (10.0, 12.0, 6.0)      # scaled by the seasonal factor below
    elec_kwh: tuple = (1.5, 1.5, 6.0)             # lettuce uses LED lighting
    water_m3: tuple = (0.08, 0.07, 0.03)
    opex_eur: tuple = (1.2, 1.1, 1.0)             # labour and inputs per m2-month
    price_eur_kg: tuple = (1.0, 0.8, 2.0)         # multiplied by the seasonal price factor
    demand_kg: tuple = (30_000.0, 25_000.0, 12_000.0)   # monthly market limit
    min_service: float = 0.6                      # share of annual demand that must be served
    # seasonal profiles, January to December
    heat_season: tuple = (2.0, 1.8, 1.4, 0.9, 0.5, 0.2, 0.1, 0.1, 0.4, 0.9, 1.5, 1.9)
    price_season: tuple = (1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.9, 0.9, 1.0, 1.1, 1.2, 1.4)
    rain_avail_m3: tuple = (300, 250, 220, 180, 150, 120, 100, 110, 160, 220, 280, 320)
    # energy and water prices
    gas_eur_kwh: float = 0.06
    grid_eur_kwh: float = 0.15
    mains_eur_m3: float = 2.0
    rain_eur_m3: float = 0.3
    # emission factors (kg CO2e)
    gas_kg_kwh: float = 0.20
    grid_kg_kwh: float = 0.28
    mains_kg_m3: float = 0.30
    biogas_leak_kg_kwh: float = 0.02
    # circular options
    residue_frac: float = 0.15                    # crop residue as share of harvested mass
    biogas_kwh_per_kg: float = 0.50               # useful heat per kg of feed
    digester_feed_cap_kg: float = 150_000.0       # per month
    digester_fixed_eur: float = 90_000.0          # annualised capex + operation
    ext_waste_max_kg: float = 200_000.0           # per month
    ext_waste_eur_kg: float = 0.01
    digestate_credit_eur_kg: float = 0.004
    recirc_share: float = 0.6                     # share of water demand saved when built
    recirc_fixed_eur: float = 15_000.0
    recirc_kwh_per_m3: float = 0.8
    allow_digester: bool = True
    allow_recirc: bool = True


class Layout:
    """Maps variable names to column indices."""
    def __init__(self):
        self.n = 0
        self.idx = {}
        for name, size in [("a", len(CROPS) * MONTHS), ("g", MONTHS), ("b", MONTHS),
                           ("w", MONTHS), ("fu", MONTHS), ("s", MONTHS), ("r", MONTHS),
                           ("m", MONTHS), ("z_dig", 1), ("z_rec", 1)]:
            self.idx[name] = np.arange(self.n, self.n + size)
            self.n += size

    def a(self, c, t):
        return self.idx["a"][c * MONTHS + t]

    def v(self, name, t=0):
        return self.idx[name][t]


def _linear_terms(p: Params, L: Layout):
    """Coefficient vectors of profit, ghg and water as linear functions of x."""
    prof = np.zeros(L.n); ghg = np.zeros(L.n); wat = np.zeros(L.n)
    for c in range(len(CROPS)):
        for t in range(MONTHS):
            j = L.a(c, t)
            prof[j] += p.yield_kg[c] * p.price_eur_kg[c] * p.price_season[t] - p.opex_eur[c]
            prof[j] -= p.elec_kwh[c] * p.grid_eur_kwh
            ghg[j] += p.elec_kwh[c] * p.grid_kg_kwh
    for t in range(MONTHS):
        prof[L.v("g", t)] -= p.gas_eur_kwh
        ghg[L.v("g", t)] += p.gas_kg_kwh
        ghg[L.v("b", t)] += p.biogas_leak_kg_kwh
        prof[L.v("w", t)] -= p.ext_waste_eur_kg
        prof[L.v("fu", t)] += p.digestate_credit_eur_kg
        prof[L.v("r", t)] -= p.rain_eur_m3
        prof[L.v("m", t)] -= p.mains_eur_m3
        ghg[L.v("m", t)] += p.mains_kg_m3
        wat[L.v("m", t)] += 1.0
        prof[L.v("s", t)] -= p.recirc_kwh_per_m3 * p.grid_eur_kwh   # pumping and treatment
        ghg[L.v("s", t)] += p.recirc_kwh_per_m3 * p.grid_kg_kwh
    prof[L.v("z_dig")] -= p.digester_fixed_eur
    prof[L.v("z_rec")] -= p.recirc_fixed_eur
    return prof, ghg, wat


def build(p: Params):
    """Build the constraint system shared by every objective."""
    L = Layout()
    prof, ghg, wat = _linear_terms(p, L)
    lo, hi = [], []
    A = lil_matrix((12 * MONTHS + 10, L.n))
    r = 0

    def add(lb, ub):
        nonlocal r
        lo.append(lb); hi.append(ub); r += 1
        return r - 1

    nC = len(CROPS)
    for t in range(MONTHS):
        k = add(-np.inf, p.area_m2)                      # greenhouse area
        for c in range(nC):
            A[k, L.a(c, t)] = 1
        for c in range(nC):                              # market limit per crop
            k = add(-np.inf, p.demand_kg[c])
            A[k, L.a(c, t)] = p.yield_kg[c]
        k = add(0, 0)                                    # heat: gas + biogas = demand
        A[k, L.v("g", t)] = 1; A[k, L.v("b", t)] = 1
        for c in range(nC):
            A[k, L.a(c, t)] = -p.heat_kwh_base[c] * p.heat_season[t]
        k = add(-np.inf, 0)                              # feed <= residues + bought waste
        A[k, L.v("fu", t)] = 1; A[k, L.v("w", t)] = -1
        for c in range(nC):
            A[k, L.a(c, t)] = -p.residue_frac * p.yield_kg[c]
        k = add(-np.inf, 0)                              # feed <= digester capacity if built
        A[k, L.v("fu", t)] = 1; A[k, L.v("z_dig")] = -p.digester_feed_cap_kg
        k = add(-np.inf, 0)                              # biogas heat from feed
        A[k, L.v("b", t)] = 1; A[k, L.v("fu", t)] = -p.biogas_kwh_per_kg
        k = add(0, 0)                                    # water: mains + saved + rain = demand
        A[k, L.v("m", t)] = 1; A[k, L.v("s", t)] = 1; A[k, L.v("r", t)] = 1
        for c in range(nC):
            A[k, L.a(c, t)] = -p.water_m3[c]
        k = add(-np.inf, 0)                              # saving <= share of demand
        A[k, L.v("s", t)] = 1
        for c in range(nC):
            A[k, L.a(c, t)] = -p.recirc_share * p.water_m3[c]
        k = add(-np.inf, 0)                              # saving only if unit is built
        A[k, L.v("s", t)] = 1
        A[k, L.v("z_rec")] = -p.recirc_share * max(p.water_m3) * p.area_m2
    for c in range(nC):                                  # minimum annual service level
        k = add(p.min_service * p.demand_kg[c] * MONTHS, np.inf)
        for t in range(MONTHS):
            A[k, L.a(c, t)] = p.yield_kg[c]
    A = A[:r].tocsr()

    ub = np.full(L.n, np.inf)
    ub[L.idx["w"]] = p.ext_waste_max_kg
    for t in range(MONTHS):
        ub[L.v("r", t)] = p.rain_avail_m3[t]
    ub[L.v("z_dig")] = 1 if p.allow_digester else 0
    ub[L.v("z_rec")] = 1 if p.allow_recirc else 0
    integrality = np.zeros(L.n)
    integrality[[L.v("z_dig"), L.v("z_rec")]] = 1
    return dict(L=L, A=A, lo=np.array(lo), hi=np.array(hi), ub=ub,
                integrality=integrality, prof=prof, ghg=ghg, wat=wat, p=p)


def solve(model, objective="profit", ghg_cap=None, water_cap=None):
    """Optimise one objective, with optional epsilon limits on the other two.

    objective: 'profit' (maximise), 'ghg' (minimise) or 'water' (minimise).
    Returns a dict of objective values and key decisions, or None if infeasible.
    """
    L, A, p = model["L"], model["A"], model["p"]
    cons = [LinearConstraint(A, model["lo"], model["hi"])]
    rows, caps = [], []
    if ghg_cap is not None and objective != "ghg":
        rows.append(model["ghg"]); caps.append(ghg_cap)
    if water_cap is not None and objective != "water":
        rows.append(model["wat"]); caps.append(water_cap)
    if rows:
        cons.append(LinearConstraint(np.vstack(rows), -np.inf, np.array(caps)))
    c = {"profit": -model["prof"], "ghg": model["ghg"], "water": model["wat"]}[objective]
    res = milp(c=c, constraints=cons, integrality=model["integrality"],
               bounds=Bounds(np.zeros(L.n), model["ub"]), options={"mip_rel_gap": 1e-7})
    if res.status != 0 or res.x is None:
        return None
    x = res.x
    heat = sum(p.heat_kwh_base[c_] * p.heat_season[t] * x[L.a(c_, t)]
               for c_ in range(len(CROPS)) for t in range(MONTHS))
    water = sum(p.water_m3[c_] * x[L.a(c_, t)] for c_ in range(len(CROPS)) for t in range(MONTHS))
    return dict(
        profit=float(model["prof"] @ x), ghg=float(model["ghg"] @ x), water=float(model["wat"] @ x),
        digester=int(round(x[L.v("z_dig")])), recirc=int(round(x[L.v("z_rec")])),
        biogas_heat_share=float(x[L.idx["b"]].sum() / heat) if heat > 0 else 0.0,
        water_saved_share=float(x[L.idx["s"]].sum() / water) if water > 0 else 0.0,
        rain_share=float(x[L.idx["r"]].sum() / water) if water > 0 else 0.0,
        x=x)

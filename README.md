# Multi-objective planning for a circular greenhouse (synthetic demonstration)

**Question.** A greenhouse can cut emissions and mains-water use by adding circular options: a small
digester that turns crop residues and bought-in organic waste into heat, and a water-recirculation
unit. These cost money. How much profit do you give up for each tonne of CO2e and each cubic metre
of water saved, and when is the investment worth it?

This repository answers that for one invented 1 ha greenhouse, using a mixed-integer linear program
and the epsilon-constraint method. I wrote it as a small, runnable example of the kind of work in the
PhD vacancy *Optimization of circular Controlled Environment Agricultural Systems* (WUR). It is a
learning project, not a research result.

## Model in one paragraph
Twelve months, three crops (tomato, cucumber, lettuce). The model chooses the planted area of each crop
each month. Heat comes from gas or from on-site biogas, water from mains, recirculation or harvested
rain. Two binary decisions build the digester and the recirculation unit. Constraints: greenhouse area,
a monthly market limit per crop, a minimum annual service level (60% of demand), and the heat, water
and feed balances. Three objectives: maximise profit, minimise GHG emissions, minimise mains water.
Everything is in `src/model.py`; all parameters are in one dataclass.

## Run it
```bash
pip install -r requirements.txt
python -m src.run_experiment     # writes tables and a figure to results/
python -m pytest tests           # 5 tests
```
Solver: SciPy `milp` (HiGHS). A run takes a few seconds.

## What I found (synthetic data, default parameters)
| Plan | Profit (EUR/yr) | GHG (t CO2e/yr) | Mains water (m3/yr) |
|---|---|---|---|
| Maximum profit | 392,687 | 301.9 | 5,030 |
| Minimum GHG | 283,913 | 143.7 | 900 |
| Minimum water | 314,219 | 305.2 | 493 |

- **Circular options matter for emissions.** The lowest reachable GHG is 143.7 t with the digester and
  recirculation allowed, against 263.8 t without them (45.5% lower), because biogas replaces gas heat.
- **They do not pay for themselves at today's assumed prices.** The profit-maximising plan builds
  neither. The digester only appears when an emissions cap forces it, or when the gas price is about
  three times the base value (`results/sensitivity_gas_price.csv`). Recirculation is built once a
  water cap is tight (below roughly 4,900 m3).
- **The front has a gap.** The digester is all-or-nothing, so the trade-off curve jumps between about
  184 and 282 t CO2e. A finer grid would not fill it.

![front](results/pareto_front.png)

## Limits (please read)
- All data are invented and rounded to plausible orders of magnitude. None come from a real greenhouse.
  Treat the numbers as illustrations of the method, not as findings about greenhouses.
- Monthly time steps, one greenhouse, deterministic prices and weather. No uncertainty, no crop growth
  dynamics, no logistics or supply chain, no storage of heat or biogas.
- The epsilon-constraint grid is coarse (9 x 6 caps), so the front is approximate.
- The digester size and the recirculation share are fixed inputs, not decisions.
- Emission factors are single constant values and ignore the electricity mix over time.

## What I would do next
Add a scenario-based stochastic version (prices and weather uncertain), make digester size a decision,
and replace the synthetic inputs with measured greenhouse data. I have used the scenario approach before
in my biogas routing demo: `github.com/derejegeleta/biogas-stochastic-routing`.

## Files
- `src/model.py` model and solver wrapper
- `src/pareto.py` anchor points, epsilon-constraint grid, non-dominated filter
- `src/run_experiment.py` experiments, tables, figure
- `tests/test_model.py` balance, monotonicity, infeasibility and service-level checks
- `results/` generated tables and figure

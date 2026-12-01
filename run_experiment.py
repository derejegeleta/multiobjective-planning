"""Run the experiments and write tables and a figure to results/.

Usage:  python -m src.run_experiment
"""
import os
from dataclasses import replace
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .model import Params, build, solve
from .pareto import pareto_grid, nondominated

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def front(params):
    df, anch = pareto_grid(build(params))
    return nondominated(df), anch


def main():
    base = Params()
    f_circ, (bp, mg, mw) = front(base)
    f_lin, (bp0, mg0, mw0) = front(replace(base, allow_digester=False, allow_recirc=False))
    f_circ.to_csv(os.path.join(OUT, "pareto_circular.csv"), index=False)
    f_lin.to_csv(os.path.join(OUT, "pareto_linear.csv"), index=False)

    print("== Anchor solutions (circular options allowed) ==")
    for name, s in [("max profit", bp), ("min GHG", mg), ("min water", mw)]:
        print(f"{name:11s} profit={s['profit']:>10,.0f}  GHG={s['ghg']:>9,.0f} kg  "
              f"water={s['water']:>7,.0f} m3  digester={s['digester']} recirc={s['recirc']}")
    print("\n== Same anchors, no circular options ==")
    for name, s in [("max profit", bp0), ("min GHG", mg0), ("min water", mw0)]:
        print(f"{name:11s} profit={s['profit']:>10,.0f}  GHG={s['ghg']:>9,.0f} kg  "
              f"water={s['water']:>7,.0f} m3")
    print(f"\nLowest reachable GHG: {mg['ghg']:,.0f} kg with circular options "
          f"vs {mg0['ghg']:,.0f} kg without ({100*(1-mg['ghg']/mg0['ghg']):.1f}% lower).")

    rows = []
    for mult in [0.5, 1.0, 1.5, 2.0, 3.0]:
        p = replace(base, gas_eur_kwh=base.gas_eur_kwh * mult)
        s = solve(build(p), "profit")
        rows.append(dict(gas_price_multiplier=mult, gas_eur_kwh=p.gas_eur_kwh, profit=s["profit"],
                         ghg=s["ghg"], digester=s["digester"], recirc=s["recirc"],
                         biogas_heat_share=s["biogas_heat_share"]))
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(OUT, "sensitivity_gas_price.csv"), index=False)
    print("\n== Profit-maximising plan vs gas price ==")
    print(sens.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sc = ax.scatter(f_circ["ghg"] / 1000, f_circ["profit"] / 1000, c=f_circ["water"],
                    cmap="viridis", s=45, label="circular options allowed")
    ax.scatter(f_lin["ghg"] / 1000, f_lin["profit"] / 1000, c="k", marker="x", s=30,
               label="no circular options")
    ax.set_xlabel("Greenhouse gas emissions (t CO2e per year)")
    ax.set_ylabel("Profit (thousand EUR per year)")
    ax.set_title("Synthetic greenhouse: profit vs emissions (colour = mains water)")
    plt.colorbar(sc, ax=ax, label="mains water (m3/yr)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pareto_front.png"), dpi=150)
    print("\nWrote tables and pareto_front.png to results/")


if __name__ == "__main__":
    main()

"""Epsilon-constraint exploration of the profit / GHG / water trade-off."""
import numpy as np
import pandas as pd
from .model import solve


def anchors(model):
    return solve(model, "profit"), solve(model, "ghg"), solve(model, "water")


def pareto_grid(model, n_ghg=9, n_water=6):
    """Maximise profit under a grid of GHG and water caps."""
    bp, mg, mw = anchors(model)
    rows = []
    for gc in np.linspace(bp["ghg"], mg["ghg"], n_ghg):
        for wc in np.linspace(bp["water"], mw["water"], n_water):
            sol = solve(model, "profit", ghg_cap=gc * (1 + 1e-9) + 1e-6,
                        water_cap=wc * (1 + 1e-9) + 1e-6)
            if sol is not None:
                rows.append({k: sol[k] for k in ["profit", "ghg", "water", "digester", "recirc",
                                                 "biogas_heat_share", "water_saved_share", "rain_share"]})
    df = pd.DataFrame(rows)
    for col in ["profit", "ghg", "water"]:
        df[col] = df[col].round(0)
    for col in ["biogas_heat_share", "water_saved_share", "rain_share"]:
        df[col] = df[col].round(3).abs()
    df = df.drop_duplicates(subset=["profit", "ghg", "water"]).reset_index(drop=True)
    return df, (bp, mg, mw)


def nondominated(df):
    """Keep points that no other point beats on profit, GHG and water at once."""
    vals = df[["profit", "ghg", "water"]].to_numpy()
    keep = []
    for i, (p, g, w) in enumerate(vals):
        dom = any((p2 >= p - 1e-6 and g2 <= g + 1e-6 and w2 <= w + 1e-6)
                  and (p2 > p + 1e-6 or g2 < g - 1e-6 or w2 < w - 1e-6)
                  for j, (p2, g2, w2) in enumerate(vals) if j != i)
        keep.append(not dom)
    return df[keep].sort_values("ghg").reset_index(drop=True)

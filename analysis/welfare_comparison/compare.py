"""Welfare comparison: social planner vs. naive arbitrageurs on the same feeder.

Holds everything from the final spring run of main.py fixed (network
feeder13bus.csv, CAISO prices for 2025-04-10, seeded demand, battery
parameters, battery allowed at the root node, 2-26 MWh budgets) and solves
three cases:

  baseline   least-cost OPF with no batteries (Stage 1)
  planner    batteries sited and dispatched to minimize total generation cost
  arbitrage  batteries sited and dispatched by naive price-takers (Stage 2),
             then generators re-dispatched at least cost with the battery
             schedule held fixed

Stage 2 maximizes arbitrage profit only, so its generator dispatch is not
pinned down; re-dispatching at least cost gives the system cost that battery
schedule actually implies. Demand is fixed, so the welfare gain from storage
is the generation cost saved relative to the baseline.

Writes results/welfare_results.csv and results/allocation_by_node.csv.
Run from the repository root:  uv run python analysis/welfare_comparison/compare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.vpp_controller.demand_data import create_all_nodes_demand  # noqa: E402
from src.vpp_controller.optimization_maximization import formulate_battery_opf_problem  # noqa: E402
from src.vpp_controller.paths import DATA_NETWORKS_DIR, DATA_PRICES_DIR  # noqa: E402
from src.vpp_controller.runner import (  # noqa: E402
    build_model_inputs_maximization,
    run_battery_arbitrage_problem,
    run_lmp_problem,
)

OUT = Path(__file__).resolve().parent / "results"
CAPACITIES = [float(k) for k in range(2, 28, 2)]
COST_KW = dict(clip_cost_positive=False, shift_cost_by_node=False)  # as in main.py

topology_df = pd.read_csv(DATA_NETWORKS_DIR / "feeder13bus.csv")
price_df = pd.read_csv(DATA_PRICES_DIR / "pricedf_0096WD_7_N001_spring_2025_04_10.csv")
price_df = price_df.sort_values(by="OPR_HR").reset_index(drop=True)
demand_df = create_all_nodes_demand(topology_df, "spring", factor=0.7, noise=0.3, shift_by_node=False)
demand_df = demand_df.rename(columns={"P_demand": "l_P", "Q_demand": "l_Q"})
demand_df["hour"] = pd.to_datetime(demand_df["timestamp"]).dt.hour
demand_df = demand_df[["node", "hour", "l_P", "l_Q"]]
n_nodes = len(topology_df)


def relaxation_loss_value(vals: dict, inputs: dict, c: np.ndarray) -> float:
    """$ value (at the root cost) of line losses beyond the exact branch-flow value.

    Zero when the SOCP relaxation L >= (P^2 + Q^2)/V is tight on every line and hour.
    """
    V = vals["V_{i,t}"]
    exact = np.zeros_like(vals["L_{ij,t}"])
    for e, (i, _) in enumerate(inputs["E"]):
        exact[e] = (vals["P_{ij,t}"][e] ** 2 + vals["Q_{ij,t}"][e] ** 2) / V[i]
    excess_mw = np.asarray(inputs["r"])[:, None] * (vals["L_{ij,t}"] - exact)
    return float(np.sum(excess_mw * c[0][None, :]))


def solve_min_cost_with_batteries(capacity: float, fixed_schedule: dict | None = None):
    """Battery OPF on the same network, minimizing generation cost.

    With fixed_schedule=None this is the social planner. With a schedule from
    Stage 2 it re-dispatches generators around the arbitrageurs' batteries.
    """
    inputs = build_model_inputs_maximization(
        topology_df=topology_df,
        demand_df=demand_df,
        price_series_root_node=price_df["$/MW"],
        lmp=np.zeros((n_nodes, 24)),  # unused: the objective is replaced below
        total_battery_capacity=capacity,
        allow_battery_at_root=True,
        **COST_KW,
    )
    f = formulate_battery_opf_problem(**inputs)
    v = f.variables
    constraints = list(f.problem.constraints)
    if fixed_schedule is not None:
        constraints += [
            v["P^{ch}_{j,t}"] == fixed_schedule["P_ch"],
            v["P^{dis}_{j,t}"] == fixed_schedule["P_dis"],
            v["e^{batt}_{j,max}"] == fixed_schedule["e_max"],
        ]
    c = inputs["c"]
    prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(c, v["p_{i,t}"]))), constraints)
    prob.solve(solver="CLARABEL")
    if prob.status != "optimal":
        prob.solve(solver="CLARABEL", max_iter=2000, tol_gap_abs=1e-7, tol_gap_rel=1e-7,
                   tol_feas=1e-7, static_regularization_constant=1e-7)
    vals = {k: np.asarray(x.value) for k, x in v.items()}
    return prob.status, float(prob.value), vals, relaxation_loss_value(vals, inputs, c)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    lmp0, base = run_lmp_problem(topology_df=topology_df, demand_df=demand_df,
                                 price_df_root_node=price_df, **COST_KW)
    c = base.variables["c_{i,t}"]
    base_cost = float(np.sum(c * base.variables["p_{i,t}"]))
    print(f"baseline: {base.status}, generation cost ${base_cost:,.2f}")

    rows, alloc = [], []
    for cap in CAPACITIES:
        arb = run_battery_arbitrage_problem(
            topology_df=topology_df, demand_df=demand_df, price_df_root_node=price_df,
            lmp=lmp0, total_battery_capacity=cap, allow_battery_at_root=True, **COST_KW,
        )
        av = arb.variables
        schedule = {"P_ch": av["P^{ch}_{j,t}"], "P_dis": av["P^{dis}_{j,t}"], "e_max": av["e^{batt}_{j,max}"]}
        st_a, cost_a, _, relax_a = solve_min_cost_with_batteries(cap, schedule)
        st_p, cost_p, vp, relax_p = solve_min_cost_with_batteries(cap)

        rows.append({
            "capacity_mwh": cap,
            "savings_planner": base_cost - cost_p,
            "savings_arbitrage": base_cost - cost_a,
            "arbitrage_share_of_planner": (base_cost - cost_a) / (base_cost - cost_p),
            "expected_profit_arbitrage": float(arb.objective_value),
            "cost_baseline": base_cost,
            "cost_planner": cost_p,
            "cost_arbitrage": cost_a,
            "relaxation_loss_value_planner": relax_p,
            "relaxation_loss_value_arbitrage": relax_a,
            "status_stage2": arb.status,
            "status_arbitrage_redispatch": st_a,
            "status_planner": st_p,
        })
        for node in range(n_nodes):
            alloc.append({"capacity_mwh": cap, "node": node,
                          "planner_mwh": float(vp["e^{batt}_{j,max}"][node]),
                          "arbitrage_mwh": float(av["e^{batt}_{j,max}"][node])})
        r = rows[-1]
        print(f"{cap:4.0f} MWh  planner ${r['savings_planner']:7.1f}  arbitrage ${r['savings_arbitrage']:7.1f}  "
              f"share {r['arbitrage_share_of_planner']:.0%}  expected profit ${r['expected_profit_arbitrage']:7.1f}")

    pd.DataFrame(rows).to_csv(OUT / "welfare_results.csv", index=False)
    pd.DataFrame(alloc).to_csv(OUT / "allocation_by_node.csv", index=False)


if __name__ == "__main__":
    main()

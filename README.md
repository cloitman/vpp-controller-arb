# Battery Siting and Arbitrage on a Distribution Feeder

Batteries on a distribution grid can soak up cheap midday solar and release it during the evening peak. Where they sit on the feeder matters, and so does who decides. A social planner places storage to lower the cost of serving everyone. A private operator places storage to earn the most from price differences. These two goals can lead to different places on the grid. This repository models the second case: profit-maximizing battery operators who take market prices as given, naïve to their own price-making power. It compares where they put storage with where a social planner would.

This repo is a fork of a UC Berkeley team project for CEE 295 (Data Science for Energy), which built the social-planner model. The fork adds the arbitrage model for ENERES 254 (Electric Power Systems). Both projects are described, with all figures, on the [project page](https://cloitman.github.io/projects/vpp.html).

## The two formulations

Both models run on a 13-node radial distribution feeder over one 24-hour day. They use hourly CAISO day-ahead prices and PG&E-area demand. The power flow is the DistFlow branch-flow model with line losses, relaxed to a convex second-order cone program (SOCP). Line thermal limits and voltage bounds are enforced at every node and hour. Everything is written in Python with CVXPY.

**1. Social planner** (parent repo, [ThibaudCambronne/vpp-controller](https://github.com/ThibaudCambronne/vpp-controller)).
The planner allocates a fixed battery budget across the nodes. It minimizes generation cost plus a penalty on curtailed demand, which stands in for price-elastic load. It chooses battery size, location and hourly dispatch together.

**2. Price-taking arbitrageurs** (this repo). The model has two stages.

- *Stage 1* solves the power flow with no batteries and minimizes generation cost. The dual variables on the power balance constraints give the locational marginal price (LMP) at each node and hour.
- *Stage 2* holds those LMPs fixed and chooses battery locations and dispatch to maximize arbitrage profit. It keeps the same network constraints and adds the battery model:
  - charge and discharge efficiency (95% each)
  - state-of-charge dynamics
  - an inverter apparent-power limit
  - a 2-hour energy-to-power ratio
  - a daily cycle that returns each battery to its starting charge
  - a total energy budget shared across nodes

Operators treat prices as fixed, so they do not account for how their combined charging and discharging would move those prices. The sweep covers budgets from 2 to 26 MWh on a spring day (April 10, 2025), when midday prices go negative.

The core model is in [`src/vpp_controller/optimization_maximization.py`](src/vpp_controller/optimization_maximization.py) (Stage 2) and [`optimization_minimization.py`](src/vpp_controller/optimization_minimization.py) (Stage 1).

## Key findings

These findings are from the [project page](https://cloitman.github.io/projects/vpp.html).

- **The two decision-makers site storage differently.** The social planner puts storage at node 1. That node sits just downstream of the generation source, and every downstream load is served through it. The arbitrageurs spread capacity across nodes 2, 3, 9 and 12, near the cheaper generators. Node 1 gets under 10%.
- **Dispatch follows the duck curve.** Batteries charge in the midday price trough and discharge into the evening peak. The timing is consistent across nodes and budgets.
- **Profit flattens as the feeder's limits bind.** Marginal profit falls from about $58/MWh to about $10/MWh. Total profit flattens above about 22 MWh, as line thermal limits, voltage bounds and generation capacity begin to bind.
- **These profits are an upper bound.** Stage 2 holds Stage 1 prices fixed. It does not capture the price compression that a fleet this size would cause in practice.
- **Congestion drives value.** In radial networks like this one, the highest-value site is the node just downstream of the most congested line. Finding it in a real network requires a congestion map and a shadow-price analysis.

The two studies use different generator setups. The planner model has one generator at node 0. The arbitrage network adds generators at nodes 3 and 9. The siting contrast above is therefore qualitative. The next section runs a controlled comparison on identical inputs.

## Controlled comparison: planner vs. arbitrageurs on the same feeder

[`analysis/welfare_comparison/`](analysis/welfare_comparison/) holds the arbitrage network fixed (`feeder13bus.csv`, generators at nodes 0, 3 and 9), along with the spring prices, seeded demand, battery parameters and 2–26 MWh budgets from `main.py`. It compares three cases:

- **No batteries:** the least-cost OPF (Stage 1).
- **Social planner:** batteries sited and dispatched to minimize total generation cost.
- **Naive arbitrageurs:** the Stage 2 siting and dispatch, with generators then re-dispatched at least cost around that battery schedule. Stage 2 maximizes profit only, so its own generator dispatch is not pinned down.

Demand is fixed, so the welfare gain from storage is the generation cost saved relative to no batteries.

![Generation cost saved: planner vs. arbitrageurs](analysis/welfare_comparison/figures/welfare_vs_capacity.png)

| Budget (MWh) | Planner savings ($/day) | Arbitrage savings ($/day) | Arbitrage share | Arbitrageurs' expected profit ($) |
|---:|---:|---:|---:|---:|
| 2 | 115.5 | 89.6 | 78% | 117.8 |
| 8 | 423.7 | 316.6 | 75% | 463.2 |
| 12 | 610.9 | 505.7 | 83% | 659.8 |
| 20 | 886.7 | 772.5 | 87% | 987.8 |
| 26 | 940.2 | 854.6 | 91% | 1,084.6 |

- **The planner saves more at every budget.** Naive arbitrage captures 75–91% of the planner's savings and leaves $26–127 per day unrealized.
- **Arbitrageurs overestimate their value.** Their expected profit, priced at the Stage 1 LMPs, exceeds both the savings they deliver and the planner's savings. In several peak hours they discharge more than the whole feeder consumes. The substation cannot export in this model, so that surplus is wasted.
- **Siting differs.** From 4 MWh up, the planner's largest block is at the substation (node 0). The arbitrageurs place nothing there until 22 MWh and concentrate at nodes 2, 3 and 9.

![Capacity by node: planner vs. arbitrageurs](analysis/welfare_comparison/figures/allocation_planner_vs_arbitrage.png)

**Caveats.** The results cover one spring day on one feeder. The SOCP relaxation is not exact in negative-price hours: the solver books about 0.2 MW of fictitious line losses per hour in every case. The arbitrage case also uses them to absorb discharge the feeder cannot use. `results/welfare_results.csv` reports their dollar value for each case. Unlike the CEE 295 planner, this planner cannot curtail demand.

Run from the repository root:

```bash
uv run python analysis/welfare_comparison/compare.py   # writes results/*.csv (a few minutes)
uv run python analysis/welfare_comparison/plot.py      # writes figures/*.png
```

## Figures

All three figures are from the final spring run with no battery allowed at the root node (`figures/spring_neg_costs_no_root_battery/`).

![Battery capacity allocation by node](figures/spring_neg_costs_no_root_battery/capacity_allocation_by_node.png)
*Battery capacity allocation by node across all budget scenarios (2–26 MWh). Capacity spreads across nodes 2, 3, 9 and 12, near the cheaper generators; node 1 receives under 10%.*

![Dispatch and LMP at node 2](figures/spring_neg_costs_no_root_battery/node_2_dispatch_and_lmp.png)
*Battery dispatch (charge/discharge) overlaid with the LMP price signal at node 2. Batteries charge during the midday price trough and discharge into the evening peak.*

![Arbitrage profit vs. capacity budget](figures/spring_neg_costs_no_root_battery/objective_vs_capacity.png)
*Total arbitrage profit (line) and marginal profit per added MWh (bars) by capacity budget. Marginal profit falls from about $58/MWh to about $10/MWh, so profit flattens above about 22 MWh.*

## Repository layout

```text
main.py                     Runs Stage 1 once, then Stage 2 for each battery budget
modify_network.py           Scales and perturbs line parameters in a network CSV
src/vpp_controller/
    optimization_minimization.py   Stage 1: no-battery DistFlow OPF (LMPs from duals)
    optimization_maximization.py   Stage 2: battery siting and arbitrage on the same OPF
    runner.py                      Builds model inputs, solves, extracts LMPs
    demand_data.py                 Builds hourly nodal demand from CAISO data
    results_format.py              Saves and loads results as JSON
    paths.py                       Shared data and output paths
code/
    Result Visualization/result_functions.py   Makes the figures from saved results
    gridCreation/create_grid.py                Converts pandapower test cases to the CSV format
data/
    networks/feeder13bus.csv      13-node feeder: loads, generators, line r, x and current limits
    clean_price_data/           CAISO day-ahead prices, one day per season (2025)
    demand/CISO-demand.csv      CAISO hourly demand (PG&E subregion used)
figures/
    spring_neg_costs_no_root_battery/   Final spring run, no battery at the root node
    spring_neg_costs_root_battery/      Final spring run, battery allowed at the root node
analysis/welfare_comparison/ Planner vs. arbitrageur comparison on the same feeder (scripts, results, figures)
tests/                      Unit test from the parent project (targets its social-planner module)
```

## How to run

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer.

```bash
uv sync                                                   # install dependencies
uv run python main.py                                     # solve Stage 1 and Stage 2; writes JSON to outputs/
uv run python "code/Result Visualization/result_functions.py"   # make figures in figures/<run name>/
```

The full sweep (one Stage 1 solve and 13 Stage 2 solves) takes about a minute on a laptop.

As committed, `main.py` allows a battery at the root node and saves its run as `spring_neg_costs_root_battery`. To reproduce the figures above, set `allow_battery_at_root=False` in `main.py`. Then change the run name to `spring_neg_costs_no_root_battery` in both `main.py` (`opVersion`) and `result_functions.py` (`date_string`).

## Team and credits

The CEE 295 project was a UC Berkeley team effort by
[Thibaud Cambronne](https://github.com/ThibaudCambronne),
[Charlie Loitman](https://github.com/cloitman),
[CourtF](https://github.com/CourtF),
[HabibDjaroueh](https://github.com/HabibDjaroueh) and
[annasophiaschmid](https://github.com/annasophiaschmid).
The parent repository is [ThibaudCambronne/vpp-controller](https://github.com/ThibaudCambronne/vpp-controller).

**My role (Charlie Loitman).** On the team project, I co-developed the model formulation and built the test feeder and network data. I rewrote the optimization model from a simpler LinDistFlow formulation, ran the seasonal sweeps and produced the figures. In this fork, I built the two-stage arbitrage model, ran the capacity sweeps and made the figures shown here.

More detail: [cloitman.github.io/projects/vpp.html](https://cloitman.github.io/projects/vpp.html)

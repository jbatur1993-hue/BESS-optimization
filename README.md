# Battery Energy Storage System Optimization

A small independent Python project demonstrating mixed-integer linear programming (MILP) for day-ahead electricity arbitrage. It uses Pyomo and HiGHS, with a historical case study for the Slovenian bidding zone.

## Model

For each interval $t$, charging and discharging powers $P_t^c,P_t^d$ are grid-side quantities in MW, stored energy $E_t$ is in MWh, and $u_t$ is binary. The objective maximizes gross arbitrage profit:

$$\max \sum_t \lambda_t(P_t^d-P_t^c)\Delta t$$

subject to

$$E_{t+1}=E_t+\eta_c P_t^c\Delta t-P_t^d\Delta t/\eta_d$$

$$E_{\min}\le E_t\le E_{\max}$$

$$0\le P_t^c\le u_t P_{\max}^c,\qquad 0\le P_t^d\le (1-u_t)P_{\max}^d$$

Initial and terminal energy are fixed. The binary variable prevents simultaneous charging and discharging within an interval; idle operation is allowed in either mode.

## Case study

1–20 November 2026 (Slovenian local time), 1,920 consecutive 15-minute intervals. Assumed battery: 10 MWh nominal capacity, 5 MW charge/discharge limits, 95% efficiency in each direction, SOC range 10–90%, initial and final SOC 50%.

| Metric | Result |
|---|---:|
| Gross arbitrage profit | EUR 20,929.36 |
| Average daily gross profit | EUR 1,046.47 |
| Purchased energy | 323.542 MWh |
| Sold energy | 291.997 MWh |
| Energy losses | 31.545 MWh |
| Equivalent full cycles (nominal capacity basis) | 30.737 |
| Solver reported gap | 0% |
| Solver runtime on original machine | 0.94 s |

![Optimization results](results/optimization.png)

## Validation

Analytical benchmarks: ideal four-hour battery (EUR 600), same case with 95% efficiencies (EUR 522), and a single negative-price interval with equal initial/final SOC (MILP EUR 0; LP relaxation EUR 95). These objective values were confirmed in the original runs. The exported Slovenian schedule was independently checked for timestamp continuity, input-price agreement, SOC and power limits, energy balance, mutually exclusive operation and interval cash flows.

## Run locally

Python 3.10 was used for the original runs. Install dependencies in a virtual environment if possible:

```sh
python -m pip install -r requirements.txt
python bess_lp.py
python bess_milp.py
```

Accept the default battery parameters and CSV path by pressing Enter to reproduce the Slovenian case. The script writes `results/schedule.csv` and `results/optimization.png`, overwriting previous outputs. Run `python prepare_data.py` to refresh the input from the API; the bundled CSV permits offline optimization. The downloader validates the expected timestamps, finite prices and reported license. Historical API values may be revised.

## Limitations

This is a deterministic perfect-foresight benchmark, not a forecast or realized trading profit. It assumes constant efficiencies, a price-taking battery, and one operating mode per interval. It excludes degradation, network charges, market fees, capital costs, self-discharge and other operating costs. Equivalent full cycles use internal energy throughput divided by twice nominal capacity. Runtime and alternative optimal schedules can vary.

## Data attribution

Slovenian day-ahead prices: Bundesnetzagentur | SMARD.de, accessed through the [Fraunhofer ISE Energy-Charts API](https://api.energy-charts.info/). The API license statement supplied with this dataset identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Data were converted from JSON to CSV, timestamps converted to UTC, and rows sorted; prices were not intentionally altered. The schedule and figure are derived from these data. See `data/source_license.txt` for the request URL and license statement. The data license is separate from any license for the project code.

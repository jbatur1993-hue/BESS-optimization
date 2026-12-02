import pyomo.environ as pyo
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path


# ==========================================
# 1. USER INPUT
# ==========================================

def read_float(prompt, default):

    while True:


        raw = input(f"{prompt} [{default}]: ")


        if raw.strip() == "":
            return float(default)

        try:
            value = float(raw.replace(",", "."))


            if np.isfinite(value):


                return value

        except ValueError:
            pass

        print("Please enter a valid number.", flush=True)


def read_parameters():

    print("\n--- BATTERY PARAMETERS ---\n")

    params = {}

    params["E_nom"] = read_float(
        "Nominal capacity [MWh]", 10
    )

    params["P_charge_max"] = read_float(
        "Maximum charging power [MW]", 5
    )

    params["P_discharge_max"] = read_float(
        "Maximum discharging power [MW]", 5
    )

    params["eta_charge"] = read_float(
        "Charging efficiency [%]", 95
    ) / 100

    params["eta_discharge"] = read_float(
        "Discharging efficiency [%]", 95
    ) / 100

    params["SOC_min"] = read_float(
        "Minimum SOC [%]", 10
    ) / 100

    params["SOC_max"] = read_float(
        "Maximum SOC [%]", 90
    ) / 100

    params["SOC_initial"] = read_float(
        "Initial SOC [%]", 50
    ) / 100

    params["SOC_final"] = read_float(
        "Final SOC [%]", 50
    ) / 100

    params["dt"] = read_float(
        "Time step [min]", 15
    ) / 60

    return params


# ==========================================
# 2. VALIDATE INPUT PARAMETERS
# ==========================================

def validate_parameters(p):

    if p["E_nom"] <= 0:
        raise ValueError("Capacity must be positive.")

    if p["P_charge_max"] <= 0:
        raise ValueError("Charging power must be positive.")

    if p["P_discharge_max"] <= 0:
        raise ValueError("Discharging power must be positive.")

    if not 0 < p["eta_charge"] <= 1:
        raise ValueError("Invalid charging efficiency.")

    if not 0 < p["eta_discharge"] <= 1:
        raise ValueError("Invalid discharging efficiency.")

    if not 0 <= p["SOC_min"] < p["SOC_max"] <= 1:
        raise ValueError("Invalid SOC limits.")

    for key in ["SOC_initial", "SOC_final"]:

        if not p["SOC_min"] <= p[key] <= p["SOC_max"]:
            raise ValueError(f"{key} outside SOC limits.")

    if p["dt"] <= 0:
        raise ValueError("Time step must be positive.")


# ==========================================
# 3. LOAD ELECTRICITY PRICES
# ==========================================

def load_prices(file_path, dt):

    df = pd.read_csv(file_path)

    required = {"timestamp", "price"}

    if not required.issubset(df.columns):
        raise ValueError("CSV must contain timestamp and price.")

    if df.empty:
        raise ValueError("Price file is empty.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise"
    )

    df["price"] = pd.to_numeric(
        df["price"],
        errors="raise"
    )

    if not np.isfinite(df["price"]).all():
        raise ValueError("Invalid electricity prices.")

    if df["timestamp"].isna().any():
        raise ValueError("Missing timestamps.")

    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    time_differences = (
        df["timestamp"].diff().dropna()
    )

    expected_step = pd.Timedelta(hours=dt)

    if not (time_differences == expected_step).all():

        raise ValueError(
            "Missing intervals or incorrect time step."
        )

    return df


# ==========================================
# 4. CREATE MILP MODEL
# ==========================================

def build_model(df, p):

    N = len(df)
    dt = p["dt"]

    m = pyo.ConcreteModel()

    # Index sets
    m.T = pyo.RangeSet(0, N - 1)
    m.S = pyo.RangeSet(0, N)

    # Model parameters
    m.price = pyo.Param(
        m.T,
        initialize=df["price"].to_dict(),
        within=pyo.Reals
    )

    # Continuous decision variables

    m.P_charge = pyo.Var(
        m.T,
        domain=pyo.NonNegativeReals,
        bounds=(0, p["P_charge_max"])
    )

    m.P_discharge = pyo.Var(
        m.T,
        domain=pyo.NonNegativeReals,
        bounds=(0, p["P_discharge_max"])
    )

    m.E = pyo.Var(
        m.S,
        domain=pyo.NonNegativeReals,
        bounds=(
            p["SOC_min"] * p["E_nom"],
            p["SOC_max"] * p["E_nom"]
        )
    )

    # Binary decision variable

    m.u = pyo.Var(
        m.T,
        domain=pyo.Binary
    )

    # Initial and final conditions

    m.E[0].fix(
        p["SOC_initial"] * p["E_nom"]
    )

    m.E[N].fix(
        p["SOC_final"] * p["E_nom"]
    )

    # Energy balance

    def energy_balance_rule(m, t):

        return (
            m.E[t + 1]
            ==
            m.E[t]
            + p["eta_charge"] * m.P_charge[t] * dt
            - m.P_discharge[t] * dt
              / p["eta_discharge"]
        )

    m.energy_balance = pyo.Constraint(
        m.T,
        rule=energy_balance_rule
    )

    # Charging mode

    def charge_limit_rule(m, t):

        return (
            m.P_charge[t]
            <=
            p["P_charge_max"] * m.u[t]
        )

    m.charge_limit = pyo.Constraint(
        m.T,
        rule=charge_limit_rule
    )

    # Discharging mode

    def discharge_limit_rule(m, t):

        return (
            m.P_discharge[t]
            <=
            p["P_discharge_max"] * (1 - m.u[t])
        )

    m.discharge_limit = pyo.Constraint(
        m.T,
        rule=discharge_limit_rule
    )

    # Objective function

    m.profit = pyo.Objective(
        expr=sum(
            m.price[t]
            * (m.P_discharge[t] - m.P_charge[t])
            * dt
            for t in m.T
        ),
        sense=pyo.maximize
    )

    return m


# ==========================================
# 5. SOLVE MODEL
# ==========================================

def solve_model(model):

    solver = pyo.SolverFactory("appsi_highs")

    solver.options["mip_rel_gap"] = 1e-6

    results = solver.solve(
        model,
        tee=True,
        load_solutions=False
    )

    print("\nSolver status:", results.solver.status)

    print(
        "Termination:",
        results.solver.termination_condition
    )

    if not pyo.check_optimal_termination(results):
        raise RuntimeError("Optimal solution not found.")

    model.solutions.load_from(results)

    return results


# ==========================================
# 6. EXTRACT RESULTS
# ==========================================

def extract_results(m, df, p):

    results = df.copy()

    dt = p["dt"]

    results["P_charge_MW"] = [
        pyo.value(m.P_charge[t])
        for t in m.T
    ]

    results["P_discharge_MW"] = [
        pyo.value(m.P_discharge[t])
        for t in m.T
    ]

    results["E_start_MWh"] = [
        pyo.value(m.E[t])
        for t in m.T
    ]

    results["E_end_MWh"] = [
        pyo.value(m.E[t + 1])
        for t in m.T
    ]

    results["SOC_percent"] = (
        100 * results["E_end_MWh"] / p["E_nom"]
    )

    results["binary_mode"] = [
        round(pyo.value(m.u[t]))
        if m.u[t].value is not None
        else None
        for t in m.T
    ]

    results["E_purchased_MWh"] = (
        results["P_charge_MW"] * dt
    )

    results["E_sold_MWh"] = (
        results["P_discharge_MW"] * dt
    )

    results["cost_EUR"] = (
        results["price"]
        * results["E_purchased_MWh"]
    )

    results["revenue_EUR"] = (
        results["price"]
        * results["E_sold_MWh"]
    )

    results["profit_EUR"] = (
        results["revenue_EUR"]
        - results["cost_EUR"]
    )

    results["cumulative_profit_EUR"] = (
        results["profit_EUR"].cumsum()
    )

    return results


# ==========================================
# 7. FINANCIAL AND ENERGY INDICATORS
# ==========================================

def print_summary(results, p):

    purchased = results["E_purchased_MWh"].sum()
    sold = results["E_sold_MWh"].sum()

    cost = results["cost_EUR"].sum()
    revenue = results["revenue_EUR"].sum()
    profit = results["profit_EUR"].sum()

    stored = purchased * p["eta_charge"]
    removed = sold / p["eta_discharge"]

    losses = (
        purchased - stored
        + removed - sold
    )

    equivalent_cycles = (
        (stored + removed)
        / (2 * p["E_nom"])
    )

    duration_days = len(results) * p["dt"] / 24

    print("\n--- OPTIMIZATION SUMMARY ---\n")

    print(f"Number of intervals: {len(results)}")
    print(f"Duration: {duration_days:.2f} days")

    print(f"Purchased energy: {purchased:.3f} MWh")
    print(f"Sold energy: {sold:.3f} MWh")
    print(f"Energy losses: {losses:.3f} MWh")

    print(f"Purchase cost: {cost:.2f} EUR")
    print(f"Sales revenue: {revenue:.2f} EUR")
    print(f"Gross profit: {profit:.2f} EUR")

    print(
        f"Equivalent full cycles: "
        f"{equivalent_cycles:.3f}"
    )

    print(
        f"Profit per 24 h: "
        f"{profit / duration_days:.2f} EUR"
    )


# ==========================================
# 8. PLOT RESULTS
# ==========================================

def plot_results(results, p, output_dir):

    time = np.arange(len(results) + 1) * p["dt"]

    prices = results["price"].to_numpy()

    net_power = (
        results["P_discharge_MW"]
        - results["P_charge_MW"]
    ).to_numpy()

    soc = np.r_[
        100 * p["SOC_initial"],
        results["SOC_percent"].to_numpy()
    ]

    cumulative_profit = np.r_[
        0,
        results["cumulative_profit_EUR"].to_numpy()
    ]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(14, 11),
        sharex=True
    )

    axes[0].stairs(prices, time, baseline=None)
    axes[0].set_ylabel("Price [EUR/MWh]")

    axes[1].stairs(net_power, time)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Net power [MW]")

    axes[2].plot(time, soc)
    axes[2].axhline(
        100 * p["SOC_min"], linestyle="--"
    )
    axes[2].axhline(
        100 * p["SOC_max"], linestyle="--"
    )
    axes[2].set_ylabel("SOC [%]")
    axes[2].set_ylim(0, 100)

    axes[3].plot(time, cumulative_profit)
    axes[3].set_ylabel("Cumulative profit [EUR]")
    axes[3].set_xlabel("Time [h]")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle("BESS Day-Ahead Optimization")

    fig.tight_layout()

    fig.savefig(
        output_dir / "optimization.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():

    base_dir = Path(__file__).resolve().parent

    output_dir = base_dir / "results"
    output_dir.mkdir(exist_ok=True)

    p = read_parameters()

    validate_parameters(p)

    default_path = base_dir / "data" / "prices_SI_november_01_20_2026.csv"

    file_path = input(
        f"\nPath to price CSV [{default_path}]: "
    )

    if not file_path.strip():
        file_path = default_path

    df = load_prices(file_path, p["dt"])

    model = build_model(df, p)

    solve_model(model)

    results = extract_results(model, df, p)

    results.to_csv(
        output_dir / "schedule.csv",
        index=False
    )

    print_summary(results, p)

    plot_results(results, p, output_dir)


if __name__ == "__main__":

    main()

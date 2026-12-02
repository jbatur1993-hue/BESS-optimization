import pyomo.environ as pyo

# ==========================================
# 1. INPUT PARAMETERS
# ==========================================

prices = [20, 40, 100, 80]

N = len(prices)

dt = 1.0

E_max = 10.0

P_charge_max = 5.0
P_discharge_max = 5.0

eta_charge = 1.0
eta_discharge = 1.0

E_initial = 0.0
E_final = 0.0

# ==========================================
# 2. CREATE MODEL
# ==========================================

model = pyo.ConcreteModel()

# Time intervals
model.T = pyo.RangeSet(0, N - 1)

# Time points
model.S = pyo.RangeSet(0, N)

# ==========================================
# 3. PARAMETERS
# ==========================================

model.price = pyo.Param(
    model.T,
    initialize={t: prices[t] for t in range(N)}
)

# ==========================================
# 4. DECISION VARIABLES
# ==========================================

model.P_charge = pyo.Var(
    model.T,
    domain=pyo.NonNegativeReals,
    bounds=(0, P_charge_max)
)

model.P_discharge = pyo.Var(
    model.T,
    domain=pyo.NonNegativeReals,
    bounds=(0, P_discharge_max)
)

model.E = pyo.Var(
    model.S,
    domain=pyo.NonNegativeReals,
    bounds=(0, E_max)
)

# ==========================================
# 5. INITIAL AND FINAL CONDITIONS
# ==========================================

model.E[0].fix(E_initial)
model.E[N].fix(E_final)

# ==========================================
# 6. ENERGY BALANCE
# ==========================================

def energy_balance_rule(m, t):

    return (
        m.E[t + 1]
        ==
        m.E[t]
        + eta_charge * m.P_charge[t] * dt
        - m.P_discharge[t] * dt / eta_discharge
    )

model.energy_balance = pyo.Constraint(
    model.T,
    rule=energy_balance_rule
)

# ==========================================
# 7. OBJECTIVE FUNCTION
# ==========================================

model.profit = pyo.Objective(
    expr=sum(
        model.price[t]
        * (model.P_discharge[t] - model.P_charge[t])
        * dt
        for t in model.T
    ),
    sense=pyo.maximize
)

# ==========================================
# 8. SOLVE MODEL
# ==========================================

solver = pyo.SolverFactory("appsi_highs")

results = solver.solve(
    model,
    tee=True,
    load_solutions=False
)

# ==========================================
# 9. RESULTS
# ==========================================

print("\nSolver status:", results.solver.status)

print(
    "Termination:",
    results.solver.termination_condition
)

if pyo.check_optimal_termination(results):

    model.solutions.load_from(results)

    print("\nOPTIMAL BATTERY SCHEDULE")

    print(
        f"{'Hour':>5}"
        f"{'Price':>10}"
        f"{'Charge':>10}"
        f"{'Discharge':>12}"
        f"{'Energy':>10}"
        f"{'Profit':>10}"
    )

    for t in model.T:

        price = pyo.value(model.price[t])

        charge = pyo.value(model.P_charge[t])

        discharge = pyo.value(model.P_discharge[t])

        energy = pyo.value(model.E[t + 1])

        profit = price * (discharge - charge) * dt

        print(
            f"{t:5d}"
            f"{price:10.2f}"
            f"{charge:10.2f}"
            f"{discharge:12.2f}"
            f"{energy:10.2f}"
            f"{profit:10.2f}"
        )

    print(
        "\nTotal profit:",
        pyo.value(model.profit),
        "EUR"
    )

else:

    print("No optimal solution found.")

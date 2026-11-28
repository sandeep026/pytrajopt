<p align="center">
  <img src="pytrajopt.png" alt="Alt text" width="1000">
</p>

## PyTrajOpt

**PyTrajOpt** (Python-based Trajectory Optimization) is a modern Python framework for solving complex optimal control problems (OCPs). Powered by CasADi for high-performance symbolic differentiation and Pydantic for strict runtime configuration validation, it supports both single-phase and multiphase formulations via multiple shooting and direct collocation. Beyond solving the problem, PyTrajOpt estimates state costates—helpful for optimality verification and indirect-method insight—and performs rigorous feasibility checks to ensure the reliability of your generated solutions. It also provides built-in utilities that reduce the burden of solving the discrete OCP and eliminate boilerplate code.

## Installation

`pytrajopt` is published on PyPI and can be installed via `pip`:

```shell
pip install pytrajopt

```

### Dependencies

| Package          | Role in `pytrajopt`                                                |
| ---------------- | ------------------------------------------------------------------ |
| **`casadi`**     | Automatic differentiation and NLP solver interface (such as IPOPT) |
| **`numpy`**      | Numerical array handling for plotting and post-processing          |
| **`scipy`**      | Sparsity visualization and numerical ODE integration via Radau     |
| **`matplotlib`** | Solution visualization and plotting (including saving to PDF)      |

### Platform Compatibility

`pytrajopt` has been tested on Windows and is also intended to run on Linux and macOS.

## Tutorial: Modeling an OCP

`pytrajopt` models trajectory optimization problems using a standardized **Bolza Optimal Control Problem (OCP)** convention through `Syms` and `Ocp`. This section explains the mathematical formulation, how constraints are written in double-bounded form, and how to translate a problem—using the brachistochrone problem—into `pytrajopt` code.

---

### 1. Generalized OCP Formulation

A continuous-time OCP in `pytrajopt` is defined over the following variables:

- **Time:** Initial time $t_0$, final time $t_f$, and continuous time $t \in [t_0, t_f]$.
- **States:** Initial state $\boldsymbol{x}_0$, final state $\boldsymbol{x}_f$, and continuous state vector $\boldsymbol{x}(t)$.
- **Controls:** Continuous control input vector $\boldsymbol{u}(t)$.

#### Objective Function (Bolza Form)

Minimize the combined running (Lagrange) and boundary (Mayer) cost:

$$\min J = \int_{t_0}^{t_f} L\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr)\,dt + E(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f)$$

#### Constraints

Problems in literature often use mixed equalities and one-sided inequalities. `pytrajopt` expects constraints in **double-bounded form** using constant numeric bounds (`int` or `float`):

| Constraint Condition | Double-Bounded Form   |
| -------------------- | --------------------- |
| $g \le 0$            | $-\infty \le g \le 0$ |
| $g = 0$              | $0 \le g \le 0$       |
| $g \ge 0$            | $0 \le g \le \infty$  |

The three constraint groups are:

1. **Event constraints** (boundary conditions on $t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f$, such as initial/final states, mixed boundary terms, or time bounds):

$$\boldsymbol{e}_{\text{lb}} \le \boldsymbol{e}(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f) \le \boldsymbol{e}_{\text{ub}}$$

2. **Dynamics constraints** (state evolution over time):

$$\dot{\boldsymbol{x}} = \boldsymbol{f}\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr)$$

You do not write $\dot{\boldsymbol{x}} - \boldsymbol{f} = 0$ as a separate constraint vector; instead, you supply the right-hand-side vector $\boldsymbol{f}$, and the transcription layer enforces $\dot{\boldsymbol{x}} - \boldsymbol{f} = \boldsymbol{0}$. 3. **Path constraints** (conditions enforced across the trajectory domain $t$):

$$\boldsymbol{h}_{\text{lb}} \le \boldsymbol{h}\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr) \le \boldsymbol{h}_{\text{ub}}$$

---

### 2. Key Modeling Rules in `pytrajopt`

Keep three rules in mind when building an `Ocp` instance:

- **Constant bounds:** Lower and upper bounds are passed as lists of numbers (`float` or `int`).
- **CasADi functions:** OCP terms ($L$, $E$, $\boldsymbol{f}$, event expressions, and path expressions) are built symbolically with `Syms` and converted into CasADi `Function` objects.
- **Scaling applies to the NLP:** Scaling factors (`J_s`, `t_s`, `x_s`, `u_s`, `e_s`, `h_s`) condition the transcribed Nonlinear Program (NLP) to improve solver convergence—they do not alter the underlying continuous-time OCP equations.

---

### 3. Worked Example: Minimum-Time Brachistochrone

Find the minimum-time trajectory from rest at the origin to $(y_f, z_f) = (1000, 1)$:

$$\min t_f$$

$$\dot{y} = v \sin\theta, \qquad \dot{z} = v \cos\theta, \qquad \dot{v} = g \cos\theta$$

$$(t_0, y_0, z_0, v_0) = (0, 0, 0, 0), \qquad (y_f, z_f) = (1000, 1)$$

#### Mapping to `pytrajopt` Conventions

| Convention Item    | Definition                              |
| ------------------ | --------------------------------------- |
| **State vector**   | $\boldsymbol{x} = [y, z, v]^{\text{T}}$ |
| **Control vector** | $\boldsymbol{u} = [\theta]$             |
| **Time horizon**   | $t_0 = 0$, $t_f$ is free (unknown)      |

| OCP Component         | Definition                                                                                                                                                                         |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Lagrange cost**     | $L = 0$                                                                                                                                                                            |
| **Mayer cost**        | $E = t_f$                                                                                                                                                                          |
| **Dynamics**          | $\boldsymbol{f} = [v \sin\theta,\, v \cos\theta,\, g \cos\theta]^{\text{T}}$                                                                                                       |
| **Event constraints** | $\boldsymbol{e} = [y_0 - 0,\, z_0 - 0,\, v_0 - 0,\, y_f - 1000,\, z_f - 1]^{\text{T}}$ with $\boldsymbol{e}_{\text{lb}} = \boldsymbol{e}_{\text{ub}} = [0, 0, 0, 0, 0]^{\text{T}}$ |
| **Path constraints**  | None for this problem                                                                                                                                                              |

#### Implementation with `Syms` and `Ocp`

```python
import casadi as cs

from pytrajopt import (
    Integrator,
    LinGuess,
    Ocp,
    Syms,
    Transcription,
    check_feasibility,
    generate_NLP,
    plot_solution,
)


def build_brachistochrone_ocp() -> Ocp:
    ocp_data = {}

    # Number of states and controls
    ocp_data["nx"] = 3
    ocp_data["nu"] = 1

    # Symbolic variables for event (boundary) and path (continuous) expressions
    syms = Syms(nx=ocp_data["nx"], nu=ocp_data["nu"])
    t0, tf, x0, xf = syms.get_event()
    t, x, u = syms.get_path()

    # Named states, boundary values, and control
    y, z, v = x[0], x[1], x[2]
    y0, z0, v0 = x0[0], x0[1], x0[2]
    yf, zf = xf[0], xf[1]
    theta = u

    # Time horizon (tf=None leaves final time free)
    ocp_data["t0"] = 0
    ocp_data["tf"] = None

    # Objective: L=None represents zero running cost; E=tf minimizes final time
    ocp_data["L"] = None
    ocp_data["E"] = syms.get_function("E", tf, "event")

    # Event constraints: initial state and target final (y, z)
    e = cs.vcat([y0 - 0, z0 - 0, v0 - 0, yf - 1000, zf - 1])
    ocp_data["e"] = syms.get_function("e", e, "event")
    ocp_data["e_lb"] = [0, 0, 0, 0, 0]
    ocp_data["e_ub"] = [0, 0, 0, 0, 0]

    # Dynamics right-hand side
    g = 9.8
    f = cs.vcat([v * cs.sin(theta), v * cs.cos(theta), g * cs.cos(theta)])
    ocp_data["f"] = syms.get_function("f", f, "path")

    # NLP scaling factors
    state_scale = [1000, 160, 20]
    ocp_data["J_s"] = 10
    ocp_data["t_s"] = 10
    ocp_data["x_s"] = state_scale
    ocp_data["u_s"] = [1]
    ocp_data["e_s"] = state_scale + state_scale[0:2]
    ocp_data["h_s"] = None

    return Ocp(**ocp_data)

```

### Numerical Methods: Transcription & Integration

`pytrajopt` converts a continuous-time Optimal Control Problem (OCP) into a finite-dimensional Nonlinear Program (NLP) using direct transcription over a time grid of $N$ intervals (`n`), pairing `Integrator` with `Transcription` and `generate_NLP`.

#### 1. Normalized Time & Scaled ODE (`Integrator`)

Internally, `Integrator` maps physical time $t \in [t_0, t_f]$ to normalized time $\tau \in [0, 1]$ via:

$$t = t_0 + (t_f - t_0)\tau$$

By the chain rule, the dynamics $\frac{d\boldsymbol{x}}{dt} = \boldsymbol{f}(t, \boldsymbol{x}, \boldsymbol{u})$ become:

$$\frac{d\boldsymbol{x}}{d\tau} = (t_f - t_0)\,\boldsymbol{f}\bigl(t_0 + (t_f - t_0)\tau,\, \boldsymbol{x},\, \boldsymbol{u}\bigr)$$

In this scaled formulation, $t_0$ and $t_f$ are treated alongside the control $\boldsymbol{u}$ as parameter inputs $\boldsymbol{p} = [\boldsymbol{u}^{\text{T}},\, t_0,\, t_f]^{\text{T}}$ to the scaled function `fs(tau, x, p)`. Treating $t_0$ and $t_f$ this way keeps the ODE structure uniform on $\tau \in [0, 1]$ whether final time is fixed or free.

- **Validation rules:** `path` must contain three `cs.SX` symbols `[t, x, u]` with shapes `(1, 1)`, `(nx, 1)`, and `(nu, 1)`, and `f` must be a column vector of shape `(nx, 1)`.
- **Plugin options:** `plugin_options` (`dict`, default `{}`) is passed through to CasADi's `integrator` for `"rk"`, `"cvodes"`, and `"collocation"`. Setting `plugin_options` on custom/built-in defect methods (`"fw_euler"`, `"bw_euler"`, `"exp_mid"`, `"trap"`, `"her_sim"`, `"rk4"`) raises a `ValueError`.

#### 2. Grid, Defects & Supported Methods (`Transcription`)

`Transcription` defines a normalized grid over $[0, 1]$ with `n + 1` nodes (defaulting to a uniform `cs.linspace(0, 1, n + 1).T`, or a validated strictly non-decreasing custom `grid` starting at `0` and ending at `1`).

Across each interval from left node $\boldsymbol{x}_l$ to right node $\boldsymbol{x}_r$ with control $\boldsymbol{u}$ and interval boundary parameters $\boldsymbol{p} = [\boldsymbol{u}^{\text{T}},\, t_l,\, t_r]^{\text{T}}$, `get_defect()` builds a CasADi `Function` computing the shooting/collocation defect:

$$\boldsymbol{d}(\boldsymbol{x}_l, \boldsymbol{x}_r, \boldsymbol{u}) = \boldsymbol{0}$$

| Plugin                              | Method Type                           | How Defect / State Step is Computed                                                                                                                                                                  | `plugin_options`           |
| ----------------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| `"rk4"` _(default)_                 | Explicit 4th-order Runge-Kutta        | Standard 4-stage RK4 step on $\tau \in [0, 1]$ using `_fs`                                                                                                                                           | Not allowed (`ValueError`) |
| `"fw_euler"`                        | Forward Euler                         | $\boldsymbol{x}_r - \boldsymbol{x}_l - \boldsymbol{f}_s(0, \boldsymbol{x}_l, \boldsymbol{p})$                                                                                                        | Not allowed (`ValueError`) |
| `"exp_mid"`                         | Explicit Midpoint                     | Midpoint $\boldsymbol{x}_m = \boldsymbol{x}_l + 0.5\boldsymbol{f}_s(0, \boldsymbol{x}_l, \boldsymbol{p})$, evaluated at $\tau = 0.5$                                                                 | Not allowed (`ValueError`) |
| `"bw_euler"` / `"bw_euler_rf"`      | Backward Euler (optional rootfinder)  | $\boldsymbol{x}_r - \boldsymbol{x}_l - \boldsymbol{f}_s(1, \boldsymbol{x}_r, \boldsymbol{p})$; `"_rf"` applies Newton `cs.rootfinder` to solve for $\boldsymbol{x}_r$                                | Not allowed (`ValueError`) |
| `"trap"` / `"trap_rf"`              | Trapezoidal (optional rootfinder)     | $\boldsymbol{x}_r - \boldsymbol{x}_l - 0.5\bigl(\boldsymbol{f}_s(0, \boldsymbol{x}_l, \boldsymbol{p}) + \boldsymbol{f}_s(1, \boldsymbol{x}_r, \boldsymbol{p})\bigr)$; `"_rf"` uses Newton rootfinder | Not allowed (`ValueError`) |
| `"her_sim"` / `"her_sim_rf"`        | Hermite-Simpson (optional rootfinder) | Cubic Hermite midpoint $\boldsymbol{x}_m$ at $\tau = 0.5$ with Simpson quadrature weight $\frac{1}{6}(\boldsymbol{k}_l + 4\boldsymbol{k}_m + \boldsymbol{k}_r)$; `"_rf"` uses Newton rootfinder      | Not allowed (`ValueError`) |
| `"rk"`, `"cvodes"`, `"collocation"` | CasADi `integrator`                   | Integrates `_scaled_ode` from `0` to `[1]` via `cs.integrator`                                                                                                                                       | Passed to `cs.integrator`  |

_(Note: In the current `get_defect()` implementation, `tl` and `tr` are accepted as symbolic inputs to the defect `Function`, while `_fs` is evaluated on the normalized interval $[0, 1]$ via `p = cs.vertcat(u, tl, tr)`.)_

#### 3. NLP Assembly & Dynamic Mesh (`generate_NLP` & `DynamicMesh`)

`generate_NLP(ocp, nlp, transcription, mesh=None)` assembles the discrete problem inside a CasADi `Opti` instance (`nlp`) and returns a `DisOcp`:

- **Decision variables & scaling:**
- When `mesh is None`, fixed `t0`/`tf` use `ocp.t0`/`ocp.tf`, while `None` creates an `nlp.variable()` with optional linear scaling (`t_s`, `t_o`). Time nodes follow $\boldsymbol{t} = t_0 + (t_f - t_0)\cdot\text{grid}$.
- When `DynamicMesh` is provided, $\boldsymbol{t}$ becomes a `1 x (n + 1)` Opti variable vector with `mesh.scale` and `mesh.offset`, pins `t0`/`tf` if fixed in `ocp`, and enforces step-size bounds $k_1 \frac{t_f - t_0}{N} \le \Delta t \le k_2 \frac{t_f - t_0}{N}$ (`k1=0.1`, `k2=2`, `scale=1`, `offset=0` by default).
- State trajectory $\boldsymbol{X}$ (`nx x (n + 1)`) and piecewise-constant control $\boldsymbol{U}$ (`nu x n`) are created as Opti variables and scaled via `x_s`/`x_o` and `u_s`/`u_o` when both scale and offset are provided.

- **Discretized objective & constraints:**
- **Lagrange term:** `0` if `ocp.L is None`, otherwise $\sum_{k=0}^{n-1} (t_{k+1} - t_k)\,L(t_k, \boldsymbol{x}_k, \boldsymbol{u}_k)$.
- **Mayer term:** `0` if `ocp.E is None`, otherwise $E(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f)$, minimized with objective scale `float(ocp.J_s)`.
- **Event, defect & path constraints:** Enforced via `nlp.bounded(...)` with their corresponding scaling factors (`e_s`, `x_s` per interval for defects, and `h_s` across `n + 1` nodes using zero-order hold `[U, U[:, -1]]` for controls when `ocp.h` is set).
- **Variable bounds:** Free `t0`/`tf` receive `t0_lb`/`t0_ub` and `tf_lb`/`tf_ub` (defaulting to `1e-8` lower bound and `+inf` upper bound when `None`), while $\boldsymbol{X}$ and $\boldsymbol{U}$ use `x_lb`/`x_ub` (defaulting to $\pm\infty$) and `u_lb`/`u_ub` (defaulting to $\pm\infty$).

- **Costate estimation note:** `get_costate(...)` is called during NLP generation, but for `"bw_euler"`, `"her_sim"`, `"trap"`, or when `mesh` is not `None`, costate entries are filled with `NaN` because costate estimation is not implemented for those cases.

#### 4. Example Usage

```python
tran_data = {}
tran_data["n"] = 20

integrator = Integrator(
    plugin="rk4",
    nx=ocp_data["nx"],
    nu=ocp_data["nu"],
    path=[ts, xs, u],
    f=f,
)
tran_data["integrator"] = integrator
transcription = Transcription(**tran_data)

```

### NLP Generation, Initial Guesses, Solving & Post-Processing

Once `ocp` and `transcription` are defined, `pytrajopt` assembles the discrete optimization problem inside a CasADi `Opti` object, applies an initial guess, invokes the NLP solver, and exports diagnostic and trajectory plots to PDF files.

---

#### 1. Generating the Discrete NLP (`generate_NLP` & `DisOcp`)

`generate_NLP(ocp, nlp, transcription, mesh=None)` populates `nlp` (`cs.Opti`) with decision variables, objective terms, and constraints, and returns a `DisOcp` container holding references to the discretized expressions (`t`, `t0`, `tf`, `X`, `U`, `L`, `E`, `e`, `f`, `h`, `J`, and `dual`):

- **Variables & scaling:** Creates state matrix $\boldsymbol{X}$ (`nx x (n + 1)`), piecewise-constant control matrix $\boldsymbol{U}$ (`nu x n`), and time variables/grid $\boldsymbol{t}$ (`1 x (n + 1)`), applying linear scaling (`x_s`/`x_o`, `u_s`/`u_o`, `t_s`/`t_o`) when configured.
- **Objective & constraints:** Combines running cost $L$ and Mayer cost $E$ scaled by `float(ocp.J_s)`, and registers event (`e`), defect (`f`), path (`h`), time (`t0`, `tf`), and simple state/control bounds (`X`, `U`) via `nlp.bounded(...)` and `nlp.subject_to(...)`.
- **Costate (`dual`) extraction:** `get_costate` reads `nlp.dual(...)` for each constraint and merges lower/upper bound multipliers via `lbub[1] - lbub[0]`. For `"bw_euler"`, `"her_sim"`, `"trap"`, or when `DynamicMesh` is active, costate values are populated with `NaN`.

---

#### 2. Providing Initial Guesses (`LinGuess` & `CusGuess`)

Nonlinear solvers like IPOPT benefit from a smooth initial guess that satisfies positivity/ordering rules on time:

- **`LinGuess`:** Linearly interpolates each state component from `xl` to `xr` across `n + 1` nodes and each control component from `ul` to `ur` across `n` intervals (equal endpoints produce a constant profile). Time defaults to `tl = 0` and `tr = 1` with `tr > tl >= 0`.
- **`CusGuess`:** Accepts user-supplied `Xg` (`nx x (n + 1)`), `Ug` (`nu x n`), and `tg` (`1 x (n + 1)`) matrices along with `t0g` and `tfg` (`tfg > t0g`, `t0g >= 0`).
- **Applying the guess:** Calling `guess.set_guess(dis_ocp, nlp)` validates shapes against `dis_ocp.X` and `dis_ocp.U` and sets initial values on `nlp` (including free time variables `t0`, `tf`, or mesh time vector `t`).

---

#### 3. Solving the NLP with IPOPT

With `nlp` populated and initialized:

1. Attach the solver via `nlp.solver("ipopt")` (or pass IPOPT/CasADi solver options if needed).
2. Solve with `sol = nlp.solve()` to obtain an `OptiSol` solution object.

---

#### 4. Post-Processing: Solution Plots, Feasibility & Diagnostics

| Function                                           | Output / Behavior                                   | Key Details from Implementation                                                                                                                                                                                                                         |
| -------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`plot_solution(sol, dis_ocp, name)`**            | Writes `<name>.pdf` in the script/working directory | Plots states $\boldsymbol{x}$ at `tx`, controls $\boldsymbol{u}$ as step plots at `tu = tx[:-1]`, and costates `lam_f` at `tlam = tx[1:]`.                                                                                                              |
| **`check_feasibility(ocp, dis_ocp, sol, name)`**   | Writes `<name>.pdf` in the script/working directory | Builds a zero-order-hold control interpolant (`pc_interp`), integrates `ocp.f` from `x0` using `scipy.integrate.solve_ivp(..., method="Radau", rtol=1e-12, atol=1e-12)` with an AD Jacobian, and compares NLP vs. time-marched states and ZOH controls. |
| **`plot_sparsity(nlp, filename)`**                 | Writes `<filename>.pdf`                             | Plots sparsity patterns (`ax.spy`) of the constraint Jacobian and Lagrangian Hessian.                                                                                                                                                                   |
| **`plot_solution_all_phase(dis_ocps, sol, name)`** | Writes `<name>.pdf`                                 | Overlays state and control trajectories across multiple phases for multiphase problems.                                                                                                                                                                 |

---

#### 5. End-to-End Solve & Post-Processing Example

```python
nlp = cs.Opti()
dis_ocp = generate_NLP(ocp, nlp, transcription)
nlp.solver("ipopt")

guess_data = {
    "n": transcription.n,
    "xl": [1, 1, 1],
    "xr": [1e3, 1e2, 3e2],
    "ul": [1e2],
    "ur": [1e2],
    "tr": 25,
}
guess = LinGuess(**guess_data)
guess.set_guess(dis_ocp, nlp)

sol = nlp.solve()
plot_solution(sol, dis_ocp, "brachistochrone_sol")
check_feasibility(ocp, dis_ocp, sol, "brachistochrone_feas")

```

[View the Brachistochrone Solution PDF](./examples/brachistochrone_sol.pdf)

## Prerequisites

uage of this package requires familiarity with

1. understanding of direct methods for optimal control
2. solving nonlinear optimization problems
3. symbolic manipulation of variables in CasADi

To simply code the OCP into pytrajopt, 1 and 2 are not important.

## Documentation

For more details about problems supported, installation, examples and api references refer to the docs.

## References

<!-- BEGIN GENERATED REFERENCES -->

1. [ally_chen.py](examples/ally_chen.py) — hen, Weifeng, and Lorenz T. Biegler. “Nested Direct Transcription Optimization for Singular Optimal Control Problems.” AIChE Journal, vol. 62, no. 10, Oct. 2016, pp. 3611–27. DOI.org (Crossref), https://doi.org/10.1002/aic.15272.
2. [bachistochrone_v2.py](examples/bachistochrone_v2.py) — Ross, I. M., et al. “Scaling and Balancing for High-Performance Computation of Optimal Controls.” Journal of Guidance, Control, and Dynamics, vol. 41, no. 10, Oct. 2018, pp. 2086–97. DOI.org (Crossref), https://doi.org/10.2514/1.G003382.
3. [brachistochrone.py](examples/brachistochrone.py) — Ross, I. M., et al. “Scaling and Balancing for High-Performance Computation of Optimal Controls.” Journal of Guidance, Control, and Dynamics, vol. 41, no. 10, Oct. 2018, pp. 2086–97. DOI.org (Crossref), https://doi.org/10.2514/1.G003382.
4. [cart_costate.py](examples/cart_costate.py) — Conway, B. A., and K. M. Larson. “Collocation Versu Differential Incluion in Direct Optimization.” Journal of Guidance, Control, and Dynamics, vol. 21, no. 5, Sept. 1998, pp. 780–85. DOI.org (Crossref), https://doi.org/10.2514/2.4306.
5. [container_crane.py](examples/container_crane.py) — https://archiv.ub.uni-heidelberg.de/volltextserver/24212/1/Dissertation_Bergner17.pdf
6. [free_flying_robot.py](examples/free_flying_robot.py) — Betts, John T. Practical Methods for Optimal Control and Estimation uing Nonlinear Programming. Second, Society for Indutrial and Applied Mathematics, 2010. DOI.org (Crossref), https://doi.org/10.1137/1.9780898718577.
7. [hypersensitive.py](examples/hypersensitive.py) — Betts, John T. Practical Methods for Optimal Control and Estimation uing Nonlinear Programming. Second, Society for Indutrial and Applied Mathematics, 2010. DOI.org (Crossref), https://doi.org/10.1137/1.9780898718577.
8. [lee_ramirez_reactor.py](examples/lee_ramirez_reactor.py) — hen, Weifeng, and Lorenz T. Biegler. “Nested Direct Transcription Optimization for Singular Optimal Control Problems.” AIChE Journal, vol. 62, no. 10, Oct. 2016, pp. 3611–27. DOI.org (Crossref), https://doi.org/10.1002/aic.15272.
9. [low_thrut.py](examples/low_thrut.py) — Ross, I. Michael, et al. “Low-Thrut, High-Accuracy Trajectory Optimization.” Journal of Guidance, Control, and Dynamics, vol. 30, no. 4, July 2007, pp. 921–33. DOI.org (Crossref), https://doi.org/10.2514/1.23181.
10. [moon_lander_time_dilation.py](examples/moon_lander_time_dilation.py) — Meditch, J.. (1964). On the problem of optimal thrut programming for a lunar soft landing. IEEE Transactions on Automatic Control, 9(4), 477–484. doi:10.1109/tac.1964.1105758 https://gpops2.com/examples/moonlander.html
11. [rocket.py](examples/rocket.py) — https://web.casadi.org/blog/nlp-scaling/
12. [rocket_multiphase.py](examples/rocket_multiphase.py) — Ross, I. Michael, and Fariba Fahroo. Pseudospectral Knotting Methods for Solving Nonsmooth Optimal Control Problems. Journal of Guidance, Control, and Dynamics, vol. 27, no. 3, May 2004, pp. 397–405. DOI.org (Crossref), https://doi.org/10.2514/1.3426.
13. [shuttle_cross_range.py](examples/shuttle_cross_range.py) — Betts, John T. Practical Methods for Optimal Control and Estimation uing Nonlinear Programming. Second, Society for Indutrial and Applied Mathematics, 2010. DOI.org (Crossref), https://doi.org/10.1137/1.9780898718577.

<!-- END GENERATED REFERENCES -->

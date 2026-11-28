<p align="center">
  <img src="pytrajopt.png" alt="Alt text" width="1000">
</p>

## PyTrajOpt

**PyTrajOpt** (Python-based Trajectory Optimization) is a modern Python framework for solving complex optimal control problems (OCPs). Powered by CasADi for high-performance symbolic differentiation and Pydantic for strict runtime configuration validation, PyTrajOpt supports both single-phase and multiphase formulations via multiple shooting and direct collocation. It goes a step further by estimating state costates and performing rigorou feasibility checks to ensure the reliability of your generated solutions.

The package is indexed on PyPI and can be installed uing

```shell
pip install pytrajopt
```

Pytrajopt depends on the following packages:

1. casadi
   a. Auto-diff and NLP solver interface to IPOPT
2. numpy
   a. Numerical data for plots
3. scipy
   a. Sparsity plots
   b. Numerical ode integration via Radau
4. matplotlib
   a. Visualize solution from pdf

Although tested on windows, it should work well on a linux and mac machine.

## Tutorial

### OCP

Any optimal control problem can be written in the generalized form given below and pytrajopt adopts the same conventions to
define the OCP via the `Ocp()` class.

#### Variables

1. $t_0,~t_f,~t$ - Initial time, final times and continuou time
2. $x_0,~x_f,~x$ - Initial state, final state and continuou state
3. $u$ -Continuou control input

#### Objective

The objective function consists of the Lagrange $L$ and Mayer $E$ term which together is known as Bolza objective.

$$
\text{min.} J= \int_{t_0}^{t_f} L(t, \boldsymbol{x}(t), \boldsymbol{u}(t)) \, dt+ E(t_0, t_f,\boldsymbol{x}_0, \boldsymbol{x}_f )
$$

Subject to the event, dynamics and path constraints.

Constraint can be a equality or inequality. Single sided constraints mut be posed as follows:

| Condition | Interval / Bound Form |
| --------- | --------------------- |
| $g \le 0$ | $-\infty \le g \le 0$ |
| $g = 0$   | $0 \le g \le 0$       |
| $g \ge 0$ | $0 \le g \le \infty$  |

`Ocp()` class expects the constraints to be in double bounded form.

#### Event constraint

The constraints placed on the boundary variables $t_0~,t_f,~x_0,~x_f$. E.g. initial conditions, final conditions on state,
mixed boundary conditions, positivity of final time etc.

$$
\boldsymbol{e}_{lb} \leq \boldsymbol{e}(t_{0}, t_{f},\boldsymbol{x}_{0}, \boldsymbol{x}_{f} ) \leq \boldsymbol{e}_{ub}
$$

#### Dynamics constraint

The evolution of the state and control defined by the dynamics of the system.

$$
\dot{\boldsymbol{x}}=\boldsymbol{f}(t, \boldsymbol{x}(t), \boldsymbol{u}(t))
$$

Although an equality constraints, uer is not required to specify any.
Simply the RHS vector needs to be passed.

$$
\dot{\boldsymbol{x}}-\boldsymbol{f}(t, \boldsymbol{x}(t), \boldsymbol{u}(t))=0
$$

$$
0<=\dot{\boldsymbol{x}}-\boldsymbol{f}(t, \boldsymbol{x}(t), \boldsymbol{u}(t))<=0
$$

#### Path constraint

Path constraints apply over the entire continuou domain $t$.

$$
 \boldsymbol{h}_{lb} \leq \boldsymbol{h}(t, \boldsymbol{x}(t), \boldsymbol{u}(t)) \leq \boldsymbol{h}_{ub}
$$

Typically the Ocp from literature or your own formulation will not follow the above syntax. Hence, its important
to identify the constraint types and write them as double bounded constraints. Similar fashion the Lagrange,
Mayer, dynamics, event and path constraint terms need to identified for your problem.

#### Example

Consider the brachistochrone example given below where the minimum-time path is computed:

$$\min t_f$$

$$\dot{y} = v \sin\theta$$

$$\dot{z} = v \cos\theta$$

$$\dot{v} = g \cos\theta$$

$$(t_0, y_0, z_0, v_0) = (0, 0, 0, 0)$$

$$(y_f, z_f) = (1000, 1)$$

First, we transform the problem into our generic OCP conventions:

| Convention Item    | Definition                         |
| ------------------ | ---------------------------------- |
| **State vector**   | $x = [y, z, v]^{\text{T}}$         |
| **Control vector** | $u = [\theta]$                     |
| **Time horizon**   | $t_0 = 0$, $t_f$ is free (unknown) |

Mapped OCP components:

| OCP Component         | Definition                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Lagrange cost**     | $L = 0$                                                                                                                   |
| **Mayer cost**        | $E = t_f$                                                                                                                 |
| **Dynamics**          | $f = [v \sin\theta, v \cos\theta, g \cos\theta]^{\text{T}}$                                                               |
| **Event constraints** | $e = [y_0-0, z_0-0, v_0-0, y_f - 1000, z_f - 1]^{\text{T}}$ with $e_{\text{lb}} = e_{\text{ub}} = [0,0,0,0,0]^{\text{T}}$ |

Path constraints are not present for this problem and can be ignored.

Once the OCP is realized in the above form, it can be modelled with the `Ocp()` class.

1. bounds are constants (list of float/int)
2. the OCP components are casadi Functions
3. scaling to reduce ill-conditioning which otherwise prevents convergence

```python
    ocp_data = {}
    # number of states and controls
    ocp_data["nx"] = 3
    ocp_data["nu"] = 1

    syms = Syms(nx=ocp_data["nx"], nu=ocp_data["nu"])
    t0, tf, x0, xf = syms.get_event()
    t, x, u = syms.get_path()

    # named states, boundary values and control
    y, z, v = x[0], x[1], x[2]
    y0, z0, v0 = x0[0], x0[1], x0[2]
    yf, zf = xf[0], xf[1]
    theta = u

    # initial and final time
    ocp_data["t0"] = 0
    ocp_data["tf"] = None  # None implies free final time

    # lagrange integrand and mayer objective
    ocp_data["L"] = None  # None means zero or can be explicitly set to zero
    ocp_data["E"] = syms.get_function("E", tf, "event")

    # event constraints
    e = cs.vcat([y0 - 0, z0 - 0, v0 - 0, yf - 1000, zf - 1])
    ocp_data["e"] = syms.get_function("e", e, "event")
    ocp_data["e_lb"] = [0, 0, 0, 0, 0]
    ocp_data["e_ub"] = [0, 0, 0, 0, 0]

    # dynamics
    g = 9.8
    f = cs.vcat([v * cs.sin(theta), v * cs.cos(theta), g * cs.cos(theta)])
    ocp_data["f"] = syms.get_function("f", f, "path")

    # scaling
    state_scale = [1000, 160, 20]
    ocp_data["J_s"] = 10
    ocp_data["t_s"] = 10
    ocp_data["x_s"] = state_scale
    ocp_data["u_s"] = [1]
    ocp_data["e_s"] = state_scale + state_scale[0:2]
    ocp_data["h_s"] = None

    #instantiate the Ocp object
    ocp = Ocp(**ocp_data)
```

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

def brach():
    ocp_data = {}
    ocp_data["nx"] = 3
    ocp_data["nu"] = 1
    syms = Syms(nx=ocp_data["nx"], nu=ocp_data["nu"])
    t0s, tfs, x0s, xfs = syms.get_event()
    ts, xs, u = syms.get_path()

    # initial and final time
    ocp_data["t0"] = 0
    ocp_data["tf"] = None

    # lagrange and mayer objective
    ocp_data["L"] = None
    ocp_data["E"] = syms.get_function("E", tfs, "event")

    # event constraints
    e = cs.vertcat(x0s - cs.DM([0, 0, 0]), xfs[0:2, :] - cs.DM([1e3, 1]))

    ocp_data["e"] = syms.get_function("e", e, "event")
    ocp_data["e_lb"] = [0] * 5
    ocp_data["e_ub"] = [0] * 5

    # dynamics
    g = 9.8
    f = cs.vcat([v * cs.sin(u), v * cs.cos(u), g * cs.cos(u)])
    ocp_data["f"] = syms.get_function("f", f, "path")

    tran_data = {}

    tran_data["n"] = 20
    integrator = Integrator(
        plugin="rk4", nx=ocp_data["nx"], nu=ocp_data["nu"], path=[ts, xs, u], f=f
    )
    tran_data["integrator"] = integrator
    transciption = Transcription(**tran_data)

    ocp_data["tf_ub"] = 100

    ocp_data["J_s"] = 10
    ocp_data["t_s"] = 10
    ocp_data["x_s"] = [1e3, 160, 20]
    ocp_data["u_s"] = [1]
    ocp_data["e_s"] = [1e3, 160, 20] + [1e3, 160]
    ocp_data["h_s"] = None

    ocp = Ocp(**ocp_data)

    nlp = cs.Opti()

    dis_ocp = generate_NLP(ocp, nlp, transciption)
    nlp.solver("ipopt")

    guess_data = {
        "n": transciption.n,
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


if __name__ == "__main__":
    brach()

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

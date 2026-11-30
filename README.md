<p align="center">
  <img src="https://github.com/sandeep026/pytrajopt/blob/main/pytrajopt.png" alt="Alt text" width="1000">
</p>

## PyTrajOpt

**PyTrajOpt** (Python-based Trajectory Optimization) is a modern Python framework for solving complex optimal control problems (OCPs). Powered by CasADi for high-performance symbolic differentiation and Pydantic for strict runtime configuration validation, it supports both single-phase and multiphase formulations via multiple shooting and direct collocation. Beyond solving the problem, PyTrajOpt estimates state costates—helpful for optimality verification and indirect-method insight and performs feasibility checks to ensure the reliability of your generated solutions. It also provides built-in utilities that reduce the burden of solving the discrete OCP and eliminate boilerplate code.

## Installation

`pytrajopt` is published on PyPI and can be installed via `pip`:

```shell
pip install pytrajopt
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


def meta():
    data = r"Ross, I. M., et al. “Scaling and Balancing for High-Performance Computation of Optimal Controls.” Journal of Guidance, Control, and Dynamics, vol. 41, no. 10, Oct. 2018, pp. 2086–97. DOI.org (Crossref), https://doi.org/10.2514/1.G003382."
    return data


def brach():
    ocp_data = {}
    ocp_data["nx"] = 3
    ocp_data["nu"] = 1
    syms = Syms(nx=ocp_data["nx"], nu=ocp_data["nu"])
    t0s, tfs, x0s, xfs = syms.get_event()
    ts, xs, us = syms.get_path()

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
    f = cs.vcat([xs[2] * cs.sin(us), xs[2] * cs.cos(us), g * cs.cos(us)])
    ocp_data["f"] = syms.get_function("f", f, "path")

    # simple bounds
    # ocp_data["tf_ub"] = 100

    # scale
    ocp_data["J_s"] = 10
    ocp_data["t_s"] = 10
    ocp_data["x_s"] = [1e3, 160, 20]
    ocp_data["u_s"] = [1]
    ocp_data["e_s"] = [1e3, 160, 20] + [1e3, 160]
    ocp_data["h_s"] = None

    ocp = Ocp(**ocp_data)

    nlp = cs.Opti()
    integrator = Integrator(
        plugin="her_sim_rf", nx=ocp.nx, nu=ocp.nu, path=[ts, xs, us], f=f
    )
    cgl = -cs.hcat([cs.cos(k * cs.pi / 20) for k in range(20 + 1)])
    transcription = Transcription(n=20, integrator=integrator, grid=(0.5) * (1 + cgl))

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


if __name__ == "__main__":
    brach()
```

[View the Brachistochrone Solution PDF](<[./examples/brachistochrone_sol.pdf](https://github.com/sandeep026/pytrajopt/blob/main/examples/brachistochrone_sol.pdf)>)

## Prerequisites

Usage of this package requires familiarity with

1. understanding of direct methods for optimal control
2. solving nonlinear optimization problems
3. symbolic manipulation of variables in CasADi

To simply code the OCP into pytrajopt, 1 and 2 are not important.

## Documentation

For more details regarding the package, visit the [documentation](https://sandeep026.github.io/pytrajopt/) website.

1. Type of problems supported by pytrajopt
2. Numerical methods used to solved them
3. Installation instructions for developement
4. Tutorials and FAQ

## Problem collection

| Source Code                                                                                                               | Solution                                                                                                                                              | Validation                                                                                                                                                  | Bibliography                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [ally_chen.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/ally_chen.py)                                   | [ally_chen_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/ally_chen_sol.pdf)                     | [ally_chen_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/ally_chen_feas.pdf)                         | Chen, Weifeng, and Lorenz T. Biegler. “Nested Direct Transcription Optimization for Singular Optimal Control Problems.” _AIChE Journal_, vol. 62, no. 10, Oct. 2016, pp. 3611–27. DOI.org (Crossref), [https://doi.org/10.1002/aic.15272](https://doi.org/10.1002/aic.15272). |
| [bachistochrone_v2.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/bachistochrone_v2.py)                   | —                                                                                                                                                     | —                                                                                                                                                           | Ross, I. M., et al. “Scaling and Balancing for High-Performance Computation of Optimal Controls.” _Journal of Guidance, Control, and Dynamics_, vol. 41, no. 10, Oct. 2018, pp. 2086–97. DOI.org (Crossref), https://doi.org/10.2514/1.G003382.                               |
| [brachistochrone.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/brachistochrone.py)                       | [brachistochrone_sol.pdf](https://github.com/sandeep026/pytrajopt/blob/main/examples/brachistochrone_sol.pdf)                                         | [brachistochrone_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/brachistochrone_feas.pdf)             | Ross, I. M., et al. “Scaling and Balancing for High-Performance Computation of Optimal Controls.” _Journal of Guidance, Control, and Dynamics_, vol. 41, no. 10, Oct. 2018, pp. 2086–97. DOI.org (Crossref), https://doi.org/10.2514/1.G003382.                               |
| [cart_costate.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/cart_costate.py)                             | [cart_costate_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/cart_costate_sol.pdf)               | [cart_costate_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/cart_costate_feas.pdf)                   | Conway, B. A., and K. M. Larson. “Collocation Versus Differential Inclusion in Direct Optimization.” _Journal of Guidance, Control, and Dynamics_, vol. 21, no. 5, Sept. 1998, pp. 780–85. DOI.org (Crossref), https://doi.org/10.2514/2.4306.                                |
| [container_crane.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/container_crane.py)                       | [container_crane_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/container_crane_sol.pdf)         | [container_crane_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/container_crane_feas.pdf)             | https://archiv.ub.uni-heidelberg.de/volltextserver/24212/1/Dissertation_Bergner17.pdf                                                                                                                                                                                         |
| [free_flying_robot.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/free_flying_robot.py)                   | [free_flying_robot_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/free_flying_robot_sol.pdf)     | [free_flying_robot_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/free_flying_robot_feas.pdf)         | Betts, John T. _Practical Methods for Optimal Control and Estimation Using Nonlinear Programming_. 2nd ed., Society for Industrial and Applied Mathematics, 2010. DOI.org (Crossref), https://doi.org/10.1137/1.9780898718577.                                                |
| [hypersensitive.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/hypersensitive.py)                         | [hyper_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/hyper_sol.pdf)                             | [hyper_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/hyper_feas.pdf)                                 | Betts, John T. _Practical Methods for Optimal Control and Estimation Using Nonlinear Programming_. 2nd ed., Society for Industrial and Applied Mathematics, 2010. DOI.org (Crossref), https://doi.org/10.1137/1.9780898718577.                                                |
| [lee_ramirez_reactor.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/lee_ramirez_reactor.py)               | [lee_ramirez_reactor_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/lee_ramirez_reactor_sol.pdf) | [lee_ramirez_reactor_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/lee_ramirez_reactor_feas.pdf)     | Chen, Weifeng, and Lorenz T. Biegler. “Nested Direct Transcription Optimization for Singular Optimal Control Problems.” _AIChE Journal_, vol. 62, no. 10, Oct. 2016, pp. 3611–27. DOI.org (Crossref), https://doi.org/10.1002/aic.15272.                                      |
| [low_thrust.py](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/low_thrust.py) | [low_thrust_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/low_thrust_sol.pdf)                   | [low_thrust_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/low_thrust_feas.pdf)                       | Ross, I. Michael, et al. “Low-Thrust, High-Accuracy Trajectory Optimization.” _Journal of Guidance, Control, and Dynamics_, vol. 30, no. 4, July 2007, pp. 921–33. DOI.org (Crossref), https://doi.org/10.2514/1.23181.                                                       |
| [moon_lander_time_dilation.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/moon_lander_time_dilation.py)   | [moon_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/moon_sol.pdf)                               | [moon_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/moon_feas.pdf)                                   | Meditch, J. “On the Problem of Optimal Thrust Programming for a Lunar Soft Landing.” _IEEE Transactions on Automatic Control_, vol. 9, no. 4, 1964, pp. 477–84. https://doi.org/10.1109/TAC.1964.1105758 ; https://gpops2.com/examples/moonlander.html                        |
| [rocket.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/rocket.py)                                         | [rocket_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/rocket_sol.pdf)                           | [rocket_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/rocket_feas.pdf)                               | https://web.casadi.org/blog/nlp-scaling/                                                                                                                                                                                                                                      |
| [rocket_multiphase.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/rocket_multiphase.py)                   | [rocket_multiphase.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/rocket_multiphase.pdf)             | [rocket_multiphase_sparsity.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/rocket_multiphase_sparsity.pdf) | Ross, I. Michael, and Fariba Fahroo. “Pseudospectral Knotting Methods for Solving Nonsmooth Optimal Control Problems.” _Journal of Guidance, Control, and Dynamics_, vol. 27, no. 3, May 2004, pp. 397–405. DOI.org (Crossref), https://doi.org/10.2514/1.3426.               |
| [shuttle_cross_range.py](https://github.com/sandeep026/pytrajopt/blob/main/examples/shuttle_cross_range.py)               | [shuttle_cross_range_sol.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/shuttle_cross_range_sol.pdf) | [shuttle_cross_range_feas.pdf](https://www.google.com/search?q=https://github.com/sandeep026/pytrajopt/blob/main/examples/shuttle_cross_range_feas.pdf)     | Betts, John T. _Practical Methods for Optimal Control and Estimation Using Nonlinear Programming_. 2nd ed., Society for Industrial and Applied Mathematics, 2010. DOI.org (Crossref), [https://doi.org/10.1137/1.9780898718577](https://doi.org/10.1137/1.9780898718577).     |

### Discrete OCP to NLP Formulation

To pass the discrete OCP to a nonlinear programming (NLP) solver, the discrete times, states, controls, objective, and constraints are stacked into vectorized decision and constraint vector.

#### Decision Vector

The NLP decision variable $\mathbf{W}$ collects the boundary times $t_1, t_{n+1}$, all $n+1$ discrete state vectors $\mathbf{x}_1, \dots, \mathbf{x}_{n+1} \in \mathbb{R}^{n_x}$, and all $n$ piecewise-constant control vectors $\mathbf{u}_1, \dots, \mathbf{u}_n \in \mathbb{R}^{n_u}$:

$$\mathbf{W} = \begin{bmatrix} t_1 \\ t_{n+1} \\ \mathbf{x}_1 \\ \vdots \\ \mathbf{x}_{n+1} \\ \mathbf{u}_1 \\ \vdots \\ \mathbf{u}_n \end{bmatrix}$$

#### Vectorized Trajectories and Time Steps

Define the row vectors over the $n$ intervals ($i = 1, \dots, n$) for left/right times, left/right state matrices, and controls:

$$\mathbf{t}_i = \begin{bmatrix} t_1 & \dots & t_n \end{bmatrix}$$

$$\mathbf{t}_{i+1} = \begin{bmatrix} t_2 & \dots & t_{n+1} \end{bmatrix}$$

$$\Delta\mathbf{t} = \mathbf{t}_{i+1} - \mathbf{t}_i = \begin{bmatrix} t_2 - t_1 & \dots & t_{n+1} - t_n \end{bmatrix}$$

$$\mathbf{X}_i = \begin{bmatrix} \mathbf{x}_1 & \dots & \mathbf{x}_n \end{bmatrix} \in \mathbb{R}^{n_x \times n}$$

$$\mathbf{X}_{i+1} = \begin{bmatrix} \mathbf{x}_2 & \dots & \mathbf{x}_{n+1} \end{bmatrix} \in \mathbb{R}^{n_x \times n}$$

$$\mathbf{U}_i = \begin{bmatrix} \mathbf{u}_1 & \dots & \mathbf{u}_n \end{bmatrix} \in \mathbb{R}^{n_u \times n}$$

#### Objective Function

With $\mathbf{L} = \begin{bmatrix} L_1 & \dots & L_n \end{bmatrix}$ denoting the running cost evaluated at each interval node $(t_i, \mathbf{x}_i, \mathbf{u}_i)$, the left Riemann sum plus Mayer boundary term becomes:

$$\min_{\mathbf{W}} J(\mathbf{W}) = \Delta\mathbf{t}\,\mathbf{L}^{\text{T}} + E(t_1, t_{n+1}, \mathbf{x}_1, \mathbf{x}_{n+1})$$

#### Dynamics Defects and Constraint Vector

Across all $n$ intervals simultaneously, the state defect matrix is:

$$\Delta\mathbf{X} - \mathbf{\Phi}(\mathbf{t}_i, \mathbf{X}_i, \mathbf{U}_i), \quad \text{where } \Delta\mathbf{X} = \mathbf{X}_{i+1} - \mathbf{X}_i$$

(or equivalently using the defect residual $\mathbf{F}$ from your chosen integration/collocation scheme). Stacking event constraints $\mathbf{e}$, vectorized dynamics defects $\operatorname{vec}(\Delta\mathbf{X} - \mathbf{\Phi})$, and vectorized path constraints $\operatorname{vec}(\mathbf{h})$ gives the NLP constraint vector $\mathbf{G}(\mathbf{W})$:

$$\mathbf{G}(\mathbf{W}) = \begin{bmatrix} \mathbf{e}(t_1, t_{n+1}, \mathbf{x}_1, \mathbf{x}_{n+1}) \\ \operatorname{vec}\bigl(\Delta\mathbf{X} - \mathbf{\Phi}(\mathbf{t}_i, \mathbf{X}_i, \mathbf{U}_i)\bigr) \\ \operatorname{vec}\bigl(\mathbf{h}(\mathbf{t}_i, \mathbf{X}_i, \mathbf{U}_i)\bigr) \end{bmatrix}$$

#### NLP Bounds

In standard NLP form, all constraints and decision variables are bounded between lower and upper limits:

$$\mathbf{G}_{\text{lb}} \le \mathbf{G}(\mathbf{W}) \le \mathbf{G}_{\text{ub}}$$

$$\mathbf{W}_{\text{lb}} \le \mathbf{W} \le \mathbf{W}_{\text{ub}}$$

where $\mathbf{G}_{\text{lb}}$ and $\mathbf{G}_{\text{ub}}$ stack $[\mathbf{e}_{\text{lb}}, \mathbf{0}, \mathbf{h}_{\text{lb}}]$ and $[\mathbf{e}_{\text{ub}}, \mathbf{0}, \mathbf{h}_{\text{ub}}]$ (with $\pm\infty$ for one-sided bounds), and $\mathbf{W}_{\text{lb}}, \mathbf{W}_{\text{ub}}$ stack the corresponding bounds on $t_1, t_{n+1}$, all $\mathbf{x}_1, \dots, \mathbf{x}_{n+1}$, and all $\mathbf{u}_1, \dots, \mathbf{u}_n$.

### Sparsity

Each interval defect only couples neighboring state nodes ($\mathbf{x}_i$ and $\mathbf{x}_{i+1}$) and its local interval variables, while path constraints, simple bounds, and left-Riemann objective terms depend only on local or boundary variables rather than the entire trajectory $\mathbf{W}$. This local structure makes the Jacobian and Hessian of the NLP highly sparse, which automatic differentiation exploits when computing sensitivities.

### Special Case: Dynamic Mesh Refinement

In dynamic mesh refinement, the time grid becomes a decision variable rather than relying solely on boundary times, expanding $\mathbf{W}$ to include all mesh nodes $t_1, t_2, \dots, t_{n+1}$:

$$\mathbf{W} = \begin{bmatrix} t_1 \\ t_2 \\ \vdots \\ t_{n+1} \\ \mathbf{x}_1 \\ \vdots \\ \mathbf{x}_{n+1} \\ \mathbf{u}_1 \\ \vdots \\ \mathbf{u}_n \end{bmatrix}$$

With dynamic mesh refinement:

* **Time vector:** $\mathbf{t}$ is defined as a $1 \times (n + 1)$ decision variable vector.
* **Boundary pinning:** The endpoint nodes ($t_1 = t_0$ and $t_{n+1} = t_f$) are pinned if fixed in the OCP formulation.
* **Step-size bounds:** Interval time steps $\Delta t_i = t_{i+1} - t_i$ are bounded relative to the average step size across the $n$ intervals:
$$k_1 \frac{t_{n+1} - t_1}{n} \le \Delta t_i \le k_2 \frac{t_{n+1} - t_1}{n}$$


with defaults $k_1 = 0.1$ and $k_2 = 2$. Setting $k_1 = k_2 = 1$ enforces equal step sizes across all intervals, recovering a uniform mesh.
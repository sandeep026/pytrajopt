## Multiphase OCP to NLP Formulation

A multiphase optimal control problem consists of $N_p$ phases indexed by $p = 1, \dots, N_p$. Each phase $p$ inherits the single-phase discretization abstraction—with $n^{(p)}$ intervals, $n^{(p)} + 1$ state nodes ($\mathbf{x}_1^{(p)}, \dots, \mathbf{x}_{n^{(p)}+1}^{(p)}$), $n^{(p)}$ piecewise-constant controls ($\mathbf{u}_1^{(p)}, \dots, \mathbf{u}_{n^{(p)}}^{(p)}$), and boundary times $t_1^{(p)}, t_{n^{(p)}+1}^{(p)}$ (or full mesh nodes $t_1^{(p)}, \dots, t_{n^{(p)}+1}^{(p)}$ when dynamic mesh refinement is enabled for that phase).

### Phase-Wise Decision Vector and Constraints

Each phase $p$ defines its own single-phase decision vector $\mathbf{W}^{(p)}$ and constraint vector $\mathbf{G}^{(p)}(\mathbf{W}^{(p)})$:

$$\mathbf{W}^{(p)} = \begin{bmatrix} t_1^{(p)} \\ t_{n^{(p)}+1}^{(p)} \\ \mathbf{x}_1^{(p)} \\ \vdots \\ \mathbf{x}_{n^{(p)}+1}^{(p)} \\ \mathbf{u}_1^{(p)} \\ \vdots \\ \mathbf{u}_{n^{(p)}}^{(p)} \end{bmatrix}, \qquad \mathbf{G}^{(p)}(\mathbf{W}^{(p)}) = \begin{bmatrix} \mathbf{e}^{(p)}\!\left(t_1^{(p)}, t_{n^{(p)}+1}^{(p)}, \mathbf{x}_1^{(p)}, \mathbf{x}_{n^{(p)}+1}^{(p)}\right) \\ \operatorname{vec}\!\left(\Delta\mathbf{X}^{(p)} - \mathbf{\Phi}^{(p)}\!\left(\mathbf{t}_i^{(p)}, \mathbf{X}_i^{(p)}, \mathbf{U}_i^{(p)}\right)\right) \\ \operatorname{vec}\!\left(\mathbf{h}^{(p)}\!\left(\mathbf{t}_i^{(p)}, \mathbf{X}_i^{(p)}, \mathbf{U}_i^{(p)}\right)\right) \end{bmatrix}$$

with phase-wise constraint bounds $\mathbf{G}_{\text{lb}}^{(p)}$ and $\mathbf{G}_{\text{ub}}^{(p)}$ stacking $\mathbf{e}_{\text{lb}}^{(p)}, \mathbf{0}, \mathbf{h}_{\text{lb}}^{(p)}$ and $\mathbf{e}_{\text{ub}}^{(p)}, \mathbf{0}, \mathbf{h}_{\text{ub}}^{(p)}$ respectively.

Stacking all $N_p$ phase decision vectors forms the global NLP decision vector $\bar{\mathbf{W}}$:

$$\bar{\mathbf{W}} = \begin{bmatrix} \mathbf{W}^{(1)} \\ \mathbf{W}^{(2)} \\ \vdots \\ \mathbf{W}^{(N_p)} \end{bmatrix}$$

### Objective Function

The global NLP objective sums the discretized running cost and Mayer terminal cost across all $N_p$ phases:

$$\min_{\bar{\mathbf{W}}} J(\bar{\mathbf{W}}) = \sum_{p=1}^{N_p} J^{(p)}\!\left(\mathbf{W}^{(p)}\right) = \sum_{p=1}^{N_p} \left( \Delta\mathbf{t}^{(p)} \left(\mathbf{L}^{(p)}\right)^{\text{T}} + E^{(p)}\!\left(t_1^{(p)}, t_{n^{(p)}+1}^{(p)}, \mathbf{x}_1^{(p)}, \mathbf{x}_{n^{(p)}+1}^{(p)}\right) \right)$$

where $\Delta\mathbf{t}^{(p)} = \begin{bmatrix} t_2^{(p)} - t_1^{(p)} & \dots & t_{n^{(p)}+1}^{(p)} - t_{n^{(p)}}^{(p)} \end{bmatrix}$ and $\mathbf{L}^{(p)} = \begin{bmatrix} L_1^{(p)} & \dots & L_{n^{(p)}}^{(p)} \end{bmatrix}$.

### Linkage Conditions and Global NLP Constraints

Across-phase linkage constraints couple boundary states, times, or events across phases (for example, state continuity $\mathbf{x}_1^{(p+1)} - \mathbf{x}_{n^{(p)}+1}^{(p)} = \mathbf{0}$ or time continuity $t_1^{(p+1)} - t_{n^{(p)}+1}^{(p)} = 0$):

$$\mathbf{g}_{\text{lb}} \le \mathbf{g}\!\left(\left\{t_1^{(p)}, t_{n^{(p)}+1}^{(p)}, \mathbf{x}_1^{(p)}, \mathbf{x}_{n^{(p)}+1}^{(p)}\right\}_{p=1}^{N_p}\right) \le \mathbf{g}_{\text{ub}}$$

Appending the linkage constraints to the stacked phase-wise constraints yields the global NLP constraint vector $\bar{\mathbf{G}}(\bar{\mathbf{W}})$ and its bounds:

$$\bar{\mathbf{G}}(\bar{\mathbf{W}}) = \begin{bmatrix} \mathbf{G}^{(1)}\!\left(\mathbf{W}^{(1)}\right) \\ \vdots \\ \mathbf{G}^{(N_p)}\!\left(\mathbf{W}^{(N_p)}\right) \\ \mathbf{g}\!\left(\left\{t_1^{(p)}, t_{n^{(p)}+1}^{(p)}, \mathbf{x}_1^{(p)}, \mathbf{x}_{n^{(p)}+1}^{(p)}\right\}_{p=1}^{N_p}\right) \end{bmatrix}, \qquad \bar{\mathbf{G}}_{\text{lb}} = \begin{bmatrix} \mathbf{G}_{\text{lb}}^{(1)} \\ \vdots \\ \mathbf{G}_{\text{lb}}^{(N_p)} \\ \mathbf{g}_{\text{lb}} \end{bmatrix}, \qquad \bar{\mathbf{G}}_{\text{ub}} = \begin{bmatrix} \mathbf{G}_{\text{ub}}^{(1)} \\ \vdots \\ \mathbf{G}_{\text{ub}}^{(N_p)} \\ \mathbf{g}_{\text{ub}} \end{bmatrix}$$

### Simple Variable Bounds

For each phase $p$, simple lower and upper bounds on time, state nodes, and interval controls are stacked into $\mathbf{W}_{\text{lb}}^{(p)}$ and $\mathbf{W}_{\text{ub}}^{(p)}$:

$$\mathbf{W}_{\text{lb}}^{(p)} = \begin{bmatrix} t_{1,\text{lb}}^{(p)} \\ t_{n^{(p)}+1,\text{lb}}^{(p)} \\ \mathbf{x}_{\text{lb}}^{(p)} \\ \vdots \\ \mathbf{x}_{\text{lb}}^{(p)} \\ \mathbf{u}_{\text{lb}}^{(p)} \\ \vdots \\ \mathbf{u}_{\text{lb}}^{(p)} \end{bmatrix}, \qquad \mathbf{W}_{\text{ub}}^{(p)} = \begin{bmatrix} t_{1,\text{ub}}^{(p)} \\ t_{n^{(p)}+1,\text{ub}}^{(p)} \\ \mathbf{x}_{\text{ub}}^{(p)} \\ \vdots \\ \mathbf{x}_{\text{ub}}^{(p)} \\ \mathbf{u}_{\text{ub}}^{(p)} \\ \vdots \\ \mathbf{u}_{\text{ub}}^{(p)} \end{bmatrix}$$

where $\mathbf{x}_{\text{lb}}^{(p)}, \mathbf{x}_{\text{ub}}^{(p)} \in \mathbb{R}^{n_x^{(p)}}$ repeat across all $n^{(p)} + 1$ state nodes, $\mathbf{u}_{\text{lb}}^{(p)}, \mathbf{u}_{\text{ub}}^{(p)} \in \mathbb{R}^{n_u^{(p)}}$ repeat across all $n^{(p)}$ control intervals, and time bounds span all $n^{(p)} + 1$ mesh nodes if dynamic mesh refinement is active in phase $p$.

Stacking across all $N_p$ phases gives the global variable bounds:

$$\bar{\mathbf{W}}_{\text{lb}} = \begin{bmatrix} \mathbf{W}_{\text{lb}}^{(1)} \\ \mathbf{W}_{\text{lb}}^{(2)} \\ \vdots \\ \mathbf{W}_{\text{lb}}^{(N_p)} \end{bmatrix}, \qquad \bar{\mathbf{W}}_{\text{ub}} = \begin{bmatrix} \mathbf{W}_{\text{ub}}^{(1)} \\ \mathbf{W}_{\text{ub}}^{(2)} \\ \vdots \\ \mathbf{W}_{\text{ub}}^{(N_p)} \end{bmatrix}$$

### Assembled Multiphase NLP

Combining the objective, composite constraints, and variable bounds gives the complete multiphase NLP:

$$\min_{\bar{\mathbf{W}}} J(\bar{\mathbf{W}}) \quad \text{subject to} \quad \bar{\mathbf{G}}_{\text{lb}} \le \bar{\mathbf{G}}(\bar{\mathbf{W}}) \le \bar{\mathbf{G}}_{\text{ub}}, \quad \bar{\mathbf{W}}_{\text{lb}} \le \bar{\mathbf{W}} \le \bar{\mathbf{W}}_{\text{ub}}$$

Each phase independently configures its own integration or collocation scheme and mesh refinement bounds, while block-diagonal and linkage sparsity across phases is preserved for automatic differentiation.
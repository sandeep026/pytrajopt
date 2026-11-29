*Note: `pytrajopt` borrows its optimal control problem (OCP) notation from the DIDO package.*

### Variables

A continuous-time OCP is defined over the following variables:

- **Time:** Initial time $t_0 \in \mathbb{R}^{+}$, final time $t_f \in \mathbb{R}^{+}$, and continuous time $t \in [t_0, t_f]$.
- **States:** Initial state $\mathbf{x}_0 \in \mathbb{R}^{n_x}$, final state $\mathbf{x}_f \in \mathbb{R}^{n_x}$, and continuous state vector $\mathbf{x}(t) \in \mathbb{R}^{n_x}$.
- **Controls:** Continuous control input vector $\mathbf{u}(t) \in \mathbb{R}^{n_u}$.

where $n_x$ and $n_u$ are the number of state and control variables, respectively.

### Objective Function (Bolza Form)

Minimize the combined running (Lagrange $L \in \mathbb{R}$) and boundary (Mayer $E \in \mathbb{R}$) cost:

$$\min J = \int_{t_0}^{t_f} L\bigl(t, \mathbf{x}(t), \mathbf{u}(t)\bigr)\,dt + E(t_0, t_f, \mathbf{x}_0, \mathbf{x}_f)$$

### Constraints

The constraints are grouped into four categories:

1. **Event constraints** ($\mathbf{e} \in \mathbb{R}^{n_e}$): Boundary conditions on $t_0, t_f, \mathbf{x}_0, \mathbf{x}_f$, such as initial or final states, mixed boundary terms, or time conditions:

   $$\mathbf{e}_{\text{lb}} \le \mathbf{e}(t_0, t_f, \mathbf{x}_0, \mathbf{x}_f) \le \mathbf{e}_{\text{ub}}$$

2. **Dynamics constraints** ($\mathbf{f} \in \mathbb{R}^{n_x}$): State evolution over time:

   $$0 \le \dot{\mathbf{x}}(t) - \mathbf{f}\bigl(t, \mathbf{x}(t), \mathbf{u}(t)\bigr) \le 0$$

3. **Path constraints** ($\mathbf{h} \in \mathbb{R}^{n_h}$): Conditions enforced across the trajectory domain $t \in [t_0, t_f]$:

   $$\mathbf{h}_{\text{lb}} \le \mathbf{h}\bigl(t, \mathbf{x}(t), \mathbf{u}(t)\bigr) \le \mathbf{h}_{\text{ub}}$$

4. **Simple bounds:** Direct box bounds on the decision variables:

   $$t_{0,\text{lb}} \le t_0 \le t_{0,\text{ub}}$$

   $$t_{f,\text{lb}} \le t_f \le t_{f,\text{ub}}$$

   $$\mathbf{x}_{\text{lb}} \le \mathbf{x}(t) \le \mathbf{x}_{\text{ub}}$$

   $$\mathbf{u}_{\text{lb}} \le \mathbf{u}(t) \le \mathbf{u}_{\text{ub}}$$

Problems in the literature often write mixed equalities and one-sided inequalities. Equivalently, they can be expressed in **double-bounded** form as shown below:

| Constraint Condition | Double-Bounded Form |
| -------------------- | ------------------- |
| $g \le 0$ | $-\infty \le g \le 0$ |
| $g = 0$ | $0 \le g \le 0$ |
| $g \ge 0$ | $0 \le g \le \infty$ |
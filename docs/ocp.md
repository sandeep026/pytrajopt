*Note: `pytrajopt` borrows its optimal control problem (OCP) notation from the DIDO package.*

### Variables

A continuous-time OCP is defined over the following variables:

- **Time:** Initial time $t_0 \in \mathbb{R}^{+}$, final time $t_f \in \mathbb{R}^{+}$, and continuous time $t \in [t_0, t_f]$.
- **States:** Initial state $\boldsymbol{x}_0 \in \mathbb{R}^{n_x}$, final state $\boldsymbol{x}_f \in \mathbb{R}^{n_x}$, and continuous state vector $\boldsymbol{x}(t) \in \mathbb{R}^{n_x}$.
- **Controls:** Continuous control input vector $\boldsymbol{u}(t) \in \mathbb{R}^{n_u}$.

where $n_x$ and $n_u$ are the number of state and control variables, respectively.

### Objective Function (Bolza Form)

Minimize the combined running (Lagrange $L \in \mathbb{R}$) and boundary (Mayer $E \in \mathbb{R}$) cost:

$$\min J = \int_{t_0}^{t_f} L\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr)\,dt + E(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f)$$

### Constraints

The constraints are grouped into four categories:

1. **Event constraints** ($\boldsymbol{e} \in \mathbb{R}^{n_e}$): Boundary conditions on $t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f$, such as initial or final states, mixed boundary terms, or time conditions:

   $$\boldsymbol{e}_{\text{lb}} \le \boldsymbol{e}(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f) \le \boldsymbol{e}_{\text{ub}}$$

2. **Dynamics constraints** ($\boldsymbol{f} \in \mathbb{R}^{n_x}$): State evolution over time:

   $$0 \le \dot{\boldsymbol{x}}(t) - \boldsymbol{f}\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr) \le 0$$

3. **Path constraints** ($\boldsymbol{h} \in \mathbb{R}^{n_h}$): Conditions enforced across the trajectory domain $t \in [t_0, t_f]$:

   $$\boldsymbol{h}_{\text{lb}} \le \boldsymbol{h}\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr) \le \boldsymbol{h}_{\text{ub}}$$

4. **Simple bounds:** Direct box bounds on the decision variables:

   $$t_{0,\text{lb}} \le t_0 \le t_{0,\text{ub}}$$

   $$t_{f,\text{lb}} \le t_f \le t_{f,\text{ub}}$$

   $$\boldsymbol{x}_{\text{lb}} \le \boldsymbol{x}(t) \le \boldsymbol{x}_{\text{ub}}$$

   $$\boldsymbol{u}_{\text{lb}} \le \boldsymbol{u}(t) \le \boldsymbol{u}_{\text{ub}}$$

Problems in the literature often write mixed equalities and one-sided inequalities. Equivalently, they can be expressed in **double-bounded** form as shown below:

| Constraint Condition | Double-Bounded Form |
| -------------------- | ------------------- |
| $g \le 0$ | $-\infty \le g \le 0$ |
| $g = 0$ | $0 \le g \le 0$ |
| $g \ge 0$ | $0 \le g \le \infty$ |
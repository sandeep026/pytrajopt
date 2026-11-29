*Note: `pytrajopt` borrows the OCP notation from the DIDO package*

### Variables

A continuous-time OCP in is defined over the following variables:

- **Time:** Initial time $t_0 \in \mathbb{R}^{+}$, final time $t_f \in \mathbb{R}^{+}$, and continuous time $t \in [t_0, t_f]$.
- **States:** Initial state $\boldsymbol{x}_0 \in \mathbb{R}^{n_x}$, final state $\boldsymbol{x}_f \in \mathbb{R}^{n_x}$, and continuous state vector $\boldsymbol{x}(t) \in \mathbb{R}^{n_x}$.
- **Controls:** Continuous control input vector $\boldsymbol{u}(t) \in \mathbb{R}^{n_u}$.

where $n_x$ and $n_u$ are number of state and control inputs.

### Objective Function (Bolza Form)

Minimize the combined running (Lagrange $(L \in \mathbb{R})$) and boundary (Mayer $(E \in \mathbb{R})$) cost:

$$\min J = \int_{t_0}^{t_f} L\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr)\,dt + E(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f)$$

### Constraints

The constraints are grouped into 3:

1. **Event constraints** ($ \boldsymbol{e} \in \mathbb{R}^{n_e}$) (boundary conditions on $t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f$, such as initial/final states, mixed boundary terms, or time bounds):

$$\boldsymbol{e}_{\text{lb}} \le \boldsymbol{e}(t_0, t_f, \boldsymbol{x}_0, \boldsymbol{x}_f) \le \boldsymbol{e}_{\text{ub}}$$

2. **Dynamics constraints** ($ \boldsymbol{f} \in \mathbb{R}^{n_x}$) (state evolution over time):

$$0 \leq \dot{\boldsymbol{x}} - \boldsymbol{f}\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr) \leq 0$$

3. **Path constraints** ($ \boldsymbol{h} \in \mathbb{R}^{n_h}$) (conditions enforced across the trajectory domain $t$):

$$\boldsymbol{h}_{\text{lb}} \le \boldsymbol{h}\bigl(t, \boldsymbol{x}(t), \boldsymbol{u}(t)\bigr) \le \boldsymbol{h}_{\text{ub}}$$

4. **Simple bounds** (pure constraints on the variables):

$$
t_{0_{lb}} \leq t_0 \leq t_{0_{ub}}
$$

$$
t_{f_{lb}} \leq t_f \leq t_{f_{ub}}
$$

$$
x_{lb} \leq \boldsymbol{x} \leq x_{ub}
$$

$$
u_{lb} \leq \boldsymbol{u} \leq u_{ub}
$$


Problems in literature often use mixed equalities and one-sided inequalities. Equivalently they can be written in **double-bounded** form as shown in table.

| Constraint Condition | Double-Bounded Form   |
| -------------------- | --------------------- |
| $g \le 0$            | $-\infty \le g \le 0$ |
| $g = 0$              | $0 \le g \le 0$       |
| $g \ge 0$            | $0 \le g \le \infty$  |
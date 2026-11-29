### Direct Multiple Shooting and Collocation

Continuous time is discretized into $n$ intervals with a piecewise-constant control $\mathbf{u}_i$, while discrete states $\mathbf{x}_i$ are defined across $n+1$ nodes:

1. **Objective integral:** Approximated using a left Riemann sum over the $n$ intervals.
2. **Dynamics (ODE):** Enforced via direct multiple shooting or collocation across intervals.
3. **Event and path constraints:** Evaluated point-wise at the discretization nodes.

*Note that the collocation constriant typically implicit can be made to a explicit mutliple shooting constraint via root-finding*

The resulting discrete OCP is:

$$
\min J = \sum_{i=1}^{n} \delta t_i\, L(t_i, \mathbf{x}_i, \mathbf{u}_i) + E(t_1, t_{n+1}, \mathbf{x}_1, \mathbf{x}_{n+1})
$$


$$
\mathbf{e}_{\text{lb}} \leq \mathbf{e}(t_1, t_{n+1}, \mathbf{x}_1, \mathbf{x}_{n+1}) \leq \mathbf{e}_{\text{ub}}
$$

$$
\mathbf{x}_{i+1} = \mathbf{\Phi}(t_i, \mathbf{x}_i, \mathbf{u}_i)
$$

or

$$
\mathbf{F}(\mathbf{x}_{i+1}, \mathbf{x}_i, \mathbf{u}_i) = \mathbf{0}
$$

$$
\mathbf{h}_{\text{lb}} \leq \mathbf{h}(t_i, \mathbf{x}_i, \mathbf{u}_i) \leq \mathbf{h}_{\text{ub}}
$$

Here are the definitions using $\mathbf{p}$ for the controls and interval endpoints on step $i$ (from $t_i$ to $t_{i+1}$), with $\mathbf{f}_s$ scaled by the step duration $(t_{i+1} - t_i)$ and each equation on its own `$$ ... $$` line:

The scaled ode discretization leads to same set of constraints as that of the unscaled ode. Scaling is done from point of implementation in code to reuse objects.

**Parameter / segment vector $\mathbf{p}$:**

$$\mathbf{p} = \bigl[\mathbf{u},\, t_i,\, t_{i+1}\bigr]$$

**Scaled dynamics $\mathbf{f}_s$:**

$$\mathbf{f}_s(\tau, \mathbf{x}, \mathbf{p}) = (t_{i+1} - t_i)\,\mathbf{f}(\tau, \mathbf{x}, \mathbf{p})$$

**Forward Euler:**

$$\mathbf{x}_{i+1} - \mathbf{x}_i - \mathbf{f}_s(0, \mathbf{x}_i, \mathbf{p})=0$$

**Backward Euler:**

$$\mathbf{x}_{i+1} - \mathbf{x}_i - \mathbf{f}_s(1, \mathbf{x}_{i+1}, \mathbf{p})=0$$

**Explicit Midpoint:**

$$\mathbf{x}_m = \mathbf{x}_i + 0.5\,\mathbf{f}_s(0, \mathbf{x}_i, \mathbf{p})$$

$$\mathbf{x}_{i+1} - \mathbf{x}_i - \mathbf{f}_s(0.5, \mathbf{x}_m, \mathbf{p})=0$$

**Trapezoidal:**

$$\mathbf{x}_{i+1} - \mathbf{x}_i - 0.5\bigl(\mathbf{f}_s(0, \mathbf{x}_i, \mathbf{p}) + \mathbf{f}_s(1, \mathbf{x}_{i+1}, \mathbf{p})\bigr)=0$$

**Hermite-Simpson:**

$$\mathbf{x}_m = 0.5(\mathbf{x}_i + \mathbf{x}_{i+1}) + \frac{1}{8}\bigl(\mathbf{f}_s(0, \mathbf{x}_i, \mathbf{p}) - \mathbf{f}_s(1, \mathbf{x}_{i+1}, \mathbf{p})\bigr)$$

$$\mathbf{x}_{i+1} - \mathbf{x}_i - \frac{1}{6}\bigl(\mathbf{f}_s(0, \mathbf{x}_i, \mathbf{p}) + 4\,\mathbf{f}_s(0.5, \mathbf{x}_m, \mathbf{p}) + \mathbf{f}_s(1, \mathbf{x}_{i+1}, \mathbf{p})\bigr)=0$$

**RK4:**

$$\mathbf{k}_1 = \mathbf{f}_s(0, \mathbf{x}_i, \mathbf{p})$$

$$\mathbf{k}_2 = \mathbf{f}_s\!\left(0.5, \mathbf{x}_i + 0.5\,\mathbf{k}_1, \mathbf{p}\right)$$

$$\mathbf{k}_3 = \mathbf{f}_s\!\left(0.5, \mathbf{x}_i + 0.5\,\mathbf{k}_2, \mathbf{p}\right)$$

$$\mathbf{k}_4 = \mathbf{f}_s(1, \mathbf{x}_i + \mathbf{k}_3, \mathbf{p})$$

$$\mathbf{x}_{i+1} - \mathbf{x}_i - \frac{1}{6}\bigl(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\bigr)=0$$

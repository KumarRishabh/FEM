# Mathematical Note on `nonlinear_FEM.ipynb`

This note explains the finite element method implemented in [nonlinear_FEM.ipynb](/Users/rishabhkumar/FEM/nonlinear_FEM.ipynb) step by step, with the mathematics placed next to the coding decisions.

The notebook solves the one-dimensional viscous Burgers equation

\[
u_t + \left(\frac{u^2}{2}\right)_x - \nu u_{xx} = 0,
\qquad x \in (0,1), \ t > 0,
\]

with homogeneous Dirichlet boundary conditions

\[
u(0,t)=0, \qquad u(1,t)=0,
\]

and initial condition

\[
u(x,0)=\sin(\pi x).
\]

The numerical method is:

- continuous piecewise linear finite elements in space,
- backward Euler in time,
- Picard iteration for the nonlinearity,
- conservative weak form for the flux term.

## 1. Why the equation is written in conservative form

The notebook uses

\[
u_t + \left(\frac{u^2}{2}\right)_x - \nu u_{xx} = 0
\]

instead of

\[
u_t + u\,u_x - \nu u_{xx} = 0.
\]

These are equivalent for smooth solutions because

\[
\left(\frac{u^2}{2}\right)_x = u\,u_x.
\]

The conservative form is useful in finite elements because, after integration by parts, the derivative falls on the test function rather than on the nonlinear quantity. That leads to a cleaner elementwise assembly.

## 2. Spatial mesh and finite element space

The interval \((0,1)\) is divided into `N` uniform elements:

\[
0 = x_0 < x_1 < \cdots < x_N = 1,
\qquad h = x_{i+1}-x_i = \frac{1}{N}.
\]

In code this is:

```python
x = np.linspace(0.0, 1.0, N + 1)
h = x[1] - x[0]
n_nodes = N + 1
```

The finite element space is the standard continuous P1 space:

\[
V_h = \left\{ v_h \in C^0([0,1]) :
v_h|_{[x_e,x_{e+1}]} \text{ is linear on each element},
\ v_h(0)=v_h(1)=0 \right\}.
\]

Each basis function \(\phi_i(x)\) is the usual hat function attached to node \(x_i\). The numerical solution is approximated by

\[
u_h(x,t) = \sum_{j=0}^{N} U_j(t)\,\phi_j(x).
\]

So the unknowns in the code are the nodal values collected in the vector `U`.

## 3. Weak form of the PDE

Take a test function \(v \in V_h\). Multiply the PDE by \(v\) and integrate over \((0,1)\):

\[
\int_0^1 u_t v \, dx
+
\int_0^1 \left(\frac{u^2}{2}\right)_x v \, dx
-
\nu \int_0^1 u_{xx} v \, dx
= 0.
\]

Now integrate by parts.

### 3.1 Convective term

\[
\int_0^1 \left(\frac{u^2}{2}\right)_x v \, dx
=
- \int_0^1 \frac{u^2}{2} v_x \, dx
+ \left[\frac{u^2}{2}v\right]_0^1.
\]

Since the test functions vanish at the Dirichlet boundary, the boundary term is zero, so

\[
\int_0^1 \left(\frac{u^2}{2}\right)_x v \, dx
=
- \int_0^1 \frac{u^2}{2} v_x \, dx.
\]

### 3.2 Diffusion term

\[
-\nu \int_0^1 u_{xx} v \, dx
=
\nu \int_0^1 u_x v_x \, dx
- \nu [u_x v]_0^1.
\]

Again the boundary term vanishes because \(v=0\) at \(x=0,1\), giving

\[
-\nu \int_0^1 u_{xx} v \, dx
=
\nu \int_0^1 u_x v_x \, dx.
\]

### 3.3 Final weak form

The weak form is therefore:

Find \(u_h(t) \in V_h\) such that for every \(v_h \in V_h\),

\[
\int_0^1 (u_h)_t v_h \, dx
- \int_0^1 \frac{u_h^2}{2} (v_h)_x \, dx
+ \nu \int_0^1 (u_h)_x (v_h)_x \, dx = 0.
\]

This is exactly the form encoded in the notebook.

## 4. Basis expansion and matrix form

Choose \(v_h = \phi_i\), the \(i\)-th basis function. Then the semidiscrete system becomes

\[
\sum_j \left(\int_0^1 \phi_j \phi_i \, dx\right) \dot U_j
+ \nu \sum_j \left(\int_0^1 \phi'_j \phi'_i \, dx\right) U_j
+ N_i(U) = 0,
\]

where the nonlinear vector is

\[
N_i(U) =
- \int_0^1 \frac{u_h^2}{2}\,\phi_i' \, dx.
\]

This leads to the matrix system

\[
M \dot U + \nu K U + N(U) = 0,
\]

where

\[
M_{ij} = \int_0^1 \phi_j \phi_i \, dx,
\qquad
K_{ij} = \int_0^1 \phi_j' \phi_i' \, dx.
\]

These are the mass and stiffness matrices.

## 5. Local element matrices

On an element \(I_e = [x_e, x_{e+1}]\), the P1 basis functions are linear. Their derivatives are constant:

\[
\phi_1' = -\frac{1}{h}, \qquad \phi_2' = \frac{1}{h}.
\]

That is why the code defines

```python
dphi = np.array([-1.0 / h, 1.0 / h])
```

### 5.1 Local mass matrix

For linear elements on a uniform interval,

\[
M^{(e)} =
\int_{x_e}^{x_{e+1}}
\begin{bmatrix}
\phi_1 \phi_1 & \phi_2 \phi_1 \\
\phi_1 \phi_2 & \phi_2 \phi_2
\end{bmatrix}
dx
=
\frac{h}{6}
\begin{bmatrix}
2 & 1 \\
1 & 2
\end{bmatrix}.
\]

This matches:

```python
M_local = (h / 6.0) * np.array([[2.0, 1.0],
                                [1.0, 2.0]])
```

### 5.2 Local stiffness matrix

Because the derivatives are constant on each element,

\[
K^{(e)} =
\int_{x_e}^{x_{e+1}}
\begin{bmatrix}
\phi_1' \phi_1' & \phi_2' \phi_1' \\
\phi_1' \phi_2' & \phi_2' \phi_2'
\end{bmatrix}
dx
=
\frac{1}{h}
\begin{bmatrix}
1 & -1 \\
-1 & 1
\end{bmatrix}.
\]

This is exactly:

```python
K_local = (1.0 / h) * np.array([[1.0, -1.0],
                                [-1.0, 1.0]])
```

## 6. Assembly of global matrices

The function

```python
def assemble_mass_and_stiffness():
```

creates full global matrices `M` and `K` of size `(n_nodes, n_nodes)`.

For each element:

1. Identify its two global nodes:
   \[
   [e, e+1].
   \]
2. Add the local matrix entries into the corresponding global positions.

In formulas, if \(A,B\) are global node indices and \(a,b\) are local indices, then

\[
M_{AB} \mathrel{+}= M^{(e)}_{ab},
\qquad
K_{AB} \mathrel{+}= K^{(e)}_{ab}.
\]

Because each basis function overlaps only with nearby basis functions, the global matrices are sparse, even though the notebook stores them as dense NumPy arrays for simplicity.

## 7. The nonlinear vector \(N(U)\)

The notebook does not build a nonlinear matrix. Instead it builds the vector

\[
N_i(U) = -\int_0^1 \frac{u_h^2}{2}\,\phi_i' \, dx.
\]

This is done in

```python
def assemble_nonlinear_vector(U):
```

### 7.1 Elementwise approximation

On a single element \(I_e = [x_e, x_{e+1}]\), the code approximates \(u_h\) at the midpoint by averaging the endpoint values:

\[
u_h(x_{e+\frac12}) \approx \frac{U_e + U_{e+1}}{2}.
\]

In code:

```python
u_mid = 0.5 * (U[elem] + U[elem + 1])
```

The physical flux is

\[
f(u)=\frac{u^2}{2},
\]

so the midpoint flux is approximated by

\[
f(u_h(x_{e+\frac12})) \approx \frac{u_{\text{mid}}^2}{2}.
\]

In code:

```python
flux_mid = 0.5 * u_mid**2
```

Since \(\phi_i'\) is constant on the element, midpoint quadrature gives

\[
-\int_{I_e} f(u_h)\,\phi_i' \, dx
\approx
- f(u_{\text{mid}})\,\phi_i' \, h.
\]

That is exactly the line

```python
Nvec[nodes[a]] += -flux_mid * dphi[a] * h
```

### 7.2 Why the sign is negative

The negative sign comes from integration by parts:

\[
\int \left(\frac{u^2}{2}\right)_x \phi_i \, dx
=
- \int \frac{u^2}{2}\phi_i' \, dx.
\]

So the code is faithfully assembling the conservative weak form.

## 8. Boundary conditions

The PDE imposes

\[
u(0,t)=u(1,t)=0.
\]

The notebook enforces these boundary conditions strongly with

```python
def apply_dirichlet(A, b, left_value=0.0, right_value=0.0):
```

The procedure is:

1. Zero out the first row and column.
2. Put a `1` on the diagonal entry `(0,0)`.
3. Set the first right-hand-side entry to the boundary value.
4. Repeat at the last node.

Algebraically, this replaces the original equations at the boundary nodes by

\[
U_0 = 0, \qquad U_N = 0.
\]

This is the standard strong imposition used in many introductory FEM codes.

## 9. Initial condition

The notebook chooses

\[
u(x,0)=\sin(\pi x),
\]

via

```python
def initial_condition(x):
    return np.sin(np.pi * x)
```

Then it samples this function at mesh nodes:

```python
U = initial_condition(x)
```

and explicitly enforces the boundary values:

```python
U[0] = 0.0
U[-1] = 0.0
```

So `U` is the initial nodal coefficient vector for the finite element solution.

## 10. Time discretization: backward Euler

Starting from

\[
M \dot U + \nu K U + N(U) = 0,
\]

the notebook uses backward Euler:

\[
\dot U(t^{n+1}) \approx \frac{U^{n+1}-U^n}{\Delta t}.
\]

Substituting gives

\[
M \frac{U^{n+1}-U^n}{\Delta t}
+ \nu K U^{n+1}
+ N(U^{n+1}) = 0.
\]

Rearranging,

\[
\left(\frac{M}{\Delta t} + \nu K\right)U^{n+1}
=
\frac{M}{\Delta t}U^n - N(U^{n+1}).
\]

This is nonlinear because of \(N(U^{n+1})\).

In the code, the linear part is:

```python
A = M / dt + nu * K
b = M @ (U_old / dt) - Nvec
```

So `A` corresponds to \(\frac{M}{\Delta t} + \nu K\), and `b` corresponds to the right-hand side.

## 11. Picard iteration for the nonlinearity

Because the equation is nonlinear, the notebook solves each time step by Picard iteration.

### 11.1 The idea

Suppose \(U^{n+1}\) is the unknown at the new time level. Instead of solving the nonlinear equation directly, introduce iterates

\[
U^{(0)}, U^{(1)}, U^{(2)}, \dots
\]

and compute

\[
\left(\frac{M}{\Delta t} + \nu K\right) U^{(k+1)}
=
\frac{M}{\Delta t} U^n - N(U^{(k)}).
\]

So the nonlinear vector is evaluated using the previous Picard iterate, which turns the problem into a linear solve at each inner iteration.

### 11.2 What the code does

At the start of each time step:

```python
U_old = U.copy()
U_iter = U_old.copy()
```

This means the initial guess for \(U^{n+1}\) is simply the old solution \(U^n\).

Then inside the Picard loop:

```python
Nvec = assemble_nonlinear_vector(U_iter)
A = M / dt + nu * K
b = M @ (U_old / dt) - Nvec
A_bc, b_bc = apply_dirichlet(A, b, 0.0, 0.0)
U_new = np.linalg.solve(A_bc, b_bc)
```

This is exactly the linearized iteration above.

### 11.3 Convergence test

The code measures the change between consecutive Picard iterates in the infinity norm:

\[
\|U^{(k+1)} - U^{(k)}\|_{\infty}.
\]

In code:

```python
err = np.linalg.norm(U_new - U_iter, ord=np.inf)
```

If

\[
\|U^{(k+1)} - U^{(k)}\|_{\infty} < 10^{-10},
\]

the iteration stops:

```python
if err < picard_tol:
    break
```

The notebook also limits the number of Picard iterations:

```python
max_picard_iter = 50
```

This prevents an infinite loop if convergence fails.

## 12. One time step written out completely

At time level \(t^n \to t^{n+1}\), the code performs the following sequence.

### Step 1: start from the previous solution

\[
U^n \text{ is known.}
\]

Set the first Picard guess

\[
U^{(0)} := U^n.
\]

### Step 2: build the nonlinear vector from the current Picard guess

For each element:

1. compute the midpoint value of the finite element function,
2. compute the midpoint flux \(f(u)=u^2/2\),
3. add the contribution
   \[
   -f(u_{\text{mid}})\phi_i' h
   \]
   to the two nodes of the element.

This produces \(N(U^{(k)})\).

### Step 3: build the linear system

Solve

\[
\left(\frac{M}{\Delta t} + \nu K\right) U^{(k+1)}
=
\frac{M}{\Delta t}U^n - N(U^{(k)}).
\]

### Step 4: enforce the boundary conditions

Replace the boundary equations by

\[
U^{(k+1)}_0 = 0,
\qquad
U^{(k+1)}_N = 0.
\]

### Step 5: solve the system

Use a dense linear solver:

```python
np.linalg.solve(A_bc, b_bc)
```

### Step 6: test Picard convergence

If the difference between old and new iterates is small enough, accept the result. Otherwise repeat from Step 2.

### Step 7: move to the next time level

Once Picard converges,

\[
U^{n+1} := U^{(k_{\text{final}})}.
\]

The new solution is stored and the code advances in time.

## 13. Why the matrices are constant in time

The mass matrix \(M\) and stiffness matrix \(K\) depend only on:

- the mesh,
- the basis functions,
- the viscosity coefficient \(\nu\) only through multiplication outside the assembly.

They do not depend on the current solution \(U\). That is why the notebook assembles them once:

```python
M, K = assemble_mass_and_stiffness()
```

and reuses them for every time step.

Only the nonlinear vector changes from one Picard iteration to the next.

## 14. Interpretation of the parameters

The notebook chooses:

```python
N = 100
nu = 0.0001
dt = 1e-3
T = 0.5
```

These mean:

- `N = 100`: the domain is split into 100 elements,
- `nu = 0.0001`: very small viscosity, so the solution is close to convection-dominated behavior,
- `dt = 1e-3`: time step size,
- `T = 0.5`: final simulation time.

Small viscosity often makes standard Galerkin discretizations oscillatory near sharp layers or fronts. That helps explain why the notebook contains a placeholder for `SUPG implementation`: SUPG is a stabilization method often added for convection-dominated problems.

## 15. Why the code stores all solutions

The lists

```python
solutions = [U.copy()]
times = [0.0]
```

are used to save the full time history. After each time step, the code appends the new solution and the new time. This makes it possible to:

- plot the initial and final profiles,
- build the space-time surface plot.

Without these lists, only the last solution would remain.

## 16. Visualization section

The notebook ends with two plots.

### 16.1 Final profile

It compares:

- the initial condition `solutions[0]`,
- the final state `solutions[-1]`.

This helps show how the PDE evolves over time.

### 16.2 Space-time surface

The arrays

```python
X, Tgrid = np.meshgrid(x, times)
Ugrid = np.array(solutions)
```

organize the data so that the numerical solution can be plotted as a surface over the \((x,t)\)-plane. This gives a qualitative picture of transport and diffusion.

## 17. What each main function means mathematically

### `assemble_mass_and_stiffness()`

Builds the matrices

\[
M_{ij} = \int \phi_j \phi_i \, dx,
\qquad
K_{ij} = \int \phi_j' \phi_i' \, dx.
\]

### `assemble_nonlinear_vector(U)`

Builds the nonlinear vector

\[
N_i(U) = -\int \frac{u_h^2}{2}\phi_i' \, dx
\]

using midpoint quadrature on each element.

### `apply_dirichlet(A, b, left_value, right_value)`

Replaces the first and last algebraic equations so the boundary nodal values are fixed.

### `initial_condition(x)`

Defines the nodal data at \(t=0\):

\[
U_i(0) = \sin(\pi x_i).
\]

## 18. Summary of the full algorithm

The notebook implements the following numerical method:

1. Build a uniform mesh on \([0,1]\).
2. Construct continuous piecewise linear basis functions.
3. Assemble the global mass matrix \(M\) and stiffness matrix \(K\).
4. Interpolate the initial condition at the nodes.
5. For each time step:
6. Start a Picard iteration with the previous time solution as the initial guess.
7. Assemble the nonlinear conservative flux vector from the current Picard iterate.
8. Solve the linear backward Euler system with Dirichlet boundary conditions.
9. Check Picard convergence.
10. Accept the converged iterate as the next time solution.
11. Store the solution for later plotting.
12. Plot the final profile and the full space-time evolution.

In compact matrix form, the core update is:

\[
\left(\frac{M}{\Delta t} + \nu K\right) U^{(k+1)}
=
\frac{M}{\Delta t} U^n - N(U^{(k)}),
\]

followed by strong enforcement of boundary values and repeated until the Picard iteration converges.

## 19. Mathematical remarks on accuracy and limitations

This notebook is a clear teaching implementation, but it also has some important numerical implications.

### 19.1 Space discretization

Continuous P1 elements are first-order accurate in the energy norm and are the standard introductory choice.

### 19.2 Time discretization

Backward Euler is first-order accurate in time and unconditionally stable for linear diffusion problems. It is robust, but numerically dissipative.

### 19.3 Nonlinear iteration

Picard iteration is simple and robust, but it can converge slowly compared with Newton's method, especially when the nonlinearity is strong.

### 19.4 Quadrature

The nonlinear term is approximated with midpoint quadrature. This keeps the implementation simple, but it is an additional approximation beyond the finite element discretization itself.

### 19.5 Convection-dominated regime

Because \(\nu\) is very small, the problem may develop steep gradients. Standard Galerkin FEM can then exhibit oscillations. This is exactly the setting where stabilization methods such as SUPG are commonly introduced.

## 20. Note on the unfinished SUPG cell

The second cell in [nonlinear_FEM.ipynb](/Users/rishabhkumar/FEM/nonlinear_FEM.ipynb) contains only:

```python
### SUPG implementation
```

So the notebook currently implements the standard Galerkin method, not SUPG. In other words, the code you have now is the unstabilized baseline method for viscous Burgers in conservative weak form.

## 21. Final interpretation

At a high level, the notebook is doing exactly this:

- represent the solution by nodal coefficients in a P1 finite element basis,
- translate the PDE into a weak integral equation,
- replace the integrals by elementwise matrix and vector contributions,
- march in time with backward Euler,
- handle the nonlinearity by fixed-point iteration,
- impose the boundary data strongly,
- visualize the resulting numerical solution.

That is the full mathematical meaning of the code.

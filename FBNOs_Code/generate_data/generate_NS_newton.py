"""Reference solutions of the 2D steady incompressible Navier-Stokes equations on the unit square.

    -Laplace(u) + (u . grad) u + grad(p) = f,   div(u) = 0,   u = 0 on the boundary.

The force f is a pair of Gaussian random fields sampled on a rectangular grid; the solution is
returned on a N_m_dim x N_m_dim grid (axis 0 = y, axis 1 = x, matching np.meshgrid(xx, yy)).
"""

import numpy as np
from ngsolve import (BilinearForm, CoefficientFunction, GridFunction, H1, InnerProduct,
                     LinearForm, Mesh, VectorH1, dx, div, grad, unit_square)
from scipy.interpolate import RegularGridInterpolator as RGI

from generate_data_2d import seeded

# ---------------------------------------------------------------------------------------------
# Force interpolation space.
#
# The force is a *datum* sampled on an Nf x Nf grid (101 x 101 in the notebooks; the smoke test at
# the bottom of this file uses 41 x 41). It has to be interpolated onto every degree of freedom of
# the space it is represented in. An order-3 VectorH1 has 10 dofs per component
# (1 vertex + 2 edge + 1 cell interior), so writing only the vertex dofs (the legacy behaviour)
# leaves 18 of the 20 dofs at zero: the resulting force equals the sampled values at the mesh
# vertices and drops back to zero at 1/3 and 2/3 of every edge, i.e. it is NOT the interpolant of
# the random field and the reference solution is the solution of a different problem.
#
# The force is therefore represented in a P1 space (one dof per vertex per component), for which
# the vertex assignment below IS the exact nodal interpolant. The velocity/pressure space stays
# at order 3/2, so the accuracy of the reference solution is unaffected.
# ---------------------------------------------------------------------------------------------
FORCE_ORDER = 1

# Diagnostics of every solve that did not reach tol (empty for a fully converged data set).
# _UNCONVERGED  : energy norm of the last Newton update of each non-converged solve
# _TOTAL_SOLVES : total number of solves attempted, used for the end-of-batch summary
_UNCONVERGED = []
_TOTAL_SOLVES = [0]


def convergence_report(strict=False):
    """Summary of the reference-solve convergence for the data generated so far.

    A non-converged Newton solve is silently returned as the reference solution, which would make
    the benchmark ill-defined. Call this after generating a batch (``_solve`` already does) and
    check the printed count; ``strict=True`` raises instead of warning.
    """
    n_bad, n_all = len(_UNCONVERGED), _TOTAL_SOLVES[0]
    if n_bad:
        msg = (f"[warn] {n_bad}/{n_all} reference NS solves did not reach tol; "
               f"the returned iterates are used as ground truth (worst energy norm "
               f"{max(_UNCONVERGED):.3e}). Re-run with a larger max_iter before reporting results.")
        if strict:
            raise RuntimeError(msg)
        print(msg)
    else:
        print(f"[converged] all {n_all} reference NS solves reached tol")
    return n_bad, n_all

NF_REFINE = 5
mesh = Mesh(unit_square.GenerateMesh(maxh=2))
for _ in range(NF_REFINE):
    mesh.Refine()

V = VectorH1(mesh, order=3, dirichlet="bottom|right|top|left")   # velocity
Q = H1(mesh, order=2)                                            # pressure
X = V * Q
u, p = X.TrialFunction()
v, q = X.TestFunction()

Vf = H1(mesh, order=FORCE_ORDER)                                 # one scalar component of the force

_stokes = (InnerProduct(grad(u), grad(v)) - div(u) * q - div(v) * p - 1e-10 * p * q)

# nonlinear form used by the Newton iteration
a = BilinearForm(X)
a += _stokes * dx
a += (grad(u) * u) * v * dx
a.Assemble()

# linear (Stokes) form
a_linear = BilinearForm(X)
a_linear += _stokes * dx
a_linear.Assemble()


def generate(N, Nt, Nx, alpha=2.5, tau=1.0, sigma=1.0, seed=None, normalize=True):
    """Gaussian random fields on a Nt x Nx grid with an isotropic power-law spectrum."""
    with seeded(seed):
        kt = np.fft.fftfreq(Nt) * Nt
        kx = np.fft.fftfreq(Nx) * Nx
        KT, KX = np.meshgrid(kt, kx, indexing='ij')

        K2 = KT ** 2 + KX ** 2
        spectrum = (K2 + tau ** 2) ** (-alpha / 2.0)
        spectrum[0, 0] = 0.0

        fields = np.zeros((N, Nt, Nx))
        for i in range(N):
            noise = np.random.randn(Nt, Nx) + 1j * np.random.randn(Nt, Nx)
            field_hat = spectrum * noise
            field = np.fft.ifft2(field_hat).real
            if normalize:
                field = sigma * field / (field.std() + 1e-12)
            fields[i] = field

    return fields


def eval_u(ys, x, y, N):
    """Sample the fields ys (N x N) at the points (x, y)."""
    res = np.zeros((ys.shape[0], x.shape[0]))
    xx = np.linspace(0, 1, num=N)
    for i in range(ys.shape[0]):
        res[i] = RGI((xx, xx), ys[i].T, method='linear', bounds_error=False, fill_value=None)((x, y))
    return res


def _force_grid_function(dd):
    """Interpolate the two sampled force components dd (2, npoints) onto all dofs of Vf.

    Each component lives in its own scalar space, so the dof numbering cannot be mixed up and
    the vertex assignment is the complete nodal interpolant (see FORCE_ORDER above).
    """
    f_x = GridFunction(Vf)
    f_y = GridFunction(Vf)
    for vv in mesh.vertices:
        dof = Vf.GetDofNrs(vv)[0]
        f_x.vec.data[dof] = dd[0, vv.nr]
        f_y.vec.data[dof] = dd[1, vv.nr]
    return CoefficientFunction((f_x, f_y))


def _newton_solve(form, f, max_iter=5, tol=1e-10, verbose=False):
    """Newton iteration for form(u) = f. Returns the converged velocity/pressure GridFunction.

    The update is applied before the convergence test, so the returned iterate is the one whose
    residual is reported (the legacy code broke out before applying the last step).
    """
    sol = GridFunction(X)
    sol.vec[:] = 0
    res = sol.vec.CreateVector()
    w = sol.vec.CreateVector()
    err = np.inf

    # Reset a.mat to the linear part: the previous sample left its last Newton linearisation in
    # form.mat, which would otherwise be reused for the first residual of this sample.
    form.Assemble()

    converged = False
    for it in range(max_iter):
        form.Apply(sol.vec, res)
        res.data[:] -= f.vec
        form.AssembleLinearization(sol.vec)
        inv = form.mat.Inverse(X.FreeDofs())
        w.data = inv * res
        sol.vec.data -= w
        # Incremental energy norm of the Newton step: <w, res> = res^T A^{-1} res. It is not the
        # residual norm itself, so print it as such.
        err = float(InnerProduct(w, res))
        if verbose:
            print(f"  Newton iteration {it}: step energy = {err:.3e}")
        if err < tol:
            converged = True
            break

    _TOTAL_SOLVES[0] += 1
    # The default budget is 5 iterations. Without this warning a non-converged solve is
    # returned silently and becomes the reference solution of the benchmark.
    if not converged:
        _UNCONVERGED.append(err)
        print(f"[warn] Newton stopped after {max_iter} iterations without reaching tol="
              f"{tol:.1e} (step energy = {err:.3e}); the returned iterate is used as the reference.")

    return sol


def _sample_solution(sol, N_m_dim, XX, YY):
    U = np.zeros((N_m_dim, N_m_dim))
    V = np.zeros((N_m_dim, N_m_dim))
    P = np.zeros((N_m_dim, N_m_dim))
    for ki in range(N_m_dim):
        for kj in range(N_m_dim):
            mip = mesh(XX[ki, kj], YY[ki, kj])
            U[ki, kj] = sol.components[0](mip)[0]
            V[ki, kj] = sol.components[0](mip)[1]
            P[ki, kj] = sol.components[1](mip)
    return U, V, P


def _solve(f1_data, f2_data, N_m_dim, nonlinear, max_iter, tol, verbose):
    N_f_dim = f1_data.shape[1]
    Nf = f1_data.shape[0]
    xx = np.linspace(0, 1, N_m_dim)
    yy = np.linspace(0, 1, N_m_dim)
    XX, YY = np.meshgrid(xx, yy)

    U_data = np.zeros((Nf, N_m_dim, N_m_dim))
    V_data = np.zeros((Nf, N_m_dim, N_m_dim))
    P_data = np.zeros((Nf, N_m_dim, N_m_dim))

    f_data = np.stack((f1_data, f2_data), axis=1).reshape(-1, N_f_dim, N_f_dim)
    xy = np.zeros((mesh.nv, 2))
    for vv in mesh.vertices:
        xy[vv.nr, :] = vv.point

    form = a if nonlinear else a_linear

    for i in range(Nf):
        features = f_data[2 * i:2 * i + 2]
        dd = eval_u(features, xy[:, 0], xy[:, 1], N_f_dim)
        f1 = _force_grid_function(dd)

        f = LinearForm(X)
        f += f1 * v * dx
        f.Assemble()

        sol = _newton_solve(form, f, max_iter=max_iter, tol=tol, verbose=verbose)
        U_data[i], V_data[i], P_data[i] = _sample_solution(sol, N_m_dim, XX, YY)
        if verbose:
            print(f"solved sample {i + 1}/{Nf}")

    # Summarise only for batch calls; the per-sample loops of the notebooks call this function once
    # per sample, where a one-line summary per sample would drown the log. Call convergence_report()
    # after such a loop to get the total.
    if Nf > 1:
        convergence_report()
    return U_data, V_data, P_data


def ngsolve_nonlinear_NS_2d(f1_data, f2_data, N_m_dim, max_iter=5, tol=1e-10, verbose=False):
    """Solve the nonlinear Navier-Stokes problem for each pair of force samples."""
    return _solve(f1_data, f2_data, N_m_dim, True, max_iter, tol, verbose)


def ngsolve_linear_NS_2d(f1_data, f2_data, N_m_dim, max_iter=5, tol=1e-10, verbose=False):
    """Solve the linear (Stokes) problem for each pair of force samples."""
    return _solve(f1_data, f2_data, N_m_dim, False, max_iter, tol, verbose)


if __name__ == "__main__":
    # quick smoke test: two samples, nonlinear and linear
    Nsamples = 2
    N_f_dim = 41
    N_m_dim = 41
    f1_data = generate(N=Nsamples, Nt=N_f_dim, Nx=N_f_dim, alpha=2.5, seed=0)
    f2_data = generate(N=Nsamples, Nt=N_f_dim, Nx=N_f_dim, alpha=2.5, seed=1)
    U, Vv, P = ngsolve_nonlinear_NS_2d(f1_data, f2_data, N_m_dim, verbose=True)
    print("nonlinear NS:", U.shape, "max|u| =", np.abs(U).max())

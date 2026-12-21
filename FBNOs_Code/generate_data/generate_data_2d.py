import contextlib

import numpy as np
import scipy.sparse
from scipy.sparse.linalg import spsolve


@contextlib.contextmanager
def seeded(seed):
    """Run a block under a fixed numpy seed and restore the caller's global RNG afterwards.

    The legacy implementation called ``np.random.seed(seed)`` and never restored the state,
    so every call silently reset the global RNG stream of the calling notebook (and made the
    training/evaluation splits depend on the order in which the generators were called).
    The draws themselves are left unchanged, so the generated fields stay bit-identical.
    """
    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


# The Dirichlet Laplacian only depends on (nx, ny), so caching it avoids rebuilding a sparse
# matrix of size (nx-2)*(ny-2) for every sample when the solver is called in a loop.
_LAPLACIAN_CACHE = {}


def solve_poisson_2d(f):
    if hasattr(f, "detach"):
        device = f.device
        f_np = f.detach().cpu().numpy()
        return_tensor = True
    else:
        f_np = np.asarray(f)
        return_tensor = False

    original_shape = f_np.shape
    if f_np.ndim == 2:
        f_np = f_np[np.newaxis, :, :]

    batch_size, nx, ny = f_np.shape

    f_np = f_np[:, 1:nx - 1, 1:ny - 1]

    dx = 1 / (nx - 1)
    dy = 1 / (ny - 1)

    A = create_laplacian_matrix_dirichlet(nx, ny, dx, dy)
    A_csc = scipy.sparse.csc_matrix(A)

    u_solutions = []
    for i in range(batch_size):
        f_flat = f_np[i].flatten()
        u_flat = spsolve(-A_csc, f_flat)
        u_sol = np.zeros((nx, ny))
        u_sol[1:nx - 1, 1:ny - 1] = u_flat.reshape(nx - 2, ny - 2)
        u_solutions.append(u_sol)

    u_np = np.array(u_solutions)

    if len(original_shape) == 2:
        u_np = u_np[0]

    if return_tensor:
        import torch
        return torch.from_numpy(u_np).to(device)
    return u_np


def create_laplacian_matrix_dirichlet(nx: int, ny: int, dx: float, dy: float):
    key = (nx, ny, dx, dy)
    if key in _LAPLACIAN_CACHE:
        return _LAPLACIAN_CACHE[key]

    n = (nx - 2) * (ny - 2)
    A = scipy.sparse.lil_matrix((n, n))

    dx2 = dx * dx
    dy2 = dy * dy
    diag_coeff = -2 / dx2 - 2 / dy2
    x_coeff = 1 / dx2
    y_coeff = 1 / dy2

    for i in range(nx - 2):
        for j in range(ny - 2):
            idx = i * (ny - 2) + j
            A[idx, idx] = diag_coeff
            if i > 0:
                A[idx, idx - (ny - 2)] = x_coeff
            if i < nx - 3:
                A[idx, idx + (ny - 2)] = x_coeff
            if j > 0:
                A[idx, idx - 1] = y_coeff
            if j < ny - 3:
                A[idx, idx + 1] = y_coeff

    A = A.tocsr()
    _LAPLACIAN_CACHE[key] = A
    return A


def solve_nonlinear_poisson_2d(f, max_iter: int = 100, tol: float = 1e-8,
                               method: str = 'newton', verbose: bool = False):
    """Solve -Laplace(u) + u^3 = f with homogeneous Dirichlet boundary conditions."""
    if hasattr(f, "detach"):
        device = f.device
        f_np = f.detach().cpu().numpy()
        return_tensor = True
    else:
        f_np = np.asarray(f)
        return_tensor = False

    original_shape = f_np.shape
    if f_np.ndim == 2:
        f_np = f_np[np.newaxis, :, :]

    batch_size, nx, ny = f_np.shape

    f_np = f_np[:, 1:nx - 1, 1:ny - 1]

    dx = 1 / (nx - 1)
    dy = 1 / (ny - 1)

    A_linear = create_laplacian_matrix_dirichlet(nx, ny, dx, dy)

    u_solutions = []
    for i in range(batch_size):
        f_current = f_np[i].flatten()
        if method == 'newton':
            u_flat = solve_newton_method(A_linear, f_current, nx, ny, max_iter, tol, verbose)
        elif method == 'picard':
            u_flat = solve_picard_iteration(A_linear, f_current, nx, ny, max_iter, tol, verbose)
        else:
            raise ValueError("method must be 'newton' or 'picard'")

        u_sol = np.zeros((nx, ny))
        u_sol[1:nx - 1, 1:ny - 1] = u_flat.reshape(nx - 2, ny - 2)
        u_solutions.append(u_sol)

    u_np = np.array(u_solutions)

    if len(original_shape) == 2:
        u_np = u_np[0]

    if return_tensor:
        import torch
        return torch.from_numpy(u_np).to(device)
    return u_np


def solve_newton_method(A_linear, f_flat, nx, ny, max_iter, tol, verbose=False):
    """Newton iteration. Returns the converged iterate and reports its own residual.

    The legacy version did ``break`` *before* applying the last update, so it returned the
    previous iterate and printed a stale residual. The step is now applied before the
    convergence test, and the reported residual always belongs to the returned iterate.
    """
    u = np.zeros(f_flat.shape)
    residual_norm = np.inf
    delta_norm = np.inf

    for _ in range(max_iter):
        residual = -A_linear.dot(u) + u ** 3 - f_flat
        jacobian = -A_linear + scipy.sparse.diags(3 * u ** 2, 0)
        delta_u = spsolve(jacobian, -residual)

        u = u + delta_u
        delta_norm = np.linalg.norm(delta_u)

        # residual of the iterate that is actually returned
        residual_norm = np.linalg.norm(-A_linear.dot(u) + u ** 3 - f_flat)
        if residual_norm < tol and delta_norm < tol:
            break
    else:
        if verbose:
            print(f"Newton's method reached the maximum number of iterations ({max_iter}), "
                  f"final residual: {residual_norm:.2e}")

    return u


def solve_picard_iteration(A_linear, f_flat, nx, ny, max_iter, tol, verbose=False):
    """Picard iteration u_{k+1} = (-Laplace)^{-1} (f - u_k^3).

    Same fix as solve_newton_method: the update is applied before the convergence test, so the
    returned iterate is the one whose residual is reported.
    """
    u = spsolve(-A_linear, f_flat)
    delta_norm = np.inf

    for _ in range(max_iter):
        u_new = spsolve(-A_linear, f_flat - u ** 3)
        delta_norm = np.linalg.norm(u_new - u)
        u = u_new
        if delta_norm < tol:
            break
    else:
        if verbose:
            print(f"Picard iteration reached the maximum number of iterations ({max_iter}), "
                  f"final update norm: {delta_norm:.2e}")

    return u


def generate(
    N, Nt, Nx,
    alpha=2.5,
    tau=1.0,
    sigma=1.0,
    seed=None,
    normalize=True
):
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


if __name__ == "__main__":
    nx, ny = 51, 51
    Lx, Ly = 1.0, 1.0

    x = np.linspace(0, Lx, nx)
    y = np.linspace(0, Ly, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    def exact_solution(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    # f = -Laplace(u) + u^3
    u_exact = exact_solution(X, Y)
    laplacian_u = (-2 * np.pi ** 2) * u_exact
    f_single_nonlinear = -laplacian_u + u_exact ** 3

    u_single_nonlinear = solve_nonlinear_poisson_2d(f_single_nonlinear, verbose=True)
    error_nonlinear = np.max(np.abs(u_single_nonlinear - u_exact))
    print(f"max |u_h - u_exact| for the manufactured solution: {error_nonlinear:.3e}")

    batch_size = 20
    f_batch = generate(N=batch_size, Nt=nx, Nx=ny, seed=0)
    u_batch_nonlinear = solve_nonlinear_poisson_2d(f_batch, method='newton')
    print(f"solved a batch of {batch_size} nonlinear Poisson problems, "
          f"output shape {u_batch_nonlinear.shape}")

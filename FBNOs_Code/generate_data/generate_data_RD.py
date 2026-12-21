import numpy as np

from generate_data_2d import seeded

L = 1.0
T = 1.0


def FD_RD_nonlinear(f, Nd, Nt, Nx, nu1=0.01, nu2=0.1):
    """Explicit finite differences for  u_t = nu1*u_xx + nu2*u^2 + f  on (0,1)x(0,1).

    The legacy implementation had a triple Python loop (Nd*Nt*Nx ~ 1e8 iterations, 1-3 h).
    The scheme is explicit and acts on each grid point independently, so the spatial loop over
    j is vectorised; the arithmetic per grid point is unchanged and the result is bit-identical.
    """
    dx = L / Nx
    dt = T / Nt
    f = np.asarray(f, dtype=float)
    u = np.zeros((Nd, Nt + 1, Nx + 1))

    for n in range(Nt):
        un = u[:, n, :]                                   # (Nd, Nx+1)
        u_next = un.copy()
        reac = nu2 * un[:, 1:Nx] ** 2
        diff = nu1 * (un[:, 2:Nx + 1] - 2 * un[:, 1:Nx] + un[:, 0:Nx - 1]) / (dx ** 2)
        u_next[:, 1:Nx] = un[:, 1:Nx] + dt * reac + dt * diff + dt * f[:, n, 1:Nx]
        u_next[:, 0] = 0.0
        u_next[:, Nx] = 0.0
        u[:, n + 1, :] = u_next

    return u


def FD_RD_linear(f, Nd, Nt, Nx, nu1=0.01):
    """Explicit finite differences for  u_t = nu1*u_xx + f  (same vectorisation as above)."""
    dx = L / Nx
    dt = T / Nt
    f = np.asarray(f, dtype=float)
    u = np.zeros((Nd, Nt + 1, Nx + 1))

    for n in range(Nt):
        un = u[:, n, :]
        u_next = un.copy()
        diff = nu1 * (un[:, 2:Nx + 1] - 2 * un[:, 1:Nx] + un[:, 0:Nx - 1]) / (dx ** 2)
        u_next[:, 1:Nx] = un[:, 1:Nx] + dt * diff + dt * f[:, n, 1:Nx]
        u_next[:, 0] = 0.0
        u_next[:, Nx] = 0.0
        u[:, n + 1, :] = u_next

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

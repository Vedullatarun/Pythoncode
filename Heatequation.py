import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Basic setup
# -----------------------------
alpha = 1.0          # thermal diffusivity
L = 1.0              # domain length (periodic)
nx = 256
dx = L / nx
x = np.linspace(0, L, nx, endpoint=False)

# Time parameters
dt = 1e-4
t_final = 0.1
nt = int(t_final / dt)

# Times (in seconds) at which we want snapshots for plotting
snapshot_times = [0.0, 0.01, 0.02, 0.05, 0.10]

# -----------------------------
# Initial condition
# -----------------------------
def gaussian_initial_condition(x, center=0.5, width=0.05):
    return np.exp(-(x - center)**2 / (2 * width**2))

u0 = gaussian_initial_condition(x)

# Fourier wave numbers
k = 2 * np.pi * np.fft.fftfreq(nx, d=dx)

# -----------------------------
# Solver that stores snapshots
# -----------------------------
def solve_heat_with_fourier_snapshots(u_start, alpha, k, dt, nt, snapshot_times):
    """
    Solve 1D heat equation with Fourier transform and
    return solution at selected times for plotting.
    """
    u = u_start.copy()
    snapshots = {0.0: u_start.copy()}
    snapshot_times = sorted(snapshot_times)
    t = 0.0

    # Ensure t=0 is included
    if 0.0 not in snapshot_times:
        snapshot_times = [0.0] + snapshot_times

    index_next = 1  # index of next snapshot time in list

    for n in range(1, nt + 1):
        # one Fourier step
        u_hat = np.fft.fft(u)
        u_hat *= np.exp(-alpha * k**2 * dt)
        u = np.real(np.fft.ifft(u_hat))

        t = n * dt

        # If we've passed the next requested snapshot time, store it
        if index_next < len(snapshot_times) and t >= snapshot_times[index_next] - 0.5 * dt:
            snapshots[ snapshot_times[index_next] ] = u.copy()
            index_next += 1

        if index_next >= len(snapshot_times):
            # no more snapshots requested; you could break here if you like
            pass

    return snapshots

snapshots = solve_heat_with_fourier_snapshots(u0, alpha, k, dt, nt, snapshot_times)

# Sort times for consistent plotting
times_sorted = sorted(snapshots.keys())

# -----------------------------
# 1) Spatial profiles at several times
# -----------------------------
plt.figure(figsize=(7, 4))
for t in times_sorted:
    plt.plot(x, snapshots[t], label=f"t = {t:.2f} s")
plt.xlabel("x")
plt.ylabel("u(x,t)")
plt.title("Heat diffusion snapshots over time")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 2) Space–time heat map (x vs t)
# -----------------------------
# Build matrix: rows = time, columns = space
U_mat = np.array([snapshots[t] for t in times_sorted])

plt.figure(figsize=(7, 4))
extent = [x[0], x[-1], times_sorted[0], times_sorted[-1]]
plt.imshow(U_mat, aspect='auto', origin='lower', extent=extent, cmap='inferno')
plt.colorbar(label="u(x,t)")
plt.xlabel("x")
plt.ylabel("t")
plt.title("Heat equation solution as space–time map")
plt.tight_layout()
plt.show()

# -----------------------------
# 3) Time series at a fixed
# -----------------------------
center_index = nx // 2   # index of the spatial midpoint
u_center = [snapshots[t][center_index] for t in times_sorted]

plt.figure(figsize=(6, 4))
plt.plot(times_sorted, u_center, marker='o')
plt.xlabel("t")
plt.ylabel("u at x = L/2")
plt.title("Temperature at rod center vs time")
plt.tight_layout()
plt.show()

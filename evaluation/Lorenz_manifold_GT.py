import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import eig

"""
Look at actual continuation methods like here https://arxiv.org/abs/2104.12261
"""
# Lorenz system parameters
sigma = 10.0
rho = 28.0
beta = 8.0 / 3.0

# Lorenz system ODEs
def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

# Equilibrium points of the Lorenz system
origin = np.array([0, 0, 0])

# Jacobian matrix of the Lorenz system at a point
def jacobian(x, y, z):
    return np.array([[-sigma, sigma, 0],
                     [rho - z, -1, -x],
                     [y, x, -beta]])

# Compute eigenvalues and eigenvectors at equilibrium points
def compute_eigen(equilibrium):
    J = jacobian(*equilibrium)
    eigenvalues, eigenvectors = eig(J)
    return eigenvalues, eigenvectors

# Integrate the Lorenz system to compute manifolds
def compute_trajectory(starting_point, time_span, num_points=10000):
    t_eval = np.linspace(time_span[0], time_span[1], num_points)
    sol = solve_ivp(lorenz, time_span, starting_point, t_eval=t_eval)
    return sol.y

# Function to generate a grid of initial conditions in the plane spanned by eigenvectors
def generate_grid_initial_conditions(eigenvectors, n_conditions=100, perturbation_size=1.5):
    v1 = eigenvectors[0]  # First stable/unstable eigenvector
    v2 = eigenvectors[1]  # Second stable/unstable eigenvector
    initial_conditions = []
   
    # Create a grid of initial conditions in the plane spanned by v1 and v2
    for i in np.linspace(-perturbation_size, perturbation_size, n_conditions):
        for j in np.linspace(-perturbation_size, perturbation_size, n_conditions):
            perturbation = i * v1 + j*5 * v2
            initial_conditions.append(origin + perturbation)
    
    return initial_conditions

# Create figure
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot Lorenz attractor for context (shorter time span)
initial_state = [1.0, 1.0, 1.0]
t_span = (0, 500)  # Shorter time span to visualize attractor
t_eval = np.linspace(t_span[0], t_span[1], 50000)
sol = solve_ivp(lorenz, t_span, initial_state, t_eval=t_eval)
ax.plot(sol.y[0], sol.y[1], sol.y[2], lw=0.5, color='gray', label="Attractor")

lorenz_attractor = sol.y

# Save the Lorenz attractor
np.save("lorenz_attractor_for_manifolds.npy", lorenz_attractor)

# Compute eigenvalues and eigenvectors at the origin
eigenvalues_origin, eigenvectors_origin = compute_eigen(origin)

# Extract stable and unstable eigenvectors (negative and positive real part eigenvalues)
stable_eigenvectors_origin = [eigenvectors_origin[:, i] for i in range(3) if np.real(eigenvalues_origin[i]) < 0]
unstable_eigenvectors_origin = [eigenvectors_origin[:, i] for i in range(3) if np.real(eigenvalues_origin[i]) > 0]

# Generate multiple initial conditions in the stable eigenvector plane
initial_conditions_stable = generate_grid_initial_conditions(stable_eigenvectors_origin, n_conditions=10)

# Plot stable manifold trajectories (integrated backwards in time)
stable_manifold = []
for initial_condition in initial_conditions_stable:
    traj = compute_trajectory(initial_condition, (0, -0.12))  # Integrate backward for stable manifold
    ax.plot(traj[0], traj[1], traj[2], color='blue', lw=0.8, label="Stable Manifold")
    stable_manifold.append(traj)

# Save the stable manifold
np.save("stable_manifold_lorenz.npy", stable_manifold)

# Generate initial conditions along the unstable eigenvectors
initial_conditions_unstable = [origin + 0.1 * (np.random.rand()*2-1) *vec for vec in unstable_eigenvectors_origin for k in range(2)]

# Plot unstable manifold trajectories (integrated forwards in time)
unstable_manifold = []
for initial_condition in initial_conditions_unstable:
    traj = compute_trajectory(initial_condition, (0, 22))  # Integrate forward for unstable manifold
    ax.plot(traj[0], traj[1], traj[2], color='red', lw=0.8, label="Unstable Manifold")
    unstable_manifold.append(traj)
# Set axis limits to usual values for Lorenz attractor visibility
ax.set_xlim([-20, 20])
ax.set_ylim([-30, 30])
ax.set_zlim([0, 50])
np.save("unstable_manifold_lorenz.npy", unstable_manifold)


ax.set_title("Lorenz Attractor with Stable and Unstable Manifolds (Short Timespan)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

plt.show()


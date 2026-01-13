import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from math import sin, cos, pi
import os 

W1_HZ = 60.0
W2_HZ = 50.0

w1 = W1_HZ * 2 * pi
w2 = W2_HZ * 2 * pi

# Constants for Animation
g = 9.81
l = 1.0
A = 0.05
dt = 0.002  # Time step
duration = 5.0 # Seconds

# Initial Conditions
theta_0 = 0.1
v_0 = 0.0
delta = 1e-4 # Initial perturbation

# Physical Model
def get_pivot_acceleration(t):
    return -A * ((w1**2) * sin(w1 * t) + (w2**2) * sin(w2 * t))

def system_dynamics(state, t):
    theta, v = state
    d_theta = v
    
    # a double dot
    a_ddot = get_pivot_acceleration(t)
    
    # Acceleration
    d_v = ((g / l) + (a_ddot / l)) * sin(theta)
    
    return np.array([d_theta, d_v])

# RK3 step
def rk4_step(state, t, dt):
    k1 = system_dynamics(state, t)
    k2 = system_dynamics(state + 0.5*dt*k1, t + 0.5*dt)
    k3 = system_dynamics(state + 0.5*dt*k2, t + 0.5*dt)
    k4 = system_dynamics(state + dt*k3, t + dt)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

# Trajectory
times = np.arange(0, duration, dt)
steps = len(times)

# Arrays to store history
traj_main = np.zeros((steps, 2)) 
traj_pert = np.zeros((steps, 2)) 

# Set initial states
state_main = np.array([theta_0, v_0])
state_pert = np.array([theta_0 + delta, v_0])

print(f"Simulating {steps} steps...")
for i, t in enumerate(times):
    traj_main[i] = state_main
    traj_pert[i] = state_pert
    
    state_main = rk4_step(state_main, t, dt)
    state_pert = rk4_step(state_pert, t, dt)

# --- Animation Setup ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8), gridspec_kw={'height_ratios': [2, 1]})

# Subplot 1: The Pendulum Visual
ax1.set_xlim(-2, 2)
ax1.set_ylim(-2, 2)
ax1.set_aspect('equal')
ax1.grid(True)
ax1.set_title(f"Parametric Pendulum (A={A}, w1={W1_HZ}Hz, w2={W2_HZ}Hz)")

# Pivot point, it should move up and down
pivot_main, = ax1.plot([], [], 'ko', markersize=5)

# Rods
line_main, = ax1.plot([], [], 'b-', lw=2, label='Main')
line_pert, = ax1.plot([], [], 'r--', lw=1, alpha=0.7, label='Perturbed')

# Mass
bob_main, = ax1.plot([], [], 'bo', markersize=10)
bob_pert, = ax1.plot([], [], 'ro', markersize=6, alpha=0.7)

ax1.legend(loc='upper right')

# Subplot 2: Divergence Plot
ax2.set_xlim(0, duration)
ax2.set_ylim(1e-5, 10)
ax2.set_yscale('log')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('|Difference| (Log Scale)')
ax2.set_title("Divergence of Trajectories")
ax2.grid(True)

trace_diff, = ax2.plot([], [], 'k-', lw=1.5)

# a(t) = A * (sin(w1*t) + sin(w2*t))
pivot_y = A * (np.sin(w1 * times) + np.sin(w2 * times))

def init():
    line_main.set_data([], [])
    line_pert.set_data([], [])
    bob_main.set_data([], [])
    bob_pert.set_data([], [])
    pivot_main.set_data([], [])
    trace_diff.set_data([], [])
    return line_main, line_pert, bob_main, bob_pert, pivot_main, trace_diff

def update(frame):
    idx = frame * 4  # Speed
    if idx >= steps: idx = steps - 1
    
    # 1. Physics Coordinates
    # Main Pendulum
    th1 = traj_main[idx, 0]
    py = pivot_y[idx] # Pivot moves vertically!
    
    x1 = l * sin(th1)
    y1 = py + l * cos(th1) # Hanging down from pivot
    
    # Perturbed Pendulum
    th2 = traj_pert[idx, 0]
    x2 = l * sin(th2)
    y2 = py + l * cos(th2)
    
    # 2. Update Artists
    pivot_main.set_data([0], [py])
    
    line_main.set_data([0, x1], [py, y1])
    bob_main.set_data([x1], [y1])
    
    line_pert.set_data([0, x2], [py, y2])
    bob_pert.set_data([x2], [y2])
    
    # 3. Update Graph
    diff = np.abs(traj_main[:idx, 0] - traj_pert[:idx, 0])
    # Avoid log(0)
    diff[diff == 0] = 1e-9
    
    trace_diff.set_data(times[:idx], diff)
    
    return line_main, line_pert, bob_main, bob_pert, pivot_main, trace_diff

# Create the animation object
ani = animation.FuncAnimation(fig, update, frames=steps//4, init_func=init, blit=True, interval=20)

# Save the Animation as gif
output_folder = "simulations"
file_name = "pendulum_chaos.gif"

# Create directory if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"Created folder: {output_folder}")

output_path = os.path.join(output_folder, file_name)

print(f"Saving animation to {output_path}...")
print("This may take a minute depending on duration...")

# fps=30 creates a smooth playback
writer = animation.PillowWriter(fps=30) 
ani.save(output_path, writer=writer)

print('Finished!!!!!!!!!!!')
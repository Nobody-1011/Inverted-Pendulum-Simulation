import taichi as ti
from taichi.math import pi, sin, cos, sqrt, log, max, min, floor
import numpy as np

ti.init(arch=ti.gpu)

dim = 1024

# Parameters
amplitude = 0.0075  
FREQ_RANGE_START = 50  # Hz
FREQ_RANGE_END = 200   # Hz

# Convert to angular frequency
w_start = FREQ_RANGE_START * 2 * pi
w_end = FREQ_RANGE_END * 2 * pi

# time step length
h = 1.0 / (40.0 * (w_end / (2*pi))) 

g_const = 9.81
l = 1.0   # Normalized pendulum
delta = 1e-6  # perturbation for initial condition

# For Visualization
VISUAL_STEPS = 100       
N_STEPS_FOR_STATS = 2000  
MIN_L = -0.5   
MAX_L = 0.5    

# --- Taichi Fields ---
pend = ti.Vector.field(4, ti.f32, (dim, dim))   
time = ti.field(ti.f32, (dim, dim))             
amps = ti.field(ti.f32, (dim, dim))             

lyapunov = ti.field(dtype=ti.f32, shape=(dim, dim))         
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(dim, dim)) 

freqs = ti.Vector.field(2, dtype=ti.f32, shape=(dim, dim))
freq_sweep_coeffs = np.linspace(w_start, w_end, dim, dtype=np.float32)
freq_coeffs_ti = ti.field(ti.f32, dim)
freq_coeffs_ti.from_numpy(freq_sweep_coeffs)

max_lyapunov_val = ti.field(ti.f32, shape=())

# UI
window = ti.ui.Window("Lyapunov Map: Red(Chaos) vs Blue(Stable)", res=(dim, dim))
canvas = window.get_canvas()
gui = window.get_gui()

# Initialization
@ti.kernel
def initialize_fields(initial_theta: ti.f32, initial_v: ti.f32):
    for i, j in pend:
        amps[i, j] = amplitude
        freqs[i, j][0] = freq_coeffs_ti[i]
        freqs[i, j][1] = freq_coeffs_ti[j]
        
        # For selected pendulum
        pend[i, j][0] = initial_theta + (ti.random(ti.f32) - 0.5) * 1e-4
        pend[i, j][2] = initial_v
        # For perturbated pendulum
        pend[i, j][1] = pend[i, j][0] + delta
        pend[i, j][3] = initial_v
        
        lyapunov[i, j] = 0.0
        time[i, j] = 0.0

# Physical Settings
@ti.func
def torque_unit(t: ti.f32, i: ti.i32, j: ti.i32):
    w1 = freqs[i, j][0]
    w2 = freqs[i, j][1]
    A = amps[i, j]
    return -A * ((w1**2) * sin(w1 * t) + (w2**2) * sin(w2 * t))

@ti.func
def acc(x: ti.f32, t: ti.f32, i: ti.i32, j: ti.i32):
    return (g_const/l - torque_unit(t, i, j)/l) * sin(x)

@ti.func
def rk4_step(x: ti.f32, y: ti.f32, t: ti.f32, i: ti.i32, j: ti.i32, dt: ti.f32) -> ti.template():
    k1v = acc(x, t, i, j)
    k1x = y
    
    k2v = acc(x + 0.5*dt*k1x, t + 0.5*dt, i, j)
    k2x = y + 0.5*dt*k1v
    
    k3v = acc(x + 0.5*dt*k2x, t + 0.5*dt, i, j)
    k3x = y + 0.5*dt*k2v
    
    k4v = acc(x + dt*k3x, t + dt, i, j)
    k4x = y + dt*k3v
    
    x_new = x + (dt/6.0)*(k1x + 2*k2x + 2*k3x + k4x)
    y_new = y + (dt/6.0)*(k1v + 2*k2v + 2*k3v + k4v)
    
    return x_new, y_new

@ti.kernel
def le_step(step_i: ti.i32):
    current_h = h
    t = ti.f32(step_i) * current_h
    
    for i, j in pend:
        # For Selected Trajectory:
        x1, y1 = pend[i, j][0], pend[i, j][2]
        x1_new, y1_new = rk4_step(x1, y1, t, i, j, current_h)
        
        # For perturbated Trajectory:
        x2, y2 = pend[i, j][1], pend[i, j][3]
        x2_new, y2_new = rk4_step(x2, y2, t, i, j, current_h)
        
        # Update
        pend[i, j][0] = x1_new
        pend[i, j][2] = y1_new
        
        # Perturbation normalization
        dx = x2_new - x1_new
        dy = y2_new - y1_new
        dist = ti.sqrt(dx**2 + dy**2)
        
        safe_dist = ti.max(dist, 1e-20) # In case of zero-division
        
        if dist > 0.0:
            lyapunov[i, j] += ti.log(safe_dist / delta)
            norm_factor = delta / safe_dist
            pend[i, j][1] = x1_new + dx * norm_factor
            pend[i, j][3] = y1_new + dy * norm_factor
        
        time[i, j] += current_h

# Filling out Pixel fields
@ti.kernel
def update_visual_map(min_l: ti.f32, max_l: ti.f32):
    for i, j in pixels:
        T = time[i, j]
        color = ti.Vector([0.0, 0.0, 0.0]) # 默认为黑色 (0)
        
        if T > 0.0:
            val = lyapunov[i, j] / T
            
            # Chaotic pendulum state: red
            if val > 0.0:
                intensity = ti.min(val / max_l, 1.0)
                color = ti.Vector([intensity, 0.0, 0.0])
            
            # Non-chaotic pendulum: black or blue
            elif val < 0.0:
                intensity = ti.min(val / min_l, 1.0)
                color = ti.Vector([0.0, 0.0, intensity])

        pixels[i, j] = color

@ti.kernel
def find_max_le(limit_val: ti.f32) -> ti.f32:
    max_v = limit_val
    for i, j in time:
        if time[i, j] > 0:
            val = lyapunov[i, j] / time[i, j]
            if val > max_v:
                max_v = val
    return max_v

#-------------------------------------------------------------------------------#
if __name__ == "__main__":
    print("--- Simulation Started ---")
    print("Scheme: Red = Chaos, Blue = Stable, Black = Zero")
    
    initialize_fields(1e-4, 0.0)
    
    step_count = 0
    max_le = 0.0

    while window.running:
        for _ in range(VISUAL_STEPS):
            le_step(step_count)
            step_count += 1
            
        if step_count % N_STEPS_FOR_STATS == 0:
            max_le = find_max_le(-100.0)

        update_visual_map(MIN_L, MAX_L)
        canvas.set_image(pixels)
        
        with gui.sub_window("Status", x=0.01, y=0.01, width=0.3, height=0.15):
            gui.text(f"Steps: {step_count}")
            gui.text(f"Time:  {step_count * h:.3f} s")
            gui.text(f"Max LE: {max_le:.4f}")
            gui.text("Red=Chaos, Blue=Stable")

        window.show()

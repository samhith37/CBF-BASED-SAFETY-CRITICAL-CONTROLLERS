import numpy as np

grav = 9.81
M =  1650.0         
f0 = 0.1
f1 = 5.0
f2 = 0.25
vd = 24.0

tau= 2.5         

v0_start = 14.0
v0_peak = 20.0
t_accel = 10.0
t_cruise_end = 30.0
T = 0.005         
sim_t = 40.0

# Lead-vehicle trapezoidal speed profile (m/s), over the 40 s simulation.

def v0_profile(t):
    if t <= 0.0:
        return v0_start

    if t < t_accel:
        return v0_start + (v0_peak - v0_start) * t / t_accel

    if t <= t_cruise_end:
        return v0_peak

    if t < sim_t:
        return v0_peak + (v0_start - v0_peak) * (t - t_cruise_end) / (sim_t - t_cruise_end)

    return v0_start 

    

# fall back controller     
def kd(x):
    return -M * (x[0] - vd)


#vector firlds, lie derivatives and gradients

def f(x, t=0.0):
    return np.array([-(1 / M) * (f0 + f1 * x[0] + f2 * x[0] ** 2), v0_profile(t) - x[0]])

def g(x):
    return np.array([1 / M, 0.0])

def clf_func(x1, x2):
    return (x1 - vd) ** 2

def cbf_func(x1, x2):
    return x2 - tau * x1

def dclf_func(x1, x2):
    return -2 * (x1 - vd) * (f0 + f1 * x1 + f2 * x1 ** 2) / M

def dcbf_func(x1, x2, t=0.0):
    return tau * (f0 + f1 * x1 + f2 * x1 ** 2) / M + v0_profile(t) - x1

def Lgh_func(x1, x2):
    return -tau / M

def LgV_func(x1, x2):
    return 2 * (x1 - vd) / M


def dynamics(t, S, u_in):
    # Unpack states
    v = S[0]   # vehicle speed
    z = S[1]   # spacing / relative distance

    # Plant Dynamics
    F_v = -(1.0 / M) * (f0 + f1 * v + f2 * v**2) + (1.0 / M) * u_in

    v_dot = F_v 
    z_dot = v0_profile(t) - v

    return np.array([v_dot, z_dot])




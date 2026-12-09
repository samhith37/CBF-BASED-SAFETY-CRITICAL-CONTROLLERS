import numpy as np
from scipy.integrate import solve_ivp
from controller import clf_cbf_qp 
from ACC import clf_func,cbf_func,dynamics,tau
import matplotlib.pyplot as plt

T = 0.005         
sim_t = 40.0

def plot(x, y, plot_xy):
    if plot_xy:
        return 0

    x_1 = x[:, 0]
    y_1 = x[:, 1]
    ts = y

    expr_traj = y_1 - tau * x_1

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 6), sharex=True)

    
    ax1.plot(ts, y_1, label='v(t)', linewidth=2)
    ax1.set_ylabel('v(t)')
    ax1.grid(True)
    ax1.legend()

    
    ax2.plot(ts, expr_traj, label='h(t)', linewidth=2)
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('h(t)')
    ax2.grid(True)
    ax2.legend()
    
    ax3.plot(ts, x_1, label='v(t)', linewidth=2)
    ax3.set_ylabel('v(t)')
    ax3.grid(True)
    ax3.legend()

    plt.tight_layout()
    plt.show()
    
    
        
        
        
    

total_k = int(np.ceil(sim_t / T))
x0 = np.array([10.0, 30.0])
S = np.array([x0[0], x0[1]]) 
ts = np.zeros(total_k)
xs = np.zeros((total_k, 2))
dhat_trace = np.zeros(total_k)
us = np.zeros(total_k - 1)
hs = np.zeros(total_k - 1)
Vs = np.zeros(total_k - 1)
t = 0.0
xs[0, :] = x0
ts[0] = 0.0
for k in range(total_k - 1):
    v = S[0]
    z = S[1]
    x_meas = np.array([v, z])
    u_qp = clf_cbf_qp(x_meas,t=t)
    u_apply = u_qp  # you had - 0*dhat_current, so just u_qp

    us[k] = u_apply
    hs[k] = float(cbf_func(x_meas[0], x_meas[1]))
    Vs[k] = float(clf_func(x_meas[0], x_meas[1]))

    sol = solve_ivp(lambda tt, y: dynamics(tt, y, u_apply),
                    [t, t + T], S, method='RK45',
                    rtol=1e-6, atol=1e-8)
    S = sol.y[:, -1]
    t = sol.t[-1]
    xs[k + 1, :] = S[0:2]
    ts[k + 1] = t
    if (k % 200) == 0:
        print(f"t={t:.2f}s, v={S[0]:.3f}, "
              f"u_qp={u_qp:.3f}, u_apply={u_apply:.3f}")

plot(xs,ts,False)
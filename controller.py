import cvxpy as cp
from ACC import clf_func,cbf_func,dclf_func,dcbf_func,Lgh_func,LgV_func,M,kd

cbf_gain = 1.0
clf_gain = 1.0

def clf_cbf_qp(x, clf_gain=clf_gain, cbf_gain=cbf_gain, t=0.0):
    u = cp.Variable(1)
    delta = cp.Variable(1, nonneg=True)
    LfV = float(dclf_func(x[0], x[1]))
    Lfh = float(dcbf_func(x[0], x[1], t))
    Lg_h = float(Lgh_func(x[0], x[1]))
    Lg_V = float(LgV_func(x[0], x[1]))
    V_now = float(clf_func(x[0], x[1]))
    h_now = float(cbf_func(x[0], x[1]))

    # Constraints
    constraints = [
        LfV + 1*Lg_V *(u)<= -clf_gain * V_now + delta,
        Lfh + 1*Lg_h *(u)+ cbf_gain * h_now >= 0,
    ]

    objective = cp.Minimize((2/(M**2))*cp.square(u) + 0.02 * cp.square(delta))

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.SCS, verbose=False)
    except Exception as e:
        print("QP solver error:", e)
        return kd(x)
    if u.value is None:
        # QP failed
        print('hi')
        return kd(x)
    return float(u.value[0])





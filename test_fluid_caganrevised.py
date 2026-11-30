"""Checks for the fluid-drag model in pendulum_library.py.

Run:  python test_fluid.py
Every check prints PASS/FAIL; the script exits non-zero if any check fails.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from scipy.integrate import solve_ivp, cumulative_trapezoid

import pendulum_library as pendulum

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


rng = np.random.default_rng(0)

# 1) Geometry matches the library's own geometry() used for plots/energy -----
N = 3
L = np.array([1.0, 0.7, 0.5]); a = np.array([0.1, -0.05, 0.2]); b = np.array([0.4, 0.3, 0.25])
th = rng.uniform(-2, 2, N); om = rng.uniform(-2, 2, N)
kin = pendulum.fluid_kinematics(L, a, b, th, om)
com, joint = pendulum.geometry(th, a, b, L)
check("COM positions match geometry()", np.allclose(kin.centers, com))
check("joint positions match geometry()", np.allclose(kin.joints, joint))

# COM velocity from the Jacobian vs. finite difference of positions
h = 1e-6
com_p, _ = pendulum.geometry(th + h * om, a, b, L)
com_m, _ = pendulum.geometry(th - h * om, a, b, L)
check("COM velocities (Jacobian) match finite difference",
      np.allclose(kin.center_velocities, (com_p - com_m) / (2 * h), atol=1e-7))

# 2) Still fluid: Q = -D(theta) omega, D symmetric PSD ----------------------
model = pendulum.GeneralFluidModel.isotropic(L, a, b, gamma=[0.4, 0.3, 0.2], eta=[0.01, 0.02, 0.03])
loads = model.loads(th, om)
check("still fluid: Q = -D omega", np.allclose(loads.generalized_torques, -loads.damping_matrix @ om))
check("D symmetric", np.allclose(loads.damping_matrix, loads.damping_matrix.T))
check("D positive semidefinite", np.linalg.eigvalsh(loads.damping_matrix).min() > -1e-12)
check("fluid only removes energy in still fluid", loads.generalized_torques @ om <= 0)

# 3) Two-link closed form for D ------------------------------------------
def two_body_drag_matrix(theta, L1, a1, b1, a2, b2, gamma1, gamma2, eta1, eta2):
    delta = theta[0] - theta[1]
    coupling = gamma2 * L1 * (b2 * np.cos(delta) + a2 * np.sin(delta))
    return np.array([[gamma1 * (a1 * a1 + b1 * b1) + gamma2 * L1 * L1 + eta1, coupling],
                     [coupling, gamma2 * (a2 * a2 + b2 * b2) + eta2]])

t2 = rng.uniform(-2, 2, 2)
m2 = pendulum.GeneralFluidModel.isotropic(L[:2], a[:2], b[:2], [0.4, 0.3], [0.01, 0.02])
D2 = m2.loads(t2, np.zeros(2)).damping_matrix
check("two-link D matches closed form",
      np.allclose(D2, two_body_drag_matrix(t2, L[0], a[0], b[0], a[1], b[1], 0.4, 0.3, 0.01, 0.02)))

# 4) Independent implementation in proposal notation (if file is present) --
try:
    import proposal_fluid
except ImportError:
    print("SKIP  proposal_fluid.py not found")
else:
    R = np.hypot(a, b); phi = np.arctan2(a, b)
    U = np.array([0.3, -0.1]); spin = 0.4; vp = np.array([0.2, 0.05])
    flow = pendulum.rotating_flow(spin, translation=U)
    # rotating flow is spatially varying -> evaluate at COMs for proposal version
    kin0 = pendulum.fluid_kinematics(L, a, b, th, om, pivot_velocity=vp)
    u_at_com = flow.sample(kin0.centers, 0.0).velocity
    ref = proposal_fluid.linear_fluid_loads(L, R, phi, th, om, [0.4, 0.3, 0.2], [0.01, 0.02, 0.03],
                                            pivot_velocity=vp, fluid_velocity=u_at_com, fluid_spin=spin)
    mine = model.loads(th, om, flow=flow, pivot_velocity=vp)
    check("matches proposal_fluid.py (rotating flow + moving pivot)",
          np.allclose(mine.generalized_torques, ref.generalized_torques))

# 5) Zero coefficients change nothing ----------------------------------------
masses = np.array([1.0, 1.0]); I_cm = np.zeros(2); Ls = np.array([1.0, 1.0])
ac = np.zeros(2); bc = Ls.copy()
base = (masses, I_cm, Ls, ac, bc, np.zeros(2), None, 9.81, False, False, True, None, False, 0.0)
zero_fluid = pendulum.build_fluid(Ls, ac, bc, gamma=0.0, eta=0.0)
y0 = np.array([1.2, 0.0, 0.3, 0.0])
d0 = pendulum.motion(0.3, y0, *base)
d1 = pendulum.motion(0.3, y0, *base, zero_fluid)
check("zero drag coefficients = no fluid", np.allclose(d0, d1))

# 6) Energy balance with fluid on (moving pivot + current) -------------------
fluid = pendulum.build_fluid(Ls, ac, bc, gamma=0.5, eta=0.0, flow_type="uniform",
                             flow_velocity=(0.3, 0.0), USE_OTHER_ACCELERATION=True)
args = (masses, I_cm, Ls, ac, bc, np.zeros(2), None, 9.81, False, True, True, None, False, 0.0, fluid)
t = np.linspace(0, 5, 1001)
sol = solve_ivp(pendulum.motion, (0, 5), y0, t_eval=t, method="DOP853", rtol=1e-11, atol=1e-12, args=args)
E = np.array([pendulum.relative_energy(sol.y[:, i], masses, I_cm, Ls, ac, bc, 9.81)[2] for i in range(len(t))])
P = np.array([pendulum.power_balance(t[i], sol.y[:, i], masses, Ls, ac, bc, False, True, False, 0.0,
                                     FLUID=fluid) for i in range(len(t))])
resid = E - E[0] - cumulative_trapezoid(P, t, initial=0.0)
check("energy balance closes with fluid + moving pivot", np.max(np.abs(resid)) < 1e-3 * np.max(np.abs(E - E[0])),
      f"(max residual {np.max(np.abs(resid)):.2e} J)")

# 7) Pivot velocity is consistent with pivot_trajectory ----------------------
xs, _ = pendulum.pivot_trajectory(False, True, t)
check("pivot_state position matches pivot_trajectory (a_x=-t)",
      np.allclose([pendulum.pivot_state(False, True, ti)[0][0] for ti in t], xs, atol=1e-5))

# 8) Fluid at rest relative to a co-moving pendulum -> no load --------------
still_rel = pendulum.GeneralFluidModel.isotropic(Ls, ac, bc, 0.5, 0.1)
lo = still_rel.loads(np.zeros(2), np.zeros(2), flow=pendulum.uniform_flow((0.7, 0.0)),
                     pivot_velocity=(0.7, 0.0))
check("no load when body moves with the fluid", np.allclose(lo.generalized_torques, 0))

print()
if failures:
    print(f"{len(failures)} check(s) failed: {failures}")
    sys.exit(1)
print("All fluid checks passed.")

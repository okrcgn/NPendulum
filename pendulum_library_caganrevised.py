import math
import time
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from dataclasses import dataclass
try:
    from pypalettes import load_cmap
except ImportError:  # pypalettes is only used for bar colours; fall back to matplotlib
    load_cmap = None
from pathlib import Path
from realsimquake import load_real_quake, simulate_earthquake

# Taylor approximation for sin and cos
def trig(theta, order=None):
    """
    Return approximations to sin(theta), cos(theta).

    order=None uses exact NumPy trigonometric functions.

    For integer order, retain polynomial terms up to
    the specified degree.

    QUADRANT_REDUCTION controls whether the argument
    is reduced before Taylor evaluation.
    """
    theta = np.asarray(theta, dtype=float)

    if order is None:
        return np.sin(theta), np.cos(theta)

    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError(
            "ORDER must be a positive integer or None."
        )

    # Quadrant reduction
    quadrant = np.rint(
        theta / (np.pi/2)
    ).astype(np.int64)
    r = theta - quadrant*(np.pi/2)

    s = np.zeros_like(r, dtype=float)
    c = np.zeros_like(r, dtype=float)

    for i in range((order + 1)//2):
        s += (
            (-1)**i * r**(2*i + 1)
            / math.factorial(2*i + 1)
        )

    for i in range(order//2 + 1):
        c += (
            (-1)**i * r**(2*i)
            / math.factorial(2*i)
        )

    q = quadrant % 4

    sine = np.select(
        [q == 0, q == 1, q == 2, q == 3],
        [s, c, -s, -c]
    )

    cosine = np.select(
        [q == 0, q == 1, q == 2, q == 3],
        [c, -s, -c, s]
    )

    return sine, cosine

# ------------------- Pivot Acceleration -------------------


from functools import lru_cache

@lru_cache(maxsize=16)
def earthquake_data(real_earthquake, earthquake_specific):
    if real_earthquake:
        EQ_t, EQ_a = load_real_quake(earthquake_specific)
    else:
        EQ_t, EQ_a = simulate_earthquake()

    return np.asarray(EQ_t), np.asarray(EQ_a)


def earthquake(t, real_earthquake=True, earthquake_specific: Path = None):
    EQ_t, EQ_a = earthquake_data(real_earthquake, earthquake_specific)

    t = np.asarray(t, dtype=float)
    ax = np.interp(t, EQ_t, EQ_a, left=0.0, right=0.0)

    return ax, np.zeros_like(t, dtype=float)


def other_acceleration(t):
    t = np.asarray(t)
    return -t, np.zeros_like(t, dtype=float)


def acceleration(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, t, real_earthquake = True, earthquake_specific: Path = None):
    return earthquake(t, real_earthquake, earthquake_specific) if USE_EARTHQUAKE else other_acceleration(t) if USE_OTHER_ACCELERATION else (0, 0)


def pivot_trajectory(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, t, x0=0.0, y0=0.0, vx0=0.0, vy0=0.0, real_earthquake = True, earthquake_specific: Path = None):
    t = np.asarray(t, dtype=float)

    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t must be a strictly increasing array.")

    ax, ay = acceleration(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, t, real_earthquake, earthquake_specific)

    ax = np.broadcast_to(ax, t.shape)
    ay = np.broadcast_to(ay, t.shape)

    vx = vx0 + cumulative_trapezoid(ax, t, initial=0.0)
    vy = vy0 + cumulative_trapezoid(ay, t, initial=0.0)

    x = x0 + cumulative_trapezoid(vx, t, initial=0.0)
    y = y0 + cumulative_trapezoid(vy, t, initial=0.0)

    return x, y


@lru_cache(maxsize=16)
def earthquake_motion(real_earthquake, earthquake_specific):
    """Pivot velocity and position on the earthquake's own time grid
    (pivot starts at rest at the origin)."""
    EQ_t, EQ_a = earthquake_data(real_earthquake, earthquake_specific)
    EQ_v = cumulative_trapezoid(EQ_a, EQ_t, initial=0.0)
    EQ_x = cumulative_trapezoid(EQ_v, EQ_t, initial=0.0)
    return EQ_t, EQ_v, EQ_x


def pivot_state(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, t,
                real_earthquake=True, earthquake_specific: Path = None):
    """Pivot position (x, y) and velocity (vx, vy) at a single time t.

    Needed by the fluid model: drag depends on the velocity of each link
    relative to the (lab-frame) fluid, so the pivot's own velocity matters.
    """
    t = float(t)
    if USE_EARTHQUAKE:
        EQ_t, EQ_v, EQ_x = earthquake_motion(real_earthquake, earthquake_specific)
        if t <= EQ_t[0]:
            return np.zeros(2), np.zeros(2)
        vx = np.interp(t, EQ_t, EQ_v)          # holds last value after record ends
        x = np.interp(t, EQ_t, EQ_x)
        if t > EQ_t[-1]:                        # coast at constant velocity afterwards
            x = EQ_x[-1] + EQ_v[-1] * (t - EQ_t[-1])
        return np.array([x, 0.0]), np.array([vx, 0.0])
    if USE_OTHER_ACCELERATION:                  # a_x = -t
        return np.array([-t**3 / 6, 0.0]), np.array([-t**2 / 2, 0.0])
    return np.zeros(2), np.zeros(2)

# ------------------- Adjusted Length and Angles -------------------

def length_defined(lengths, a_cm, b_cm, index, pendulum_number):
    if index < pendulum_number:
        return lengths[index]
    elif index == pendulum_number:
        distance_to_cm = (a_cm[index] ** 2 + b_cm[index] ** 2) ** (1/2)
        return distance_to_cm
    elif index > pendulum_number:
        return 0

def angle_defined(angles, a_cm, b_cm, index, pendulum_number):
    if index < pendulum_number:
        return angles[index]
    elif index == pendulum_number:
        phi = math.atan2(a_cm[index], b_cm[index])
        return angles[index] + phi
    elif index > pendulum_number:
        return 0

# ------------------- Derived Matrix Equations -------------------

def dd_theta_matrix(masses, I_cm, lengths, a_cm, b_cm, thetas, order):
    N = len(masses)
    matrix = np.zeros((N, N))

    for k in range(N):
        for j in range(N):

            # Rotational inertia about center of mass
            if k == j:
                matrix[k, j] = I_cm[k]

            # Translational inertia contributions
            for n in range(max(k, j), N):
                theta_nk = angle_defined(
                    thetas, a_cm, b_cm, k, n
                )
                theta_nj = angle_defined(
                    thetas, a_cm, b_cm, j, n
                )

                length_nk = length_defined(
                    lengths, a_cm, b_cm, k, n
                )
                length_nj = length_defined(
                    lengths, a_cm, b_cm, j, n
                )

                matrix[k, j] += (
                    masses[n]
                    * length_nk
                    * length_nj
                    * trig(
                        theta_nk - theta_nj, order
                    )[1]
                )

    return matrix

def d_theta_2_matrix(masses, lengths, a_cm, b_cm, thetas, order):
    N = len(masses)
    matrix = np.zeros((N, N))

    for k in range(N):
        for j in range(N):

            for n in range(max(k, j), N):
                theta_nk = angle_defined(
                    thetas, a_cm, b_cm, k, n
                )
                theta_nj = angle_defined(
                    thetas, a_cm, b_cm, j, n
                )

                length_nk = length_defined(
                    lengths, a_cm, b_cm, k, n
                )
                length_nj = length_defined(
                    lengths, a_cm, b_cm, j, n
                )

                matrix[k, j] += (
                    masses[n]
                    * length_nk
                    * length_nj
                    * trig(
                        theta_nk - theta_nj, order
                    )[0]
                )

    return matrix

def theta_matrix(masses, lengths, a_cm, b_cm, thetas, order, t, g = 9.81, use_earthquake=False, use_other_acceleration = False, real_earthquake = True, earthquake_specific: Path = None):
    N = len(masses)
    vector = np.zeros(N)

    ax, ay = acceleration(use_earthquake, use_other_acceleration, t, real_earthquake, earthquake_specific)

    for k in range(N):
        for n in range(k, N):
            theta_nk = angle_defined(
                thetas, a_cm, b_cm, k, n
            )

            length_nk = length_defined(
                lengths, a_cm, b_cm, k, n
            )

            vector[k] += (
                masses[n]
                * length_nk
                * ax * trig(theta_nk, order)[1]
                + masses[n]
                * length_nk
                * (ay + g) * trig(theta_nk, order)[0]
            )

    return vector

def applied_torques(N, t, theta, omega):
    return np.zeros(N)

# ------------------- Fluid Drag -------------------
"""
Shape-parameterized planar fluid loads (quasi-steady, linear resistance).

Each link feels, at its centre of mass, a force and torque that resist its
motion RELATIVE to the surrounding fluid:
    [F_x, F_y, T_cm]_body = -R_i @ [V_x - u_x, V_y - u_y, omega - fluid_spin]_body
    (+ an optional strain response if the flow is straining, e.g. shear)
R_i is a 3x3 symmetric positive-semidefinite resistance matrix written in the
link's own body axes (x = sideways/normal, y = along the link). It already
contains the fluid viscosity and the body shape; nothing is inferred from mass
or inertia. These forces are mapped to generalized torques with the COM
Jacobian H_i, Q = sum_i H_i^T [F, T], which is added to the right-hand side of
the equations of motion (same units as the gravity / damping torques).

Supported ambient flows (prescribed, lab frame): still fluid, uniform current,
solid-body rotation, simple shear, and any AffineFlow u = U + A (x - x0).
This does not solve fluid dynamics; hydrodynamic interaction between links
is neglected.
"""

_ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])


def _fluid_vector(value, n, name):
    try:
        out = np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must be scalar or length {n}") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return out


def _fluid_xy(value, name):
    out = np.asarray(value, dtype=float)
    if out.shape != (2,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a finite 2-vector")
    return out


@dataclass(frozen=True)
class FlowSample:
    velocity: np.ndarray
    spin: np.ndarray
    strain: np.ndarray


class AffineFlow:
    """u(x,t) = U(t) + A(t) @ (x - origin(t)), with trace(A) = 0.

    Each argument can be a constant or a function of time. Covers uniform
    translation, solid-body rotation, simple shear and planar extension.
    A is the velocity gradient, A_ij = d u_i / d x_j.
    """

    def __init__(self, velocity=(0.0, 0.0), gradient=None, origin=(0.0, 0.0)):
        self.velocity = velocity
        self.gradient = np.zeros((2, 2)) if gradient is None else gradient
        self.origin = origin

    def sample(self, positions, time):
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 2 or not np.all(np.isfinite(positions)):
            raise ValueError("positions must have shape (N,2) and be finite")
        u = _fluid_xy(self.velocity(time) if callable(self.velocity) else self.velocity, "flow velocity")
        origin = _fluid_xy(self.origin(time) if callable(self.origin) else self.origin, "flow origin")
        a = np.asarray(self.gradient(time) if callable(self.gradient) else self.gradient, dtype=float)
        if a.shape != (2, 2) or not np.all(np.isfinite(a)):
            raise ValueError("flow gradient must be a finite 2x2 matrix")
        if abs(np.trace(a)) > 1e-12 * max(1.0, np.linalg.norm(a)):
            raise ValueError("This affine model assumes incompressible flow: trace(A)=0")
        count = len(positions)
        velocities = u + (positions - origin) @ a.T
        spin = np.full(count, (a[1, 0] - a[0, 1]) / 2)
        strain = np.broadcast_to((a + a.T) / 2, (count, 2, 2)).copy()
        return FlowSample(velocities, spin, strain)


def uniform_flow(velocity):
    """Uniform current (e.g. a steady river/wind), no rotation or strain."""
    return AffineFlow(velocity=velocity)


def rotating_flow(spin, *, translation=(0.0, 0.0), origin=(0.0, 0.0)):
    """Solid-body rotating ambient fluid with angular velocity `spin`; no strain."""
    gradient = (lambda t: float(spin(t)) * _ROT90) if callable(spin) else float(spin) * _ROT90
    return AffineFlow(translation, gradient, origin)


def shear_flow(rate, *, translation=(0.0, 0.0)):
    """u = (rate*y, 0). Note the ambient spin is -rate/2, not rate."""
    if callable(rate):
        gradient = lambda t: np.array([[0.0, float(rate(t))], [0.0, 0.0]])
    else:
        gradient = np.array([[0.0, float(rate)], [0.0, 0.0]])
    return AffineFlow(velocity=translation, gradient=gradient)


@dataclass(frozen=True)
class Kinematics:
    joints: np.ndarray
    centers: np.ndarray
    center_velocities: np.ndarray
    along: np.ndarray
    normal: np.ndarray
    com_offsets: np.ndarray
    body_to_world: np.ndarray
    H: np.ndarray


def fluid_kinematics(lengths, a_cm, b_cm, theta, omega, *,
                     pivot_position=(0.0, 0.0), pivot_velocity=(0.0, 0.0)):
    """Joint/COM positions, COM velocities and the COM Jacobians H_i (3 x N).

    Uses the same convention as geometry() below: COM_i = joint_i +
    (a c + b s, a s - b c), joint_{i+1} = joint_i + L_i (s, -c).
    """
    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0 or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("lengths must be a nonempty positive finite vector")
    count = len(lengths)
    a, b = _fluid_vector(a_cm, count, "a_cm"), _fluid_vector(b_cm, count, "b_cm")
    theta, omega = _fluid_vector(theta, count, "theta"), _fluid_vector(omega, count, "omega")
    rp, vp = _fluid_xy(pivot_position, "pivot position"), _fluid_xy(pivot_velocity, "pivot velocity")
    sn, cs = np.sin(theta), np.cos(theta)
    along = np.column_stack((sn, -cs))
    normal = np.column_stack((cs, sn))
    joints = np.vstack((rp, rp + np.cumsum(lengths[:, None] * along, axis=0)))
    offsets = a[:, None] * normal + b[:, None] * along
    centers = joints[:-1] + offsets
    h = np.zeros((count, 3, count))
    for i in range(count):
        h[i, :2, :i] = (lengths[:i, None] * normal[:i]).T
        h[i, :2, i] = b[i] * normal[i] - a[i] * along[i]
        h[i, 2, i] = 1
    velocities = vp + np.einsum("ijk,k->ij", h[:, :2, :], omega)
    rotation = np.zeros((count, 3, 3))
    rotation[:, 0, 0] = cs
    rotation[:, 0, 1] = -sn
    rotation[:, 1, 0] = sn
    rotation[:, 1, 1] = cs
    rotation[:, 2, 2] = 1
    return Kinematics(joints, centers, velocities, along, normal, offsets, rotation, h)


@dataclass(frozen=True)
class FluidLoads:
    forces: np.ndarray
    torques_about_com: np.ndarray
    torques_about_joint: np.ndarray
    generalized_torques: np.ndarray
    damping_matrix: np.ndarray
    flow_forcing: np.ndarray
    relative_body_velocities: np.ndarray
    resistance_potential: float
    resistance_power: float
    strain_relative_power: float
    ambient_power: float
    mechanical_power: float


class GeneralFluidModel:
    """Planar body resistance at each COM, in body Cartesian x-right/y-up axes.

    resistance_body: (N,3,3), or one shared (3,3), maps [Vx,Vy,omega] to
    minus [Fx,Fy,T_COM]. It must be symmetric positive semidefinite.

    strain_response_body: (N,3,2), or shared (3,2), maps [E_xx_body,E_xy_body]
    to added [Fx,Fy,T_COM]. E is symmetric and trace-free. Its entries are
    separate shape-dependent coefficients. None is accepted for zero-strain
    flows only. Explicitly pass zeros to deliberately assume zero response.

    Single-body resistance blocks neglect inter-body hydrodynamic interaction.
    """

    def __init__(self, lengths, a_cm, b_cm, resistance_body,
                 strain_response_body=None):
        lengths = np.asarray(lengths, dtype=float)
        fluid_kinematics(lengths, a_cm, b_cm, np.zeros(len(lengths)), np.zeros(len(lengths)))
        self.lengths = lengths.copy()
        self.n = len(lengths)
        self.a_cm = _fluid_vector(a_cm, self.n, "a_cm")
        self.b_cm = _fluid_vector(b_cm, self.n, "b_cm")
        r = np.asarray(resistance_body, dtype=float)
        if r.shape == (3, 3):
            r = np.broadcast_to(r, (self.n, 3, 3)).copy()
        if r.shape != (self.n, 3, 3) or not np.all(np.isfinite(r)):
            raise ValueError("resistance_body must have shape (N,3,3) or (3,3)")
        for item in r:
            if not np.allclose(item, item.T, rtol=1e-12, atol=1e-14):
                raise ValueError("Resistance must be symmetric")
            if np.linalg.eigvalsh(item)[0] < -1e-12 * max(np.linalg.norm(item), 1e-300):
                raise ValueError("Resistance must be positive semidefinite")
        self.resistance = (r + r.transpose(0, 2, 1)) / 2
        self.strain_response = None
        if strain_response_body is not None:
            s = np.asarray(strain_response_body, dtype=float)
            if s.shape == (3, 2):
                s = np.broadcast_to(s, (self.n, 3, 2)).copy()
            if s.shape != (self.n, 3, 2) or not np.all(np.isfinite(s)):
                raise ValueError("strain_response_body must have shape (N,3,2) or (3,2)")
            self.strain_response = s.copy()

    @classmethod
    def isotropic(cls, lengths, a_cm, b_cm, gamma, eta, *, strain_response_body=None):
        """Reduced model: force = -gamma*slip, torque = -eta*(omega - fluid_spin).

        gamma has units kg/s, eta kg*m^2/s. Neither is inferred from m or I.
        Equal x/y translational resistance is an explicit modeling assumption.
        """
        count = len(lengths)
        gamma, eta = _fluid_vector(gamma, count, "gamma"), _fluid_vector(eta, count, "eta")
        if np.any(gamma < 0) or np.any(eta < 0):
            raise ValueError("gamma and eta must be nonnegative")
        matrices = np.array([np.diag([g, g, e]) for g, e in zip(gamma, eta)])
        return cls(lengths, a_cm, b_cm, matrices, strain_response_body)

    @classmethod
    def anisotropic(cls, lengths, a_cm, b_cm, gamma_normal, gamma_along, eta,
                    *, strain_response_body=None):
        """Slender-body style model: different drag sideways (normal to the link)
        and along the link. For a thin rod in viscous flow gamma_normal ~ 2*gamma_along.
        """
        count = len(lengths)
        gn = _fluid_vector(gamma_normal, count, "gamma_normal")
        ga = _fluid_vector(gamma_along, count, "gamma_along")
        eta = _fluid_vector(eta, count, "eta")
        if np.any(gn < 0) or np.any(ga < 0) or np.any(eta < 0):
            raise ValueError("drag coefficients must be nonnegative")
        matrices = np.array([np.diag([x, y, e]) for x, y, e in zip(gn, ga, eta)])
        return cls(lengths, a_cm, b_cm, matrices, strain_response_body)

    def loads(self, theta, omega, *, time=0.0, flow=None,
              pivot_position=(0.0, 0.0), pivot_velocity=(0.0, 0.0)):
        theta, omega = _fluid_vector(theta, self.n, "theta"), _fluid_vector(omega, self.n, "omega")
        vp = _fluid_xy(pivot_velocity, "pivot_velocity")
        kin = fluid_kinematics(self.lengths, self.a_cm, self.b_cm, theta, omega,
                               pivot_position=pivot_position, pivot_velocity=vp)
        field = AffineFlow() if flow is None else flow
        ambient = field.sample(kin.centers, time)
        if self.strain_response is None and np.max(np.abs(ambient.strain)) > 1e-14:
            raise ValueError("Straining flow (e.g. shear) needs an explicit shape-dependent strain "
                             "response; pass zero matrices only as a deliberate zero-response assumption")
        forces = np.zeros((self.n, 2))
        tc = np.zeros(self.n)
        q = np.zeros(self.n)
        damping = np.zeros((self.n, self.n))
        forcing = np.zeros(self.n)
        relative_body = np.zeros((self.n, 3))
        resistance_power = strain_power = ambient_power = mechanical_power = 0.0
        for i in range(self.n):
            rotation, h = kin.body_to_world[i], kin.H[i]
            velocity = np.r_[kin.center_velocities[i] - ambient.velocity[i],
                             omega[i] - ambient.spin[i]]
            nu = rotation.T @ velocity
            relative_body[i] = nu
            strain_body = rotation[:2, :2].T @ ambient.strain[i] @ rotation[:2, :2]
            epsilon = np.array([strain_body[0, 0], strain_body[0, 1]])
            strain_load = (np.zeros(3) if self.strain_response is None
                           else self.strain_response[i] @ epsilon)
            load_world = rotation @ (-self.resistance[i] @ nu + strain_load)
            forces[i], tc[i] = load_world[:2], load_world[2]
            q += h.T @ load_world
            resistance_world = rotation @ self.resistance[i] @ rotation.T
            damping += h.T @ resistance_world @ h
            flow_slip = np.r_[ambient.velocity[i] - vp, ambient.spin[i]]
            forcing += h.T @ (resistance_world @ flow_slip + rotation @ strain_load)
            resistance_power += float(nu @ self.resistance[i] @ nu)
            strain_power += float(nu @ strain_load)
            ambient_power += float(ambient.velocity[i] @ forces[i] + ambient.spin[i] * tc[i])
            mechanical_power += float(kin.center_velocities[i] @ forces[i] + omega[i] * tc[i])
        offsets = kin.com_offsets
        tp = tc + offsets[:, 0] * forces[:, 1] - offsets[:, 1] * forces[:, 0]
        return FluidLoads(forces, tc, tp, q, damping, forcing, relative_body,
                          resistance_power / 2, resistance_power, strain_power,
                          ambient_power, mechanical_power)


class FluidDrag:
    """Bundles a GeneralFluidModel with an ambient flow and the pivot motion,
    so motion() can ask for the fluid generalized torques at (t, theta, omega).
    """

    def __init__(self, model, flow=None, USE_EARTHQUAKE=False, USE_OTHER_ACCELERATION=False,
                 real_earthquake=True, earthquake_specific: Path = None):
        self.model = model
        self.flow = AffineFlow() if flow is None else flow
        self.pivot_args = (USE_EARTHQUAKE, USE_OTHER_ACCELERATION)
        self.pivot_kwargs = dict(real_earthquake=real_earthquake,
                                 earthquake_specific=earthquake_specific)

    def loads(self, t, theta, omega):
        rp, vp = pivot_state(*self.pivot_args, t, **self.pivot_kwargs)
        return self.model.loads(theta, omega, time=t, flow=self.flow,
                                pivot_position=rp, pivot_velocity=vp)

    def generalized_torques(self, t, theta, omega):
        return self.loads(t, theta, omega).generalized_torques


def build_fluid(lengths, a_cm, b_cm, gamma, eta, gamma_along=None,
                flow_type="still", flow_velocity=(0.0, 0.0), flow_spin=0.0,
                shear_rate=0.0, zero_strain_response=False,
                USE_EARTHQUAKE=False, USE_OTHER_ACCELERATION=False,
                real_earthquake=True, earthquake_specific: Path = None):
    """Convenience constructor used by AnyPendulum_v2.py.

    gamma        : translational drag (kg/s). Sideways drag if gamma_along is given.
    gamma_along  : optional drag along the link (kg/s); None -> isotropic (= gamma).
    eta          : rotational drag about the COM (kg m^2/s).
    flow_type    : "still", "uniform", "rotating" or "shear".
    """
    strain = np.zeros((3, 2)) if zero_strain_response else None
    if gamma_along is None:
        model = GeneralFluidModel.isotropic(lengths, a_cm, b_cm, gamma, eta,
                                            strain_response_body=strain)
    else:
        model = GeneralFluidModel.anisotropic(lengths, a_cm, b_cm, gamma, gamma_along, eta,
                                              strain_response_body=strain)
    velocity = _fluid_xy(flow_velocity, "flow velocity")
    if flow_type == "still":
        flow = AffineFlow()
    elif flow_type == "uniform":
        flow = uniform_flow(velocity)
    elif flow_type == "rotating":
        flow = rotating_flow(flow_spin, translation=velocity)
    elif flow_type == "shear":
        if not zero_strain_response:
            raise ValueError("Shear flow strains the fluid; set fluid_zero_strain=true to "
                             "deliberately assume zero strain response.")
        flow = shear_flow(shear_rate, translation=velocity)
    else:
        raise ValueError("flow_type must be still, uniform, rotating or shear")
    return FluidDrag(model, flow, USE_EARTHQUAKE, USE_OTHER_ACCELERATION,
                     real_earthquake, earthquake_specific)

# ------------------- Equations of Motion -------------------

def motion(t, state, masses, I_cm, lengths, a_cm, b_cm,
        thetas, ORDER, G, USE_EARTHQUAKE, USE_OTHER_ACCELERATION,
        real_earthquake, earthquake_specific,
        USE_DAMPING, DAMPING, FLUID=None):
    thetas = state[0::2]
    theta_dots = state[1::2]

    A = dd_theta_matrix(
        masses, I_cm, lengths, a_cm, b_cm,
        thetas, ORDER
    )

    B = d_theta_2_matrix(
        masses, lengths, a_cm, b_cm,
        thetas, ORDER
    )

    gravity = theta_matrix(
        masses, lengths, a_cm, b_cm,
        thetas, ORDER, t, g=G,
        use_earthquake=USE_EARTHQUAKE,
        use_other_acceleration=USE_OTHER_ACCELERATION,
        real_earthquake=real_earthquake, earthquake_specific=earthquake_specific
    )

    F = applied_torques(len(masses), t, thetas, theta_dots).copy()

    if USE_DAMPING:
        F -= DAMPING * theta_dots

    if FLUID is not None:
        F += FLUID.generalized_torques(t, thetas, theta_dots)

    theta_ddot = np.linalg.solve(
        A,
        F - B @ (theta_dots**2) - gravity
    )

    derivative = np.empty_like(state)
    derivative[0::2] = theta_dots
    derivative[1::2] = theta_ddot

    return derivative

# ------------------- Geometry for Visualization -------------------

def geometry(theta, a_cm, b_cm, lengths):
    n = len(theta)

    s, c = np.sin(theta), np.cos(theta)

    joint = np.zeros((n + 1, 2))
    com = np.zeros((n, 2))

    for k in range(n):
        com[k] = joint[k] + np.array([
            a_cm[k] * c[k] + b_cm[k] * s[k],
            a_cm[k] * s[k] - b_cm[k] * c[k]
        ])

        joint[k + 1] = joint[k] + lengths[k] * np.array([
            s[k], -c[k]
        ])

    return com, joint


# ------------------- Energy -------------------

def relative_energy(state, masses, I_cm, lengths, a_cm, b_cm, G):
    thetas = state[0::2]
    theta_dots = state[1::2]

    A = dd_theta_matrix(
        masses, I_cm, lengths, a_cm, b_cm,
        thetas, None
    )

    T = 0.5 * theta_dots @ A @ theta_dots

    com, _ = geometry(thetas, a_cm, b_cm, lengths)
    V = G * masses @ com[:, 1]

    return T, V, T + V


def power_balance(t, state, masses, lengths, a_cm, b_cm,
        USE_EARTHQUAKE, USE_OTHER_ACCELERATION, USE_DAMPING, DAMPING,
        real_earthquake = True, earthquake_specific: Path = None, FLUID=None):
    thetas = state[0::2]
    theta_dots = state[1::2]

    ax, ay = acceleration(USE_EARTHQUAKE, USE_OTHER_ACCELERATION, t, real_earthquake, earthquake_specific)

    R = np.hypot(a_cm, b_cm)
    phi = np.arctan2(a_cm, b_cm)

    P_pivot = 0.0

    for k in range(len(masses)):
        vx = (
            np.sum(
                lengths[:k] * np.cos(thetas[:k])
                * theta_dots[:k]
            )
            + R[k] * np.cos(thetas[k] + phi[k])
            * theta_dots[k]
        )

        vy = (
            np.sum(
                lengths[:k] * np.sin(thetas[:k])
                * theta_dots[:k]
            )
            + R[k] * np.sin(thetas[k] + phi[k])
            * theta_dots[k]
        )

        P_pivot -= masses[k] * (
            float(ax) * vx + float(ay) * vy
        )

    P_damping = (
        -DAMPING * np.dot(theta_dots, theta_dots)
        if USE_DAMPING else 0.0
    )

    P_torque = applied_torques(len(masses), t, thetas, theta_dots) @ theta_dots

    # Fluid power in the pivot frame (the frame relative_energy is measured in)
    P_fluid = (
        FLUID.generalized_torques(t, thetas, theta_dots) @ theta_dots
        if FLUID is not None else 0.0
    )

    return P_pivot + P_damping + P_torque + P_fluid

def solve(
    sol,
    masses, I_cm, lengths, a_cm, b_cm,
    G, ORDER,
    USE_EARTHQUAKE, USE_OTHER_ACCELERATION, real_earthquake, earthquake_specific,
    USE_DAMPING, DAMPING,
    FOLLOW_PIVOT, TRACE_PATH, PHASE,
    FRAMERATE, GIF_FRAMERATE, PLAY_BACK,
    errors, motion_args = None, FLUID = None):
    
    N = len(masses)
    # ------------------- Pivot and Link Positions -------------------
    xp, yp = pivot_trajectory(
        USE_EARTHQUAKE, USE_OTHER_ACCELERATION, sol.t,
        real_earthquake=real_earthquake,
        earthquake_specific=earthquake_specific
    )    
    
    theta = sol.y[0::2]
    omega = sol.y[1::2]
    
    frames = len(sol.t)
    
    joints = np.zeros((N + 1, 2, frames))
    centers = np.zeros((N, 2, frames))
    
    for f in range(frames):
        com, joint = geometry(theta[:, f], a_cm, b_cm, lengths)
    
        centers[:, :, f] = com + np.array([xp[f], yp[f]])
        joints[:, :, f] = joint + np.array([xp[f], yp[f]])
    
    
    # ------------------- Angle Plot -------------------
    
    fig_angles, ax_angles = plt.subplots(figsize=(9, 4))
    
    for k in range(N):
        ax_angles.plot(sol.t, theta[k], label=f"Link {k+1}")
    
    ax_angles.set(
        xlabel="Time (s)",
        ylabel="Angle (rad)",
        title="Link Angles"
    )
    
    ax_angles.legend()
    ax_angles.grid(True)
    fig_angles.tight_layout()
    
    
    # ------------------- Energy Plot -------------------
    
    E = np.array([
        relative_energy(sol.y[:, f], masses, I_cm, lengths, a_cm, b_cm, G)
        for f in range(frames)
    ])
    
    power = np.array([
        power_balance(sol.t[f], sol.y[:, f], masses, lengths, a_cm, b_cm,
        USE_EARTHQUAKE, USE_OTHER_ACCELERATION, USE_DAMPING, DAMPING, real_earthquake, earthquake_specific,
        FLUID=FLUID)
        for f in range(frames)
    ])

    if FLUID is not None:
        fluid_power = np.array([
            FLUID.generalized_torques(sol.t[f], theta[:, f], omega[:, f]) @ omega[:, f]
            for f in range(frames)
        ])
        print(
            "Energy exchanged with fluid (J):",
            cumulative_trapezoid(fluid_power, sol.t, initial=0.0)[-1]
        )
    
    work = cumulative_trapezoid(
        power, sol.t, initial=0.0
    )
    
    residual = E[:, 2] - E[0, 2] - work
    
    energy_scale = max(
        np.max(np.abs(E[:, 0])),
        np.max(np.abs(E[:, 1])),
        np.max(np.abs(work)),
        1e-12
    )
    
    residual_fraction = residual / energy_scale
    int_error = np.trapezoid(np.abs(residual_fraction), x=sol.t) / (sol.t[-1] - sol.t[0])
    errors.append(int_error)
    
    fig_energy, axes = plt.subplots(
        3, 1, figsize=(9, 7), sharex=True
    )
    
    axes[0].plot(
        sol.t,
        E[:, 2] - E[0, 2],
        label="Measured Relative Energy Change"
    )
    
    axes[0].plot(
        sol.t,
        work,
        "--",
        label="Integrated External Work"
    )
    
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_ylabel("Energy (J)")
    
    axes[1].plot(
        sol.t,
        residual,
        label="Energy Balance Residual"
    )
    
    axes[1].set(
        ylabel="Residual (J)"
    )
    
    axes[1].legend()
    axes[1].grid(True)
    
    axes[2].plot(
        sol.t,
        residual_fraction,
        label="Energy Balance Residual Fraction"
    )
    
    axes[2].set(
        xlabel="Time (s)",
        ylabel="Residual (Fraction)"
    )
    
    axes[2].legend()
    axes[2].grid(True)
    
    fig_energy.tight_layout()
    
    print(
        "Maximum energy balance residual (J):",
        np.max(np.abs(residual))
    )
    
    if ORDER is not None:
        print(
            "Note: finite Taylor order may not preserve "
            "exact Lagrangian energy identities."
        )
    
    # ------------------ Phase Space ------------------

    if PHASE:
        fig_phase, ax_phase = plt.subplots(figsize=(8, 8))

        ax_phase.set_aspect(.25)
        ax_phase.grid(True)

        ax_phase.set(
            xlabel='Angle',
            xlim=(1.2*theta.min(), 1.2*theta.max()),
            ylabel='Angular Velocity (m/s)',
            ylim=(1.2*omega.min(), 1.2*omega.max()),
            title='Phase Space for Pendulum'
        )
        phase_paths = [None]*N
        phase_points = [None]*N
        for k in range(N):
            phase_paths[k]  = ax_phase.plot([], [], alpha=0.5, label=f'Pendulum {k+1}')[0]
            phase_points[k] = ax_phase.plot([], [], marker='o', markerfacecolor='r', color='k')[0]
        
        ax_phase.legend(loc='upper center',
            bbox_to_anchor=(0.5, -0.15),
            ncol=3,
            fontsize='x-small'
        )

        def update_phase(f):
            for k, line in enumerate(phase_paths):
                line.set_data(theta[k, :f], omega[k, :f])
            for k, line in enumerate(phase_points):
                line.set_data([theta[k, f]], [omega[k, f]])

            return *phase_paths, *phase_points,


        animation_phase = FuncAnimation(
            fig_phase,
            update_phase,
            frames=range(0, frames, max(1, round(FRAMERATE / GIF_FRAMERATE))),
            blit=True,
            interval=1000 * max(1, round(FRAMERATE / GIF_FRAMERATE)) / FRAMERATE / PLAY_BACK,
            repeat=False
        )

        fig_phase._animation = animation_phase
        plt.show()

    # ------------------- Animation -------------------
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#ffffff")                  # Inner plot background
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    
    ax.set(
        xlabel="x (m)",
        ylabel="y (m)",
        title="Physical Multi-Link Pendulum"
    )
    
    margin = 1.3 * (
        np.sum(lengths) + np.max(np.hypot(a_cm, b_cm))
    )
    
    if FOLLOW_PIVOT:
        ax.set_xlim(xp[0] - margin, xp[0] + margin)
        ax.set_ylim(yp[0] - margin, yp[0] + margin)
    else:
        ax.set_xlim(np.min(xp) - margin, np.max(xp) + margin)
        ax.set_ylim(np.min(yp) - margin, np.max(yp) + margin)
    
    rods, = ax.plot(
        [], [], "o-",
        color="black",
        lw=2,
        ms=4
    )
    
    cms = ax.scatter(
        [], [],
        s=65,
        color="tab:red",
        label="Centers of Mass",
        zorder=4
    )
    
    pivot, = ax.plot([], [], "ko", ms=8)
    
    trace, = ax.plot(
        [], [],
        color="tab:red",
        alpha=0.35
    )
    
    clock = ax.text(
        0.02, 0.95, "",
        transform=ax.transAxes
    )
    
    ax.legend(loc="upper right")
    
    
    def update(f):
        rods.set_data(
            joints[:, 0, f],
            joints[:, 1, f]
        )
    
        cms.set_offsets(centers[:, :, f])
    
        pivot.set_data(
            [xp[f]],
            [yp[f]]
        )
    
        clock.set_text(f"t = {sol.t[f]:.2f} s")
    
        if TRACE_PATH:
            trace.set_data(
                centers[-1, 0, :f+1],
                centers[-1, 1, :f+1]
            )
    
        if FOLLOW_PIVOT:
            ax.set_xlim(xp[f] - margin, xp[f] + margin)
            ax.set_ylim(yp[f] - margin, yp[f] + margin)
    
        return rods, cms, pivot, trace, clock
    
    # Full redraw is required because FOLLOW_PIVOT changes axis limits.
    blit = False

    animation = FuncAnimation(
        fig,
        update,
        frames=range(0, frames, max(1, round(FRAMERATE / GIF_FRAMERATE))),
        init_func=lambda: update(0),
        blit=blit,
        interval=1000 * max(1, round(FRAMERATE / GIF_FRAMERATE)) / FRAMERATE / PLAY_BACK,
        repeat=False
    )

    fig._animation = animation

    # ----- Plot for Phase space and pendulum movement
    if PHASE:
        fig_combined, (ax_phase_combined, ax_pendulum_combined) = plt.subplots(
            1, 2, figsize=(14, 7)
        )

        # Copy phase-space plot settings
        ax_phase_combined.set(
            xlabel="Angle (rad)",
            ylabel="Angular Velocity (rad/s)",
            title="Phase Space",
            xlim=ax_phase.get_xlim(),
            ylim=ax_phase.get_ylim()
        )
        ax_phase_combined.grid(True)

        combined_phase_paths = []
        combined_phase_points = []

        for k in range(N):
            line, = ax_phase_combined.plot(
                [], [], alpha=0.5, label=f"Pendulum {k+1}"
            )
            point, = ax_phase_combined.plot(
                [], [], "o", color=line.get_color()
            )

            combined_phase_paths.append(line)
            combined_phase_points.append(point)

        ax_phase_combined.legend()

        # Copy pendulum plot settings
        ax_pendulum_combined.set(
            xlabel="x (m)",
            ylabel="y (m)",
            title="Multi-Link Pendulum"
        )

        ax_pendulum_combined.set_aspect("equal")
        ax_pendulum_combined.grid(True)

        ax_pendulum_combined.set_xlim(ax.get_xlim())
        ax_pendulum_combined.set_ylim(ax.get_ylim())

        combined_rods, = ax_pendulum_combined.plot(
            [], [], "o-", color="black", lw=2, ms=4
        )

        combined_cms = ax_pendulum_combined.scatter(
            [], [], s=65, color="tab:red"
        )

        combined_pivot, = ax_pendulum_combined.plot(
            [], [], "ko", ms=8
        )

        combined_trace, = ax_pendulum_combined.plot(
            [], [], color="tab:red", alpha=0.35
        )

        combined_clock = ax_pendulum_combined.text(
            0.02, 0.95, "",
            transform=ax_pendulum_combined.transAxes
        )

        def update_combined(f):
            # Phase space
            for k in range(N):
                combined_phase_paths[k].set_data(
                    theta[k, :f+1], omega[k, :f+1]
                )
                combined_phase_points[k].set_data(
                    [theta[k, f]], [omega[k, f]]
                )

            # Pendulum
            combined_rods.set_data(
                joints[:, 0, f], joints[:, 1, f]
            )

            combined_cms.set_offsets(centers[:, :, f])

            combined_pivot.set_data([xp[f]], [yp[f]])

            combined_clock.set_text(f"t = {sol.t[f]:.2f} s")

            if TRACE_PATH:
                combined_trace.set_data(
                    centers[-1, 0, :f+1],
                    centers[-1, 1, :f+1]
                )

            if FOLLOW_PIVOT:
                ax_pendulum_combined.set_xlim(
                    xp[f] - margin, xp[f] + margin
                )
                ax_pendulum_combined.set_ylim(
                    yp[f] - margin, yp[f] + margin
                )

            return (
                *combined_phase_paths,
                *combined_phase_points,
                combined_rods,
                combined_cms,
                combined_pivot,
                combined_trace,
                combined_clock
            )

        combined_animation = FuncAnimation(
            fig_combined,
            update_combined,
            frames=range(
                0, frames,
                max(1, round(FRAMERATE / GIF_FRAMERATE))
            ),
            init_func=lambda: update_combined(0),
            blit=False,
            interval=1000 * max(
                1, round(FRAMERATE / GIF_FRAMERATE)
            ) / FRAMERATE / PLAY_BACK,
            repeat=False
        )

        fig_combined._animation = combined_animation
        fig_combined.tight_layout()

    else:
        fig_combined = None
        combined_animation = None

    # ----- Plot for x_movement over time - goal of minimizing for earthquake

    x_bottom = centers[-1, 0, :]

    fig_x, ax_x = plt.subplots(figsize=(9, 4))

    ax_x.plot(sol.t, x_bottom - xp, label="Bottom Pendulum - Top Pendulum")

    ax_x.set(
        xlabel="Time (s)",
        ylabel="Relative Horizontal Position (m)",
        title="Bottom Pendulum Horizontal Position Relative to Top Pendulum"
    )

    ax_x.legend()
    ax_x.grid(True)
    fig_x.tight_layout()

    # ----- Plot for x_angular_acceleration over time - goal of minimizing for earthquake

    angular_acceleration = np.array([
        motion(
            sol.t[i],
            sol.y[:, i],
            *motion_args
        )[1::2]
        for i in range(len(sol.t))
    ])

    bottom_angular_acceleration = angular_acceleration[:, -1]
    max_bottom_angular_acceleration = max(bottom_angular_acceleration)
    print(f"Maximum angular acceleration: {max_bottom_angular_acceleration}")

    fig_angular_x, angular_x = plt.subplots(figsize=(9, 4))
    angular_x.plot(sol.t, bottom_angular_acceleration)
    angular_x.set(
        xlabel="Time (s)",
        ylabel="Angular Acceleration (rad/s^2)",
        title="Bottom Link Angular Acceleration"
    )
    angular_x.grid(True)
    fig_angular_x.tight_layout()

    return (
        fig,
        fig_angles,
        fig_energy,
        fig_x,
        fig_angular_x,
        animation,
        fig_phase if PHASE else None,
        animation_phase if PHASE else None,
        fig_combined,
        combined_animation,
        max_bottom_angular_acceleration
    )

def solver_accuracy(methods, angular_errors, errors, solver_runtimes, function_evaluations, OUTPUT_FOLDER):
    if load_cmap is not None:
        hex_colors = load_cmap("Sunset", keep_first_n=len(methods)).colors
    else:
        hex_colors = [plt.cm.plasma(i / max(1, len(methods))) for i in range(len(methods))]

    fig_bar, ax_bar = plt.subplots(figsize=(9, 4))

    ax_bar.bar(methods, errors, color=hex_colors)
    ax_bar.set_yscale("log")
    ax_bar.set_ylabel("Mean Absolute Energy Balance Residual (Fraction)")
    ax_bar.set_xlabel("Numerical Integration Methods")

    fig_bar.tight_layout()

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    fig_bar.savefig(
        OUTPUT_FOLDER / "solver_comparison.png",
        dpi=300, bbox_inches="tight"
    )

    # ----
    
    # Energy residuals above test energy balance; this chart compares trajectories.
    fig_accuracy, ax_accuracy = plt.subplots(figsize=(9, 4))
    ax_accuracy.bar(methods, angular_errors, color=hex_colors)
    ax_accuracy.set_yscale("log")
    ax_accuracy.set(
        xlabel="Numerical Integration Methods",
        ylabel="RMS Angular Difference (rad)",
        title="Trajectory Difference from High-Accuracy DOP853 Reference"
    )
    ax_accuracy.grid(axis="y", alpha=0.3)
    fig_accuracy.tight_layout()
    fig_accuracy.savefig(OUTPUT_FOLDER / "trajectory_accuracy.png", dpi=300, bbox_inches="tight")

    fig_cost, ax_cost = plt.subplots(figsize=(9, 4))
    ax_cost.bar(methods, [solver_runtimes[m] for m in methods], color=hex_colors)
    ax_cost.set(
        xlabel="Numerical Integration Methods",
        ylabel="Integration Runtime (s)",
        title="Numerical Solver Runtime (Excluding Plots and GIFs)"
    )
    ax_cost.grid(axis="y", alpha=0.3)
    fig_cost.tight_layout()
    fig_cost.savefig(OUTPUT_FOLDER / "solver_runtime.png", dpi=300, bbox_inches="tight")

    print("\nMethod | RMS angle difference (rad) | Runtime (s) | Function evaluations")
    for m, error, nfev in zip(methods, angular_errors, function_evaluations):
        print(f"{m:6s} | {error:.6e} | {solver_runtimes[m]:.3f} | {nfev}")

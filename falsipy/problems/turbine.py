"""A wind turbine with pitch and torque control, in the spirit of the wind
turbine of ARCH-COMP (WT), but much simpler.

A 5 MW turbine (rotor radius 63 m, gearbox ratio 97) driven by the wind speed
v. The rotor speed W follows

    J dW/dt = P_aero / W - 97 Mg,   P_aero = 0.5 rho pi R^2 Cp(lambda, theta) v^3,

with the usual empirical power coefficient Cp of the tip speed ratio
lambda = W R / v and the blade pitch theta. Below the rated speed the
generator torque Mg grows with the square of the speed (maximum power
tracking) and then ramps up to the rated torque; once the blades pitch, Mg
keeps the power at 5 MW, up to the largest torque of 47.4 kNm. A gain-scheduled PI
controller on the speed error sets the pitch demand theta_d in [0, 30] deg; the
pitch follows it at most 4 deg/s. The turbine starts at rest at the first
wind speed's equilibrium.

Input: the wind speed v in [8, 16] m/s over 630 s, a piecewise linear signal
with 63 pieces of 10 s (64 values): a long horizon and a high input
dimension. Outputs: the pitch theta and its demand theta_d (deg), the
generator torque demand Mg (kNm) and the rotor speed W (rpm).
"""

import math

import numpy as np

from ..problem import Output, PiecewiseLinear, Problem, SignalInput, System

DT = 0.2
HORIZON = 630
RHO, RADIUS, GEAR = 1.225, 63.0, 97.0
AREA = math.pi * RADIUS ** 2
INERTIA = 4.0e7                     # kg m^2, rotor and generator seen from the rotor
P_RATED = 5.0e6                     # W
MG_MAX = 47402.9                    # Nm, the generator's largest torque
W_RATED = 12.1 * math.pi / 30       # rad/s
CP_MAX, LAMBDA_OPT = 0.48, 8.1
# Region 2: the generator torque (Nm) that keeps the tip speed ratio at its optimum.
K_TORQUE = 0.5 * RHO * AREA * RADIUS ** 3 * CP_MAX / LAMBDA_OPT ** 3 / GEAR
PITCH_MAX, PITCH_RATE = 30.0, 4.0
# PI gains of the pitch controller at zero pitch, in deg per rad/s of rotor speed error (and per rad).
KP, KI = 0.01883 * GEAR * 180 / math.pi, 0.008068 * GEAR * 180 / math.pi
SCHEDULE = 6.3                      # deg: the gains halve at this pitch


def power_coefficient(tip_speed_ratio, pitch):
    inv = 1 / (tip_speed_ratio + 0.08 * pitch) - 0.035 / (pitch ** 3 + 1)
    return max(0.0, 0.5176 * (116 * inv - 0.4 * pitch - 5) * math.exp(-21 * inv) + 0.0068 * tip_speed_ratio)


def generator_torque(w, pitch):
    """Generator torque (Nm) for the rotor speed w (rad/s) and the pitch (deg)."""
    constant_power = min(MG_MAX, P_RATED / (GEAR * max(w, 0.1)))
    if pitch > 1.0:
        # Region 3: constant power.
        return constant_power
    # Region 2: optimal tip speed ratio; region 2 1/2: a linear ramp to the
    # rated torque between 95 % and 100 % of the rated speed.
    w1 = 0.95 * W_RATED
    if w <= w1:
        return K_TORQUE * w ** 2
    ramp = K_TORQUE * w1 ** 2 + (P_RATED / (GEAR * W_RATED) - K_TORQUE * w1 ** 2) * (w - w1) / (W_RATED - w1)
    return min(ramp, constant_power)


def simulate(wind, substeps=2):
    n = len(wind)
    out = np.empty((n, 4))
    h = DT / substeps
    w = W_RATED * min(1.0, wind[0] / 11.4)
    pitch = demand = 0.0
    integral = 0.0
    for k in range(n):
        v = wind[k]
        mg = generator_torque(w, pitch)
        out[k] = (pitch, demand, mg / 1000, w * 30 / math.pi)
        for _ in range(substeps):
            mg = generator_torque(w, pitch)
            cp = power_coefficient(w * RADIUS / v, pitch)
            aero_torque = 0.5 * RHO * AREA * cp * v ** 3 / max(w, 0.1)
            w = max(0.0, w + h * (aero_torque - GEAR * mg) / INERTIA)
            # Gain-scheduled PI pitch controller with anti-windup.
            error = w - W_RATED
            gain = 1 / (1 + pitch / SCHEDULE)
            integral = min(PITCH_MAX / (KI * gain), max(0.0, integral + h * error))
            demand = min(PITCH_MAX, max(0.0, gain * (KP * error + KI * integral)))
            pitch += max(-PITCH_RATE * h, min(PITCH_RATE * h, demand - pitch))
    return out


def turbine(v):
    out = simulate(v)
    return {"theta": out[:, 0], "theta_d": out[:, 1], "Mg": out[:, 2], "W": out[:, 3]}


TURBINE = System("turbine", turbine, [SignalInput("v", 8, 16)],
                 [Output("theta", 0, 30), Output("theta_d", 0, 30), Output("Mg", 0, 50), Output("W", 0, 30)],
                 horizon=HORIZON, sampling_period=DT, parametrization={"v": PiecewiseLinear.uniform(63, HORIZON)})

# Counterexamples (found by random search).
WIND_PITCH = [
    9.2199, 8.2249, 10.2838, 14.6441, 8.7939, 8.1527, 15.9924, 15.9718, 15.8801, 9.8004, 14.638, 9.1449,
    11.0152, 8.0158, 8.7619, 15.201, 13.2758, 8.7335, 9.7097, 15.0671, 15.0321, 15.291, 15.0216, 15.3193,
    14.4342, 15.038, 14.1148, 15.3817, 14.548, 10.8326, 8.0954, 13.6284, 11.0068, 14.3937, 9.2586, 11.6913,
    8.5643, 9.6737, 13.4113, 9.4643, 13.7689, 11.9565, 10.0773, 10.0132, 10.3784, 8.348, 10.1891, 10.9498,
    10.3423, 8.8347, 11.3173, 11.1653, 15.737, 9.2436, 8.7771, 15.4795, 8.9306, 12.189, 9.4248, 15.5958,
    9.0006, 11.0869, 8.4349, 9.0594]
WIND_TORQUE = [
    13.7256, 13.9345, 10.092, 13.7155, 10.7965, 8.4787, 14.3441, 11.3467, 8.714, 10.728, 12.5326, 12.2442, 14.5768,
    9.7824, 9.1129, 8.5789, 14.2385, 12.008, 15.8866, 9.4322, 15.7458, 8.0901, 9.384, 12.4605, 15.6586, 9.7071,
    15.8406, 11.7357, 10.6959, 10.1479, 8.6676, 15.0254, 11.1124, 12.3415, 14.5155, 15.5879, 8.1797, 12.3725, 8.9167,
    9.4259, 13.1148, 11.8546, 15.9429, 15.996, 8.0516, 15.1379, 9.8927, 10.0032, 10.4563, 8.8882, 9.7165, 14.6827,
    11.2355, 8.7241, 15.1972, 12.2207, 10.5889, 14.5809, 10.416, 11.1699, 10.9828, 13.0438, 9.8421, 14.6745]
WIND_OVERSPEED = [
    9.1218, 11.5605, 14.9753, 8.5539, 11.8404, 11.6081, 14.1322, 9.2842, 9.6783, 12.3502, 10.2953, 10.1487, 10.8368,
    14.9753, 14.4971, 15.0473, 15.7373, 14.725, 10.3709, 13.9665, 13.1337, 12.7198, 11.1412, 15.3558, 8.2559, 8.4756,
    8.934, 11.2691, 10.9492, 8.1635, 8.8649, 15.2947, 11.1308, 8.3804, 14.7922, 15.8669, 13.6486, 15.9361, 15.9438,
    14.743, 15.0419, 8.7262, 14.8617, 12.2364, 9.9855, 14.8173, 11.8759, 13.4248, 13.1521, 14.5155, 10.2412, 9.0695,
    11.8563, 11.3064, 12.0748, 12.9984, 13.0036, 14.8952, 10.4041, 12.7191, 9.0445, 10.4092, 8.7331, 14.0793]
WIND_TRACKING = [
    13.1891, 9.7529, 9.9601, 15.1243, 11.7505, 14.0647, 9.6631, 11.5151, 15.3775, 15.8503, 12.4886, 9.9412, 12.0919,
    12.6562, 12.7568, 15.5518, 14.9065, 8.6057, 10.4162, 13.167, 11.851, 15.4598, 14.753, 13.2612, 11.9244, 15.6569,
    15.1165, 9.931, 14.3832, 11.6219, 15.9894, 15.9589, 8.0388, 12.1211, 8.9581, 9.4406, 14.3309, 13.2196, 8.1961,
    15.678, 13.8249, 13.6854, 10.6977, 15.8681, 8.9091, 12.1729, 10.0625, 15.1376, 13.6835, 12.3395, 9.019, 11.3676,
    11.4457, 13.5907, 15.3746, 11.3971, 10.1901, 11.1803, 9.7999, 11.3533, 12.7934, 8.9209, 15.5364, 12.9031]

PROBLEMS = [
    Problem("turbine_pitch", TURBINE, "always[30,630] theta <= 21", counterexample={"v": WIND_PITCH},
            landscape="smooth",
            tags=("archcomplike",),
            description="Like ARCH-COMP WT1: the pitch stays at most 21 deg. Only a strong gust after a lull, "
                        "when the rotor runs fast, needs that much pitch."),
    Problem("turbine_torque", TURBINE, "always[30,630] Mg >= 12", counterexample={"v": WIND_TORQUE}, landscape="smooth",
            tags=("archcomplike",),
            description="Like ARCH-COMP WT2 (lower bound): the generator torque stays at 12 kNm or more. A sudden "
                        "lull at full pitch slows the rotor below its optimal speed."),
    Problem("turbine_overspeed", TURBINE, "always[30,630] W <= 13.86", counterexample={"v": WIND_OVERSPEED},
            landscape="smooth",
            tags=("archcomplike",),
            description="Like ARCH-COMP WT3: the rotor speed stays at most 13.86 rpm. The pitch rate limit lets a "
                        "fast rise of the wind speed overspeed the rotor."),
    Problem("turbine_tracking", TURBINE, "always[30,629] eventually[0,1] |theta - theta_d| <= 2.6",
            counterexample={"v": WIND_TRACKING},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP WT4: the pitch is never more than 2.6 deg from its demand for over 1 s. "
                        "The demand must change faster than the 4 deg/s the pitch can follow, for long enough."),
]

"""A platoon of five cars, in the spirit of the chasing cars of ARCH-COMP (CC).

Car 1 leads; its throttle and brake are the inputs. Cars 2-5 follow with an
adaptive cruise control: each one accelerates towards a gap of 4 m + 1 s
times its speed and towards the speed of the car in front,

    a_cmd = clip(0.5 (d - 4 - v) + 0.9 (v_front - v), -7, 2.5),

and its acceleration follows a_cmd with a lag of 0.6 s (engine and brakes).
The lag makes the platoon string unstable: a change of the leader's speed
grows from car to car. The leader accelerates by 3 throttle - 8 brake - air
drag. All cars start at rest, 10 m apart. Speeds never go below 0, and a car
that reaches the car in front collides with it: the gap stays at 0 or above.

Inputs: throttle and brake of the leader in [0, 1], piecewise constant signals
with 10 pieces of 10 s over 100 s (20 values). Outputs: the gaps d1 (between
cars 1 and 2), ..., d4 (between cars 4 and 5), in m.

The requirements follow ARCH-COMP CC1-CC5 and CCx with thresholds for this
model: they compare gaps and nest temporal operators up to three levels.
"""

import numpy as np

from ..problem import Output, PiecewiseConstant, Problem, SignalInput, System

DT = 0.1
HORIZON = 100
CARS = 5
GAP0 = 10.0
KP, KV, A_MAX, A_MIN, LAG = 0.5, 0.9, 2.5, -7.0, 0.6


def simulate(throttle, brake, substeps=2):
    n = len(throttle)
    gaps = np.empty((n, CARS - 1))
    y = -GAP0 * np.arange(CARS, dtype=float)
    v = np.zeros(CARS)
    a = np.zeros(CARS)
    h = DT / substeps
    for k in range(n):
        gaps[k] = y[:-1] - y[1:]
        for _ in range(substeps):
            acc = np.empty(CARS)
            acc[0] = 3.0 * throttle[k] - 8.0 * brake[k] - 0.002 * v[0] ** 2
            d = y[:-1] - y[1:]
            command = np.clip(KP * (d - 4.0 - v[1:]) + KV * (v[:-1] - v[1:]), A_MIN, A_MAX)
            a[1:] += h * (command - a[1:]) / LAG
            acc[1:] = a[1:]
            y += h * v
            v = np.maximum(0.0, v + h * acc)
            # A car that reaches the car in front collides with it: it stops at
            # its rear and drives on at the slower of the two speeds.
            for i in range(1, CARS):
                if y[i] > y[i - 1]:
                    y[i] = y[i - 1]
                    v[i] = min(v[i], v[i - 1])
    return gaps


def platoon(throttle, brake):
    gaps = simulate(throttle, brake)
    return {f"d{i + 1}": gaps[:, i] for i in range(CARS - 1)}


PLATOON = System("platoon", platoon, [SignalInput("throttle", 0, 1), SignalInput("brake", 0, 1)],
                 [Output(f"d{i + 1}", 0, 300) for i in range(CARS - 1)], horizon=HORIZON, sampling_period=DT,
                 parametrization={"throttle": PiecewiseConstant.uniform(10, HORIZON),
                                  "brake": PiecewiseConstant.uniform(10, HORIZON)})

PROBLEMS = [
    Problem("platoon_gap", PLATOON, "always[0,100] d4 < 36.7",
            counterexample={
                "throttle": [0.6551, 0.9682, 0.9834, 0.1263, 0.1865, 0.9971, 0.8819, 0.5747, 0.398, 0.6974],
                "brake": [0.0318, 0.0074, 0.0211, 0.412, 0.9208, 0.4919, 0.4924, 0.9063, 0.3487, 0.5105]},
            landscape="smooth", tags=("archcomplike",),
            description="Like ARCH-COMP CC1: open a gap of 36.7 m before the last car. A strong acceleration of the "
                        "leader is amplified down the platoon."),
    Problem("platoon_close_up", PLATOON, "always[0,70] eventually[0,30] d4 < 25",
            counterexample={
                "throttle": [0.0869, 0.5816, 0.7054, 0.8791, 0.935, 0.8692, 0.914, 0.9679, 0.4978, 0.3625],
                "brake": [0.421, 0.0763, 0.1954, 0.1048, 0.0296, 0.0912, 0.0169, 0.0664, 0.4483, 0.3587]},
            landscape="smooth", tags=("archcomplike",),
            description="Like ARCH-COMP CC2 (always eventually): keep the last gap at 25 m or more for 30 s, which "
                        "needs the platoon to drive fast for that long."),
    Problem("platoon_lead_or_tail", PLATOON, "always[0,80] ((always[0,20] d1 <= 32) or (eventually[0,20] d4 >= 14.3))",
            counterexample={
                "throttle": [0.4078, 0.9501, 0.2905, 0.2964, 0.4276, 0.7348, 0.0984, 0.9684, 0.7071, 0.3158],
                "brake": [0.7855, 0.0068, 0.89, 0.1209, 0.2726, 0.805, 0.9923, 0.0145, 0.5384, 0.7151]},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP CC3: within 20 s, open the first gap beyond 32 m without the last gap "
                        "reaching 14.3 m. The disjunction makes the robustness the larger of two distances."),
    Problem("platoon_settle", PLATOON, "always[0,65] eventually[0,30] always[0,5] d4 <= 27.5",
            counterexample={
                "throttle": [0.6457, 0.9278, 0.9312, 0.9729, 0.7719, 0.9912, 0.1816, 0.212, 0.1786, 0.4279],
                "brake": [0.0176, 0.0384, 0.0336, 0.0456, 0.0766, 0.2597, 0.0536, 0.1346, 0.1054, 0.6655]},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP CC4 (three nested operators): for 35 s, never keep the last gap at most "
                        "27.5 m for 5 s in a row."),
    Problem("platoon_follow", PLATOON,
            "always[0,72] eventually[0,8] ((always[0,5] d1 >= 20) -> (always[5,20] d4 >= 4.2))",
            counterexample={
                "throttle": [0.3303, 0.1086, 0.4959, 0.9103, 0.6789, 0.6188, 0.9925, 0.9604, 0.0943, 0.4118],
                "brake": [0.528, 0.2992, 0.3898, 0.6597, 0.1438, 0.0962, 0.0548, 0.1176, 0.9919, 0.5057]},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP CC5: a wide first gap for 13 s while the last gap drops below 4.2 m: the "
                        "leader speeds up while the tail is still slow."),
    Problem("platoon_collision", PLATOON, "always[0,14] (d1 > 0.5 and d2 > 0.5 and d3 > 0.5 and d4 > 0.5)",
            counterexample={
                "throttle": [0.9723, 0.0463, 0.5553, 0.6583, 0.8464, 0.8484, 0.7126, 0.0644, 0.7378, 0.4145],
                "brake": [0.0546, 0.964, 0.1282, 0.7179, 0.8961, 0.8907, 0.0543, 0.799, 0.093, 0.7503]},
            landscape="smooth", tags=("archcomplike",),
            description="Like ARCH-COMP CCx: in the first 14 s, all four gaps stay above 0.5 m. Only a hard "
                        "brake right after a fast start makes a follower come that close so early; the robustness "
                        "is the smallest gap."),
]

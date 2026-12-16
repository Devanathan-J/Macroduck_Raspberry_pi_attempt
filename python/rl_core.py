# Adapted from Microduck deployment processing (Pollen Robotics).
# Modified for XGO Duck joint mapping, policies, filtering and MCU sample timing.
# Upstream portions: Apache-2.0; see THIRD_PARTY_NOTICES.md and LICENSES/.
"""Policy/filter math synchronized with rl/raspi_deploy infer.py and duck.py."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np


GYRO_ALPHA = 0.5

VEL_ALPHA = 0.4

FEEDBACK_PERIOD = 0.01  # 100 Hz feedback and EMA reference interval.

GRAVITY_TAU = 0.3

# Static IMU attitude when the robot is standing level, in the policy body frame
# (degrees). Stand still and read grav: pitch = atan2(gy, -gz), roll = atan2(gx, -gz).
IMU_BIAS_DEG = (0.0, 0.0, 0.0)  # roll, pitch, yaw

MOTOR_IDS = [
    10, 11, 12, 13, 14,
    20, 21, 22, 23, 24,
    30, 31, 32, 33, 34,
]

# Standing fallback pose in MOTOR_IDS order:
# IDs 10..14 = RIGHT leg, 20..24 = LEFT leg, 30..33 = head, 34 = mouth (virtual).
# Overridden at import time by python/motor_calib.json "standing_rad" when present.
_FALLBACK_DEFAULT_DEG = [
    0.0, 5.0, 4.0, -7.8, 11.0,    # 10-14: right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
    0.0, -2.5, -9.4, 7.4, -12.3,  # 20-24: left leg  (hip_yaw, hip_roll, hip_pitch, knee, ankle)
    -22.5, -23.8, -3.9, 0.5, 0.0, # 30-34: neck_pitch, head_pitch, head_yaw, head_roll, mouth
]


def _load_default_deg() -> List[float]:
    path = Path(__file__).resolve().parent / "motor_calib.json"
    if not path.is_file():
        return list(_FALLBACK_DEFAULT_DEG)
    data = json.loads(path.read_text(encoding="utf-8"))
    standing_rad = data.get("standing_rad", {})
    joints = data.get("joints", {})
    id_to_deg = {
        int(info["id"]): math.degrees(float(standing_rad[name]))
        for name, info in joints.items()
        if name in standing_rad
    }
    return [id_to_deg.get(sid, _FALLBACK_DEFAULT_DEG[i]) for i, sid in enumerate(MOTOR_IDS)]


DEFAULT_DEG = _load_default_deg()

# Fixed Roller leg home, keyed by motor ID. Neck/head retain the model's home.
ROLLER_LEG_DEFAULT_DEG = {
    20: 0.0, 21: 2.0, 22: -8.5, 23: 8.5, 24: 17.0,
    10: 0.0, 11: -2.0, 12: 8.5, 13: -8.5, 14: -17.0,
}

# Must match xgoduck_walk.onnx joint_names order:
# right_hip_yaw..right_ankle (10..14), left_hip_yaw..left_ankle (20..24), neck_pitch..head_roll (30..33).
POLICY_IDS = [
    10, 11, 12, 13, 14,
    20, 21, 22, 23, 24,
    30, 31, 32, 33,
]

POLICY_INDEX = np.array([MOTOR_IDS.index(i) for i in POLICY_IDS])

HOME_DEG = np.array(DEFAULT_DEG, dtype=np.float32)[POLICY_INDEX]

MOUTH_INDEX = MOTOR_IDS.index(34)

MOUTH_MAX_DEG = 30.0
MOUTH_MIN_DEG = -3.0

OBS_DIM = 61

ACTION_DIM = 14

# Matches Mjlab-Velocity-Flat-Macroduck-FF metadata ('action_scale': '0.25').
ACTION_SCALE = 0.25

# microduck_rl / mjlab policies are UNFILTERED (no action low-pass in training).
ACTION_ALPHA = 0.40

ACTION_ALPHA_HEAD = 0.0

@dataclass
class State:
    acc: List[float]
    gyro: List[float]
    angles: List[float]  # MOTOR_IDS order
    vels: List[float]
    grav: List[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    gyro_rad: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

def _rotate_imu_bias(vec: List[float]) -> List[float]:
    """Rotate an IMU vector to cancel IMU_BIAS_DEG. Identity when the bias is zero."""
    roll, pitch, yaw = IMU_BIAS_DEG
    if roll == 0.0 and pitch == 0.0 and yaw == 0.0:
        return vec
    r, p, y = math.radians(roll), math.radians(pitch), math.radians(yaw)
    x, yv, z = vec
    if y:
        cy, sy = math.cos(y), math.sin(y)
        x, yv = x * cy - yv * sy, x * sy + yv * cy
    if r:
        cr, sr = math.cos(r), math.sin(r)
        yv, z = yv * cr - z * sr, yv * sr + z * cr
    if p:
        cp, sp = math.cos(p), math.sin(p)
        x, z = x * cp + z * sp, -x * sp + z * cp
    return [x, yv, z]


class ImuFilter:
    """Body-frame gravity: gyro prediction plus accel-magnitude-weighted correction. No bias estimate."""

    def __init__(self, gyro_alpha: float = GYRO_ALPHA, vel_alpha: float = VEL_ALPHA,
                 gravity_tau_s: float = GRAVITY_TAU, *, body_transform=None) -> None:
        self.gyro_alpha = gyro_alpha
        self.vel_alpha = vel_alpha
        self.gravity_tau_s = gravity_tau_s
        self.body_transform = body_transform
        self._gravity: Optional[List[float]] = None
        self._gyro: Optional[List[float]] = None
        self._vel: Optional[List[float]] = None

    def update(self, st: State, dt: float = FEEDBACK_PERIOD, *, imu_dt=None,
               update_imu=True) -> State:
        velocity_dt = max(0.001, min(dt, 0.1))
        if self._vel is None or dt > 0.1:
            self._vel = list(st.vels)
        else:
            va = self.vel_alpha ** (velocity_dt / FEEDBACK_PERIOD)
            self._vel = [va * o + (1 - va) * n for o, n in zip(self._vel, st.vels)]
        if not update_imu:
            st.grav = list(self._gravity or [0.0, 0.0, -1.0])
            st.gyro_rad = [math.radians(v) for v in (self._gyro or [0.0]*3)]
            st.vels = list(self._vel)
            return st
        dt = dt if imu_dt is None else imu_dt
        # With axis_map=(1, 2, 3), pi_bridge outputs specific force in macroduck_v4 body frame (+X right, +Y fwd, +Z up).
        # Standing upright reads acc ~ [0, 0, +g]; negate acc to match projected_gravity [0, 0, -1].
        acc_n = [-st.acc[0], -st.acc[1], -st.acc[2]]
        gyro_n = list(st.gyro)
        if self.body_transform is None:
            acc_n, gyro_n = _rotate_imu_bias(acc_n), _rotate_imu_bias(gyro_n)
        else:
            acc_n, gyro_n = self.body_transform(acc_n, gyro_n)
        norm = math.sqrt(sum(v * v for v in acc_n))
        acc_unit = [v / norm for v in acc_n] if norm > 1e-6 else None
        # Large gaps cannot be reconstructed from a single angular-rate sample.
        reset = self._gravity is None or dt > 0.1
        dt = max(0.001, min(dt, 0.1))
        if reset:
            self._gravity = acc_unit if acc_unit is not None else [0.0, 0.0, -1.0]
            self._gyro = gyro_n
        else:
            gx, gy, gz = self._gravity
            wx, wy, wz = [math.radians(v) for v in gyro_n]
            # A world-fixed vector in rotating body coordinates: dg/dt = -omega x g.
            predicted = [gx + (wz * gy - wy * gz) * dt,
                         gy + (wx * gz - wz * gx) * dt,
                         gz + (wy * gx - wx * gy) * dt]
            pnorm = math.sqrt(sum(v * v for v in predicted))
            predicted = [v / pnorm for v in predicted]
            trust = max(0.0, 1.0 - abs(norm / 9.8 - 1.0) / 0.2)
            gain = (1.0 - math.exp(-dt / self.gravity_tau_s)) * trust
            if acc_unit is not None:
                predicted = [(1 - gain) * p + gain * a for p, a in zip(predicted, acc_unit)]
            pnorm = math.sqrt(sum(v * v for v in predicted))
            self._gravity = [v / pnorm for v in predicted]
            # IMU smoothing follows source time; servo velocity follows receive time.
            ga = self.gyro_alpha ** (dt / FEEDBACK_PERIOD)
            self._gyro = [ga * o + (1 - ga) * n for o, n in zip(self._gyro, gyro_n)]
        st.grav = list(self._gravity)
        st.gyro_rad = [v * math.pi / 180.0 for v in self._gyro]
        st.vels = list(self._vel)
        return st

def policy_from_state(st: State, home_deg=HOME_DEG) -> Tuple[np.ndarray, np.ndarray]:
    """Absolute joint degrees minus the home pose, then converted to radians."""
    q_deg = np.asarray(st.angles, dtype=np.float32)[POLICY_INDEX]
    v_deg = np.asarray(st.vels, dtype=np.float32)[POLICY_INDEX]
    return np.deg2rad(q_deg - home_deg), np.deg2rad(v_deg)

def build_obs(
    st: State,
    prev_action: np.ndarray,
    twist: np.ndarray,
    head: np.ndarray,
    out: np.ndarray | None = None,
    home_deg=HOME_DEG,
) -> np.ndarray:
    obs = np.empty(OBS_DIM, dtype=np.float32) if out is None else out
    obs[0:3] = st.gyro_rad
    obs[3:6] = st.grav
    obs[6:20], obs[20:34] = policy_from_state(st, home_deg)
    obs[34:48] = prev_action
    obs[48:51] = twist
    obs[51:55] = head
    obs[55:61] = 0.0
    return obs

def action_to_deg(action: np.ndarray, mouth_deg: float = 0.0, *, home_deg=HOME_DEG,
                  action_scale=ACTION_SCALE) -> List[float]:
    """Policy output is radians relative to home. Convert to degrees and add the home pose."""
    q_deg = home_deg + np.rad2deg(action_scale * action)
    targets = np.zeros(len(MOTOR_IDS), dtype=np.float32)
    targets[POLICY_INDEX] = q_deg
    targets[MOUTH_INDEX] = float(np.clip(mouth_deg, MOUTH_MIN_DEG, MOUTH_MAX_DEG))
    return targets.tolist()
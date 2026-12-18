"""Load simulated joint trajectory from servo_gait_log.md and offset it relative to the physical robot's DEFAULT_DEG."""
from __future__ import annotations
import math
from pathlib import Path

try:
    from rl_core import DEFAULT_DEG, MOTOR_IDS
except ImportError:
    from python.rl_core import DEFAULT_DEG, MOTOR_IDS

JOINT_NAMES = (
    'right_hip_yaw', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle',
    'left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle',
    'neck_pitch', 'head_pitch', 'head_yaw', 'head_roll',
)

_DEG_PER_TICK = 360.0 / 4096.0

SIM_NEUTRAL_TICKS = (
    2055, 2153, 2133, 2012, 2179,
    2031, 1924, 1964, 2148, 1801,
    1753, 1900, 2050, 2009,
)


def _find_gait_path(path: Path | None = None) -> Path | None:
    if path is not None:
        return path if path.is_file() else None
    here = Path(__file__).resolve().parent
    for candidate in (here / 'servo_gait_log.md', here.parent / 'servo_gait_log.md'):
        if candidate.is_file():
            return candidate
    return None


def load_gait_data(path: Path | None = None) -> tuple[list[list[float]], list[list[float]]]:
    p = _find_gait_path(path)
    if p is None:
        return [], []

    pos_cols: list[int] | None = None
    trq_cols: list[int] | None = None
    is_ticks = False
    frames: list[list[float]] = []
    torques: list[list[float]] = []

    for line in p.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line.startswith('|'):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        if pos_cols is None:
            if 't_s' in cells and f'pos_ticks_{JOINT_NAMES[0]}' in cells:
                pos_cols = [cells.index(f'pos_ticks_{name}') for name in JOINT_NAMES]
                is_ticks = True
                trq_cols = [cells.index(f'torque_{name}') for name in JOINT_NAMES] if f'torque_{JOINT_NAMES[0]}' in cells else None
            elif 't_s' in cells and f'pos_{JOINT_NAMES[0]}' in cells:
                pos_cols = [cells.index(f'pos_{name}') for name in JOINT_NAMES]
                is_ticks = False
                trq_cols = [cells.index(f'torque_{name}') for name in JOINT_NAMES] if f'torque_{JOINT_NAMES[0]}' in cells else None
            continue
        if not cells or cells[0].startswith('---'):
            continue
        try:
            if is_ticks:
                deg = [
                    float(DEFAULT_DEG[i]) + (float(cells[idx]) - SIM_NEUTRAL_TICKS[i]) * _DEG_PER_TICK
                    for i, idx in enumerate(pos_cols)
                ]
            else:
                deg = [math.degrees(float(cells[idx])) for idx in pos_cols]
            deg.append(0.0)  # virtual mouth (ID 34)
            if len(deg) == len(MOTOR_IDS):
                frames.append(deg)
                if trq_cols is not None:
                    torques.append([float(cells[idx]) for idx in trq_cols])
                else:
                    torques.append([0.0] * len(JOINT_NAMES))
        except (ValueError, IndexError):
            continue

    return frames, torques


def load_gait_log(path: Path | None = None) -> list[list[float]]:
    frames, _ = load_gait_data(path)
    return frames
"""Load simulated joint trajectory from servo_gait_log.md and offset it relative to the physical robot's DEFAULT_DEG."""
from __future__ import annotations
import json
import math
import os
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


def load_gait_trajectory(path: Path | None = None):
    configured_path = os.environ.get('DUCK_GAIT_LOG')
    if path is None and configured_path:
        path = Path(configured_path)
    p = _find_gait_path(path)
    if p is None:
        return [], [], []

    reference_path = os.environ.get('DUCK_GAIT_REFERENCE')
    references = None
    if reference_path:
        references = json.loads(Path(reference_path).read_text(encoding='utf-8'))
    neutral = SIM_NEUTRAL_TICKS
    signs = [1] * len(JOINT_NAMES)
    if references is not None:
        neutral = [float(references[name]['standing_tick']) for name in JOINT_NAMES]
        signs = [float(references[name]['sign']) for name in JOINT_NAMES]
        if any(not 0 <= tick <= 4095 for tick in neutral) or any(sign not in (-1, 1) for sign in signs):
            raise ValueError('Invalid simulation standing tick or direction in gait reference')

    scale = gait_factor('DUCK_GAIT_SCALE')

    pos_cols: list[int] | None = None
    trq_cols: list[int] | None = None
    is_ticks = False
    frames: list[list[float]] = []
    torques: list[list[float]] = []
    times: list[float] = []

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
            if pos_cols is not None:
                time_col = cells.index('t_s')
            continue
        if not cells or cells[0].startswith('---'):
            continue
        try:
            sample_time = float(cells[time_col])
            if is_ticks:
                ticks = [float(cells[idx]) for idx in pos_cols]
                if any(not 0 <= tick <= 4095 for tick in ticks):
                    raise ValueError('position tick outside 0–4095')
                deg = [
                    DEFAULT_DEG[i] + scale * signs[i] * (tick - neutral[i]) * _DEG_PER_TICK
                    for i, tick in enumerate(ticks)
                ]
            else:
                deg = [
                    DEFAULT_DEG[i] + scale * (math.degrees(float(cells[idx])) - DEFAULT_DEG[i])
                    for i, idx in enumerate(pos_cols)
                ]
            deg.append(0.0)  # virtual mouth (ID 34)
            torque = [float(cells[idx]) for idx in trq_cols] if trq_cols is not None else []
            if not all(math.isfinite(x) for x in (sample_time, *deg, *torque)):
                raise ValueError('non-finite sample')
            if times and sample_time <= times[-1]:
                raise ValueError('timestamps must increase')
        except (ValueError, IndexError) as exc:
            raise ValueError(f'Invalid gait frame in {p}: {exc}') from exc
        times.append(sample_time)
        frames.append(deg)
        torques.append(torque)

    if len(times) < 2:
        raise ValueError(f'Expected at least two gait frames in {p}')
    return frames, torques, [sample - times[0] for sample in times]


def gait_factor(name: str) -> float:
    value = float(os.environ.get(name, '1'))
    if not 0 < value <= 1:
        raise ValueError(f'{name} must be greater than 0 and at most 1')
    return value


def gait_limit_report(frames, limits):
    report = []
    for i, name in enumerate(JOINT_NAMES):
        sid = MOTOR_IDS[i]
        low, high = limits.get(sid, (-math.inf, math.inf))
        values = [frame[i] for frame in frames]
        count = sum(value < low or value > high for value in values)
        report.append((sid, name, min(values), max(values), low, high, count))
    return report


def load_gait_data(path: Path | None = None) -> tuple[list[list[float]], list[list[float]]]:
    frames, torques, _ = load_gait_trajectory(path)
    return frames, torques


def load_gait_log(path: Path | None = None) -> list[list[float]]:
    frames, _ = load_gait_data(path)
    return frames


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Check replay ranges against motor_calib.json.')
    parser.add_argument('--reference-template', action='store_true',
                        help='Print an editable JSON reference for all 14 physical joints.')
    args = parser.parse_args()
    if args.reference_template:
        print(json.dumps({
            name: {'standing_tick': tick, 'sign': 1}
            for name, tick in zip(JOINT_NAMES, SIM_NEUTRAL_TICKS)
        }, indent=2))
        raise SystemExit(0)

    from pi_bridge import JOINT_LIMITS_DEG

    frames, _, times = load_gait_trajectory()
    if not frames:
        raise SystemExit('Gait file missing')
    print(f'{len(frames)} frames, {times[-1] / gait_factor("DUCK_GAIT_RATE"):.2f} seconds')
    report = gait_limit_report([DEFAULT_DEG, *frames], JOINT_LIMITS_DEG)
    for sid, name, minimum, maximum, low, high, count in report:
        print(f'{sid} {name:16} goal {minimum:6.1f}..{maximum:5.1f} deg '
              f'limit {low:6.1f}..{high:5.1f} deg, {count} outside')
    raise SystemExit(any(row[-1] for row in report))

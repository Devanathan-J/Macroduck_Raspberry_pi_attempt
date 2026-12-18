"""Background CSV logger for Walking Motion hardware feedback (writes to data/)."""
from __future__ import annotations
import csv
from datetime import datetime
import queue
import threading
import time
from app_paths import DATA
from rl_core import MOTOR_IDS

JOINT_NAMES = (
    'right_hip_yaw', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle',
    'left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle',
    'neck_pitch', 'head_pitch', 'head_yaw', 'head_roll',
)
POS_TOLERANCE_DEG = 2.0
LOAD_EXCEED_PCT = 95.0

HEADER = [
    'tick', 'phase', 'elapsed_s', 'exec_dt_ms', 'tx_uart_ms',
    'servo_id', 'joint_name',
    'sim_pos_deg', 'goal_deg', 'goal_tick',
    'actual_deg', 'actual_tick', 'pos_error_deg', 'not_achieved',
    'speed_dps', 'load_pct', 'sim_torque_nm',
    'torque_exceeded', 'load_excess_pct', 'volt_v', 'err_hex',
]


class WalkingMotionLog:
    def __init__(self):
        self._q: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._last_t: float | None = None
        self.path = None

    def start(self) -> str:
        self.stop()
        DATA.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.path = DATA / f'walking_motion_{stamp}.csv'
        self._q = queue.Queue(maxsize=2048)
        self._t0 = time.monotonic()
        self._last_t = None
        q = self._q
        path = self.path

        def _writer():
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(HEADER)
                while True:
                    batch = q.get()
                    if batch is None:
                        break
                    w.writerows(batch)
                f.flush()

        self._thread = threading.Thread(target=_writer, name='walking-motion-log', daemon=True)
        self._thread.start()
        print(f'[walking-motion] Logging motor feedback to {self.path}', flush=True)
        return str(self.path)

    def log_tick(
        self,
        *,
        tick: int,
        phase: str,
        now: float,
        sim_deg: list[float] | None,
        sim_torque: list[float] | None,
        goal_deg: list[float],
        fb,
        telem: dict,
    ) -> None:
        if self._q is None or fb is None:
            return
        elapsed_s = now - self._t0
        dt_ms = 0.0 if self._last_t is None else (now - self._last_t) * 1000.0
        self._last_t = now

        loads = telem.get('loads_pct', [0.0] * 15)
        goals_raw = telem.get('goals_raw', [2047] * 15)
        raw_pos = telem.get('raw_pos', [2047] * 15)
        volts = telem.get('volts_v', [0.0] * 15)
        errs = telem.get('errors', [0] * 15)
        tx_ms = telem.get('tx_ms', 0.0)

        rows = []
        for i, name in enumerate(JOINT_NAMES):
            sid = MOTOR_IDS[i]
            online = bool(fb.mask & (1 << i))
            g_deg = float(goal_deg[i])
            a_deg = float(fb.angles[i]) if online else float('nan')
            err_deg = (g_deg - a_deg) if online else float('nan')
            not_achieved = int((not online) or abs(err_deg) > POS_TOLERANCE_DEG)
            spd = float(fb.velocities[i]) if online else float('nan')
            load_pct = float(loads[i]) if online else 0.0
            err_code = int(errs[i]) if i < len(errs) else 0
            overcurrent = bool(err_code & 0x08)
            exceeded = int(overcurrent or abs(load_pct) >= LOAD_EXCEED_PCT)
            excess_pct = round(max(0.0, abs(load_pct) - LOAD_EXCEED_PCT), 2) if exceeded else 0.0

            rows.append([
                tick,
                phase,
                round(elapsed_s, 4),
                round(dt_ms, 2),
                round(tx_ms, 3),
                sid,
                name,
                round(float(sim_deg[i]), 3) if sim_deg is not None else '',
                round(g_deg, 3),
                int(goals_raw[i]),
                round(a_deg, 3) if online else '',
                int(raw_pos[i]) if online else '',
                round(err_deg, 3) if online else '',
                not_achieved,
                round(spd, 2) if online else '',
                round(load_pct, 1) if online else '',
                round(float(sim_torque[i]), 4) if sim_torque is not None else '',
                exceeded,
                excess_pct,
                round(float(volts[i]), 2) if online else '',
                f'0x{err_code:02x}',
            ])

        try:
            self._q.put_nowait(rows)
        except queue.Full:
            pass

    def stop(self) -> None:
        if self._q is not None:
            try:
                self._q.put(None, timeout=1.0)
            except Exception:
                pass
            self._q = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
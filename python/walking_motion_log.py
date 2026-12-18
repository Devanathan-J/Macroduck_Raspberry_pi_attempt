"""Write one CSV row per motion tick and physical joint."""
from __future__ import annotations

import csv
from datetime import datetime
import queue
import threading
import time

from app_paths import DATA
from gait_replay import JOINT_NAMES
from rl_core import MOTOR_IDS

POS_TOLERANCE_DEG = 2.0
HEADER = [
    'tick', 'phase', 'elapsed_s', 'exec_dt_ms', 'frame', 'sim_t_s', 'scale', 'rate', 'dry_run',
    'command_seq', 'tx_return_mono_s', 'tx_write_ms', 'feedback_seq', 'feedback_rx_mono_s',
    'servo_id', 'joint_name', 'online', 'requested_deg', 'uart_goal_deg', 'uart_goal_tick',
    'feedback_mono_s', 'feedback_command_seq', 'feedback_goal_deg', 'feedback_goal_tick',
    'actual_deg', 'actual_tick', 'pos_error_deg', 'not_achieved', 'speed_dps', 'load_pct',
    'sim_torque_nm', 'volt_v', 'status_hex', 'temp_c', 'current_raw',
]


class WalkingMotionLog:
    def __init__(self):
        self._q: queue.SimpleQueue | None = None
        self._t0 = 0.0
        self._last_t: float | None = None
        self._scale = self._rate = 1.0
        self.path = None
        self.error = ''

    def start(self, *, scale: float, rate: float) -> str:
        self.stop()
        DATA.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.path = DATA / f'walking_motion_{stamp}.csv'
        # Open before arming so permissions and disk errors surface to the API.
        output = self.path.open('x', newline='', encoding='utf-8')
        self._t0 = time.monotonic()
        self._last_t = None
        self._scale, self._rate = scale, rate
        outbox = queue.SimpleQueue()
        self._q = outbox
        self.error = ''

        def writer():
            try:
                with output:
                    rows = csv.writer(output)
                    rows.writerow(HEADER)
                    while (batch := outbox.get()) is not None:
                        rows.writerows(batch)
                    output.flush()
            except OSError as exc:
                if self.path == output_path:
                    self.error = str(exc)
                print(f'[walking-motion] CSV write failed: {exc}', flush=True)

        output_path = self.path
        threading.Thread(target=writer, name='walking-motion-log', daemon=True).start()
        return str(self.path)

    def log_tick(self, *, tick, phase, now, frame, sim_t, sim_torque, goal_deg,
                 command_seq, fb, feedback_received_at, telem):
        if self._q is None:
            return
        dt_ms = 0.0 if self._last_t is None else (now - self._last_t) * 1000.0
        self._last_t = now
        samples = telem['samples']
        rows = []
        for i, name in enumerate(JOINT_NAMES):
            online = bool(fb.mask & (1 << i))
            actual = fb.angles[i] if online else None
            sample = samples[i] if samples else None
            sample_at, sample_seq, sample_tick, sample_goal, raw, load, volts, status, temp, current = (
                sample if sample is not None else (None,) * 10
            )
            error = sample_goal - actual if sample_goal is not None and actual is not None else None
            sent = telem['tx_at'] is not None
            rows.append([
                tick, phase, round(now - self._t0, 6), round(dt_ms, 3), frame, sim_t,
                self._scale, self._rate, int(telem['dry_run']),
                command_seq, telem['tx_at'], telem['tx_ms'] if sent else None, fb.seq, feedback_received_at,
                MOTOR_IDS[i], name, int(online), round(goal_deg[i], 3),
                round(telem['goals_deg'][i], 3) if sent else None, telem['goals_raw'][i] if sent else None,
                sample_at, sample_seq, sample_goal, sample_tick,
                round(actual, 3) if actual is not None else None, raw,
                round(error, 3) if error is not None else None,
                int(abs(error) > POS_TOLERANCE_DEG) if error is not None else None,
                round(fb.velocities[i], 2) if online else None, load,
                sim_torque[i] if sim_torque else None, volts,
                f'0x{status:02x}' if status is not None else None, temp, current,
            ])
        self._q.put(rows)

    def stop(self) -> None:
        if self._q is not None:
            self._q.put(None)
            self._q = None

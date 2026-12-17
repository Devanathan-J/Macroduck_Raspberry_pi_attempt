"""Non-invasive 5+ minute exact dataflow recorder for main.py (IMU, Motors, ONNX).

Leaves all existing files untouched. Run instead of main.py with the same flags:
    python log_dataflow.py --log-minutes 5
    python log_dataflow.py --dry-run --log-minutes 5
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
import queue
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

from app_paths import DATA
import controller as ctrl_mod
import main as main_mod
import pi_bridge as bridge_mod
import policy as policy_mod
from rl_core import MOTOR_IDS, POLICY_IDS
from wire import COMMAND, DISARM, ARM, POLICY, HOLD, STATE

POLICY_JOINT_NAMES = [
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
]
ALL_JOINT_NAMES = POLICY_JOINT_NAMES + ["mouth_virtual"]
MODE_NAMES = {DISARM: "DISARM", ARM: "ARM", POLICY: "POLICY", HOLD: "HOLD"}

OBS_LABELS = (
    ["gyro_rad_x", "gyro_rad_y", "gyro_rad_z"]
    + ["grav_x", "grav_y", "grav_z"]
    + [f"pos_rel_rad_{sid}_{name}" for sid, name in zip(POLICY_IDS, POLICY_JOINT_NAMES)]
    + [f"vel_rads_{sid}_{name}" for sid, name in zip(POLICY_IDS, POLICY_JOINT_NAMES)]
    + [f"prev_act_{i:02d}_{sid}" for i, sid in enumerate(POLICY_IDS)]
    + ["twist_body_x_right", "twist_body_y_fwd_neg", "twist_body_wz"]
    + ["head_cmd_0_neck", "head_cmd_1_pitch", "head_cmd_2_yaw", "head_cmd_3_roll"]
    + [f"body_cmd_{i}" for i in range(6)]
)
assert len(OBS_LABELS) == 61


def _build_dictionary_rows() -> list[list[str]]:
    rows = [
        ["component", "signal_or_columns", "direction", "sent_by", "received_by",
         "used_by_downstream", "code_location", "units_and_notes"],
        ["IMU_HW", "imu_raw_accel_ms2, imu_raw_gyro_rads, imu_quat_xyzw, imu_proj_grav, imu_temp_c, imu_healthy",
         "IMU -> Pi", "MPU6050 I2C (0x68) -> MPU6050Fusion", "PiBridge._poll_imu",
         "PiBridge packs into DQS2 wire packet", "mpu_fusion.py:_burst_read_calibrated / pi_bridge.py:_poll_imu",
         "m/s^2, rad/s, unitless quat (xyzw), deg C; axis_map=(1,2,3)"],
        ["IMU_WIRE", "wire_acc_lsb_x..z, wire_gyro_lsb_x..z",
         "Bridge -> Controller", "PiBridge._run (DQS2 v3)", "Controller.receive (wire.decode_state)",
         "SignalFilter.update -> ImuFilter.update", "pi_bridge.py:_poll_imu / wire.py:decode_state",
         "4096 LSB/g, 65.5 LSB/(deg/s) converted back to m/s^2 and deg/s"],
        ["IMU_FILTERED", "filt_grav_x..z, filt_gyro_rad_x..z",
         "Filter -> Policy/Safety", "SignalFilter / ImuFilter", "Controller.step",
         "Policy.build_obs (obs[0:6]), Recovery.update, HeadingHold.observe", "proc.py:SignalFilter.update / rl_core.py:ImuFilter.update",
         "grav unit vector ([0,0,-1] upright), gyro_rad in rad/s"],
        ["MOTOR_RX", "rx_raw_tick_*, rx_vel_dps_*, rx_volt_dv_*, rx_err_*",
         "Motors -> Pi", "STS3215 servos via STS3215UART.read_present (reg 0x38)", "PiBridge._poll_servos",
         "Controller.receive -> Policy.build_obs (obs[6:34]), StallRecovery, Battery", "pi_bridge.py:read_present / _poll_servos",
         "ticks 0..4095, deg/s (_SPEED_UNIT_TICK_S=1.0), 0.1V, error bitmask"],
        ["MOTOR_FILTERED", "obs[20:34] (vel_rads_*)",
         "Filter -> ONNX", "SignalFilter / ImuFilter (VEL_ALPHA=0.4)", "Policy.build_obs",
         "ONNX xgoduck_walk.onnx", "proc.py / rl_core.py:policy_from_state",
         "rad/s (EMA-filtered velocity converted from deg/s)"],
        ["ONNX_IN", "obs_00..obs_60 (61 floats)",
         "Controller -> ONNX", "Policy.build_obs (from SignalFilter + Controller twist/head + prev_action)", "onnxruntime.InferenceSession.run",
         "xgoduck_walk.onnx [1,61]", "policy.py:Policy.build_obs / rl_core.py:build_obs",
         "gyro_rad(3), grav(3), pos_rel(14), vel(14), prev_act(14), twist(3), head(4), body(6)"],
        ["ONNX_OUT_RAW", "onnx_raw_act_00..13 (14 floats)",
         "ONNX -> Policy", "xgoduck_walk.onnx [1,14]", "Policy.infer",
         "Stored as next tick prev_action (obs[34:48]) and EMA-filtered", "policy.py:Policy.infer",
         "Raw policy action in scaled radian offsets"],
        ["ONNX_OUT_FILT", "onnx_filt_act_00..13, policy_deg_10..33",
         "Policy -> Controller", "Policy.infer / Policy.action_to_deg", "Controller.step",
         "Blended via _walk_blend with DEFAULT_DEG into final_target_deg", "policy.py:action_to_deg / controller.py:step",
         "home_deg + rad2deg(action_scale * act_filt), ACTION_ALPHA=0.40 legs / 0.0 head"],
        ["MOTOR_TX_CMD", "dqc1_mode, dqc1_target_deg_10..34",
         "Controller -> Bridge", "Controller._send_motion_locked (DQC1)", "PiBridge._handle_command",
         "LOCK_HEAD_IN_WALK, _clamp_deg, _deg_to_raw", "controller.py:step / pi_bridge.py:_handle_command",
         "15 target angles in deg + mode (DISARM/ARM/POLICY/HOLD)"],
        ["MOTOR_TX_HW", "tx_torque_enabled, tx_goal_tick_10..34",
         "Pi -> Motors", "PiBridge._handle_command -> STS3215UART.sync_write_goals / set_torque_all", "Physical STS3215 servos on /dev/serial0",
         "Physical joint actuation", "pi_bridge.py:sync_write_goals / set_torque_all",
         "Goal ticks 0..4095 written to reg 0x2A; torque 0/1 written to reg 0x28"],
    ]
    return rows


class RunningStats:
    def __init__(self, names: list[str]):
        self.names = names
        self.n = [0] * len(names)
        self.vmin = [math.inf] * len(names)
        self.vmax = [-math.inf] * len(names)
        self.vsum = [0.0] * len(names)
        self.vsum2 = [0.0] * len(names)

    def update(self, values: list[float | None]) -> None:
        for i, v in enumerate(values):
            if v is None or isinstance(v, bool) or not math.isfinite(v):
                continue
            self.n[i] += 1
            if v < self.vmin[i]:
                self.vmin[i] = v
            if v > self.vmax[i]:
                self.vmax[i] = v
            self.vsum[i] += v
            self.vsum2[i] += v * v

    def rows(self) -> list[list]:
        out = []
        for i, name in enumerate(self.names):
            c = self.n[i]
            if c == 0:
                out.append([name, 0, "", "", "", ""])
            else:
                mean = self.vsum[i] / c
                var = max(0.0, self.vsum2[i] / c - mean * mean)
                out.append([name, c, round(self.vmin[i], 6), round(mean, 6), round(self.vmax[i], 6), round(math.sqrt(var), 6)])
        return out


class TraceRecorder:
    def __init__(self, out_dir: Path, target_minutes: float):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.target_s = float(target_minutes) * 60.0
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.q: queue.Queue = queue.Queue(maxsize=4096)
        self.stop_event = threading.Event()
        self.dropped = 0
        self.summary_written_5m = False

        # Shared latest hardware snapshots (written by 100 Hz / UART wrappers, read by 50 Hz / 100 Hz)
        self.last_imu_state = None
        self.last_rx_present: dict[int, tuple[int, float, int, int] | None] = {sid: None for sid in MOTOR_IDS}
        self.last_tx_torque: bool = False
        self.last_tx_mode: int = DISARM
        self.last_tx_dqc1_deg: list[float] = [0.0] * 15
        self.last_tx_goals: list[int] = [2047] * 15
        self.last_infer = None

        self.tick_50 = 0
        self.tick_100 = 0

        # Build headers
        self.h50 = (
            ["tick_50hz", "elapsed_s", "wall_iso", "mode", "enabled", "walk_blend",
             "recovery_phase", "recovery_angle_deg", "heading_wz_corr", "infer_ms",
             "cmd_twist_vx", "cmd_twist_vy", "cmd_twist_wz",
             "cmd_head_0", "cmd_head_1", "cmd_head_2", "cmd_head_3", "cmd_mouth",
             "filt_grav_x", "filt_grav_y", "filt_grav_z",
             "filt_gyro_rad_x", "filt_gyro_rad_y", "filt_gyro_rad_z",
             "onnx_ran", "onnx_action_scale"]
            + [f"obs_{i:02d}_{lbl}" for i, lbl in enumerate(OBS_LABELS)]
            + [f"onnx_raw_act_{i:02d}_{sid}" for i, sid in enumerate(POLICY_IDS)]
            + [f"onnx_filt_act_{i:02d}_{sid}" for i, sid in enumerate(POLICY_IDS)]
            + [f"policy_deg_{sid}_{nm}" for sid, nm in zip(POLICY_IDS, POLICY_JOINT_NAMES)]
            + [f"final_target_deg_{sid}_{nm}" for sid, nm in zip(MOTOR_IDS, ALL_JOINT_NAMES)]
            + [f"motor_meas_deg_{sid}_{nm}" for sid, nm in zip(MOTOR_IDS, ALL_JOINT_NAMES)]
            + [f"motor_meas_vel_dps_{sid}_{nm}" for sid, nm in zip(MOTOR_IDS, ALL_JOINT_NAMES)]
            + [f"motor_meas_tick_{sid}" for sid in MOTOR_IDS]
            + [f"motor_goal_tick_{sid}" for sid in MOTOR_IDS]
            + [f"motor_volt_v_{sid}" for sid in MOTOR_IDS]
            + [f"motor_err_{sid}" for sid in MOTOR_IDS]
        )

        self.h100 = (
            ["tick_100hz", "elapsed_s", "seq", "mask_hex", "flags", "enabled", "cmd_seq", "cmd_age_us",
             "imu_ok", "imu_hw_healthy", "imu_temp_c",
             "imu_hw_acc_x", "imu_hw_acc_y", "imu_hw_acc_z",
             "imu_hw_gyro_x", "imu_hw_gyro_y", "imu_hw_gyro_z",
             "imu_hw_pg_x", "imu_hw_pg_y", "imu_hw_pg_z",
             "imu_hw_qx", "imu_hw_qy", "imu_hw_qz", "imu_hw_qw",
             "wire_acc_lsb_x", "wire_acc_lsb_y", "wire_acc_lsb_z",
             "wire_gyro_lsb_x", "wire_gyro_lsb_y", "wire_gyro_lsb_z",
             "tx_torque_enabled", "tx_dqc1_mode"]
            + [f"rx_raw_tick_{sid}" for sid in MOTOR_IDS]
            + [f"rx_raw_vel_dps_{sid}" for sid in MOTOR_IDS]
            + [f"rx_volt_dv_{sid}" for sid in MOTOR_IDS]
            + [f"rx_err_byte_{sid}" for sid in MOTOR_IDS]
            + [f"tx_dqc1_deg_{sid}" for sid in MOTOR_IDS]
            + [f"tx_goal_tick_{sid}" for sid in MOTOR_IDS]
        )

        stat_names = (
            ["infer_ms", "recovery_angle_deg", "walk_blend", "imu_temp_c", "bus_voltage_v"]
            + [f"obs_{i:02d}_{lbl}" for i, lbl in enumerate(OBS_LABELS)]
            + [f"onnx_raw_act_{i:02d}_{sid}" for i, sid in enumerate(POLICY_IDS)]
            + [f"track_err_deg_{sid}_{nm}" for sid, nm in zip(MOTOR_IDS, ALL_JOINT_NAMES)]
        )
        self.stats = RunningStats(stat_names)

        # Write dictionary immediately
        dict_path = self.out_dir / "00_DATAFLOW_DICTIONARY.csv"
        with dict_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(_build_dictionary_rows())

        self.f50 = (self.out_dir / "01_onnx_and_control_50hz.csv").open("w", newline="", encoding="utf-8")
        self.w50 = csv.writer(self.f50)
        self.w50.writerow(self.h50)

        self.f100 = (self.out_dir / "02_hardware_imu_motor_100hz.csv").open("w", newline="", encoding="utf-8")
        self.w100 = csv.writer(self.f100)
        self.w100.writerow(self.h100)

        self.thread = threading.Thread(target=self._writer_loop, name="trace-csv-writer", daemon=True)
        self.thread.start()
        print(f"[trace] Recording exact IMU/Motor/ONNX sheets into: {self.out_dir} (target={target_minutes:g} min)", flush=True)

    def _enqueue(self, kind: str, row: list, stat_vals: list | None = None) -> None:
        try:
            self.q.put_nowait((kind, row, stat_vals))
        except queue.Full:
            self.dropped += 1

    def _write_summary(self, elapsed_s: float) -> None:
        summary_path = self.out_dir / "03_5min_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["meta_key", "meta_value"])
            w.writerow(["elapsed_s", round(elapsed_s, 2)])
            w.writerow(["rows_50hz", self.tick_50])
            w.writerow(["rows_100hz", self.tick_100])
            w.writerow(["dropped_queue_rows", self.dropped])
            w.writerow([])
            w.writerow(["channel", "samples", "min", "mean", "max", "std"])
            w.writerows(self.stats.rows())

    def _writer_loop(self) -> None:
        last_flush = time.monotonic()
        n50 = 0
        n100 = 0
        while True:
            try:
                item = self.q.get(timeout=0.25)
            except queue.Empty:
                item = None
            if item is None:
                if self.stop_event.is_set() and self.q.empty():
                    break
            else:
                kind, row, stat_vals = item
                if kind == "50":
                    self.w50.writerow(row)
                    n50 += 1
                    if stat_vals is not None:
                        self.stats.update(stat_vals)
                elif kind == "100":
                    self.w100.writerow(row)
                    n100 += 1

            now = time.monotonic()
            if now - last_flush >= 1.0:
                self.f50.flush()
                self.f100.flush()
                last_flush = now
                elapsed = now - self.t0
                if not self.summary_written_5m and elapsed >= self.target_s:
                    self.summary_written_5m = True
                    self._write_summary(elapsed)
                    print(f"[trace] Target {self.target_s:.0f}s reached! Snapshot written to 03_5min_summary.csv (continuing until Ctrl+C)", flush=True)

        self.f50.flush()
        self.f100.flush()
        self._write_summary(time.monotonic() - self.t0)
        self.f50.close()
        self.f100.close()
        print(f"[trace] Closed sheets cleanly. 50Hz={n50} rows, 100Hz={n100} rows, dropped={self.dropped}", flush=True)

    def close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5.0)


def install_hooks(rec: TraceRecorder) -> None:
    # 1. STS3215UART hooks (exact raw servo RX & TX)
    orig_read_present = bridge_mod.STS3215UART.read_present
    orig_sync_write = bridge_mod.STS3215UART.sync_write_goals
    orig_set_torque = bridge_mod.STS3215UART.set_torque_all

    def wrapped_read_present(self, sid: int):
        res = orig_read_present(self, sid)
        with rec.lock:
            rec.last_rx_present[sid] = res
        return res

    def wrapped_sync_write(self, goals_raw: list[int]):
        with rec.lock:
            rec.last_tx_goals = [int(g) for g in goals_raw]
        return orig_sync_write(self, goals_raw)

    def wrapped_set_torque(self, enabled: bool):
        with rec.lock:
            rec.last_tx_torque = bool(enabled)
        return orig_set_torque(self, enabled)

    bridge_mod.STS3215UART.read_present = wrapped_read_present
    bridge_mod.STS3215UART.sync_write_goals = wrapped_sync_write
    bridge_mod.STS3215UART.set_torque_all = wrapped_set_torque

    # 2. PiBridge hooks (IMU + 100Hz wire state + DQC1 incoming command)
    orig_poll_imu = bridge_mod.PiBridge._poll_imu
    orig_handle_cmd = bridge_mod.PiBridge._handle_command
    orig_emit = bridge_mod.PiBridge._emit

    def wrapped_poll_imu(self):
        tup = orig_poll_imu(self)
        imu_st = None
        if self._imu is not None:
            try:
                imu_st = self._imu.read()
            except Exception:
                imu_st = None
        with rec.lock:
            rec.last_imu_state = imu_st
            rec._last_wire_imu = tup
        return tup

    def wrapped_handle_cmd(self, payload: bytes):
        if len(payload) == COMMAND.size:
            magic, _seq, _src, _ttl, mode, _r1, _r2, *targs = COMMAND.unpack(payload)
            if magic == b"DQC1":
                with rec.lock:
                    rec.last_tx_mode = mode
                    rec.last_tx_dqc1_deg = [float(v) for v in targs]
        return orig_handle_cmd(self, payload)

    def wrapped_emit(self, name: str, payload: bytes):
        orig_emit(self, name, payload)
        if name != "duck_state" or len(payload) < STATE.size:
            return
        x = STATE.unpack_from(payload)
        flags, mask, seq, _su, _iu, cseq, cage = x[2], x[3], x[4], x[5], x[6], x[7], x[8]
        ax_i, ay_i, az_i, gx_i, gy_i, gz_i = x[14:20]
        with rec.lock:
            rec.tick_100 += 1
            t100 = rec.tick_100
            imu_st = rec.last_imu_state
            rx_map = dict(rec.last_rx_present)
            tx_tq = rec.last_tx_torque
            tx_mode = rec.last_tx_mode
            tx_dqc1 = list(rec.last_tx_dqc1_deg)
            tx_goals = list(rec.last_tx_goals)

        if imu_st is not None:
            imu_vals = [
                int(imu_st.healthy), round(imu_st.temp_c, 2),
                round(imu_st.accel_raw[0], 5), round(imu_st.accel_raw[1], 5), round(imu_st.accel_raw[2], 5),
                round(imu_st.gyro[0], 5), round(imu_st.gyro[1], 5), round(imu_st.gyro[2], 5),
                round(imu_st.projected_gravity[0], 5), round(imu_st.projected_gravity[1], 5), round(imu_st.projected_gravity[2], 5),
                round(imu_st.quat[0], 6), round(imu_st.quat[1], 6), round(imu_st.quat[2], 6), round(imu_st.quat[3], 6),
            ]
        else:
            imu_vals = [0, ""] + [""] * 13

        rx_ticks, rx_vels, rx_volts, rx_errs = [], [], [], []
        for sid in MOTOR_IDS:
            r = rx_map.get(sid)
            if r is None:
                rx_ticks.append(""); rx_vels.append(""); rx_volts.append(""); rx_errs.append("")
            else:
                rx_ticks.append(r[0]); rx_vels.append(round(r[1], 3)); rx_volts.append(r[2]); rx_errs.append(r[3])

        row100 = (
            [t100, round(time.monotonic() - rec.t0, 4), seq, f"0x{mask:04x}", flags, int(bool(flags & 2)),
             cseq, cage, int(bool(flags & 1))]
            + imu_vals
            + [ax_i, ay_i, az_i, gx_i, gy_i, gz_i, int(tx_tq), MODE_NAMES.get(tx_mode, str(tx_mode))]
            + rx_ticks + rx_vels + rx_volts + rx_errs + tx_dqc1 + tx_goals
        )
        rec._enqueue("100", row100)

    bridge_mod.PiBridge._poll_imu = wrapped_poll_imu
    bridge_mod.PiBridge._handle_command = wrapped_handle_cmd
    bridge_mod.PiBridge._emit = wrapped_emit

    # 3. Policy.infer hook (exact 61 inputs + 14 raw & filtered outputs)
    orig_infer = policy_mod.Policy.infer

    def wrapped_infer(self, grav, gyro_rad, angles_deg, vels_deg, cmd=None, head=None, *, action_alphas=None):
        out = orig_infer(self, grav, gyro_rad, angles_deg, vels_deg, cmd, head, action_alphas=action_alphas)
        if out is not None:
            rec.last_infer = (
                self._obs.copy(),
                self.prev_action.copy(),
                out.copy(),
                self.action_to_deg(out),
                float(self.action_scale),
            )
        return out

    policy_mod.Policy.infer = wrapped_infer

    # 4. Controller.step hook (50 Hz complete snapshot)
    orig_step = ctrl_mod.Controller.step

    def wrapped_step(self):
        rec.last_infer = None
        try:
            return orig_step(self)
        finally:
            now = time.monotonic()
            with self.lock:
                fb = self.feedback
                filt = self.filtered
                mode = self.mode
                walk_blend = float(getattr(self, "_walk_blend", 0.0))
                twist = list(self.twist)
                head = list(self.head)
                mouth = float(self.mouth)
                rec_phase = self.recovery.phase
                rec_ang = self.recovery.angle_deg
                head_corr = float(self.heading.correction)
                infer_ms = float(self.infer_ms[-1]) if self.infer_ms else None
                final_tgt = list(self.last_action)
                diag_mv = self.diagnostics.get("servo_bus_voltage_mv")

            infer_snap = rec.last_infer
            rec.last_infer = None

            with rec.lock:
                rec.tick_50 += 1
                t50 = rec.tick_50
                goals = list(rec.last_tx_goals)
                rx_map = dict(rec.last_rx_present)
                imu_st = rec.last_imu_state

            if infer_snap is not None:
                obs61, raw_act14, filt_act14, pol_deg15, act_scale = infer_snap
                onnx_ran = 1
                obs_list = [round(float(v), 6) for v in obs61]
                raw_list = [round(float(v), 6) for v in raw_act14]
                filt_list = [round(float(v), 6) for v in filt_act14]
                pol_deg14 = [round(float(pol_deg15[i]), 3) for i in range(14)]
            else:
                onnx_ran = 0
                act_scale = ""
                obs_list = [""] * 61
                raw_list = [""] * 14
                filt_list = [""] * 14
                pol_deg14 = [""] * 14

            grav = filt["grav"] if filt else [0.0, 0.0, -1.0]
            gyro_rad = filt["gyro_rad"] if filt else [0.0, 0.0, 0.0]
            meas_deg = [round(float(fb.angles[i]), 3) for i in range(15)] if fb else [""] * 15
            meas_vel = [round(float(fb.velocities[i]), 3) for i in range(15)] if fb else [""] * 15
            raw_ticks = [rx_map[sid][0] if rx_map.get(sid) is not None else "" for sid in MOTOR_IDS]
            volts_v = [round(rx_map[sid][2] / 10.0, 1) if rx_map.get(sid) is not None else "" for sid in MOTOR_IDS]
            errs = [rx_map[sid][3] if rx_map.get(sid) is not None else "" for sid in MOTOR_IDS]

            row50 = (
                [t50, round(now - rec.t0, 4), datetime.now().isoformat(timespec="milliseconds"),
                 mode, int(bool(fb and fb.enabled)), round(walk_blend, 4),
                 rec_phase, round(rec_ang, 2) if rec_ang is not None else "",
                 round(head_corr, 4), round(infer_ms, 3) if infer_ms is not None else "",
                 round(twist[0], 4), round(twist[1], 4), round(twist[2], 4),
                 round(head[0], 4), round(head[1], 4), round(head[2], 4), round(head[3], 4), round(mouth, 2),
                 round(grav[0], 5), round(grav[1], 5), round(grav[2], 5),
                 round(gyro_rad[0], 5), round(gyro_rad[1], 5), round(gyro_rad[2], 5),
                 onnx_ran, act_scale]
                + obs_list + raw_list + filt_list + pol_deg14
                + [round(float(v), 3) for v in final_tgt]
                + meas_deg + meas_vel + raw_ticks + goals + volts_v + errs
            )

            track_errs = [
                (float(final_tgt[i]) - float(fb.angles[i])) if fb is not None else None
                for i in range(15)
            ]
            bus_v = (diag_mv / 1000.0) if diag_mv else None
            stat_vals = (
                [infer_ms, rec_ang, walk_blend, imu_st.temp_c if imu_st else None, bus_v]
                + ([float(v) for v in infer_snap[0]] if infer_snap is not None else [None] * 61)
                + ([float(v) for v in infer_snap[1]] if infer_snap is not None else [None] * 14)
                + track_errs
            )
            rec._enqueue("50", row50, stat_vals)

    ctrl_mod.Controller.step = wrapped_step


def launch():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--log-minutes", type=float, default=5.0)
    p.add_argument("--log-dir", type=Path, default=None)
    log_args, remaining = p.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = log_args.log_dir or (DATA / f"trace_{stamp}")
    rec = TraceRecorder(out_dir=out_dir, target_minutes=log_args.log_minutes)
    install_hooks(rec)
    try:
        main_mod.main()
    finally:
        rec.close()


if __name__ == "__main__":
    launch()
"""Direct Raspberry Pi 4 hardware backend implementing the Controller bridge interface.

Replaces the Arduino Uno Q STM32 + RouterBridge with a single-board Pi 4 loop:
- Feetech STS3215 servos over UART (default /dev/serial0 @ 1,000,000 baud) via pyserial
- MPU6050 IMU over I2C (default bus 1, addr 0x68) via mpu_fusion.MPU6050Fusion
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
import struct
import threading
import time
from typing import Callable, Dict, List, Optional

from rl_core import DEFAULT_DEG, MOTOR_IDS
from wire import (
    ALL_MASK,
    COMMAND,
    DISARM,
    ARM,
    HOLD,
    POLICY,
    DIAGNOSTIC_V2,
    NO_SERVO_ERRORS,
    RAW,
    SERVO,
    SERVO_CENTER_POS,
    SERVO_ENTER,
    SERVO_EXIT,
    SERVO_PING,
    SERVO_READ,
    SERVO_REPLY,
    SERVO_SET_ID,
    SERVO_SET_PERM_KP_KD,
    SERVO_UNLOCK,
    STATE,
    STATE_REPLY_DETAIL,
    VOLTAGE,
)

# Feetech STS3215 Protocol v1 instructions & registers
_INST_PING = 0x01
_INST_READ = 0x02
_INST_SYNC_WRITE = 0x83

# The Pi runtime only writes torque enable and goal position in RAM.
_ADDR_TORQUE = 0x28
_ADDR_GOAL_POS = 0x2A
_ADDR_PRESENT_POS = 0x38
_PRESENT_READ_SIZE = 15  # registers 56 through 70, including temperature and current

_DEG_PER_TICK = 360.0 / 4096.0
_TICKS_PER_DEG = 4096.0 / 360.0
_SPEED_UNIT_TICK_S = 1.0
_ACC_LSB_PER_G = 4096.0
_GYRO_LSB_PER_DPS = 65.5
_GRAVITY = 9.80665

# Default 1:1 software motor signs; overridden per-ID by "dir" in python/motor_calib.json.
DEFAULT_MOTOR_SIGN = [1.0] * len(MOTOR_IDS)

# Set True to freeze neck/head (30..33) at DEFAULT_DEG during walking; False for normal ONNX head motion.
LOCK_HEAD_IN_WALK = True


def _load_joint_calib() -> tuple[Dict[int, tuple[float, float]], Dict[int, int], Dict[int, float]]:
    """Load per-servo [min_deg, max_deg] limits, software zero ticks, and dir signs from python/motor_calib.json."""
    path = Path(__file__).resolve().parent / "motor_calib.json"
    limits: Dict[int, tuple[float, float]] = {}
    zeros: Dict[int, int] = {}
    dirs: Dict[int, float] = {}
    if not path.is_file():
        return limits, zeros, dirs
    data = json.loads(path.read_text(encoding="utf-8"))
    for info in data.get("joints", {}).values():
        sid = int(info["id"])
        lo_rad, hi_rad = info["range_rad"]
        limits[sid] = (math.degrees(float(lo_rad)), math.degrees(float(hi_rad)))
        if "zero_tick" in info:
            zeros[sid] = int(info["zero_tick"])
        if "dir" in info:
            dirs[sid] = float(info["dir"])
    for sid_str, tick in data.get("neutral", {}).items():
        zeros.setdefault(int(sid_str), int(tick))
    return limits, zeros, dirs


JOINT_LIMITS_DEG, JOINT_ZERO_TICK, JOINT_DIR = _load_joint_calib()


def _checksum(body: bytes | List[int]) -> int:
    return (~sum(body)) & 0xFF


def _build_pkt(servo_id: int, inst: int, params: List[int]) -> bytes:
    body = [servo_id & 0xFF, (len(params) + 2) & 0xFF, inst & 0xFF, *params]
    return bytes([0xFF, 0xFF, *body, _checksum(body)])


def _sign_mag_speed(raw_u16: int) -> float:
    mag = raw_u16 & 0x7FFF
    return -float(mag) if (raw_u16 & 0x8000) else float(mag)


def _sign_mag_load(raw_u16: int) -> float:
    # STS3215 Present Load (0x3C): 0..1000 in 0.1% units; bit 10 (0x0400) is direction.
    mag = raw_u16 & 0x03FF
    pct = min(100.0, mag * 0.1)
    return -pct if (raw_u16 & 0x0400) else pct


class STS3215UART:
    """Minimal half-duplex Feetech STS3215 Protocol v1 driver over pyserial."""

    def __init__(self, port: str = "/dev/serial0", baud: int = 1_000_000, timeout: float = 0.008):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser = None
        self._lock = threading.Lock()

    def open(self) -> None:
        import serial  # type: ignore

        with self._lock:
            if self._ser is not None and self._ser.is_open:
                return
            self._ser = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout,
                write_timeout=0.02,
            )

    def close(self) -> None:
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None

    def _read_reply(self, expected_id: int, expected_data_len: int) -> Optional[bytes]:
        total = expected_data_len + 4  # 0xFF 0xFF ID LEN [ERR + DATA...] CHK
        buf = bytearray()
        deadline = time.monotonic() + 0.004
        while time.monotonic() < deadline and len(buf) < total + 16:
            waiting = self._ser.in_waiting
            need = max(1, min(waiting, total + 16 - len(buf))) if waiting else (total - len(buf) if not buf else 1)
            chunk = self._ser.read(need)
            if not chunk:
                continue
            buf.extend(chunk)
            while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
                del buf[0]
            if len(buf) >= 4:
                pkt_len = buf[3]
                pkt_size = pkt_len + 4
                if len(buf) >= pkt_size:
                    pkt = buf[:pkt_size]
                    body = pkt[2:-1]
                    if pkt[2] == expected_id and pkt_len == expected_data_len and _checksum(body) == pkt[-1]:
                        return bytes(pkt[4:-1])
                    del buf[0]
        return None

    def ping(self, sid: int) -> bool:
        with self._lock:
            if self._ser is None:
                return False
            self._ser.reset_input_buffer()
            self._ser.write(_build_pkt(sid, _INST_PING, []))
            return self._read_reply(sid, 2) is not None

    def read_present(self, sid: int):
        """Return position, velocity, voltage, reply status, load, temperature and raw current."""
        with self._lock:
            if self._ser is None:
                return None
            self._ser.reset_input_buffer()
            self._ser.write(_build_pkt(sid, _INST_READ, [_ADDR_PRESENT_POS, _PRESENT_READ_SIZE]))
            reply = self._read_reply(sid, _PRESENT_READ_SIZE + 2)
            if reply is None or len(reply) != _PRESENT_READ_SIZE + 1:
                return None
            err = reply[0]
            pos = reply[1] | (reply[2] << 8)
            spd_raw = reply[3] | (reply[4] << 8)
            load_raw = reply[5] | (reply[6] << 8)
            volt = reply[7]
            vel_deg_s = _sign_mag_speed(spd_raw) * _SPEED_UNIT_TICK_S * _DEG_PER_TICK
            load_pct = _sign_mag_load(load_raw)
            return pos, vel_deg_s, volt, err, load_pct, reply[8], reply[14] | (reply[15] << 8)

    def set_torque_all(self, enabled: bool) -> None:
        val = 1 if enabled else 0
        params = [_ADDR_TORQUE, 1]
        for sid in MOTOR_IDS:
            params.extend([sid, val])
        with self._lock:
            if self._ser is None:
                return
            self._ser.write(_build_pkt(0xFE, _INST_SYNC_WRITE, params))

    def sync_write_goals(self, goals_raw: List[int]) -> None:
        params = [_ADDR_GOAL_POS, 2]
        for sid, pos in zip(MOTOR_IDS, goals_raw):
            p = max(0, min(4095, int(pos)))
            params.extend([sid, p & 0xFF, (p >> 8) & 0xFF])
        with self._lock:
            if self._ser is None:
                return
            self._ser.write(_build_pkt(0xFE, _INST_SYNC_WRITE, params))


class PiBridge:
    """Drop-in replacement for Arduino RouterBridge running directly on Raspberry Pi 4."""

    def __init__(
        self,
        serial_port: str = "/dev/serial0",
        baud: int = 1_000_000,
        i2c_bus: int = 1,
        imu_addr: int = 0x68,
        axis_map: tuple[int, int, int] = (1, 2, 3),
        motor_sign: Optional[List[float]] = None,
        loop_hz: float = 100.0,
        skip_ids: tuple[int, ...] = (34,),
        dry_run: bool = False,
    ):
        self.address = f"pi-uart://{serial_port}"
        self.serial_port = serial_port
        self.baud = baud
        self.i2c_bus = i2c_bus
        self.imu_addr = imu_addr
        self.axis_map = axis_map
        if motor_sign is None:
            self.motor_sign = [JOINT_DIR.get(sid, DEFAULT_MOTOR_SIGN[i]) for i, sid in enumerate(MOTOR_IDS)]
        else:
            self.motor_sign = list(motor_sign)
        self.joint_limits_deg = dict(JOINT_LIMITS_DEG)
        self.joint_zero_tick = dict(JOINT_ZERO_TICK)
        self.skip_ids = set(skip_ids)
        self.loop_dt = 1.0 / loop_hz
        self.dry_run = dry_run

        self._handlers: Dict[str, Callable[[bytes], None]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._bus = STS3215UART(serial_port, baud)
        self._imu = None

        # State tracking mirroring STM32 firmware
        self._seq = 0
        self._command_seq = 0
        self._last_cmd_us = 0
        self._have_cmd = False
        self._enabled = False
        self._servo_debug = False
        self._targets_deg = [0.0] * len(MOTOR_IDS)
        self._angles_deg = [0.0] * len(MOTOR_IDS)
        self._vels_deg = [0.0] * len(MOTOR_IDS)
        self._raw_pos = [SERVO_CENTER_POS] * len(MOTOR_IDS)
        self._volts_deci_v = [0] * len(MOTOR_IDS)
        self._loads_pct = [0.0] * len(MOTOR_IDS)
        self._errors = [0] * len(MOTOR_IDS)
        self._last_goals_raw = [SERVO_CENTER_POS] * len(MOTOR_IDS)
        self._last_tx_ms = 0.0
        self._last_tx_at = None
        self._motor_samples = [None] * len(MOTOR_IDS)
        self._telemetry_samples = deque(maxlen=8)
        self._servo_mask = 0
        self._t0 = time.monotonic()

    def _now_us(self) -> int:
        return int((time.monotonic() - self._t0) * 1_000_000) & 0xFFFFFFFF

    def _emit(self, name: str, payload: bytes) -> None:
        handler = self._handlers.get(name)
        if handler is not None:
            handler(payload)

    def provide(self, name: str, handler: Callable[[bytes], None]) -> None:
        self._handlers[name] = handler

    def get_motor_telemetry(self, feedback_seq: int) -> dict:
        with self._lock:
            samples = next((samples for seq, samples in reversed(self._telemetry_samples)
                            if seq == feedback_seq), ())
            return {
                "samples": samples,
                "goals_raw": tuple(self._last_goals_raw),
                "goals_deg": tuple(self._raw_to_deg(i, raw) for i, raw in enumerate(self._last_goals_raw)),
                "tx_at": self._last_tx_at,
                "tx_ms": self._last_tx_ms,
                "dry_run": self.dry_run,
            }

    def connect(self, timeout: float = 0.0) -> None:
        if not self.dry_run:
            try:
                self._bus.open()
                print(f"[pi-bridge] UART opened: {self.serial_port} @ {self.baud} (skip_ids={sorted(self.skip_ids)})", flush=True)
            except Exception as exc:
                print(f"[pi-bridge] UART {self.serial_port} unavailable: {exc}", flush=True)
            try:
                from mpu_fusion import MPU6050Fusion

                self._imu = MPU6050Fusion(
                    bus_id=self.i2c_bus,
                    address=self.imu_addr,
                    target_hz=200.0,
                    dlpf_mode=2,
                    axis_map=self.axis_map,
                )
                cal_path = Path(__file__).resolve().parent / "mpu6050_cal.json"
                loaded_cal = self._imu.load_calibration(cal_path)
                ok_cal = self._imu.calibrate_startup(samples=100)
                print(
                    f"[pi-bridge] MPU6050 cal_loaded={loaded_cal} gyro_bias_cal={ok_cal} "
                    f"gyro_bias={self._imu.gyro_bias_raw}",
                    flush=True,
                )
                self._imu.start()
                print(f"[pi-bridge] MPU6050 started: i2c-{self.i2c_bus} addr={hex(self.imu_addr)} axis_map={self.axis_map}", flush=True)
            except Exception as exc:
                print(f"[pi-bridge] MPU6050 I2C bus {self.i2c_bus} unavailable: {exc}", flush=True)
                self._imu = None

        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="pi-hw-loop", daemon=True)
            self._thread.start()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if not self.dry_run:
            try:
                self._bus.set_torque_all(False)
            except Exception:
                pass
            self._bus.close()
        if self._imu is not None:
            try:
                self._imu.stop()
            except Exception:
                pass
            self._imu = None

    def notify(self, name: str, payload: bytes) -> None:
        if name == "duck_command":
            self._handle_command(payload)
        elif name == "duck_servo":
            self._handle_servo(payload)

    def _clamp_deg(self, idx: int, deg: float) -> float:
        sid = MOTOR_IDS[idx]
        lim = self.joint_limits_deg.get(sid)
        if lim is None:
            return deg
        return max(lim[0], min(lim[1], deg))

    def _zero_tick(self, idx: int) -> int:
        return self.joint_zero_tick.get(MOTOR_IDS[idx], SERVO_CENTER_POS)

    def _deg_to_raw(self, idx: int, deg: float) -> int:
        clamped = self._clamp_deg(idx, deg)
        return max(0, min(4095, round(self._zero_tick(idx) + clamped * self.motor_sign[idx] * _TICKS_PER_DEG)))

    def _raw_to_deg(self, idx: int, raw: int) -> float:
        return (raw - self._zero_tick(idx)) * self.motor_sign[idx] * _DEG_PER_TICK

    def _handle_command(self, payload: bytes) -> None:
        if len(payload) != COMMAND.size:
            return
        magic, seq, _src_us, _ttl_us, mode, _res, _res2, *targets = COMMAND.unpack(payload)
        if magic != b"DQC1" or mode not in (DISARM, ARM, POLICY, HOLD):
            return
        with self._lock:
            if self._servo_debug and mode != DISARM:
                return
            self._command_seq = seq
            self._last_cmd_us = self._now_us()
            self._have_cmd = True
            targets = list(targets)
            if LOCK_HEAD_IN_WALK and mode == POLICY:
                for i, sid in enumerate(MOTOR_IDS):
                    if sid in (30, 31, 32, 33):
                        targets[i] = DEFAULT_DEG[i]
            self._targets_deg = targets
            want_enable = mode in (ARM, POLICY, HOLD)
            if want_enable != self._enabled:
                self._enabled = want_enable
                if not self.dry_run:
                    self._bus.set_torque_all(want_enable)
                    
            goals = [self._deg_to_raw(i, targets[i]) for i in range(len(MOTOR_IDS))]
            self._last_goals_raw = goals
            self._last_tx_at = None
            self._last_tx_ms = 0.0
            if want_enable and not self.dry_run:
                t_tx = time.monotonic()
                self._bus.sync_write_goals(goals)
                self._last_tx_at = time.monotonic()
                self._last_tx_ms = (self._last_tx_at - t_tx) * 1000.0

    def _handle_servo(self, payload: bytes) -> None:
        if len(payload) != SERVO.size:
            return
        magic, op, sid, arg1, kp, kd, _pflags, _pcur = SERVO.unpack(payload)
        if magic != b"DQV2":
            return
        ok = False
        raw_pos = 0
        out_kp = kp
        out_kd = kd
        with self._lock:
            if op == SERVO_ENTER:
                self._servo_debug = True
                self._enabled = False
                if not self.dry_run:
                    self._bus.set_torque_all(False)
                ok = True
            elif op == SERVO_EXIT:
                self._servo_debug = False
                ok = True
            elif op in (SERVO_UNLOCK, SERVO_SET_ID, SERVO_SET_PERM_KP_KD):
                print(f"[pi-bridge] blocked EEPROM servo op={op} id={sid}", flush=True)
                ok = False
            elif op == SERVO_PING and not self.dry_run:
                ok = self._bus.ping(sid)
            elif op == SERVO_READ and not self.dry_run:
                res = self._bus.read_present(sid)
                if res is not None:
                    raw_pos = res[0]
                    ok = True
        reply = SERVO_REPLY.pack(
            b"DQS3", op, sid, 1 if ok else 0, 0, raw_pos, SERVO_CENTER_POS, out_kp, out_kd
        )
        self._emit("duck_servo_reply", reply)

    def _poll_imu(self) -> tuple[bool, int, int, int, int, int, int]:
        """Return (imu_ok, ax, ay, az, gx, gy, gz) in DQS2 v3 raw units (4096 LSB/g, 65.5 LSB/dps)."""
        if self.dry_run:
            return True, 0, 0, 4096, 0, 0, 0
        if self._imu is None:
            return False, 0, 0, 0, 0, 0, 0
        st = self._imu.read()
        if not st.healthy:
            return False, 0, 0, 0, 0, 0, 0
        ax = int(max(-32767, min(32767, round(st.accel_raw[0] * (_ACC_LSB_PER_G / _GRAVITY)))))
        ay = int(max(-32767, min(32767, round(st.accel_raw[1] * (_ACC_LSB_PER_G / _GRAVITY)))))
        az = int(max(-32767, min(32767, round(st.accel_raw[2] * (_ACC_LSB_PER_G / _GRAVITY)))))
        dps_scale = (180.0 / math.pi) * _GYRO_LSB_PER_DPS
        gx = int(max(-32767, min(32767, round(st.gyro[0] * dps_scale))))
        gy = int(max(-32767, min(32767, round(st.gyro[1] * dps_scale))))
        gz = int(max(-32767, min(32767, round(st.gyro[2] * dps_scale))))
        return True, ax, ay, az, gx, gy, gz

    def _poll_servos(self) -> tuple[int, bytes]:
        if self.dry_run:
            with self._lock:
                self._angles_deg = list(self._targets_deg)
                self._vels_deg = [0.0] * len(MOTOR_IDS)
                self._raw_pos = [self._deg_to_raw(i, d) for i, d in enumerate(self._targets_deg)]
                self._volts_deci_v = [74] * len(MOTOR_IDS)
                self._loads_pct = [0.0] * len(MOTOR_IDS)
                self._errors = [0] * len(MOTOR_IDS)
                self._motor_samples = [None] * len(MOTOR_IDS)
                self._servo_mask = ALL_MASK
            return ALL_MASK, NO_SERVO_ERRORS
        mask = 0
        errors = bytearray(len(MOTOR_IDS))
        samples = [None] * len(MOTOR_IDS)
        for i, sid in enumerate(MOTOR_IDS):
            if sid in self.skip_ids:
                mask |= 1 << i
                self._raw_pos[i] = SERVO_CENTER_POS
                self._angles_deg[i] = self._targets_deg[i]
                self._vels_deg[i] = 0.0
                self._volts_deci_v[i] = 0
                self._loads_pct[i] = 0.0
                continue
            with self._lock:
                res = self._bus.read_present(sid)
                sample_at = time.monotonic()
                command_seq = self._command_seq if self._enabled and self._last_tx_at is not None else None
                goal_raw = self._last_goals_raw[i] if command_seq is not None else None
            if res is None:
                continue
            raw_pos, vel_deg_s, volt, err, load_pct, temp_c, current_raw = res
            samples[i] = (sample_at, command_seq, goal_raw,
                          self._raw_to_deg(i, goal_raw) if goal_raw is not None else None,
                          raw_pos, load_pct * self.motor_sign[i], volt / 10.0, err, temp_c, current_raw)
            errors[i] = err
            if 0 <= raw_pos <= 4095:
                mask |= 1 << i
                self._raw_pos[i] = raw_pos
                self._angles_deg[i] = self._raw_to_deg(i, raw_pos)
                self._vels_deg[i] = vel_deg_s * self.motor_sign[i]
                self._volts_deci_v[i] = volt
                self._loads_pct[i] = load_pct * self.motor_sign[i]
        with self._lock:
            self._servo_mask = mask
            self._errors = list(errors)
            self._motor_samples = samples
        return mask, bytes(errors)

    def _run(self) -> None:
        next_t = time.monotonic()
        reports = 0
        while not self._stop.is_set():
            t_start = time.monotonic()
            mask, _errors = self._poll_servos()
            imu_ok, ax, ay, az, gx, gy, gz = self._poll_imu()
            work_us = int((time.monotonic() - t_start) * 1_000_000)

            with self._lock:
                now_us = self._now_us()
                self._seq = (self._seq + 1) & 0xFFFFFFFF
                self._telemetry_samples.append((self._seq, tuple(self._motor_samples)))
                flags = (1 if imu_ok else 0) | (2 if self._enabled else 0) | (16 if self._servo_debug else 0)
                cmd_age = ((now_us - self._last_cmd_us) & 0xFFFFFFFF) if self._have_cmd else 0xFFFFFFFF
                state_pkt = STATE.pack(
                    b"DQS2", 3, flags, mask,
                    self._seq, now_us, now_us, self._command_seq, cmd_age,
                    int(self.loop_dt * 1_000_000), work_us, 0, 0, 0,
                    ax, ay, az, gx, gy, gz,
                    *self._angles_deg, *self._vels_deg, *self._targets_deg,
                )
                if mask != ALL_MASK or any(_errors):
                    state_pkt += STATE_REPLY_DETAIL.pack(0, 0, _errors)
                raw_pkt = RAW.pack(b"DQR2", mask, 0, *self._raw_pos)
                volts = list(self._volts_deci_v)
                seq = self._seq
            self._emit("duck_state", state_pkt)
            if self._servo_debug:
                self._emit("duck_raw", raw_pkt)

            reports += 1
            if reports == 1 or reports % 100 == 0:
                print(
                    f"[pi-bridge] poll #{reports}: servos={bin(mask).count('1')}/15 "
                    f"imu_ok={imu_ok} work_ms={work_us / 1000:.1f}",
                    flush=True,
                )
            if reports % 10 == 0:
                valid_v = [v for v in volts if v > 0]
                bus_mv = int(sorted(valid_v)[len(valid_v) // 2] * 100) if valid_v else 0
                diag = DIAGNOSTIC_V2.pack(
                    b"DQD2", 3, 1, 0, 0,
                    seq, now_us, int(self.loop_dt * 1_000_000), work_us, 0, 0, 1,
                    0, 0, 0, 0, 0, bus_mv,
                )
                self._emit("duck_diagnostics", diag)
                volt_pkt = VOLTAGE.pack(b"DQV1", seq, now_us, mask, *volts)
                self._emit("duck_voltage", volt_pkt)

            next_t += self.loop_dt
            rem = next_t - time.monotonic()
            if rem > 0:
                self._stop.wait(rem)
            elif rem < -2.0 * self.loop_dt:
                next_t = time.monotonic()

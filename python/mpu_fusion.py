from __future__ import annotations

import json
import math
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Deque, Dict, List, Literal, Optional, Tuple

try:
    from smbus2 import SMBus, i2c_msg
except ImportError as e:
    raise ImportError("Install smbus2: pip install smbus2") from e


_DC_KWARGS = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(**_DC_KWARGS)
class IMUState:
    """6-DoF fused IMU state in right-handed robot body frame."""
    quat: Tuple[float, float, float, float]          # (x, y, z, w) by default; body -> world
    projected_gravity: Tuple[float, float, float]     # Unit gravity [0, 0, -1] when upright
    linear_accel: Tuple[float, float, float]          # Gravity-free accel (m/s^2) in body frame
    gyro: Tuple[float, float, float]                  # Bias-corrected angular vel (rad/s)
    accel_raw: Tuple[float, float, float]             # Bias/scale-calibrated accel (m/s^2)
    euler: Tuple[float, float, float]                 # (roll, pitch, yaw) rad; yaw is gyro-only
    temp_c: float
    timestamp: float
    healthy: bool


def _validate_axis_map(axis_map: Tuple[int, int, int]) -> None:
    """Ensures axis_map is a proper right-handed signed permutation (det == +1)."""
    if len(axis_map) != 3 or sorted(abs(a) for a in axis_map) != [1, 2, 3]:
        raise ValueError(f"axis_map must be a signed permutation of (1, 2, 3), got {axis_map}")

    m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for row, val in enumerate(axis_map):
        col = abs(val) - 1
        m[row][col] = 1 if val > 0 else -1

    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    if det != 1:
        raise ValueError(
            f"axis_map {axis_map} has determinant {det} (mirrored/left-handed). "
            "Must have determinant +1."
        )


class MPU6050Fusion:
    """
    Fault-tolerant MPU6050 driver + Adaptive Mahony 6-DoF complementary filter.

    Recommended sample rates (exact 1000 Hz dividers):
      - 200 Hz loop (default): target_hz=200.0, dlpf_mode=2 (~94 Hz BW, ~3 ms delay)
      - 100 Hz loop:           target_hz=100.0, dlpf_mode=3 (~44 Hz BW, ~5 ms delay)
      - 2x oversampled 100 Hz: target_hz=200.0, hw_hz=100.0, dlpf_mode=3
    """

    # Registers
    REG_SMPLRT_DIV   = 0x19
    REG_CONFIG       = 0x1A
    REG_GYRO_CONFIG  = 0x1B
    REG_ACCEL_CONFIG = 0x1C
    REG_ACCEL_XOUT_H = 0x3B
    REG_PWR_MGMT_1   = 0x6B
    REG_WHO_AM_I     = 0x75

    # Approximate DLPF bandwidths (Hz) for valid 1 kHz clock modes 1..6
    DLPF_BANDWIDTH_HZ = {
        1: 184.0,
        2: 94.0,
        3: 44.0,
        4: 21.0,
        5: 10.0,
        6: 5.0,
    }

    # Constants
    GRAVITY = 9.80665
    ACCEL_SCALE_8G = GRAVITY / 4096.0                 # +/- 8g (0x10) prevents footstrike clipping
    GYRO_SCALE_500DPS = (math.pi / 180.0) / 65.5      # +/- 500 deg/s (0x08)
    EXPECTED_WHO_AM_I = {0x68, 0x69}                  # Standard MPU6050 IDs (0x70/0x72 = clones)

    def __init__(
        self,
        bus_id: int = 1,
        address: int = 0x68,
        target_hz: float = 200.0,
        hw_hz: Optional[float] = None,
        dlpf_mode: Optional[int] = 2,
        stale_s: float = 0.03,
        kp: float = 0.45,
        ki: float = 0.01,
        integral_limit: float = 0.05,
        axis_map: Tuple[int, int, int] = (1, 2, 3),
        quat_order: Literal["xyzw", "wxyz"] = "xyzw",
        bus_reset_cb: Optional[Callable[[], None]] = None,
    ):
        _validate_axis_map(axis_map)
        if quat_order not in ("xyzw", "wxyz"):
            raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order}")
        if target_hz <= 0:
            raise ValueError("target_hz must be positive")
        if stale_s <= 0:
            raise ValueError("stale_s must be positive")

        self.bus_id = bus_id
        self.address = address
        self.target_hz = float(target_hz)
        self.target_dt = 1.0 / self.target_hz
        self.stale_s = float(stale_s)

        requested_hw_hz = float(hw_hz) if hw_hz is not None else self.target_hz
        div = max(0, min(255, int(round(1000.0 / requested_hw_hz)) - 1))
        self._smplrt_div = div
        self.hw_hz = 1000.0 / (1 + div)
        if abs(self.hw_hz - requested_hw_hz) > 1e-3:
            print(
                f"[MPU6050Fusion] Warning: hw_hz={requested_hw_hz:.1f} Hz quantized to "
                f"{self.hw_hz:.1f} Hz (SMPLRT_DIV={div}). Prefer 100, 125, 200, or 250 Hz."
            )

        if dlpf_mode is None:
            self.dlpf_mode = 3 if self.hw_hz <= 120.0 else 2
        else:
            if not isinstance(dlpf_mode, int) or not (1 <= dlpf_mode <= 6):
                raise ValueError(
                    f"dlpf_mode must be in 1..6 (got {dlpf_mode}); mode 0/7 switches gyro clock to 8 kHz."
                )
            self.dlpf_mode = dlpf_mode
            bw = self.DLPF_BANDWIDTH_HZ[self.dlpf_mode]
            if bw > 0.5 * self.hw_hz:
                print(
                    f"[MPU6050Fusion] Warning: dlpf_mode={self.dlpf_mode} (~{bw:.0f} Hz BW) exceeds "
                    f"Nyquist ({0.5 * self.hw_hz:.0f} Hz) for hw_hz={self.hw_hz:.1f} Hz."
                )

        self.kp_base = kp
        self.ki_base = ki
        self.integral_limit = integral_limit
        self.axis_map = axis_map
        self.quat_order = quat_order
        self.bus_reset_cb = bus_reset_cb

        # Thread timing & error telemetry
        self.rate_hz: float = 0.0
        self.dt_max: float = 0.0
        self.last_error: Optional[str] = None
        self.error_count: int = 0

        self._bus: Optional[SMBus] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Raw sensor-frame calibration parameters (applied BEFORE axis_map)
        self.gyro_bias_raw: List[float] = [0.0, 0.0, 0.0]     # rad/s
        self.accel_bias_raw: List[float] = [0.0, 0.0, 0.0]    # m/s^2
        self.accel_scale_corr: List[float] = [1.0, 1.0, 1.0]  # dimensionless

        # Internal quaternion stored as [w, x, y, z]
        self.q: List[float] = [1.0, 0.0, 0.0, 0.0]
        self._integral_err: List[float] = [0.0, 0.0, 0.0]

        init_q = (0.0, 0.0, 0.0, 1.0) if quat_order == "xyzw" else (1.0, 0.0, 0.0, 0.0)
        self._state = IMUState(
            quat=init_q,
            projected_gravity=(0.0, 0.0, -1.0),
            linear_accel=(0.0, 0.0, 0.0),
            gyro=(0.0, 0.0, 0.0),
            accel_raw=(0.0, 0.0, self.GRAVITY),
            euler=(0.0, 0.0, 0.0),
            temp_c=25.0,
            timestamp=0.0,
            healthy=False,
        )

        self._connect_and_configure(hard_reset=True)

    def _close_bus(self) -> None:
        if self._bus is not None:
            try:
                self._bus.close()
            except Exception:
                pass
            self._bus = None

    def _connect_and_configure(self, hard_reset: bool = True, run_bus_cb: bool = False) -> None:
        self._close_bus()

        if run_bus_cb and self.bus_reset_cb is not None:
            # Clear stuck SDA line (e.g., 9 SCL pulses or GPIO power cycle) BEFORE I2C writes
            self.bus_reset_cb()

        self._bus = SMBus(self.bus_id)

        who = self._bus.read_byte_data(self.address, self.REG_WHO_AM_I)
        if who not in self.EXPECTED_WHO_AM_I:
            print(
                f"[MPU6050Fusion] Warning: unexpected WHO_AM_I=0x{who:02X} "
                f"(possible MPU6500/clone chip)."
            )

        if hard_reset:
            self._bus.write_byte_data(self.address, self.REG_PWR_MGMT_1, 0x80)
            time.sleep(0.10)

        # Wake up & select PLL with X-axis gyro reference (0x01)
        self._bus.write_byte_data(self.address, self.REG_PWR_MGMT_1, 0x01)
        time.sleep(0.03)

        # Hardware DLPF (modes 1..6 set 1 kHz internal gyro base clock)
        self._bus.write_byte_data(self.address, self.REG_CONFIG, self.dlpf_mode)

        # Sample Rate = 1000 Hz / (1 + SMPLRT_DIV)
        self._bus.write_byte_data(self.address, self.REG_SMPLRT_DIV, self._smplrt_div)

        # +/- 500 deg/s gyro (0x08) & +/- 8g accel (0x10)
        self._bus.write_byte_data(self.address, self.REG_GYRO_CONFIG, 0x08)
        self._bus.write_byte_data(self.address, self.REG_ACCEL_CONFIG, 0x10)
        time.sleep(0.02)

    def _ensure_bus(self) -> None:
        if self._bus is None:
            self._connect_and_configure(hard_reset=False)

    def _remap(self, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Applies validated right-handed axis_map from sensor frame to body frame."""
        m0, m1, m2 = self.axis_map
        return (
            vec[abs(m0) - 1] if m0 > 0 else -vec[abs(m0) - 1],
            vec[abs(m1) - 1] if m1 > 0 else -vec[abs(m1) - 1],
            vec[abs(m2) - 1] if m2 > 0 else -vec[abs(m2) - 1],
        )

    def _read_sensor_frame(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float]:
        """14-byte burst read returning un-remapped sensor-frame (accel_m_s2, gyro_rad_s, temp_c)."""
        read = i2c_msg.read(self.address, 14)
        write = i2c_msg.write(self.address, [self.REG_ACCEL_XOUT_H])
        self._bus.i2c_rdwr(write, read)

        ax_r, ay_r, az_r, temp_r, gx_r, gy_r, gz_r = struct.unpack(">hhhhhhh", bytes(read))

        accel_s = (
            ax_r * self.ACCEL_SCALE_8G,
            ay_r * self.ACCEL_SCALE_8G,
            az_r * self.ACCEL_SCALE_8G,
        )
        gyro_s = (
            gx_r * self.GYRO_SCALE_500DPS,
            gy_r * self.GYRO_SCALE_500DPS,
            gz_r * self.GYRO_SCALE_500DPS,
        )
        temp_c = (temp_r / 340.0) + 36.53
        return accel_s, gyro_s, temp_c

    def _burst_read_calibrated(
        self,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float]:
        """Applies raw bias/scale calibration in sensor frame, then remaps to body frame."""
        accel_s, gyro_s, temp_c = self._read_sensor_frame()

        accel_cal_s = (
            (accel_s[0] - self.accel_bias_raw[0]) * self.accel_scale_corr[0],
            (accel_s[1] - self.accel_bias_raw[1]) * self.accel_scale_corr[1],
            (accel_s[2] - self.accel_bias_raw[2]) * self.accel_scale_corr[2],
        )
        gyro_cal_s = (
            gyro_s[0] - self.gyro_bias_raw[0],
            gyro_s[1] - self.gyro_bias_raw[1],
            gyro_s[2] - self.gyro_bias_raw[2],
        )
        return self._remap(accel_cal_s), self._remap(gyro_cal_s), temp_c

    def calibrate_6pos(
        self,
        samples_per_face: int = 200,
        prompt_fn: Callable[[str], None] = input,
    ) -> bool:
        """
        Interactive 6-position accelerometer calibration (+X, -X, +Y, -Y, +Z, -Z up).
        Computes per-axis bias = (max + min)/2 and scale = 2g / (max - min) in raw sensor frame.
        """
        if self._running:
            raise RuntimeError("Call stop() before calibrating")
        self._ensure_bus()

        faces = ["+Z up (flat)", "-Z up (inverted)", "+X up", "-X up", "+Y up", "-Y up"]
        face_means: List[List[float]] = []

        for label in faces:
            prompt_fn(f"Place IMU steady with [{label}], then press Enter...")
            acc_samples: List[Tuple[float, float, float]] = []
            for _ in range(samples_per_face):
                try:
                    a_s, _, _ = self._read_sensor_frame()
                    acc_samples.append(a_s)
                except OSError:
                    pass
                time.sleep(0.004)

            if len(acc_samples) < samples_per_face // 2:
                return False
            mean = [sum(s[i] for s in acc_samples) / len(acc_samples) for i in range(3)]
            face_means.append(mean)

        for axis in range(3):
            vals = [m[axis] for m in face_means]
            a_max, a_min = max(vals), min(vals)
            span = a_max - a_min
            if span < self.GRAVITY:
                return False
            self.accel_bias_raw[axis] = 0.5 * (a_max + a_min)
            self.accel_scale_corr[axis] = (2.0 * self.GRAVITY) / span

        return True

    def save_calibration(self, path: str | Path) -> None:
        data = {
            "gyro_bias_raw": self.gyro_bias_raw,
            "accel_bias_raw": self.accel_bias_raw,
            "accel_scale_corr": self.accel_scale_corr,
        }
        Path(path).write_text(json.dumps(data, indent=2))

    def load_calibration(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        data = json.loads(p.read_text())
        self.gyro_bias_raw = list(data["gyro_bias_raw"])
        self.accel_bias_raw = list(data["accel_bias_raw"])
        self.accel_scale_corr = list(data["accel_scale_corr"])
        return True

    def calibrate_startup(self, samples: int = 300, motion_thresh: float = 0.04) -> bool:
        """
        Captures stationary gyro bias (run after 1-2 min thermal warmup) and snaps
        initial roll/pitch quaternion to the calibrated gravity vector.
        """
        if self._running:
            raise RuntimeError("Call stop() before calibrating")
        self._ensure_bus()

        gyros_s: List[Tuple[float, float, float]] = []
        accels_b: List[Tuple[float, float, float]] = []

        for _ in range(samples):
            try:
                a_s, g_s, _ = self._read_sensor_frame()
                gyros_s.append(g_s)
                a_cal_s = (
                    (a_s[0] - self.accel_bias_raw[0]) * self.accel_scale_corr[0],
                    (a_s[1] - self.accel_bias_raw[1]) * self.accel_scale_corr[1],
                    (a_s[2] - self.accel_bias_raw[2]) * self.accel_scale_corr[2],
                )
                accels_b.append(self._remap(a_cal_s))
            except OSError:
                pass
            time.sleep(0.004)

        if len(gyros_s) < samples // 2:
            return False

        g_mean = [sum(x[i] for x in gyros_s) / len(gyros_s) for i in range(3)]
        g_rms = math.sqrt(
            sum((g[i] - g_mean[i]) ** 2 for g in gyros_s for i in range(3)) / len(gyros_s)
        )
        if g_rms > motion_thresh:
            return False

        self.gyro_bias_raw = g_mean
        self._integral_err = [0.0, 0.0, 0.0]

        # Snap initial roll/pitch to measured gravity vector (yaw = 0)
        a_mean = [sum(x[i] for x in accels_b) / len(accels_b) for i in range(3)]
        ax, ay, az = a_mean
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm > 1e-6:
            ax, ay, az = ax / norm, ay / norm, az / norm
            roll = math.atan2(ay, az)
            pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
            cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
            cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
            self.q = [cr * cp, sr * cp, cr * sp, -sr * sp]

        return True

    def _update_mahony(
        self,
        accel: Tuple[float, float, float],
        gyro: Tuple[float, float, float],
        dt: float,
    ) -> None:
        """
        Adaptive Mahony AHRS update:
        - Integral bias term is ALWAYS applied and clamped (no step jumps on impact).
        - Integral bias accumulates ONLY when quasi-static (avoids walking gait windup).
        - Proportional accel correction is gated by both |a| - g error and |gyro| rate.
        """
        qw, qx, qy, qz = self.q
        gx, gy, gz = gyro
        ax, ay, az = accel

        # Estimated up-vector from current attitude: R(q)^T * [0, 0, 1]
        vx = 2.0 * (qx * qz - qw * qy)
        vy = 2.0 * (qw * qx + qy * qz)
        vz = qw * qw - qx * qx - qy * qy + qz * qz

        kp_ex, kp_ey, kp_ez = 0.0, 0.0, 0.0
        a_mag = math.sqrt(ax * ax + ay * ay + az * az)

        if a_mag > 1e-6:
            g_err_ratio = abs(a_mag - self.GRAVITY) / self.GRAVITY
            g_mag = math.sqrt(gx * gx + gy * gy + gz * gz)

            trust_accel = math.exp(-16.0 * g_err_ratio * g_err_ratio)
            trust_gyro = math.exp(-0.5 * g_mag * g_mag)
            trust = trust_accel * trust_gyro

            if trust > 0.05:
                inv_a = 1.0 / a_mag
                ax_n, ay_n, az_n = ax * inv_a, ay * inv_a, az * inv_a

                # Cross product (measured_up x estimated_up)
                ex = ay_n * vz - az_n * vy
                ey = az_n * vx - ax_n * vz
                ez = ax_n * vy - ay_n * vx

                kp = self.kp_base * trust
                kp_ex = kp * ex
                kp_ey = kp * ey
                kp_ez = kp * ez

                # Accumulate gyro bias integral ONLY when quasi-static
                if g_mag < 0.1 and g_err_ratio < 0.02:
                    lim = self.integral_limit
                    ki = self.ki_base
                    self._integral_err[0] = max(-lim, min(lim, self._integral_err[0] + ki * ex * dt))
                    self._integral_err[1] = max(-lim, min(lim, self._integral_err[1] + ki * ey * dt))
                    self._integral_err[2] = max(-lim, min(lim, self._integral_err[2] + ki * ez * dt))

        # Always apply integral gyro bias estimate + gated proportional tilt correction
        gx += kp_ex + self._integral_err[0]
        gy += kp_ey + self._integral_err[1]
        gz += kp_ez + self._integral_err[2]

        # Quaternion kinematics integration
        half_dt = 0.5 * dt
        dw = (-qx * gx - qy * gy - qz * gz) * half_dt
        dx = (qw * gx + qy * gz - qz * gy) * half_dt
        dy = (qw * gy - qx * gz + qz * gx) * half_dt
        dz = (qw * gz + qx * gy - qy * gx) * half_dt

        qw += dw
        qx += dx
        qy += dy
        qz += dz

        inv_q = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        self.q = [qw * inv_q, qx * inv_q, qy * inv_q, qz * inv_q]

    def _build_state(
        self,
        accel: Tuple[float, float, float],
        gyro: Tuple[float, float, float],
        temp_c: float,
        now: float,
        healthy: bool,
    ) -> IMUState:
        qw, qx, qy, qz = self.q

        vx = 2.0 * (qx * qz - qw * qy)
        vy = 2.0 * (qw * qx + qy * qz)
        vz = qw * qw - qx * qx - qy * qy + qz * qz

        proj_grav = (-vx, -vy, -vz)
        lin_accel = (
            accel[0] - vx * self.GRAVITY,
            accel[1] - vy * self.GRAVITY,
            accel[2] - vz * self.GRAVITY,
        )

        # Roll, pitch, yaw (ZYX aerospace convention)
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (qw * qy - qz * qx)
        pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        quat_out = (qx, qy, qz, qw) if self.quat_order == "xyzw" else (qw, qx, qy, qz)

        return IMUState(
            quat=quat_out,
            projected_gravity=proj_grav,
            linear_accel=lin_accel,
            gyro=gyro,
            accel_raw=accel,
            euler=(roll, pitch, yaw),
            temp_c=temp_c,
            timestamp=now,
            healthy=healthy,
        )

    def start(self) -> None:
        """Starts (or restarts) the background fusion thread."""
        if self._running:
            return
        self._ensure_bus()
        self.rate_hz = 0.0
        self.dt_max = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stops the fusion thread and releases the I2C bus (can be restarted via start())."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        self._close_bus()

    def _loop(self) -> None:
        last_t = time.perf_counter()
        next_t = last_t
        consecutive_bus_errors = 0

        while self._running:
            now = time.perf_counter()
            raw_dt = max(now - last_t, 1e-6)
            dt = min(max(raw_dt, 1e-4), 0.05)
            last_t = now

            try:
                accel, gyro, temp_c = self._burst_read_calibrated()

                inst_hz = 1.0 / raw_dt
                self.rate_hz = inst_hz if self.rate_hz == 0.0 else (0.98 * self.rate_hz + 0.02 * inst_hz)
                self.dt_max = max(self.dt_max, raw_dt)

                self._update_mahony(accel, gyro, dt)
                state = self._build_state(accel, gyro, temp_c, now, healthy=True)
                consecutive_bus_errors = 0

            except Exception as e:
                self.last_error = repr(e)
                self.error_count += 1
                is_bus_err = isinstance(e, OSError)
                if is_bus_err:
                    consecutive_bus_errors += 1

                last = self._state
                # Cap dead reckoning at 50 ms so attitude holds rather than spinning away
                if now - last.timestamp < 0.05:
                    self._update_mahony((0.0, 0.0, 0.0), last.gyro, dt)

                # Single transient bus glitches stay healthy until stale_s or >= 3 consecutive errors
                fault = (not is_bus_err) or consecutive_bus_errors >= 3
                state = self._build_state(
                    last.accel_raw, last.gyro, last.temp_c, last.timestamp, healthy=not fault
                )

                if is_bus_err and consecutive_bus_errors >= 10:
                    try:
                        # Unstick SDA first via bus_reset_cb if provided, then hard-reset chip
                        self._connect_and_configure(
                            hard_reset=True, run_bus_cb=(self.bus_reset_cb is not None)
                        )
                        consecutive_bus_errors = 0
                    except Exception as reset_err:
                        self.last_error = repr(reset_err)
                        self.error_count += 1
                        try:
                            self._connect_and_configure(hard_reset=False, run_bus_cb=False)
                            consecutive_bus_errors = 0
                        except Exception:
                            time.sleep(0.01)

            with self._lock:
                self._state = state

            next_t += self.target_dt
            sleep_time = next_t - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            elif sleep_time < -2.0 * self.target_dt:
                next_t = time.perf_counter()

    def read(self) -> IMUState:
        """Non-blocking snapshot; age > stale_s (default 30 ms) is the primary staleness guard."""
        with self._lock:
            s = self._state
        if not s.healthy or (time.perf_counter() - s.timestamp) > self.stale_s:
            return replace(s, healthy=False)
        return s


if __name__ == "__main__":
    CAL_FILE = Path("mpu6050_cal.json")

    # 1. Initialize (200 Hz with DLPF mode 2 = ~94 Hz BW, 30 ms staleness guard)
    imu = MPU6050Fusion(
        bus_id=1,
        target_hz=200.0,
        dlpf_mode=2,
        stale_s=0.03,
        axis_map=(1, 2, 3),
        quat_order="xyzw",
    )

    # 2. Load 6-position accel calibration (or run once and save)
    if not imu.load_calibration(CAL_FILE):
        print("No saved 6-pos calibration found. Starting 6-position calibration...")
        if imu.calibrate_6pos():
            imu.save_calibration(CAL_FILE)
            print(f"Saved 6-position calibration to {CAL_FILE}")
        else:
            print("Warning: 6-position calibration failed; proceeding with zero accel bias.")

    # 3. Stationary gyro bias + initial gravity snap (run after 1-2 min thermal warmup)
    print("Calibrating stationary gyro bias...")
    if not imu.calibrate_startup():
        print("Warning: Motion detected during startup calibration; using zero gyro bias.")

    # 4. Start background fusion thread
    imu.start()
    print("Running 50 Hz telemetry capture into ring buffer (no stdout I/O). Press Ctrl+C to stop...")

    # Ring buffer holds last 5 seconds (250 ticks @ 50 Hz) without terminal I/O jitter
    ring: Deque[Dict[str, object]] = deque(maxlen=250)
    control_dt = 0.02  # 50 Hz
    next_ctrl = time.perf_counter()
    ctrl_max_jitter_ms = 0.0
    unhealthy_ticks = 0

    try:
        while True:
            t0 = time.perf_counter()
            s = imu.read()

            if not s.healthy:
                unhealthy_ticks += 1
                # In your robot controller: branch here to damp joints / hold safe pose

            ring.append({
                "t": t0,
                "healthy": s.healthy,
                "age_ms": (t0 - s.timestamp) * 1000.0,
                "imu_hz": imu.rate_hz,
                "imu_dt_max_ms": imu.dt_max * 1000.0,
                "rpy_deg": tuple(round(math.degrees(a), 2) for a in s.euler),
                "proj_g": tuple(round(v, 4) for v in s.projected_gravity),
                "lin_acc": tuple(round(v, 3) for v in s.linear_accel),
            })

            next_ctrl += control_dt
            rem = next_ctrl - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                ctrl_max_jitter_ms = max(ctrl_max_jitter_ms, -rem * 1000.0)
                next_ctrl = time.perf_counter()

    except KeyboardInterrupt:
        imu.stop()
        print("\n--- Run Summary ---")
        print(
            f"IMU thread: rate_hz={imu.rate_hz:.1f} Hz | dt_max={imu.dt_max * 1000.0:.2f} ms | "
            f"bus_errors={imu.error_count} | last_error={imu.last_error}"
        )
        print(
            f"50 Hz loop: unhealthy_ticks={unhealthy_ticks} | "
            f"ctrl_max_jitter={ctrl_max_jitter_ms:.2f} ms"
        )
        print("\n--- Last 10 Ring Buffer Samples ---")
        for entry in list(ring)[-10:]:
            print(
                f"OK={entry['healthy']} age={entry['age_ms']:.1f}ms "
                f"imu_hz={entry['imu_hz']:.1f} RPY={entry['rpy_deg']} "
                f"ProjG={entry['proj_g']} LinAcc={entry['lin_acc']}"
            )
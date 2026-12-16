r"""Real-time closed-loop Macroduck controller for Raspberry Pi 4 (headless over SSH).

Ports walk_sim_to_real.py to Raspberry Pi 4 without requiring MuJoCo on the Pi:
- Reads real-time orientation (projected_gravity) and angular velocity (base_ang_vel)
  from an MPU6050 IMU over I2C (/dev/i2c-1, GPIO 2 SDA / GPIO 3 SCL, addr 0x68).
- Controls and reads 14 STS3215 servos over GPIO UART (/dev/serial0 @ 1,000,000 baud)
  using Waveshare Bus Servo Adapter (A) V1.1 (verify jumper A=USB vs B=UART in Waveshare wiki) and pyserial.
- Runs the exported ONNX policy at 50 Hz using real IMU + real servo feedback.
- Streams real-time IMU orientation and joint angles over UDP to sim_viewer.py on a
  Windows/desktop PC for live 3D MuJoCo digital-twin visualization.
- Supports non-blocking SSH terminal keyboard controls (termios + select).

Usage on Raspberry Pi 4 (from ~/STST3215 with .venv activated):
    source .venv/bin/activate
    python physical.py --viewer-host <WINDOWS_PC_IP>
    python physical.py --port /dev/serial0 --viewer-host 192.168.1.50 --vy -0.20
    python physical.py --dry-run --viewer-host 192.168.1.50
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import select
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import serial  # type: ignore

if sys.platform != "win32":
    import termios
    import tty
else:
    import msvcrt


ROOT_DIR = Path(__file__).resolve().parent
# Prefer local ROOT_DIR/mpu_fusion.py if copied alongside physical.py; fallback to tutorial src/
MICRODUCK_SRC_DIR = ROOT_DIR / "Microduck-build-tutorial" / "microduck" / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if MICRODUCK_SRC_DIR.is_dir() and str(MICRODUCK_SRC_DIR) not in sys.path:
    sys.path.append(str(MICRODUCK_SRC_DIR))

try:
    from mpu_fusion import MPU6050Fusion  # type: ignore
    HAS_MPU_FUSION = True
    _MPU_FUSION_IMPORT_ERR: Exception | None = None
except Exception as exc:
    MPU6050Fusion = None
    HAS_MPU_FUSION = False
    _MPU_FUSION_IMPORT_ERR = exc


def _find_default_onnx() -> Path:
    candidates = [
        ROOT_DIR / "2026-12-11_10-03-10_velocity.onnx",
        ROOT_DIR
        / "microduck_rl"
        / "logs"
        / "rsl_rl"
        / "velocity"
        / "2026-12-11_10-03-10_velocity"
        / "2026-12-11_10-03-10_velocity.onnx",
        ROOT_DIR / "2026-12-07_15-51-21_velocity.onnx",
    ]
    for c in candidates:
        if c.is_file():
            return c
    vel_dir = ROOT_DIR / "microduck_rl" / "logs" / "rsl_rl" / "velocity"
    if vel_dir.is_dir():
        vel_onnx = sorted(vel_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if vel_onnx:
            return vel_onnx[0]
    onnx_files = sorted(ROOT_DIR.glob("*.onnx"))
    if onnx_files:
        return onnx_files[0]
    return candidates[0]


DEFAULT_ONNX = _find_default_onnx()
DEFAULT_CALIB = ROOT_DIR / "calibration.json"

TICKS_PER_RAD = 4096.0 / (2.0 * math.pi)
RAD_PER_TICK = (2.0 * math.pi) / 4096.0

EXPECTED_JOINTS = [
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
]

RIGHT_THEN_LEFT_20_10 = [20, 21, 22, 23, 24, 10, 11, 12, 13, 14, 30, 31, 32, 33]
RIGHT_THEN_LEFT_10_20 = [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33]

SERVO_SIGNS = {
    10: 1, 11: 1, 12: 1, 13: 1, 14: 1,
    20: 1, 21: 1, 22: 1, 23: 1, 24: 1,
    30: 1, 31: 1, 32: 1, 33: 1,
}

DEFAULT_LIMITS = {
    10: [1848, 2205], 11: [1955, 2234], 12: [1500, 3140], 13: [1516, 3112], 14: [1200, 2900],
    20: [1852, 2209], 21: [1791, 2149], 22: [681, 2600],  23: [1377, 2669], 24: [1100, 2800],
    30: [1753, 2726], 31: [1640, 2692], 32: [804, 3302],  33: [1700, 2300],
}

DEFAULT_NEUTRAL = {
    10: 2055, 11: 2153, 12: 2133, 13: 2012, 14: 2179,
    20: 2031, 21: 1924, 22: 1964, 23: 2148, 24: 1801,
    30: 1753, 31: 1900, 32: 2050, 33: 2009,
}

# UDP packet format: magic(4s="DUCK") + version(B=1) + mode(B) + torque(B) + pad(B)
# + timestamp(d) + quat_wxyz(4f) + ang_vel(3f) + proj_grav(3f) + qpos(14f) + cmd_vel(3f) + voltage(f)
UDP_MAGIC = b"DUCK"
UDP_STRUCT = struct.Struct("<4sBBBx d 4f 3f 3f 14f 3f f")


# --------------------------------------------------------------------------------------
# Feetech STS3215 Bus Driver (pyserial over Pi GPIO UART /dev/serial0)
# --------------------------------------------------------------------------------------
class STS3215Bus:
    """Feetech STS3215 half-duplex UART protocol over serial."""

    INST_PING = 0x01
    INST_READ = 0x02
    INST_WRITE = 0x03
    INST_SYNC_READ = 0x82
    INST_SYNC_WRITE = 0x83

    ADDR_P_COEFF = 21
    ADDR_D_COEFF = 22
    ADDR_I_COEFF = 23
    ADDR_MODE = 33
    ADDR_TORQUE_ENABLE = 40
    ADDR_ACC = 41
    ADDR_GOAL_POSITION = 42
    ADDR_GOAL_SPEED = 46
    ADDR_TORQUE_LIMIT = 48
    ADDR_LOCK = 55
    ADDR_PRESENT_POSITION = 56
    ADDR_PRESENT_SPEED = 58
    ADDR_PRESENT_VOLTAGE = 62

    def __init__(self, port: str, baudrate: int = 1_000_000, timeout: float = 0.006):
        self.ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        self.ser.reset_input_buffer()
        self.last_errors: dict[int, int] = {}

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass

    @staticmethod
    def _packet(sid: int, inst: int, params: bytes) -> bytes:
        length = len(params) + 2
        body = bytes([sid, length, inst]) + params
        checksum = (~sum(body)) & 0xFF
        return b"\xff\xff" + body + bytes([checksum])

    def _read_reply(self, expected_id: int, expected_param_len: int) -> bytes | None:
        total_len = 6 + expected_param_len
        raw = self.ser.read(total_len)
        if len(raw) < total_len:
            return None
        idx = raw.find(b"\xff\xff")
        if idx < 0 or idx + total_len > len(raw):
            return None
        pkt = raw[idx : idx + total_len]
        if pkt[2] != expected_id:
            return None
        chk = (~sum(pkt[2:-1])) & 0xFF
        if chk != pkt[-1]:
            return None
        return pkt[5:-1]

    def ping(self, sid: int) -> bool:
        self.ser.reset_input_buffer()
        self.ser.write(self._packet(sid, self.INST_PING, b""))
        return self._read_reply(sid, 0) is not None

    def write_bytes(self, sid: int, addr: int, data: bytes) -> None:
        self.ser.write(self._packet(sid, self.INST_WRITE, bytes([addr]) + data))

    def read_bytes(self, sid: int, addr: int, length: int) -> bytes | None:
        self.ser.reset_input_buffer()
        self.ser.write(self._packet(sid, self.INST_READ, bytes([addr, length])))
        return self._read_reply(sid, length)

    def read_position(self, sid: int) -> int | None:
        params = self.read_bytes(sid, self.ADDR_PRESENT_POSITION, 2)
        if params is None or len(params) != 2:
            return None
        return int(params[0] | (params[1] << 8))

    def read_voltage(self, sid: int) -> float | None:
        params = self.read_bytes(sid, self.ADDR_PRESENT_VOLTAGE, 1)
        if params is None or len(params) != 1:
            return None
        return params[0] / 10.0

    def set_torque_all(self, sids: list[int], enable: bool) -> None:
        if not sids:
            return
        val = 1 if enable else 0
        payload = bytearray([self.ADDR_TORQUE_ENABLE, 1])
        for sid in sids:
            payload.extend((sid & 0xFF, val))
        pkt = self._packet(0xFE, self.INST_SYNC_WRITE, bytes(payload))
        self.ser.write(pkt)
        time.sleep(0.002)
        self.ser.write(pkt)

    def configure_position_mode(
        self,
        sid: int,
        p_coeff: int | None = None,
        d_coeff: int | None = None,
        torque_limit: int | None = None,
        acc: int = 50,
        write_eeprom: bool = True,
    ) -> None:
        # Unlock EEPROM before writing MODE (33) and PID (21..23); relock after.
        # Only write EEPROM once per run to avoid unnecessary flash wear.
        # Turnaround delay between writes prevents TX->RX clipping on half-duplex UART.
        if write_eeprom:
            self.write_bytes(sid, self.ADDR_LOCK, bytes([0]))
            time.sleep(0.002)
            self.write_bytes(sid, self.ADDR_MODE, bytes([0]))
            time.sleep(0.002)
            if p_coeff is not None:
                self.write_bytes(sid, self.ADDR_P_COEFF, bytes([max(1, min(254, int(p_coeff)))]))
                time.sleep(0.002)
            if d_coeff is not None:
                self.write_bytes(sid, self.ADDR_D_COEFF, bytes([max(0, min(254, int(d_coeff)))]))
                time.sleep(0.002)
            self.write_bytes(sid, self.ADDR_I_COEFF, bytes([0]))
            time.sleep(0.002)
            self.write_bytes(sid, self.ADDR_LOCK, bytes([1]))
            time.sleep(0.002)
        # RAM-only parameters (safe on torque re-enable)
        self.write_bytes(sid, self.ADDR_ACC, bytes([max(0, min(254, int(acc)))]))
        time.sleep(0.002)
        self.write_bytes(sid, self.ADDR_GOAL_SPEED, bytes([0, 0]))
        time.sleep(0.002)
        if torque_limit is not None:
            tl = max(0, min(1000, int(torque_limit)))
            self.write_bytes(sid, self.ADDR_TORQUE_LIMIT, bytes([tl & 0xFF, (tl >> 8) & 0xFF]))
            time.sleep(0.002)
        self.ser.reset_input_buffer()

    def sync_read_pos_vel(self, sids: list[int]) -> tuple[dict[int, int], dict[int, int]]:
        """Read present_position (56..57) and present_speed (58..59) in one sync_read packet."""
        if not sids:
            return {}, {}
        self.ser.reset_input_buffer()
        payload = bytes([self.ADDR_PRESENT_POSITION, 4] + [s & 0xFF for s in sids])
        self.ser.write(self._packet(0xFE, self.INST_SYNC_READ, payload))
        raw = self.ser.read(len(sids) * 10)
        positions: dict[int, int] = {}
        speeds: dict[int, int] = {}
        errs: dict[int, int] = {}
        i = 0
        n = len(raw)
        while i + 9 < n:
            if raw[i] == 0xFF and raw[i + 1] == 0xFF:
                sid = raw[i + 2]
                length = raw[i + 3]
                if length == 6:
                    chk = (~sum(raw[i + 2 : i + 9])) & 0xFF
                    if chk == raw[i + 9]:
                        err_byte = int(raw[i + 4])
                        if err_byte:
                            errs[sid] = err_byte
                        positions[sid] = int(raw[i + 5] | (raw[i + 6] << 8))
                        raw_spd = int(raw[i + 7] | (raw[i + 8] << 8))
                        # STS3215 present_speed uses sign-magnitude (bit 15 = direction)
                        speeds[sid] = -(raw_spd & 0x7FFF) if (raw_spd & 0x8000) else raw_spd
                        i += 10
                        continue
            i += 1
        self.last_errors = errs
        return positions, speeds

    def sync_read_positions(self, sids: list[int]) -> dict[int, int]:
        positions, _ = self.sync_read_pos_vel(sids)
        return positions

    def sync_write_positions(self, targets: dict[int, int]) -> None:
        if not targets:
            return
        payload = bytearray([self.ADDR_GOAL_POSITION, 2])
        for sid, pos in targets.items():
            p = int(pos)
            payload.extend((sid & 0xFF, p & 0xFF, (p >> 8) & 0xFF))
        self.ser.write(self._packet(0xFE, self.INST_SYNC_WRITE, bytes(payload)))


# --------------------------------------------------------------------------------------
# MPU6050 I2C Driver + Complementary Filter
# --------------------------------------------------------------------------------------
def _parse_axis_map(spec: str) -> tuple[list[int], list[float]]:
    """Parse axis mapping like '+x,+y,+z' or '-y,+x,+z' into (indices, signs)."""
    parts = [p.strip().lower() for p in spec.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Invalid --imu-map '{spec}'. Expected 3 comma-separated axes, e.g. '+x,+y,+z'")
    axis_idx = {"x": 0, "y": 1, "z": 2}
    indices: list[int] = []
    signs: list[float] = []
    for p in parts:
        sign = 1.0
        if p[0] == "+":
            ax = p[1:]
        elif p[0] == "-":
            sign = -1.0
            ax = p[1:]
        else:
            ax = p
        if ax not in axis_idx:
            raise ValueError(f"Invalid axis '{p}' in --imu-map '{spec}'")
        indices.append(axis_idx[ax])
        signs.append(sign)
    if len(set(indices)) != 3:
        raise ValueError(f"Duplicate axis in --imu-map '{spec}'")
    return indices, signs


def _axis_map_to_tuple(spec: str) -> tuple[int, int, int]:
    """Convert '--imu-map' string like '+x,+y,+z' or '-y,+x,+z' to MPU6050Fusion axis_map tuple."""
    indices, signs = _parse_axis_map(spec)
    return tuple((indices[k] + 1) * (1 if signs[k] > 0 else -1) for k in range(3))  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# Helpers: Calibration, Policy Loading, Terminal Keyboard
# --------------------------------------------------------------------------------------
def load_calibration(calib_path: Path | None):
    limits = {k: list(v) for k, v in DEFAULT_LIMITS.items()}
    neutral = dict(DEFAULT_NEUTRAL)
    if calib_path is not None and calib_path.is_file():
        with open(calib_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        limits.update({int(k): [int(v[0]), int(v[1])] for k, v in saved.get("limits", {}).items()})
        neutral.update({int(k): int(v) for k, v in saved.get("neutral", {}).items()})
        print(f"[*] Loaded calibration: {calib_path}")
    else:
        print("[!] calibration.json not found; using built-in DEFAULT_LIMITS / DEFAULT_NEUTRAL")
    return limits, neutral


def rad_to_ticks(
    q_rad: np.ndarray,
    sids: list[int],
    neutral: dict[int, int],
    limits: dict[int, list[int]],
) -> dict[int, int]:
    targets: dict[int, int] = {}
    for i, sid in enumerate(sids):
        ticks = neutral[sid] + float(q_rad[i]) * SERVO_SIGNS[sid] * TICKS_PER_RAD
        lo, hi = limits[sid]
        targets[sid] = int(max(lo, min(hi, round(ticks))))
    return targets


def ticks_to_rad(
    positions: dict[int, int],
    sids: list[int],
    neutral: dict[int, int],
    last_ticks: dict[int, int],
) -> np.ndarray:
    out = np.zeros(len(sids), dtype=np.float32)
    for i, sid in enumerate(sids):
        pos = positions.get(sid)
        if pos is not None and 0 <= pos <= 4095:
            last_ticks[sid] = pos
        out[i] = (last_ticks[sid] - neutral[sid]) * RAD_PER_TICK * SERVO_SIGNS[sid]
    return out


def load_policy(onnx_path: Path):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map

    if "joint_names" in meta:
        joint_names = [s.strip() for s in meta["joint_names"].split(",") if s.strip()]
    else:
        joint_names = list(EXPECTED_JOINTS)

    if "default_joint_pos" in meta:
        default_pos = np.array(
            [float(x) for x in meta["default_joint_pos"].split(",") if x.strip()],
            dtype=np.float32,
        )
    else:
        default_pos = np.array(
            [0.0, 0.0, 0.0, -0.4, 0.4, 0.0, 0.0, 0.0, 0.4, -0.4, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    action_scale = float(meta.get("action_scale", "0.25"))
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    return sess, in_name, out_name, joint_names, default_pos, action_scale, meta


class TerminalKeyReader:
    """Non-blocking single-key reader for Linux SSH (termios/select) and Windows (msvcrt)."""

    def __init__(self) -> None:
        self._fd: int | None = None
        self._old_settings = None
        if sys.platform != "win32" and sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)

    def restore(self) -> None:
        if self._fd is not None and self._old_settings is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
            self._old_settings = None

    def read_key(self) -> str | None:
        if sys.platform == "win32":
            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getch()
            if ch in (b"\x00", b"\xe0"):
                arrow = msvcrt.getch()
                return {b"H": "up", b"P": "down", b"K": "left", b"M": "right"}.get(arrow)
            return ch.decode("ascii", errors="ignore").lower()

        if self._fd is None:
            return None
        r, _, _ = select.select([self._fd], [], [], 0.0)
        if not r:
            return None
        ch = os.read(self._fd, 1)
        if not ch:
            return None
        if ch == b"\x1b":
            r2, _, _ = select.select([self._fd], [], [], 0.005)
            if r2:
                seq = os.read(self._fd, 2)
                return {b"[A": "up", b"[B": "down", b"[D": "left", b"[C": "right"}.get(seq)
            return None
        return ch.decode("ascii", errors="ignore").lower()


# --------------------------------------------------------------------------------------
# FastAPI Web Joystick UI (used when --web is passed)
# --------------------------------------------------------------------------------------
WEB_MAX_VX = 0.25
WEB_MAX_VY = 0.40
WEB_MAX_WZ = 1.00

JOYSTICK_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Macroduck Controller</title>
<style>
  :root { --bg:#11161d; --panel:#1a222d; --fg:#e6edf3; --muted:#8b949e; --ok:#2ea043; --warn:#d29922; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing:border-box; -webkit-user-select:none; user-select:none; }
  body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,sans-serif; display:flex; flex-direction:column; align-items:center; gap:14px; touch-action:none; }
  h1 { margin:0; font-size:18px; letter-spacing:.03em; }
  .status { width:100%; max-width:380px; background:var(--panel); border-radius:10px; padding:10px 12px; font-family:ui-monospace,monospace; font-size:12px; line-height:1.5; }
  .row { display:flex; justify-content:space-between; }
  .badge { padding:1px 7px; border-radius:99px; font-weight:600; font-size:11px; }
  .ok { background:#1f4f2a; color:#7ee787; }
  .bad { background:#5a1d1f; color:#ffa198; }
  .warn { background:#4b3b12; color:#e3b341; }
  #pad { position:relative; width:240px; height:240px; border-radius:50%; background:radial-gradient(circle at center,#243040 0%,#161c24 72%); border:2px solid #30363d; touch-action:none; }
  #knob { position:absolute; left:50%; top:50%; width:72px; height:72px; margin:-36px 0 0 -36px; border-radius:50%; background:var(--accent); box-shadow:0 4px 16px rgba(88,166,255,.35); transition:transform .04s linear; }
  .yaw { display:flex; gap:10px; width:100%; max-width:380px; }
  .btns { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; width:100%; max-width:380px; }
  button { padding:14px 8px; border:none; border-radius:10px; font-size:15px; font-weight:700; color:#fff; cursor:pointer; touch-action:manipulation; }
  .yaw button { flex:1; background:#2b3648; padding:10px; font-size:13px; }
  .b-stand { background:#2d6cdf; }
  .b-walk { background:var(--ok); }
  .b-estop { background:var(--bad); }
  button:active { opacity:.82; transform:scale(.98); }
  .hint { font-size:11px; color:var(--muted); text-align:center; }
</style>
</head>
<body>
  <h1>Macroduck Web Joystick</h1>
  <div class="status">
    <div class="row"><span>Link: <b id="link" class="badge bad">DISCONNECTED</b></span><span>Mode: <b id="mode" class="badge warn">--</b></span></div>
    <div class="row"><span>Torque: <b id="torque">--</b></span><span>Volt: <b id="volt">--</b></span></div>
    <div class="row"><span>cmd: <b id="cmd">vx=+0.00 vy=+0.00 wz=+0.00</b></span></div>
    <div class="row"><span>grav: <b id="grav">--</b></span></div>
  </div>
  <div id="pad"><div id="knob"></div></div>
  <div class="yaw">
    <button id="yawL">Turn Left (+wz)</button>
    <button id="yawR">Turn Right (-wz)</button>
  </div>
  <div class="btns">
    <button class="b-stand" onclick="sendMode('stand')">STAND</button>
    <button class="b-walk" onclick="sendMode('walk')">WALK</button>
    <button class="b-estop" onclick="sendMode('estop')">E-STOP</button>
  </div>
  <div class="hint">Up = forward (-vy) &nbsp;|&nbsp; Right = right (+vx) &nbsp;|&nbsp; Deadman stops walk on disconnect</div>
<script>
const pad = document.getElementById('pad');
const knob = document.getElementById('knob');
const maxR = 84;
let ws = null, vx = 0, vy = 0, wz = 0, activePtr = null;

function sendJson(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}
function sendMode(m) {
  if (m !== 'walk') { vx = 0; vy = 0; wz = 0; knob.style.transform = 'translate(0px,0px)'; }
  sendJson({ type: 'mode', value: m });
}
function sendCmd() {
  sendJson({ type: 'cmd', vx: vx, vy: vy, wz: wz });
}
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  const linkEl = document.getElementById('link');
  ws.onopen = () => { linkEl.textContent = 'CONNECTED'; linkEl.className = 'badge ok'; sendCmd(); };
  ws.onclose = () => { linkEl.textContent = 'DISCONNECTED'; linkEl.className = 'badge bad'; setTimeout(connect, 1000); };
  ws.onmessage = (ev) => {
    try {
      const d = JSON.parse(ev.data);
      const mEl = document.getElementById('mode');
      mEl.textContent = (d.mode || '--').toUpperCase();
      mEl.className = d.mode === 'walk' ? 'badge ok' : 'badge warn';
      document.getElementById('torque').textContent = d.torque ? 'ON' : 'OFF';
      document.getElementById('volt').textContent = d.voltage != null ? d.voltage.toFixed(2) + 'V' : '--';
      if (d.cmd_vel) document.getElementById('cmd').textContent = `vx=${d.cmd_vel[0].toFixed(2)} vy=${d.cmd_vel[1].toFixed(2)} wz=${d.cmd_vel[2].toFixed(2)}`;
      if (d.grav) document.getElementById('grav').textContent = `(${d.grav[0].toFixed(2)}, ${d.grav[1].toFixed(2)}, ${d.grav[2].toFixed(2)})`;
    } catch (_) {}
  };
}
function updateStick(clientX, clientY) {
  const r = pad.getBoundingClientRect();
  let dx = clientX - (r.left + r.width / 2);
  let dy = clientY - (r.top + r.height / 2);
  const dist = Math.hypot(dx, dy);
  if (dist > maxR) { dx = dx / dist * maxR; dy = dy / dist * maxR; }
  knob.style.transform = `translate(${dx}px,${dy}px)`;
  // Up on stick (dy < 0) -> negative vy (forward); Right (dx > 0) -> positive vx (right)
  vy = dy / maxR;
  vx = dx / maxR;
  sendCmd();
}
pad.addEventListener('pointerdown', (e) => { activePtr = e.pointerId; pad.setPointerCapture(e.pointerId); updateStick(e.clientX, e.clientY); });
pad.addEventListener('pointermove', (e) => { if (activePtr === e.pointerId) updateStick(e.clientX, e.clientY); });
function resetStick(e) {
  if (activePtr !== null && e.pointerId === activePtr) {
    activePtr = null; vx = 0; vy = 0; knob.style.transform = 'translate(0px,0px)'; sendCmd();
  }
}
pad.addEventListener('pointerup', resetStick);
pad.addEventListener('pointercancel', resetStick);

const yawL = document.getElementById('yawL'), yawR = document.getElementById('yawR');
yawL.addEventListener('pointerdown', () => { wz = 0.6; sendCmd(); });
yawR.addEventListener('pointerdown', () => { wz = -0.6; sendCmd(); });
['pointerup','pointercancel','pointerleave'].forEach(ev => {
  yawL.addEventListener(ev, () => { wz = 0; sendCmd(); });
  yawR.addEventListener(ev, () => { wz = 0; sendCmd(); });
});
setInterval(() => { sendJson({ type: 'hb', vx, vy, wz }); }, 150);
connect();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------------------
# Main Control Loop
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Macroduck controller on Raspberry Pi 4 (MPU6050 + UART)")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX, help="Path to exported ONNX policy")
    parser.add_argument("--port", default="/dev/serial0", help="UART port for STS3215 bus (default: /dev/serial0)")
    parser.add_argument("--baud", type=int, default=1_000_000, help="Serial baudrate (default: 1000000)")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB, help="Calibration JSON path")
    parser.add_argument("--no-calib-is-default", action="store_true",
                        help="Treat calibration neutral as straight q=0 instead of the standing pose")
    parser.add_argument("--no-lock-neck", action="store_true",
                        help="Allow policy to move neck/head (30..33) instead of holding calibration.json neutral")
    parser.add_argument("--swap-legs", action="store_true", help="Use [20..24, 10..14] instead of [10..14, 20..24]")

    # MPU6050 IMU arguments (uses Microduck-build-tutorial/microduck/src/mpu_fusion.py)
    parser.add_argument("--i2c-bus", type=int, default=1, help="Raspberry Pi I2C bus number (default: 1 -> /dev/i2c-1)")
    parser.add_argument("--imu-addr", type=lambda x: int(x, 0), default=0x68, help="MPU6050 I2C address (default: 0x68)")
    parser.add_argument("--imu-map", default="+x,+y,+z",
                        help="Map MPU6050 axes to duck IMU frame (+X right, -Y fwd, +Z up), e.g. '-y,+x,+z'")
    parser.add_argument("--imu-hz", type=float, default=200.0,
                        help="MPU6050Fusion background thread sample rate in Hz (default: 200.0)")
    parser.add_argument("--imu-dlpf", type=int, default=2,
                        help="MPU6050 DLPF mode 1..6 (default: 2 ~= 94 Hz BW for 200 Hz)")
    parser.add_argument("--imu-stale-s", type=float, default=0.03,
                        help="Max IMU sample age in seconds before marking unhealthy (default: 0.03)")
    parser.add_argument("--imu-kp", type=float, default=0.45, help="Mahony filter proportional gain (default: 0.45)")
    parser.add_argument("--imu-ki", type=float, default=0.01, help="Mahony filter integral gain (default: 0.01)")
    parser.add_argument("--imu-cal", type=Path, default=ROOT_DIR / "mpu6050_cal.json",
                        help="Optional 6-position accelerometer calibration JSON for MPU6050Fusion")
    parser.add_argument("--no-imu", action="store_true",
                        help="Disable MPU6050 I2C reads and feed flat dummy IMU (for bench testing without sensor)")

    # UDP Digital Twin Viewer streaming
    parser.add_argument("--viewer-host", default="",
                        help="Windows/PC IP address running sim_viewer.py (empty disables UDP streaming)")
    parser.add_argument("--viewer-port", type=int, default=9876,
                        help="UDP port for sim_viewer.py (default: 9876)")

    # Gait & hardware tuning (defaults match unfiltered microduck_rl training contract)
    parser.add_argument("--gait", choices=["sine", "policy"], default="policy",
                        help="Walking gait source: 'policy' (ONNX, default) or 'sine'")
    parser.add_argument("--gait-freq", type=float, default=1.35, help="Sine gait frequency in Hz")
    parser.add_argument("--gait-roll", type=float, default=0.11, help="Sine gait weight-shift roll (rad)")
    parser.add_argument("--gait-knee", type=float, default=0.30, help="Sine gait knee lift (rad)")
    parser.add_argument("--gait-stride", type=float, default=0.16, help="Sine gait hip-pitch stride (rad)")
    parser.add_argument("--hw-shaping", action="store_true",
                        help="Enable legacy hardware-only joint shaping (off by default to match microduck_rl)")
    parser.add_argument("--max-step-rad", type=float, default=0.0,
                        help="Extra slew-rate limit per 20ms tick sent to physical servos (rad, 0=unfiltered)")
    parser.add_argument("--sim-max-vel", type=float, default=0.0,
                        help="Max joint target speed in policy slew limiter (rad/s, 0=unfiltered)")
    parser.add_argument("--roll-scale", type=float, default=1.0, help="Scale for policy hip_roll (default: 1.0)")
    parser.add_argument("--max-roll-rad", type=float, default=1.0, help="Clamp policy hip_roll delta (rad, default: 1.0)")
    parser.add_argument("--hw-roll-gain", type=float, default=1.0, help="Hardware multiplier on dynamic hip_roll")
    parser.add_argument("--hw-roll-shift", type=float, default=0.0, help="Extra parallel weight-shift roll (rad)")
    parser.add_argument("--hw-max-roll-rad", type=float, default=0.14, help="Clamp hardware hip_roll delta (rad)")
    parser.add_argument("--hw-leg-gain", type=float, default=1.25, help="Hardware multiplier on hip_pitch/knee")
    parser.add_argument("--hw-right-gain", type=float, default=1.10, help="Extra multiplier on right leg (10-14)")
    parser.add_argument("--hw-swing-lift", type=float, default=0.14, help="Smooth knee lift (rad) on swing leg")
    parser.add_argument("--leg-p", type=int, default=24, help="STS3215 P gain for 10..13, 20..23")
    parser.add_argument("--leg-d", type=int, default=20, help="STS3215 D gain for 10..13, 20..23")
    parser.add_argument("--leg-torque", type=int, default=900, help="STS3215 torque limit (0..1000) for legs")
    parser.add_argument("--ankle-p", type=int, default=18, help="STS3215 P gain for ankles 14, 24")
    parser.add_argument("--ankle-d", type=int, default=18, help="STS3215 D gain for ankles 14, 24")
    parser.add_argument("--ankle-torque", type=int, default=750, help="STS3215 torque limit (0..1000) for ankles")
    parser.add_argument("--servo-acc", type=int, default=50, help="STS3215 RAM acceleration limit (0..254, default: 50)")
    parser.add_argument("--allow-missing-servos", action="store_true",
                        help="Continue in STAND-only mode if fewer than 14 servos respond (refuses WALK)")
    parser.add_argument("--action-scale", type=float, default=None, help="Override ONNX action_scale")
    parser.add_argument("--hw-alpha", type=float, default=1.0,
                        help="Action low-pass factor (0..1]; default 1.0 = unfiltered to match microduck_rl")
    parser.add_argument("--speed-scale", type=float, default=1.0,
                        help="Scale multiplier for hardware present_speed (default: 1.0; set 50.0 if 50 steps/s, or -1.0 to invert)")
    parser.add_argument("--jvel-alpha", type=float, default=0.35, help="Low-pass smoothing for finite-diff joint_vel (dry-run only)")
    parser.add_argument("--ramp-time", type=float, default=2.0, help="Seconds to ramp physical duck to stand pose")
    parser.add_argument("--web", action="store_true",
                        help="Start FastAPI WebSocket joystick server on main thread (control loop runs in background thread)")
    parser.add_argument("--web-host", default="0.0.0.0", help="FastAPI bind host (default: 0.0.0.0)")
    parser.add_argument("--web-port", type=int, default=8000, help="FastAPI bind port (default: 8000)")
    parser.add_argument("--deadman-s", type=float, default=0.40,
                        help="WebSocket deadman timeout (s) before zeroing cmd_vel in walk mode (default: 0.40)")
    parser.add_argument("--vx", type=float, default=0.0, help="Initial lateral velocity (+X right, m/s)")
    parser.add_argument("--vy", type=float, default=-0.20, help="Initial forward velocity (-Y toward toes, m/s)")
    parser.add_argument("--wz", type=float, default=0.0, help="Initial yaw angular velocity (+Z CCW, rad/s)")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional duration (s); 0 = run until Ctrl+C")
    parser.add_argument("--dry-run", action="store_true", help="Do not power physical servos (still reads IMU)")
    parser.add_argument("--check-servos", action="store_true",
                        help="Ping all 14 servos, print position/voltage/status without enabling torque, and exit")
    parser.add_argument("--walk-on-start", action="store_true", help="Start walking immediately instead of STAND")
    parser.add_argument("--hip-pitch-offset-deg", type=float, default=0.0,
                        help="Offset in degrees during WALK (+deg to 12, -deg to 22)")
    parser.add_argument("--ankle-pitch-offset-deg", type=float, default=0.0,
                        help="Fine trim in degrees on ankle leveling (+deg to 14, -deg to 24)")
    parser.add_argument("--hw-fb-gain", type=float, default=0.0,
                        help="Closed-loop encoder feedback gain (only active with --hw-shaping)")
    args = parser.parse_args()

    if args.check_servos:
        policy_sids = RIGHT_THEN_LEFT_20_10 if args.swap_legs else RIGHT_THEN_LEFT_10_20
        limits, neutral = load_calibration(args.calib)
        print(f"[*] Checking servos on {args.port} @ {args.baud} baud (torque remains OFF)...")
        bus = STS3215Bus(args.port, args.baud)
        try:
            online_cnt = 0
            print(f"{'ID':>4}  {'Joint':<18}  {'Status':<8}  {'Ticks':>6}  {'Deg':>7}  {'Volt':>6}")
            print("-" * 60)
            for sid, jname in zip(policy_sids, EXPECTED_JOINTS):
                ok = bus.ping(sid)
                if ok:
                    online_cnt += 1
                    pos = bus.read_position(sid)
                    volt = bus.read_voltage(sid)
                    pos_s = f"{pos:6d}" if pos is not None else "   err"
                    deg_s = f"{math.degrees((pos - neutral[sid]) * RAD_PER_TICK * SERVO_SIGNS[sid]):+7.1f}" if pos is not None else "    err"
                    v_s = f"{volt:5.1f}V" if volt is not None else "   err"
                    print(f"{sid:>4}  {jname:<18}  {'ONLINE':<8}  {pos_s}  {deg_s}  {v_s}")
                else:
                    print(f"{sid:>4}  {jname:<18}  {'MISSING':<8}  {'--':>6}  {'--':>7}  {'--':>6}")
            print("-" * 60)
            print(f"[*] Result: {online_cnt}/14 servos online.")
        finally:
            bus.close()
        return

    if not args.onnx.is_file():
        print(f"ERROR: ONNX file not found: {args.onnx}", file=sys.stderr)
        sys.exit(1)

    sess, in_name, out_name, joint_names, default_pos, action_scale, meta = load_policy(args.onnx)
    if args.action_scale is not None:
        action_scale = float(args.action_scale)
    if joint_names != EXPECTED_JOINTS:
        print(f"[!] Warning: ONNX joint_names={joint_names} differs from EXPECTED_JOINTS")
    in_shape = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    expected_obs_dim = 3 + 3 + len(joint_names) * 3 + 3 + 4 + 6  # 61 for 14 joints
    if isinstance(in_shape[-1], int) and in_shape[-1] != expected_obs_dim:
        raise ValueError(
            f"ONNX obs dimension mismatch: model expects {in_shape[-1]}, controller builds {expected_obs_dim}"
        )
    if isinstance(out_shape[-1], int) and out_shape[-1] != len(joint_names):
        raise ValueError(
            f"ONNX action dimension mismatch: model outputs {out_shape[-1]}, expected {len(joint_names)}"
        )
    print(
        f"[*] Policy loaded: task={meta.get('task_id', 'unknown')} ckpt={meta.get('checkpoint', '?')} "
        f"action_scale={action_scale:.4f} obs={in_shape} act={out_shape}"
    )

    policy_sids = RIGHT_THEN_LEFT_20_10 if args.swap_legs else RIGHT_THEN_LEFT_10_20
    limits, neutral = load_calibration(args.calib)
    calib_is_default = not args.no_calib_is_default
    sim_neck_rad = float(default_pos[10])
    policy_dt = 0.02  # 50 Hz

    # UDP Socket for Digital Twin Viewer
    udp_sock: socket.socket | None = None
    viewer_addr: tuple[str, int] | None = None
    if args.viewer_host:
        udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        viewer_addr = (args.viewer_host, args.viewer_port)
        print(f"[*] Streaming digital twin telemetry to {args.viewer_host}:{args.viewer_port} (UDP)")

    # Initialize MPU6050Fusion (200 Hz background Mahony thread from mpu_fusion.py)
    imu = None
    if not args.no_imu:
        if not HAS_MPU_FUSION or MPU6050Fusion is None:
            raise RuntimeError(
                f"Failed to import MPU6050Fusion from {MICRODUCK_SRC_DIR / 'mpu_fusion.py'}: {_MPU_FUSION_IMPORT_ERR}"
            )
        axis_map_tuple = _axis_map_to_tuple(args.imu_map)
        print(
            f"[*] Initializing MPU6050Fusion on I2C bus {args.i2c_bus} "
            f"(addr=0x{args.imu_addr:02x}, map={args.imu_map} -> {axis_map_tuple}, "
            f"hz={args.imu_hz:.0f}, dlpf={args.imu_dlpf})..."
        )
        imu = MPU6050Fusion(
            bus_id=args.i2c_bus,
            address=args.imu_addr,
            target_hz=args.imu_hz,
            dlpf_mode=args.imu_dlpf,
            stale_s=args.imu_stale_s,
            kp=args.imu_kp,
            ki=args.imu_ki,
            axis_map=axis_map_tuple,
            quat_order="wxyz",
        )
        if args.imu_cal is not None and args.imu_cal.is_file():
            if imu.load_calibration(args.imu_cal):
                print(f"[*] Loaded MPU6050 6-pos calibration: {args.imu_cal}")

    bus: STS3215Bus | None = None
    online: list[int] = []
    torque_enabled = False
    stop_event = threading.Event()
    state_lock = threading.Lock()
    key_reader = TerminalKeyReader() if not args.web else None
    shutdown_done = False

    def shutdown_hardware() -> None:
        nonlocal torque_enabled, shutdown_done
        stop_event.set()
        if shutdown_done:
            return
        shutdown_done = True
        if key_reader is not None:
            key_reader.restore()
        if bus is not None:
            if torque_enabled:
                try:
                    bus.set_torque_all(policy_sids, False)
                except Exception:
                    pass
                torque_enabled = False
                print("\n[*] All motor torques released. Exiting safely.")
            bus.close()
        if imu is not None:
            imu.stop()
        if udp_sock is not None:
            udp_sock.close()

    def _sig_handler(_signum, _frame) -> None:
        print("\n[!] Signal/Ctrl+C detected: Turning OFF torque for all motors safely...")
        stop_event.set()
        if not args.web:
            shutdown_hardware()
            sys.exit(0)
        raise KeyboardInterrupt

    atexit.register(shutdown_hardware)
    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _sig_handler)

    def servo_compliance(sid: int) -> tuple[int | None, int | None, int | None]:
        if sid in (14, 24):
            return args.ankle_p, args.ankle_d, args.ankle_torque
        if sid in (10, 11, 12, 13, 20, 21, 22, 23):
            return args.leg_p, args.leg_d, args.leg_torque
        return None, None, None

    if not args.dry_run:
        print(f"[*] Connecting to physical duck on {args.port} @ {args.baud} baud...")
        bus = STS3215Bus(args.port, args.baud)
        online = [sid for sid in policy_sids if bus.ping(sid)]
        missing = [sid for sid in policy_sids if sid not in online]
        print(f"[*] Online servos ({len(online)}/14): {online}")
        if missing:
            if not args.allow_missing_servos:
                print(f"[!] ERROR: Missing servos: {missing}. Aborting (pass --allow-missing-servos for STAND-only).")
                bus.close()
                bus = None
                sys.exit(1)
            print(f"[!] WARNING: Missing servos: {missing}. WALK mode disabled.")
            if args.walk_on_start:
                print("[!] Ignoring --walk-on-start because fewer than 14 servos are online.")
                args.walk_on_start = False

        volts = [v for sid in online if (v := bus.read_voltage(sid)) is not None]
        if volts:
            avg_v = sum(volts) / len(volts)
            print(f"[*] Servo Bus Voltage: {avg_v:.2f}V")
            if avg_v < 6.4:
                print("[!] WARNING: Bus voltage is low (< 6.4V).")

        start_ticks = {}
        for sid in policy_sids:
            pos = bus.read_position(sid)
            start_ticks[sid] = pos if (pos is not None and 0 <= pos <= 4095) else neutral[sid]

        hw_stand_ref = default_pos if calib_is_default else np.zeros_like(default_pos)
        stand_ticks = rad_to_ticks(default_pos - hw_stand_ref, policy_sids, neutral, limits)
        for sid in online:
            p_c, d_c, t_lim = servo_compliance(sid)
            bus.configure_position_mode(sid, p_coeff=p_c, d_coeff=d_c, torque_limit=t_lim, acc=args.servo_acc, write_eeprom=True)
            time.sleep(0.002)
        bus.set_torque_all(online, True)
        torque_enabled = True

        ramp_steps = max(1, int(args.ramp_time / policy_dt))
        print(f"[*] Ramping physical duck to standing pose ({args.ramp_time:.1f}s)...")
        for s in range(1, ramp_steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * s / ramp_steps))
            interp = {
                sid: int(round(start_ticks[sid] + a * (stand_ticks[sid] - start_ticks[sid])))
                for sid in policy_sids
            }
            bus.sync_write_positions(interp)
            time.sleep(policy_dt)
        print("[*] Physical duck synced to starting pose!")
    else:
        print("[*] DRY-RUN mode: physical servos will NOT be powered.")

    if imu is not None:
        print("[*] Keep duck upright and still to calibrate MPU6050Fusion gyro bias...")
        if imu.calibrate_startup(samples=250):
            print("[*] MPU6050Fusion startup calibration OK.")
        else:
            print("[!] WARNING: Motion detected or I2C read missed during startup calibration; proceeding.")
        imu.start()
        time.sleep(0.05)
        s0 = imu.read()
        print(
            f"[*] MPU6050Fusion running: healthy={s0.healthy} rate={imu.rate_hz:.1f}Hz "
            f"proj_grav=({s0.projected_gravity[0]:+.3f}, {s0.projected_gravity[1]:+.3f}, {s0.projected_gravity[2]:+.3f})"
        )
        if s0.projected_gravity[2] > -0.7:
            print(
                "[!] WARNING: projected_gravity Z is not close to -1.0! "
                "Check MPU6050 mounting or pass --imu-map (e.g. --imu-map='+y,-x,+z')."
            )

    saved_walk_cmd = np.array([args.vx, args.vy, args.wz], dtype=np.float32)
    mode = "walk" if args.walk_on_start else "stand"
    cmd_vel = saved_walk_cmd.copy() if mode == "walk" else np.zeros(3, dtype=np.float32)
    head_cmd = np.zeros(4, dtype=np.float32)
    body_cmd = np.zeros(6, dtype=np.float32)
    prev_action = np.zeros(len(joint_names), dtype=np.float32)
    prev_ctrl = default_pos.copy()
    prev_hw_rad = default_pos.copy()
    phys_sim_rad = default_pos.copy()
    prev_phys_rad = default_pos.copy()
    joint_vel_est = np.zeros(len(joint_names), dtype=np.float32)
    hw_fb_trim = np.zeros(len(joint_names), dtype=np.float32)
    raw_policy_roll = default_pos[[1, 6]].copy()
    roll_ema = default_pos[[1, 6]].copy()
    gait_phase = 0.0
    volt_idx = 0
    cur_v: float | None = None
    min_v: float | None = None
    last_phys_ticks = dict(neutral)
    r_mae_deg: float | None = None
    l_mae_deg: float | None = None

    blend_steps = max(1, int(0.5 / policy_dt))
    blend_left = 0
    blend_start_rad = default_pos.copy()
    last_servo_err_log = 0.0
    pending_torque: bool | None = None
    last_ws_hb: float | None = None
    telemetry_snap: dict[str, object] = {
        "mode": mode,
        "torque": torque_enabled,
        "cmd_vel": [float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2])],
        "voltage": None,
        "grav": [0.0, 0.0, -1.0],
    }

    print("=" * 78)
    print(f"Macroduck Pi4 Closed-Loop Controller | Port={args.port} | Gait={args.gait}")
    print(f"ONNX: {args.onnx}")
    if args.web:
        print(f"Web Joystick: http://{args.web_host}:{args.web_port} (deadman={args.deadman_s:.2f}s)")
    else:
        print("SSH Terminal Controls:")
        print("  Up/I/W : -vy forward    Down/K/S : +vy back  Left/J/A : -vx    Right/L/D : +vx")
        print("  U/Q    : +wz turn left  O/E      : -wz turn right")
        print("  X      : Stop cmd_vel   Z/R      : Reset policy state")
        print("  7      : Toggle STAND (torque ON) <-> WALK (starts in STAND)")
        print("  8      : Toggle TORQUE ON / OFF")
        print("  Space  : EMERGENCY TORQUE OFF")
    print("=" * 78)

    def start_blend() -> None:
        nonlocal blend_left, blend_start_rad
        blend_start_rad = prev_hw_rad.copy()
        blend_left = blend_steps

    def set_all_torque(enable: bool) -> None:
        nonlocal torque_enabled
        if bus is None:
            return
        if enable and not torque_enabled:
            # RAM-only registers on torque re-enable (avoids EEPROM wear)
            for sid in online:
                p_c, d_c, t_lim = servo_compliance(sid)
                bus.configure_position_mode(sid, p_coeff=p_c, d_coeff=d_c, torque_limit=t_lim, acc=args.servo_acc, write_eeprom=False)
                time.sleep(0.002)
            bus.set_torque_all(online, True)
            torque_enabled = True
            prev_hw_rad[:] = phys_sim_rad
            start_blend()
        elif not enable and torque_enabled:
            try:
                bus.set_torque_all(policy_sids, False)
            except Exception:
                pass
            torque_enabled = False

    def apply_command(token: str, *, from_web: bool = False) -> bool:
        nonlocal mode, saved_walk_cmd, prev_action, prev_ctrl, gait_phase, hw_fb_trim, pending_torque
        def _req_torque(enable: bool) -> None:
            nonlocal pending_torque
            if from_web:
                pending_torque = enable
            else:
                set_all_torque(enable)

        if token in (" ", "estop"):
            _req_torque(False)
            mode = "stand"
            cmd_vel[:] = 0.0
            print("\n[!] EMERGENCY TORQUE OFF!")
            return True
        if token == "stand":
            mode = "stand"
            cmd_vel[:] = 0.0
            _req_torque(True)
            start_blend()
            print("\n[MODE] STAND (0.5s blend, torque ON)")
            return True
        if token == "walk":
            if bus is not None and len(online) < len(policy_sids):
                print(f"\n[!] Refusing WALK: only {len(online)}/{len(policy_sids)} servos online.")
                return True
            _req_torque(True)
            mode = "walk"
            if not from_web:
                cmd_vel[:] = saved_walk_cmd
            start_blend()
            print(f"\n[MODE] WALK (0.5s blend, cmd=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f}))")
            return True
        if token == "8":
            if torque_enabled:
                if mode == "walk" and np.any(np.abs(cmd_vel) > 1e-4):
                    saved_walk_cmd = cmd_vel.copy()
                _req_torque(False)
                cmd_vel[:] = 0.0
                print("\n[TORQUE] OFF")
            else:
                mode = "stand"
                cmd_vel[:] = 0.0
                _req_torque(True)
                print("\n[TORQUE] ON -> STAND (0.5s blend)")
            return True
        if token == "7":
            if mode == "walk":
                if np.any(np.abs(cmd_vel) > 1e-4):
                    saved_walk_cmd = cmd_vel.copy()
                mode = "stand"
                cmd_vel[:] = 0.0
                _req_torque(True)
                start_blend()
                print("\n[MODE] STAND (0.5s blend, torque ON)")
            else:
                if bus is not None and len(online) < len(policy_sids):
                    print(f"\n[!] Refusing WALK: only {len(online)}/{len(policy_sids)} servos online.")
                    return True
                _req_torque(True)
                mode = "walk"
                cmd_vel[:] = saved_walk_cmd
                start_blend()
                print(f"\n[MODE] WALK (0.5s blend, cmd=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f}))")
            return True
        if token in ("up", "i", "w"):
            cmd_vel[1] = float(np.clip(cmd_vel[1] - 0.05, -0.40, 0.40))
        elif token in ("down", "k", "s"):
            cmd_vel[1] = float(np.clip(cmd_vel[1] + 0.05, -0.40, 0.40))
        elif token in ("left", "j", "a"):
            cmd_vel[0] = float(np.clip(cmd_vel[0] - 0.05, -0.25, 0.25))
        elif token in ("right", "l", "d"):
            cmd_vel[0] = float(np.clip(cmd_vel[0] + 0.05, -0.25, 0.25))
        elif token in ("u", "q"):
            cmd_vel[2] = float(np.clip(cmd_vel[2] + 0.20, -1.0, 1.0))
        elif token in ("o", "e"):
            cmd_vel[2] = float(np.clip(cmd_vel[2] - 0.20, -1.0, 1.0))
        elif token == "x":
            cmd_vel[:] = 0.0
        elif token in ("z", "r"):
            prev_action[:] = 0.0
            prev_ctrl[:] = default_pos
            hw_fb_trim[:] = 0.0
            gait_phase = 0.0
            print(">> Policy state reset")
            return True
        else:
            return False
        print(f">> Cmd: vx={cmd_vel[0]:+.2f} vy={cmd_vel[1]:+.2f} wz={cmd_vel[2]:+.2f}")
        return True

    def run_control_loop() -> None:
        nonlocal mode, prev_action, prev_ctrl, prev_hw_rad, phys_sim_rad, prev_phys_rad
        nonlocal joint_vel_est, hw_fb_trim, raw_policy_roll, roll_ema, gait_phase
        nonlocal volt_idx, cur_v, min_v, r_mae_deg, l_mae_deg, blend_left, blend_start_rad
        nonlocal last_servo_err_log, pending_torque

        step_count = 0
        unhealthy_imu_ticks = 0
        servo_drop_ticks = 0
        t_start = time.perf_counter()
        next_tick = t_start

        while not stop_event.is_set():
            t0 = time.perf_counter()
            if args.duration > 0.0 and (t0 - t_start) >= args.duration:
                stop_event.set()
                break

            if key_reader is not None:
                term_key = key_reader.read_key()
                if term_key is not None:
                    with state_lock:
                        apply_command(term_key, from_web=False)

            # Drain any pending torque request issued from the web thread (keeps all UART I/O on this thread)
            with state_lock:
                req_tq = pending_torque
                pending_torque = None
            if req_tq is not None:
                set_all_torque(req_tq)

            # WebSocket deadman safety: zero cmd_vel if heartbeat stops in walk mode
            if args.web:
                with state_lock:
                    if mode == "walk" and last_ws_hb is not None and (t0 - last_ws_hb) > args.deadman_s:
                        if np.any(np.abs(cmd_vel) > 1e-4):
                            cmd_vel[:] = 0.0
                            print(f"\n[!] Web deadman (> {args.deadman_s:.2f}s) -> cmd_vel zeroed.")
                    cur_mode = mode
                    cur_cmd_vel = cmd_vel.copy()
            else:
                cur_mode = mode
                cur_cmd_vel = cmd_vel.copy()

            # 1. Read real-time MPU6050Fusion IMU (non-blocking snapshot)
            imu_healthy = True
            if imu is not None:
                s = imu.read()
                base_ang_vel = np.array(s.gyro, dtype=np.float32)
                projected_gravity = np.array(s.projected_gravity, dtype=np.float32)
                quat_wxyz = np.array(s.quat, dtype=np.float32)
                imu_healthy = bool(s.healthy)
                if not imu_healthy:
                    unhealthy_imu_ticks += 1
                    if unhealthy_imu_ticks == 1 or unhealthy_imu_ticks % 25 == 0:
                        print(f"\n[!] IMU unhealthy/stale (count={unhealthy_imu_ticks}, err={imu.last_error})")
                    if cur_mode == "walk" and unhealthy_imu_ticks >= 12:
                        with state_lock:
                            mode = "stand"
                            cmd_vel[:] = 0.0
                        cur_mode = "stand"
                        cur_cmd_vel[:] = 0.0
                        start_blend()
                        print("\n[!] IMU stale > 0.24s -> fallback to STAND (0.5s blend) for safety.")
                else:
                    unhealthy_imu_ticks = 0
            else:
                base_ang_vel = np.zeros(3, dtype=np.float32)
                projected_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

            # 2. Read real-time joint positions & hardware present_speed in one sync_read packet
            if bus is not None:
                positions, speeds = bus.sync_read_pos_vel(policy_sids)
                if bus.last_errors and (t0 - last_servo_err_log) >= 1.0:
                    last_servo_err_log = t0
                    err_str = ", ".join(f"{sid}:0x{code:02x}" for sid, code in sorted(bus.last_errors.items()))
                    print(f"\n[!] Servo status/error flags: {err_str}")
                if len(positions) < len(online):
                    servo_drop_ticks += 1
                    if servo_drop_ticks == 1 or servo_drop_ticks % 25 == 0:
                        print(
                            f"\n[!] Servo bus partial reply: {len(positions)}/{len(online)} "
                            f"(consecutive={servo_drop_ticks})"
                        )
                    if servo_drop_ticks >= 5 and cur_mode == "walk":
                        with state_lock:
                            mode = "stand"
                            cmd_vel[:] = 0.0
                        cur_mode = "stand"
                        cur_cmd_vel[:] = 0.0
                        start_blend()
                        print("\n[!] Servo bus drop >= 5 ticks -> fallback to STAND (0.5s blend) for safety.")
                    if servo_drop_ticks >= 25 and torque_enabled:
                        set_all_torque(False)
                        print("\n[!] Servo bus drop >= 25 ticks -> EMERGENCY TORQUE OFF!")
                else:
                    servo_drop_ticks = 0
                q_rel = ticks_to_rad(positions, policy_sids, neutral, last_phys_ticks)
                phys_sim_rad = q_rel + (default_pos if calib_is_default else 0.0)
                if not args.no_lock_neck:
                    phys_sim_rad[10] = sim_neck_rad + q_rel[10]
                joint_vel_est = np.array(
                    [speeds.get(sid, 0) * RAD_PER_TICK * SERVO_SIGNS[sid] * args.speed_scale for sid in policy_sids],
                    dtype=np.float32,
                )
            else:
                phys_sim_rad = prev_hw_rad.copy()
                raw_jvel = (phys_sim_rad - prev_phys_rad) / policy_dt
                joint_vel_est = (1.0 - args.jvel_alpha) * joint_vel_est + args.jvel_alpha * raw_jvel
            prev_phys_rad[:] = phys_sim_rad

            # 3. Compute policy / gait target
            if bus is not None and not torque_enabled:
                prev_hw_rad[:] = phys_sim_rad
                prev_ctrl[:] = phys_sim_rad
                prev_action[:] = 0.0
            elif cur_mode == "stand":
                prev_action[:] = 0.0
                gait_phase = 0.0
                prev_ctrl[:] = default_pos
                hw_fb_trim[:] = 0.0
                raw_hw = default_pos.copy()
            elif args.gait == "sine":
                speed_mag = float(np.clip(math.hypot(float(cur_cmd_vel[0]), float(cur_cmd_vel[1])) / 0.20, 0.0, 1.3))
                turn_mag = float(np.clip(abs(float(cur_cmd_vel[2])) / 0.50, 0.0, 1.0))
                active = max(speed_mag, turn_mag)
                if active < 0.05:
                    gait_phase = 0.0
                    raw_hw = default_pos.copy()
                else:
                    gait_phase = (gait_phase + 2.0 * math.pi * args.gait_freq * policy_dt) % (2.0 * math.pi)
                    s = math.sin(gait_phase)
                    c = math.cos(gait_phase)
                    l_lift = max(0.0, math.sin(gait_phase - 0.15))
                    r_lift = max(0.0, -math.sin(gait_phase - 0.15))
                    vy_scale = float(np.clip(-float(cur_cmd_vel[1]) / 0.20, -1.2, 1.2))
                    wz_scale = float(np.clip(float(cur_cmd_vel[2]) / 0.50, -1.0, 1.0))

                    raw_hw = default_pos.copy()
                    raw_hw[1] += args.gait_roll * active * s
                    raw_hw[6] += args.gait_roll * active * s
                    raw_hw[8] += args.gait_knee * active * l_lift
                    raw_hw[3] -= args.gait_knee * active * r_lift
                    raw_hw[2] += args.gait_stride * vy_scale * c
                    raw_hw[7] += args.gait_stride * vy_scale * c
                    raw_hw[0] += 0.08 * wz_scale * (r_lift - l_lift)
                    raw_hw[5] -= 0.08 * wz_scale * (l_lift - r_lift)
                    if not args.no_lock_neck:
                        raw_hw[10:14] = default_pos[10:14]
                    hp_off = math.radians(args.hip_pitch_offset_deg)
                    raw_hw[2] += hp_off
                    raw_hw[7] -= hp_off
                    ank_off = math.radians(args.ankle_pitch_offset_deg)
                    raw_hw[4] = default_pos[4] + (raw_hw[2] - default_pos[2]) - (raw_hw[3] - default_pos[3]) + ank_off
                    raw_hw[9] = default_pos[9] + (raw_hw[7] - default_pos[7]) - (raw_hw[8] - default_pos[8]) - ank_off
                prev_ctrl[:] = raw_hw
            else:
                joint_pos_rel = (phys_sim_rad - default_pos).astype(np.float32)
                obs = np.concatenate(
                    [
                        base_ang_vel,
                        projected_gravity,
                        joint_pos_rel,
                        joint_vel_est.astype(np.float32),
                        prev_action,
                        cur_cmd_vel,
                        head_cmd,
                        body_cmd,
                    ],
                    axis=0,
                )
                if not np.all(np.isfinite(obs)):
                    print("\n[!] Non-finite obs detected; holding previous control target.")
                    raw_hw = prev_ctrl.copy()
                else:
                    raw_action = sess.run([out_name], {in_name: obs[None, :]})[0][0]
                    if not np.all(np.isfinite(raw_action)):
                        print("\n[!] Non-finite action from ONNX; holding previous control target.")
                        raw_hw = prev_ctrl.copy()
                    else:
                        prev_action = raw_action.astype(np.float32)
                        ctrl = default_pos + action_scale * prev_action
                        raw_policy_roll = ctrl[[1, 6]].copy()
                        if not args.no_lock_neck:
                            ctrl[10:14] = default_pos[10:14]
                        if args.roll_scale != 1.0 or args.max_roll_rad < 1.0:
                            ctrl[[1, 6]] = default_pos[[1, 6]] + np.clip(
                                (ctrl[[1, 6]] - default_pos[[1, 6]]) * args.roll_scale,
                                -args.max_roll_rad,
                                args.max_roll_rad,
                            )
                        if args.sim_max_vel > 0:
                            max_d = args.sim_max_vel * policy_dt
                            ctrl = prev_ctrl + np.clip(ctrl - prev_ctrl, -max_d, max_d)
                        prev_ctrl[:] = ctrl

                        raw_hw = ctrl.copy()
                        if not args.hw_shaping:
                            if not args.no_lock_neck:
                                raw_hw[10:14] = default_pos[10:14]
                        else:
                            r_leg_idx = [2, 3]
                            l_leg_idx = [7, 8]
                            r_swing_raw = max(0.0, -(float(raw_hw[3]) - float(default_pos[3])))
                            l_swing_raw = max(0.0, +(float(raw_hw[8]) - float(default_pos[8])))
                            if r_swing_raw >= l_swing_raw:
                                r_phase = min(1.0, max(0.0, (r_swing_raw - l_swing_raw) / 0.12))
                                l_phase = 0.0
                            else:
                                r_phase = 0.0
                                l_phase = min(1.0, max(0.0, (l_swing_raw - r_swing_raw) / 0.16))

                            roll_ema = 0.95 * roll_ema + 0.05 * raw_policy_roll
                            roll_shift = (l_phase - r_phase) * args.hw_roll_shift
                            r_roll_delta = (raw_policy_roll[0] - roll_ema[0]) * args.hw_roll_gain * args.hw_right_gain + roll_shift
                            l_roll_delta = (raw_policy_roll[1] - roll_ema[1]) * args.hw_roll_gain + roll_shift
                            raw_hw[1] = default_pos[1] + float(np.clip(r_roll_delta, -args.hw_max_roll_rad, args.hw_max_roll_rad))
                            raw_hw[6] = default_pos[6] + float(np.clip(l_roll_delta, -args.hw_max_roll_rad, args.hw_max_roll_rad))

                            raw_hw[r_leg_idx] = default_pos[r_leg_idx] + (raw_hw[r_leg_idx] - default_pos[r_leg_idx]) * (
                                args.hw_leg_gain * args.hw_right_gain
                            )
                            raw_hw[l_leg_idx] = default_pos[l_leg_idx] + (raw_hw[l_leg_idx] - default_pos[l_leg_idx]) * args.hw_leg_gain

                            if args.hw_swing_lift > 0.0:
                                r_lift = args.hw_swing_lift * r_phase
                                l_lift = args.hw_swing_lift * l_phase
                                raw_hw[2] += 0.35 * r_lift
                                raw_hw[7] -= 0.35 * l_lift
                                raw_hw[3] -= r_lift
                                raw_hw[8] += l_lift
                            if not args.no_lock_neck:
                                raw_hw[10:14] = default_pos[10:14]
                            hp_off = math.radians(args.hip_pitch_offset_deg)
                            raw_hw[2] += hp_off
                            raw_hw[7] -= hp_off

                            raw_hw[[0, 1, 2, 3, 5, 6, 7, 8]] += hw_fb_trim[[0, 1, 2, 3, 5, 6, 7, 8]]

                            ank_off = math.radians(args.ankle_pitch_offset_deg)
                            raw_hw[4] = default_pos[4] + (raw_hw[2] - default_pos[2]) - (raw_hw[3] - default_pos[3]) + ank_off
                            raw_hw[9] = default_pos[9] + (raw_hw[7] - default_pos[7]) - (raw_hw[8] - default_pos[8]) - ank_off

            # 4. Smooth & write to physical servos (unfiltered by default to match microduck_rl)
            if bus is not None and torque_enabled:
                if blend_left > 0:
                    a = 1.0 - (blend_left / blend_steps)
                    a = 0.5 * (1.0 - math.cos(math.pi * a))
                    raw_hw = blend_start_rad + a * (raw_hw - blend_start_rad)
                    blend_left -= 1
                desired_rad = prev_hw_rad + args.hw_alpha * (raw_hw - prev_hw_rad)
                if args.max_step_rad > 0.0:
                    delta = np.clip(desired_rad - prev_hw_rad, -args.max_step_rad, args.max_step_rad)
                    safe_rad = prev_hw_rad + delta
                else:
                    safe_rad = desired_rad
                prev_hw_rad = safe_rad.astype(np.float32)
                targets = rad_to_ticks(safe_rad - (default_pos if calib_is_default else 0.0), policy_sids, neutral, limits)
                bus.sync_write_positions(targets)

                if cur_mode == "walk" and args.hw_fb_gain > 0.0:
                    track_err = prev_hw_rad - phys_sim_rad
                    hw_fb_trim = np.clip(
                        0.85 * hw_fb_trim + 0.15 * args.hw_fb_gain * track_err, -0.08, 0.08
                    ).astype(np.float32)
                r_mae_deg = float(np.degrees(np.mean(np.abs(prev_hw_rad[0:5] - phys_sim_rad[0:5]))))
                l_mae_deg = float(np.degrees(np.mean(np.abs(prev_hw_rad[5:10] - phys_sim_rad[5:10]))))

                if step_count % 15 == 0:
                    sid = policy_sids[volt_idx % len(policy_sids)]
                    volt_idx += 1
                    v = bus.read_voltage(sid)
                    if v is not None:
                        cur_v = v
                        min_v = v if min_v is None else min(min_v, v)
                        if v < 6.2:
                            print(f"\n[!] VOLTAGE DIP: {v:.1f}V on servo {sid} (min={min_v:.1f}V)")
            elif bus is None:
                # Dry-run without servos: advance prev_hw_rad so sim_viewer shows commanded motion
                desired_rad = prev_hw_rad + args.hw_alpha * (raw_hw - prev_hw_rad)
                if args.max_step_rad > 0.0:
                    prev_hw_rad = (prev_hw_rad + np.clip(desired_rad - prev_hw_rad, -args.max_step_rad, args.max_step_rad)).astype(
                        np.float32
                    )
                else:
                    prev_hw_rad = desired_rad.astype(np.float32)
                phys_sim_rad = prev_hw_rad.copy()

            # 5. Stream real-time state to Windows MuJoCo Digital Twin Viewer
            if udp_sock is not None and viewer_addr is not None:
                mode_byte = 1 if cur_mode == "walk" else 0
                pkt = UDP_STRUCT.pack(
                    UDP_MAGIC,
                    1,
                    mode_byte,
                    1 if torque_enabled else 0,
                    time.perf_counter() - t_start,
                    float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]),
                    float(base_ang_vel[0]), float(base_ang_vel[1]), float(base_ang_vel[2]),
                    float(projected_gravity[0]), float(projected_gravity[1]), float(projected_gravity[2]),
                    *[float(x) for x in phys_sim_rad],
                    float(cur_cmd_vel[0]), float(cur_cmd_vel[1]), float(cur_cmd_vel[2]),
                    float(cur_v if cur_v is not None else 0.0),
                )
                try:
                    udp_sock.sendto(pkt, viewer_addr)
                except OSError:
                    pass

            if args.web and step_count % 5 == 0:
                with state_lock:
                    telemetry_snap["mode"] = cur_mode
                    telemetry_snap["torque"] = bool(torque_enabled)
                    telemetry_snap["cmd_vel"] = [float(cur_cmd_vel[0]), float(cur_cmd_vel[1]), float(cur_cmd_vel[2])]
                    telemetry_snap["voltage"] = cur_v
                    telemetry_snap["grav"] = [
                        float(projected_gravity[0]),
                        float(projected_gravity[1]),
                        float(projected_gravity[2]),
                    ]

            step_count += 1
            if step_count % 50 == 0:
                v_str = f" | V={cur_v:.1f}V(min={min_v:.1f}V)" if cur_v is not None else ""
                leg_str = f" R_err={r_mae_deg:.1f} L_err={l_mae_deg:.1f}" if r_mae_deg is not None else ""
                print(
                    f"[t={step_count*policy_dt:5.1f}s] {cur_mode.upper()} cmd=({cur_cmd_vel[0]:+.2f},{cur_cmd_vel[1]:+.2f},{cur_cmd_vel[2]:+.2f}) "
                    f"| grav=({projected_gravity[0]:+.2f},{projected_gravity[1]:+.2f},{projected_gravity[2]:+.2f}) "
                    f"| gyro=({base_ang_vel[0]:+.2f},{base_ang_vel[1]:+.2f},{base_ang_vel[2]:+.2f}){v_str}{leg_str}"
                )

            next_tick += policy_dt
            rem = next_tick - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            elif rem < -2.0 * policy_dt:
                next_tick = time.perf_counter()

    if args.web:
        try:
            import asyncio
            from fastapi import FastAPI, WebSocket, WebSocketDisconnect
            from fastapi.responses import HTMLResponse
            import uvicorn
        except ImportError as exc:
            shutdown_hardware()
            raise RuntimeError(
                "FastAPI web joystick requires 'fastapi' and 'uvicorn'. "
                "Install with: pip install fastapi uvicorn[standard]"
            ) from exc

        app = FastAPI()

        @app.get("/")
        async def index() -> HTMLResponse:
            return HTMLResponse(JOYSTICK_HTML)

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            nonlocal last_ws_hb
            await ws.accept()
            with state_lock:
                last_ws_hb = time.perf_counter()

            async def send_telemetry() -> None:
                while True:
                    await asyncio.sleep(0.1)
                    with state_lock:
                        snap = dict(telemetry_snap)
                    await ws.send_json(snap)

            tx_task = asyncio.create_task(send_telemetry())
            try:
                while True:
                    msg = await ws.receive_json()
                    now = time.perf_counter()
                    mtype = msg.get("type")
                    with state_lock:
                        last_ws_hb = now
                        if mtype == "cmd":
                            vx_n = max(-1.0, min(1.0, float(msg.get("vx", 0.0))))
                            vy_n = max(-1.0, min(1.0, float(msg.get("vy", 0.0))))
                            wz_n = max(-1.0, min(1.0, float(msg.get("wz", 0.0))))
                            if mode == "walk":
                                cmd_vel[0] = vx_n * WEB_MAX_VX
                                cmd_vel[1] = vy_n * WEB_MAX_VY
                                cmd_vel[2] = wz_n * WEB_MAX_WZ
                        elif mtype == "mode":
                            val = str(msg.get("value", "")).lower()
                            if val in ("stand", "walk", "estop"):
                                apply_command(val, from_web=True)
            except (WebSocketDisconnect, Exception):
                pass
            finally:
                tx_task.cancel()
                with state_lock:
                    if mode == "walk":
                        cmd_vel[:] = 0.0
                    last_ws_hb = None

        ctrl_thread = threading.Thread(target=run_control_loop, name="macroduck-ctrl", daemon=True)
        ctrl_thread.start()
        try:
            uvicorn.run(app, host=args.web_host, port=args.web_port, log_level="warning")
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            ctrl_thread.join(timeout=1.0)
            shutdown_hardware()
    else:
        try:
            run_control_loop()
        except KeyboardInterrupt:
            pass
        finally:
            shutdown_hardware()


if __name__ == "__main__":
    main()

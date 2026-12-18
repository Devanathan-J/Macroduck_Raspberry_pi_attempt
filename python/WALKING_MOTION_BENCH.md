# XGO Duck walking-motion bench test

Run these commands from the repository's `python/` directory, using the runtime's Python environment. Support the robot so its legs can move freely for the first pass. Keep the torque-off control within reach.

## 1. Standing reference and directions

In MuJoCo, set the joints to the pose that corresponds to the robot's physical standing pose. Export those 14 joint positions as STS ticks using the same conversion as the gait log. Start with this editable file:

```sh
python gait_replay.py --reference-template > gait_reference.json
```

Fill in each joint's MuJoCo `standing_tick`. Inspect the real servo IDs, zero ticks, directions and standing angles in `motor_calib.json`. With the robot supported, compare a small positive physical joint move against a small positive change in the exported MuJoCo ticks for the same joint. Set the replay `sign` to `1` if the motions agree and `-1` if they are opposite. Record the physical standing angles from the web UI's joints table and compare them with `standing_rad` in the calibration file, converting radians to degrees. When the reference is ready:

```sh
export DUCK_GAIT_REFERENCE="$PWD/gait_reference.json"
```

The bundled clip is lateral (`vy=-0.15`). For forward walking, export a five-second clip with `vx` forward and `vy=0`. The exported Markdown needs the same `t_s`, `pos_ticks_<joint>` and optional `torque_<joint>` columns. Set `DUCK_GAIT_LOG=/absolute/path/to/servo_gait_log.md` to load it.

## 2. Joint limits

```sh
python gait_replay.py
```

Save the terminal output. It gives the mapped minimum and maximum, configured limits and number of out-of-range poses by joint. With the bundled calibration, the full-scale clip exceeds the yaw limits on IDs 10 and 20 and the neck-pitch limit on ID 30. Verify the mapping and physical clearance before changing a limit. If the trajectory still exceeds measured clearance, regenerate it within those limits.

For a supported first pass using the bundled clip and reference:

```sh
export DUCK_GAIT_SCALE=0.35 DUCK_GAIT_RATE=0.5
python gait_replay.py
```

Confirm every row shows `0 outside`. A rate of 0.5 plays the five seconds of simulation over ten wall-clock seconds. A scale of 0.35 applies 35% of the joint displacement from standing.

## 3. Button, timing, and stop behavior

If the browser patch has not been applied, run this once from `python/` with write access to the repository's `assets/` directory:

```sh
patch --binary -d .. -p1 -i "$PWD/walking_motion_ui.patch"
```

With any existing runtime stopped, start a software-only check with `DUCK_DATA_DIR=/tmp/duck-walking-check python main.py --dry-run --host 127.0.0.1`. Open the web UI on port 9527. Click **Walking motion**, try **Esc** to return to Default pose, then start again and try **Space** to release torque. Stop the dry-run runtime before starting `python main.py` on the Pi for hardware feedback. Keep the scale, rate, and reference environment variables the same as in the preflight. Repeat the stop checks on the supported robot before allowing ground contact.

For a five-second run, set `DUCK_GAIT_RATE=1`, rerun the preflight, then restart the runtime. Setup and return each add about 0.4 seconds outside the replay countdown. Use `DUCK_GAIT_SCALE=1` after verifying the full-scale trajectory passes the limit check.

## 4. Hardware CSV

Let a supported run finish, then find the newest file:

```sh
ls -t ../data/walking_motion_*.csv | head -1
```

If you set `DUCK_DATA_DIR`, look there. Attach the CSV, preflight output, reference JSON, and exact simulation clip when comparing runs. Check these columns first:

| Question | CSV columns |
| --- | --- |
| Do the test and simulator line up in time? | `phase`, `frame`, `sim_t_s`, `elapsed_s`, `exec_dt_ms` |
| Did software clamp the goal? | `requested_deg`, `uart_goal_deg`, `uart_goal_tick` |
| How closely did the servo follow its active goal? | `feedback_mono_s`, `feedback_command_seq`, `feedback_goal_deg`, `actual_deg`, `pos_error_deg` |
| Did voltage, load, or faults change? | `volt_v`, `load_pct`, `current_raw`, `temp_c`, `status_hex` |

Match `feedback_command_seq` to `command_seq` for the same servo when looking up its earlier goal. `tx_write_ms` measures the host UART write call. `current_raw` is the servo register value. Blank feedback fields indicate a missing hardware sample or command association. Dry-run rows are marked `dry_run=1`. Collect a reduced-speed run and a normal-rate run at the same scale before deciding whether to tune servo acceleration.

## Live Walk / get up policy

For a software-only check, run `python main.py --dry-run --align-onnx-standing`. The flag uses the calibrated physical standing pose as the ONNX reference for both joint feedback and joint goals. It uses the ONNX metadata for the model's training reference and action scale. The replay's tick offsets, amplitude and rate apply only to **Walking motion**.

After verifying the standing pose and joint directions, start the Pi with `python main.py --align-onnx-standing`. Support the robot for the first test. Click **Walk / get up** and give a small movement command. This build loads the walk model only.

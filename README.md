# PiPER Digital Twin v2 (Isaac Sim 6.2 — Cobot Magic Tracer2 Offline Workstation)

Clean, self-contained, REP-103 (`+X` forward, `+Y` left, `+Z` up, ground `Z=0`) Isaac Sim 6.2 digital twin workspace featuring the official AgileX Cobot Magic Tracer2 mobile chassis (parked with `fix_base=True`, stripped of redundant master/old arms), dual full-physics PiPER follower arms (`assets/piper.usdc`) mounted at exact 1:1 OEM coordinates `(+0.23875, ±0.300, +0.775)`, lift/tilt front camera stand, and a front work table with physics test props.

## Structure
- `assets/piper.usdc`: Verified full-physics PiPER arm asset (SHA256 `dc5a57e1348e0f43...`).
- `assets/workstation/cobot_magic_tracer2_body.usd`: Self-contained binary USD converted from official `mobile_aloha_sim@v2.0.0:aloha_tracer2_dabai_dark.urdf` (4 arms stripped, zero dependency on `assets/upstream_official/`).
- `config/rig_config.yaml`: Externalized chassis, camera lift/pitch, dual-arm 1:1 mounts, 3-camera DC1 intrinsics & nominal extrinsics (`calibrated: false`), front work table, lighting, and prop parameters.
- `scenes/`: Modular relative-path USD layers (`workstation_rig.usda`, `dual_piper_rig.usda`, `environment_props.usda`, `main_digital_twin.usda`).
- `scripts/convert_official_chassis.py`: Re-runnable headless URDF-to-USD converter producing `assets/workstation/cobot_magic_tracer2_body.usd`.
- `scripts/build_workstation_stage.py`: Deterministically rebuilds all 4 layered `.usda` files from `config/rig_config.yaml`.
- `scripts/verify_m1_stage.py`: Read-only headless Isaac Sim 6.2 verifier (path/reference audit, standalone chassis check, dual-arm 1:1 coords & Articulation check, 46-collider & clearance check, 60-step physics stability test).
- `gateway/`: Windows FastAPI supervisor and WebSocket/MJPEG gateway.
- `web/`: Static, build-free local console.

## M2 + M3 本机运行

双击 `Start-Web-Console.cmd`，默认浏览器会打开 `http://127.0.0.1:8080/`。首次使用需要本机 Python 3.11+（`py -3`）和下载网关依赖的网络连接。独立环境在 `runtime/console-env`。Isaac Sim 默认路径为 `D:\IsaacSim\6.2.0`，可通过 `ISAAC_SIM_DIR` 指定其他 6.2 安装目录。

选择 Headless 或 GUI，然后点“启动”。首次着色器编译期间页面会显示启动中与占位图。状态变为“就绪”后可选择录制并播放。关闭浏览器后网关继续运行，网页“停止”只停止仿真。在启动窗口按 Ctrl+C 可关闭网关及其子进程。Kit 缓存、日志在 `runtime/`，仿真标准输出在 `runtime/sim.log`。

网关 API 默认仅允许反馈。网页中勾选“允许离线回放”会在启动时传入 `accept_replay=true`。历史轨迹从同级 `piper_digital_twin_20261103/evidence` 只读打开，左右臂只监听本机 UDP 8301/8302。不要移动两个项目的相对位置。仅右臂回放时，网关将左臂目标设为零。双臂镜像按 J1–J6 的 `[-1,+1,+1,-1,+1,-1]` 符号变换，总夹爪开度保持一致。角度单位 rad，夹爪开度单位 m。回放速度在开始播放时生效。平滑回零自动停止回放。Depth 显示与 RGB 对齐的虚拟光轴距离，伪彩范围 0–3 m。

仿真可独立用 `D:\IsaacSim\6.2.0\python.bat scripts\sim_service.py --headless --accept-replay` 运行，也可用 `--gui`。独立进程和网关托管的仿真共用 8081、8301、8302 端口，每次启动一个。网页接口文档见本机 `/docs`。运行完整验收前先退出网关：

```powershell
.\runtime\console-env\Scripts\python.exe scripts\verify_m2_web_e2e.py
```

验收结果写入 `evidence/m2_web_e2e.json`。加 `--gui-smoke` 可额外验证从 Headless 重启到 GUI，以及仅监听反馈时的回放源过滤。清理检查以本次网关和子进程的 PID 与创建时间为准。

## Commands
```powershell
# (Optional) Re-convert stripped official Cobot Magic Tracer2 chassis to self-contained USD
D:\IsaacSim\6.2.0\python.bat scripts\convert_official_chassis.py

# Rebuild all layered USD scenes from config/rig_config.yaml
D:\IsaacSim\6.2.0\python.bat scripts\build_workstation_stage.py

# Run read-only headless M1.5 verification (60 PhysX steps = 0.50 s)
D:\IsaacSim\6.2.0\python.bat scripts\verify_m1_stage.py
```

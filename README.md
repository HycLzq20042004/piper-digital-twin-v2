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

## M5 叠衣服与成功数据集

双击 `Start-Web-Console.cmd`，在顶部选“叠衣服 Cloth”和衣物，再点 Headless 启动。总览与头部画面共用操作模式。“单臂拉线”从衣角按住拖到落点，“双臂同步折”依次点左起点、右起点、左终点、右终点。同一条手势使用同一相机。世界坐标以米显示。“快捷操控”提供对折、再折、方块入桶和中断。切换任务或衣物会重启仿真实例，照明预设可在运行中直接切换。

自动采集默认开启。在“重置衣物 / 道具”后执行第一次动作，接下来按仿真时钟每 50 ms 同步采集。成功并稳定 0.5 s 后，“成功数据集”显示首尾画面与 Episode。重新开始一次独立示范前请重置。数据保存在本机 `datasets/<任务>/`，RGB 为 uint8，深度为 uint16 毫米，零表示无返回值。TCP 位姿为世界系米和弧度，每帧 16 维关节数据依次为左臂 J1–J8、右臂 J1–J8。

Isaac Sim 6.2 使用原生 PhysX GPU Surface Deformable。闭爪时根据实测指端与网格顶点的重叠区域建立局部 PhysX 夹持约束，张爪时释放。折叠面积从求解后的网格投影并集估计，栅格间距 0.5 mm。关节和相机的采样频率按仿真时间计算，实际运行速度可在顶栏查看。刚体预设继续使用 CPU PhysX 和指面摩擦抓取。

全链路验收命令为 `.\runtime\console-env\Scripts\python.exe scripts\verify_m5_cloth_and_data_e2e.py`。运行前关闭网关。报告位于 `evidence/m5_cloth_and_data_e2e.json`，折叠前后的真实相机帧位于 `evidence/snapshots_m5/`。

## M4 网页示教

双击 `Start-Web-Console.cmd`，在总览区点击“一键启动仿真操作台（Headless）”。离线卡片使用最近一次验收保存的整机截图；仿真就绪后自动切换至四路 RTX 实时画面。需要交互式 Kit 窗口时选择 GUI。

在“快捷操控”点“作业预备姿”，再选择右臂、左臂或以右臂为主的镜像联动。点动步长与旋转步长成对显示。世界系使用 REP-103，末端系使用当前 TCP 的轴。展开“输入目标 TCP 位姿”可以输入世界绝对位姿；选末端系时，输入值相对于发令时的 TCP。位置以 m 输入，面板姿态以度输入，API 的 RPY 使用 rad。夹爪开度是两指间总距离。“快捷操控”默认展开精细末端与关节面板。勾选“启用键盘”，使用默认的“精细点动（按步长）”，W/S、A/D、Q/E 按所选坐标系和步长移动，J/L 旋转 Yaw，空格切换夹爪。选择“连续驾驶（长按 / 手柄）”可长按移动，松键停稳。

在“轨迹回放与系统”点击“开始录制”，切回机械臂页执行动作，再点“停止并保存”。新文件出现在下拉列表首部；选择“手操双臂原轨迹”可复现独立的左右臂输入。录制以仿真时间每 20 ms 采样实测关节，右臂沿用 v1 的 `packet`，同帧左臂保存在 `left_packet`。文件完成后原子发布到 `evidence/manual_recordings/`。

手动指令取得双臂控制权并停止回放。正常关节目标限速为 1.2 rad/s，总开度限速为 0.04 m/s。回零使用独立的 smoothstep 和临时 J5 阻尼。关节误差表使用本步施加的驱动目标；滑块旁的箭头显示最终目标。云台可独立调节。刚体抓取使用指面摩擦与 PhysX 接触。非相邻连杆自碰撞开启；固定连接的法兰与直接相邻关节共享相邻件排除规则。

退出网关后可在 v2 根目录运行 `.\runtime\console-env\Scripts\python.exe scripts\verify_m4_teleop_e2e.py`。脚本使用本机 Edge 或 Chrome 的独立临时配置打开网页。报告位于 `evidence/m4_teleop_e2e.json`，四路原始 JPEG 位于 `evidence/snapshots/`。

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

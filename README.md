# PiPER Digital Twin v2

在 Windows 本机运行的四臂叠衣仿真工作站。Isaac Sim 6.2 负责 PhysX 仿真和四路 RTX 相机，FastAPI 提供网页控制台。前方两只 PiPER 操作衣物，后方两只示教臂保持原位。网页可以观察、点动、录制和回放，也可以让双臂从平铺开始，完成揉团、展开、铺平、同步折叠和撤手复查。

**自动叠衣使用仿真网格反馈和几何运动规划。** 控制器直接读取袖口、肩线和下摆的三维位置，通过实测夹爪状态调节轨迹。相机用于观察、手动选点和数据采集。当前流程不依赖 VLA、训练权重或真机连接，成功率只反映这个仿真场景。

## 快速启动

已有完整本地资产时，双击 `Start-Web-Console.cmd`，等待[本机控制台](http://127.0.0.1:8080/)显示就绪，即可点击 **双臂揉团并整叠**。默认启动 Headless 短袖 T 恤场景，关闭回放接收和成功自动采集。首次编译着色器期间会显示占位图。

### 从 GitHub 首次安装

1. 准备支持 Isaac Sim 6.2 的 Windows 工作站、RTX 显卡和本机 Python 3.11 或更高版本（`py -3`）。默认仿真安装目录为 `D:\IsaacSim\6.2.0`。如果装在其他目录，请将环境变量 `ISAAC_SIM_DIR` 设为包含 `python.bat` 的目录。
2. 仓库已有前臂和底盘资产。后方两臂共用的 `piper_master.usdc` 需在本地生成。下载 [AgileX mobile_aloha_sim 对应版本](https://github.com/agilexrobotics/mobile_aloha_sim/tree/f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a)，将完整源码解压到 `assets/upstream_official/mobile_aloha_sim/`。确认该目录直接包含 `aloha_new_description/urdf/aloha_tracer2_dabai_dark.urdf` 和相应网格文件。
3. 在项目根目录打开 PowerShell，执行以下命令。已有 `assets/workstation/piper_master.usdc` 时可跳过转换。

```powershell
$isaac = if ($env:ISAAC_SIM_DIR) { $env:ISAAC_SIM_DIR } else { 'D:\IsaacSim\6.2.0' }
& "$isaac\python.bat" scripts\convert_master_arm.py --work $env:TEMP
.\Start-Web-Console.cmd
```

启动器首次运行会联网安装 [网关依赖](gateway/requirements.txt) 到独立的 `runtime/console-env/`，并在本地生成棉布纹理和场景图集。网页无需 Node.js。启动后浏览器关闭不影响网关运行。网页“停止”只结束仿真，在启动窗口按 Ctrl+C 可退出网关并清理子进程。

## 跑一轮叠衣

| 起始状态 | 网页操作 | 适用场景 |
| --- | --- | --- |
| 平铺 | **双臂揉团并整叠** | 两臂抓起衣身、收拢、放开，待衣物落稳后重新规划。完整成功率按这条路径统计。 |
| 随机姿态 | **L1 轻度揉乱** 或 **L2 重度成团** → 等待落稳 → **从当前状态展开并整叠** | 比较不同初始形态。可输入种子或选择“用上次”。 |
| 分步调试 | **展开平铺** → 检查袖口和朝向 → **T 恤整叠** | 逐段检查抓点、翻折和松手回弹。 |

用“俯视”观察轮廓和折边，用“桌面”检查夹持和高度。自动动作中按“中断”会解除夹持。请等“撤手复查中”结束再移动机械臂或重置。下一轮独立实验先点“重置 T 恤”。种子控制初始条件和规划，GPU 接触求解仍可能产生差异。

### 双臂如何协作

1. **展开与对齐**。优先抓取露出的下摆边角，提升时拉开衣身，落桌后检查边角回卷、覆盖率和偏航。L2 状态下若检查未通过且衣物仍在桌面，可再次抓袖抖展。
2. **双侧同步收袖**。两侧分别选择可夹持的袖边，按实际抓点修正落点。夹持约束只作用于指垫间的局部布料。袖口落位受阻时允许一次小幅向外卸力，松手后仍有外露布边可局部补抓。
3. **同步翻下摆**。根据肩线、衣身中段和下摆拟合折线，沿折线反射抓点得到目标。双腕共享二次 Bézier 弧线进度，利用中点下垂、两侧间距和五条布带的弧长调节张力，落边前先卸力，再依据两爪实测开度释放。
4. **局部修正与复查**。根据折边偏移和高点分布选择修正动作。对成片残余褶皱，闭合指垫沿褶皱短轴小幅抚平。双手撤离后按相同标准重新判定，全程不靠重置衣物完成折叠。

### 通过标准与实测

| 阶段 | 检查项 |
| --- | --- |
| 展开 | 覆盖率 ≥ 82%，峰高 ≤ 22 mm，偏航绝对值 ≤ 12°，衣身居中、袖口展开，撤臂后保持 0.75 秒。 |
| 整叠 | 轮廓面积比 0.37–0.49，较远袖口距中线 ≤ 90 mm，下摆差 ≤ 14 mm，峰高 ≤ 20 mm，顶点高度 P95 ≤ 12 mm，撤臂后稳定 1.25 秒。 |
| 完整揉团任务 | 额外自由仿真 180 步（1.5 秒仿真时间）后复查。复查中断或形状漂移均不计成功。 |

2026-12-17 的四路 RTX 网页基准关闭了自动采集。20 轮完整任务中，20 轮通过展开，19 轮进入最终检查，**12 轮通过撤手复查（60%）**。单轮实际耗时中位数为 109.7 秒，包含局部修正和稳定验收，不含启动、重置和额外 180 步复查。主要失败项是折层高度。之后加入了袖口受阻时的卸力动作，网页抽测 3 轮均通过，但没有触发该动作，尚不能据此判断它对总体成功率的影响。

网页保留本次仿真最近 20 条整叠记录。“揉团到整叠”包含展开失败的完整任务。回弹量取两侧下摆在解夹到抬腕间较大的三维位移，包含垂直落稳距离。纵向应变表示布面路径长度变化，不能直接换算为牛顿。

## 控制台与示教

- **观察**。工位总览、头部、左腕、右腕各提供 640 × 480 MJPEG，支持 RGB 和伪彩深度。总览和头部支持画面交互。单臂从抓点拖到落点，双臂按左起点、右起点、左终点、右终点顺序点击，同一次手势使用同一相机。
- **精细操作**。展开“高级手动控制”，选择左臂、右臂或镜像联动。启用键盘后，W/S、A/D、Q/E 平移，J/L 调整偏航，空格切换夹爪。可切换按步长点动或长按连续驾驶，也可输入 TCP 位姿、微调关节和云台。位置单位为米，面板姿态使用度，API 使用弧度。手动控制和平滑回零会停止回放。
- **录制与回放**。手动示教每 20 ms 仿真时间采样一次，保存至 `evidence/manual_recordings/`。允许离线回放后，可使用双臂原轨迹、仅右臂或双臂镜像。历史约 49 Hz 轨迹按 `source_mono_ns` 定时，从同级 `piper_digital_twin_20261103/evidence/` 只读加载。没有旧目录也能运行自动叠衣。镜像的 J1–J6 符号为 `[-1,+1,+1,-1,+1,-1]`，夹爪总开度不变。
- **成功采集**。在“系统与高级”开启“成功自动采集”。每 50 ms 仿真时间同步采样，完整揉团任务通过复查后才将 HDF5 写入本机 `datasets/<任务>/`。单独展开不产出整叠样本。RGB 为 uint8，深度为 uint16 毫米，0 表示无返回。关节按左 J1–J8、右 J1–J8 排列，TCP 使用世界系米和弧度。训练数据、手动轨迹、权重、运行缓存和新验收输出均由 Git 忽略。

## 运行结构

| 入口 | 用途 |
| --- | --- |
| [工作站配置](config/rig_config.yaml) · [主舞台](scenes/main_digital_twin.usda) | REP-103 世界系，X 向前、Y 向左、Z 向上。固定 Tracer2 底盘、四臂安装位、桌面与道具。DC1 外参为名义值，尚未实机标定。 |
| [仿真服务](scripts/sim_service.py) · [相机](scripts/rtx_views.py) | 布料采用 PhysX GPU Surface Deformable，刚体预设使用 CPU PhysX。物理步长为 1/120 秒，每 3 步更新动作反馈，每 6 步采样验收。未采集时整叠画面按仿真时间 15 Hz 取帧，采集时为 20 Hz。实际步频见网页顶栏。 |
| [感知](scripts/garment_perception.py) · [揉乱](scripts/garment_scrambler.py) · [展开](scripts/garment_unfold.py) | 初始姿态、网格特征、展开与对齐。 |
| [动作序列](scripts/motion_primitives.py) · [收袖](scripts/shirt_sleeves.py) · [张力](scripts/shirt_tension.py) · [修正](scripts/shirt_repair.py) · [判定](scripts/task_judge.py) | 双臂闭环控制与几何验收。 |
| [FastAPI 网关](gateway/app.py) · [静态网页](web/index.html) | 本机 8080 提供[接口文档](http://127.0.0.1:8080/docs)、四路视频和 20 Hz 遥测。内部控制使用 8081，左右臂 UDP 分别使用 8301、8302。 |

## 验证与排查

网页与纯物理批测使用相同的控制和判定逻辑。纯物理批测不渲染四路 RTX，耗时不能直接与网页对比。在项目根目录使用上文的 `$isaac`，先退出网关，再按需选择一条命令执行。

```powershell
# 只读检查四臂舞台、碰撞体与 60 步物理稳定性
& "$isaac\python.bat" scripts\verify_m1_stage.py

# ARM 从平铺开始物理揉团，L1/L2 从指定扰动开始，FRESH 用于平铺整叠
$out = Join-Path $env:TEMP ("piper-fold-" + (Get-Date -Format yyyyMMdd-HHmmss))
& "$isaac\python.bat" scripts\verify_prod_unfold.py --out $out ARM:17 ARM:18 L1:101 L2:201

# 网页端到端测试，首次启动网关安装依赖后可用
$py = '.\runtime\console-env\Scripts\python.exe'
& $py scripts\verify_m5_cloth_and_data_e2e.py
& $py scripts\verify_m4_teleop_e2e.py
& $py scripts\verify_m2_web_e2e.py
```

M5 检查衣物与采集链路，M4 需要本机 Edge 或 Chrome，M2 需要本机历史回放轨迹。网页验收报告和截图写入本机 `evidence/`。仿真启动异常先查看 `runtime/sim.log`，确认模型已生成、安装路径正确且端口空闲。手动启动 `scripts/sim_service.py --headless` 或 `--gui` 前请先停止网关托管的仿真。

修改工位布局后，可用 Isaac Sim 的 `python.bat` 运行 `scripts/build_workstation_stage.py` 重建舞台。场景和衣物材质分别由 `scripts/build_room.py` 和 `scripts/cloth_builder.py` 生成。需要重新转换底盘时使用 `scripts/convert_official_chassis.py`。

## 算法参考

- [SpeedFolding](https://github.com/pantor/speedfolding/blob/db06519a2fd1e39b9ed2a2fa1610d08759ea1732/manipulation/heuristics/folding.py#L39-L80) 的对称落点计算
- [Syncloth](https://github.com/Victorlouisdg/syncloth/blob/f6167cc780fec7175ed4ee50667daeefc468582f/syncloth/syncloth/folding/fold_arcs/position_trajectories/bezier.py#L12-L33) 的 Bézier 翻折弧线
- [FlingBot](https://github.com/real-stanford/flingbot/blob/c5f35c785c6bc5d49282fb10117aa66ca04bf144/environment/simEnv.py#L140-L184) 的布面中点反馈
- [Grasping Points Detection](https://github.com/arielherreraaguiar/Grasping-Points-Detection/blob/d28599ae261ce6cc694cb17cc12403d56bca0e13/test_dataset_keypoints_wrinkles/wrinkles-generator.py#L51-L100) 的褶皱方向估计

# RealBot-01 标定配合流程

## 控制器零位与腕部相机（2026-11-11）

`configs/realman/calibration/zero_pose_20261111.json` 保存了本次零位照片哈希、
实际读数及工具/工作坐标系查询结果。双臂关节在零位的最大读数偏差为 0.002°，
身体为 0.004°；头部不在零位。照片显示身体竖直、双臂水平展开、相机在腕部上方。

控制器零位不等于 URDF 所有关节取零。当前 CAD 在全零时将相机放在腕部下方；
既有候选映射的两侧 J7 有效零偏 +180° 将相机转到上方。原 CAD 相机原点相对腕部
原点的竖直分量从 −84.16 mm 变为 +84.16 mm。这些距离是模型计算值，不是照片测量值。
这支持用于粗仿真的零位/装配约定，不能单凭照片区分编码器零偏和固定法兰装配变换。
不要再通过反转相机固定关节补偿同一个 180°，也不要改写电机编码器零点。

生成可复现的对照模型与三个视角：

```bash
MUJOCO_GL=egl .venv-v58/bin/python scripts/realman/review_zero_pose.py \
  --output tmp/calibrate/Cal_1111_02/simulation_reference
```

生成的 `controller_zero_reference.xml` 包含 `controller_zero` keyframe。
加载后显式调用 `mj_resetDataKeyframe(model, data, model.key("controller_zero").id)`，
再调用 `mj_forward`；普通 `mj_resetData` 仍是厂家 URDF 零位。
该模型用于运动学可视化，不是咖啡场景或动力学控制器。
相机支架转角暂取 CAD 的 0 rad，尚未重新标定其精确外参；CAD 相机坐标系也不能
直接替代光学坐标系。历史手眼结果仍应在各自控制器工具坐标系下使用。

v58 保存的任务初始状态是两臂 `[0,-90,0,0,0,0,90]` 度的 URDF 姿态，元数据
标明 `startup_pose_measured=false`，不能与这次控制器零位照片直接等同。
本次未覆盖 v58 checkpoint、厂家 URDF、历史手眼结果或真机运动策略。
后续需将相机观察与实测姿态统一后重新验证任务轨迹；身体关节符号和限位仍未定案。

## 2026-11-11 单关节粗标定接口

架构采用机器人本地单一 ROS2 后端（`/robot/command` 和
`/robot_slave/states`），MCP 提供上层工具与可审计的参数契约。
网络只传递离散请求，运动监督在机器人本地运行。原生工具尚未加载时，
允许诊断 MCP 客户端通过 `scripts/realman/connect_shared_mcp.sh` 连接同一个后端；
不得另起直接 ROS 运动程序。SSH 客户端断开不是急停，后台已接收的动作
仍受本地限步和反馈监督；未知结果不得重发。

- `cap_capture_joint_calibration`：保存四路彩色图、CameraInfo、源图像时间戳、
  双臂控制器读数及全身状态前后夹持记录。端点静止检查不证明整个采集期间静止，
  也不是硬件同步。应先停稳，结合外部正面/侧面照片使用。
- `cap_preview_calibration_step` / `cap_calibration_step`：`group` 为
  `left`、`right` 或 `body`；`joint_index` 从 0 开始；增量为控制器角度，
  单次绝对值 0.05–0.5°；必须传入完整的 `expected_start_deg`。
  身体顺序为 `xt_joint_1, xt_joint_2, dt_joint, yb_joint, xb_joint`。
  不自动往返，不修改编码器零位，不使用 URDF 角度作为控制器目标。
- `cap_stop_calibration`：对指定部件发送停止并读取新的静止证据，随后锁住运动。

双臂沿用既有控制器与 ROS 双源监督。身体使用五轴 ROS 状态，要求三个新到位样本，
检查其他部件不动、步进走廊、限位、反馈间隔不超过 0.75 秒和采样平均速度
不超过 1°/s。约 2 Hz 的状态流不能证明采样间瞬时峰值速度。
该接口不是全身碰撞规划器，只用于经现场审查的小范围标定。

身体运动独立要求 `body.stop_verified`、有依据的控制器限位、审查过的局部包络、
`allowed_joint_indices`、现场审查和控制独占。默认配置全部关闭；不能通过直接
将这些字段写成 true 来冒充验收。限位符号未知时不能把 URDF 限位当成控制器限位。
所有新增接口打入带校验和的 release；部署保留机器人端策略，启动不运动。

截至 2026-10-27，左右腕 RGB 手眼均已完成采集、求解和各 4 个独立姿态的局部验证，见
[左腕结果](left-handeye-20261027.md)和[右腕结果](right-handeye-20261027.md)。
头/胸相机已开始共同棋盘多姿态采集，第 1 组质量通过，尚未完成外参验证；
夹爪 TCP 和完整关节映射仍未完成。右腕采样结束后服务已恢复只读。
下文作为后续标定的配合流程；原生低速调试接口可在逐项验收后限定启用。

## 标定板信息

当前使用普通棋盘格：11×8 内角点，方格边长 60 mm；配置已写入
`configs/realman/calibration_board.json`。换板时按以下信息更新：

- 普通棋盘格：横向 × 纵向的**内角点数**、每格实际边长（毫米）。
  例如 10×7 个黑白方格对应 9×6 个内角点。量实际板，不能只相信打印纸标注。
- ChArUco：方格横纵数、方格边长、标记边长、ArUco 字典（最好提供生成配置/型号）。
- AprilTag 或其他板：提供具体标签家族、ID 排列及实际边长；当前预检程序支持棋盘格和 ChArUco，其他板先按规格扩展。
- 确认板面平整、刚性固定，不是手持会弯曲的纸。普通棋盘格在边框标记一个方向，避免不同照片中的坐标原点翻转。

先把板放在胸部深度相机彩色图能完整看到的位置，不挡住机械臂。
这一轮只检查是否能清晰识别、大小是否合适、图像边缘是否清楚，**不需要摆动机器人**。
提供板规格并摆好后，再采新的只读图像；旧场景照片不能代替这一步。

## 分开做四类标定

| 项目 | 现场配合 | 输入与产物 |
|---|---|---|
| 相机内参核验 | 机器人固定，人工改变板的位置/倾角，覆盖中心和四角；同一图像模式 | 新 RGB、CameraInfo、板角点；验证内参/畸变，必要时重标 |
| 腕部手眼（左右分别） | 板固定不动，底盘和身体保持固定；腕部采用不同位置及绕不同轴的姿态 | 同步 `T_base_flange` 和 `T_camera_board`，求 `T_flange_camera` |
| 头/胸相机到机械臂基座 | 头/身体与底盘固定；使用已验证腕部相机作为共同参考。每组让腕部相机与头/胸相机同时看到同一块板，组内保持板静止；组间改变板相对机器人基座的位置 | 固定相机外参；不能把腕部手眼矩阵直接复制给胸部 |
| 工具与关节映射 | 先核对当前 tool/work frame、控制器关节、URDF/DH；再做限定范围的对应验证；TCP 用刚性参考点 | 关节顺序/符号/零偏、双臂工具偏移和开合轴、特定夹爪开口下的中心 |

标定板不能独自给出机械臂关节零偏、夹爪 TCP 或全身坐标关系。
手眼可先使用经核对的控制器法兰位姿，不必等 URDF 完全标定；但不能用未经验证的
`URDF FK(ROS 关节值)` 冒充法兰位姿，也不能混用控制器左右臂基座。

头/胸固定相机与腕部相机的共同棋盘流程由
[`inspect_fixed_camera_pose.py`](../../scripts/realman/inspect_fixed_camera_pose.py) 和
[`solve_fixed_cameras.py`](../../scripts/realman/solve_fixed_cameras.py) 实现。它通过已验证的
`T_tool_camera` 与控制器法兰位姿重建每组 `T_base_board`，再与同组头/胸 `T_camera_board`
配对，估计 `T_base_camera`，并用分开的验证组检查结果。**该流程不要求棋盘安装在法兰上**：
现场棋盘可逐组移到两类相机都能看见的位置，组内固定不动；头/身体/底盘须在整个数据集内固定。
如果选择法兰安装板，必须另行记录板到法兰的刚性变换，并使用相应几何求解，不能将其直接代入共同板流程。

普通手眼的变换约定是：`T_A_B` 把 B 系点变换到 A 系。
固定板的每组样本应满足：

```text
T_base_flange[i] × T_flange_camera × T_camera_board[i] = T_base_board
```

OpenCV 的 `calibrateHandEye` 对应输入 gripper→base、target→camera，输出 camera→gripper。
仅平移或始终绕同一轴转动不能充分约束解。方法约定见
[OpenCV 官方文档](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html)。

首轮计划每只腕部相机约 15–20 个有姿态差异的开发样本，再另采 5 个验证姿态；
这是采集预算，不是达到张数就自动通过。每个姿态停稳后采集原始图像、角点、
源时间戳、控制器法兰位姿/关节、tool/work frame、身体/底盘上下文和配置版本。
不能只记录命令目标，不能只依赖没有源时间戳的 ROS 状态与图像“差不多同时”到达。

## 动作采集接口

现已提供原生 CAP 关节预览、受门控低速运动、停止、观察及
`cap_capture_handeye_sample`。后者保存停稳的控制器位姿—图像时间夹持记录，
包括原始时间戳和 tool/work frame，属于软件配对而非硬件同步。
运动需事先审查完整路径并保留现场安全条件，不能因为左腕标定完成就放开其他动作。
不要用 shell 发送运动命令，也不要重放历史动作脚本来补样本。
工作区 [AGENTS.md](../../AGENTS.md) 规定：“Act through registered native `mcp__cap__*` tools; never bypass them … with … shell-wrapped motion.”

单组头/胸共同板数据可用只读脚本采集：

```bash
.venv-system2/bin/python scripts/realman/capture_fixed_camera_set.py \
  --output tmp/calibrate/shared_board/pose_00
PYTHONPATH=src .venv-v58/bin/python scripts/realman/inspect_fixed_camera_pose.py \
  --pose tmp/calibrate/shared_board/pose_00 --robust-corners
```

脚本只调用 `cap_get_robot_state`、所选腕部的 `cap_capture_handeye_sample` 和头/胸 `cap_observe`，并用文档规定的 SCP
下载腕部原始样本；没有运动工具调用。默认使用左腕。若右腕图像链路和已有右腕局部手眼标定的内参一致，也可传 `--arm right` 并把对应的右腕标定传给检查器。每组开始前先把完整棋盘放进所选腕部、头部、胸部三幅 RGB 画面，运行期间保持板、底盘、头和身体静止。
保存通过单组质量审查的 `quality_robust.json` 后，组间移动棋盘以覆盖位置跨度至少 30 mm、方向跨度至少 10°；机器人上下文不变。
沿用已有流程划分 6 组训练和 3 组独立验证，不能拿验证组调整阈值。该脚本只负责单组采集，不会拟合、部署或自动放行外参。
每次输出路径必须新建。连接中断时 `capture_manifest.json` 会保留失败状态和最后一个 `pending_unknown` 调用；不要覆盖该目录，重试时另用新路径。使用右腕时，检查命令需显式指定 `--reference configs/realman/calibration/right_wrist_20261027.json`；一个数据集的所有姿态必须使用同一腕侧和对应基座坐标系。

九组均通过单组审查后，显式冻结分区并按训练组拟合，再用原封不动的验证组评估：

```bash
PYTHONPATH=src .venv-v58/bin/python scripts/realman/assemble_fixed_camera_session.py \
  --root tmp/calibrate/shared_board \
  --train pose_00 pose_01 pose_02 pose_03 pose_04 pose_05 \
  --validation pose_06 pose_07 pose_08
PYTHONPATH=src .venv-v58/bin/python scripts/realman/solve_fixed_cameras.py \
  --session tmp/calibrate/shared_board/session.json \
  --frozen tmp/calibrate/shared_board/training_fit.json
PYTHONPATH=src .venv-v58/bin/python scripts/realman/solve_fixed_cameras.py \
  --session tmp/calibrate/shared_board/session.json \
  --frozen tmp/calibrate/shared_board/training_fit.json \
  --evaluation-output tmp/calibrate/shared_board/validation.json
```

session 工具要求显式列出分组、拒绝重复/缺失组，并绑定输入文件哈希；求解器会核验分区与输入未变。
训练拟合只产生待验证文件，只有独立验证通过各项位置、方向和像素门限后，才可另行审查外参用途。

## 当前可用工具

板规格写入 `configs/realman/calibration_board.json`，未知值保持 null。

```bash
# 只对已采集数据做离线检查；不会访问运动接口。
PYTHONPATH=src .venv-libero/bin/python -m cap_harness.realman calibration-check \
  artifacts/realman/aspire_coffee_capture_20261026_01
```

输出每路相机的图像/CameraInfo 尺寸与坐标系一致性；提供板规格后，检测角点并保存其像素坐标到输出 JSON。
角点检测成功不等于内参准确，不等于手眼完成。程序不会自动将任何 commissioning 字段改成 verified。
手眼求解与独立验证已实现于 `scripts/realman/solve_handeye.py`，复现命令见左腕结果报告。
工具/关节标定仍需单独实施。

验收时分别查看重投影误差、独立姿态的板位姿闭环残差、重复采样稳定性，以及工作区内的独立实物对齐。
只有训练姿态误差小仍不足以通过；后续毫米级插入也不能仅凭单帧深度或小重投影误差放行。

## 2026-11-11 下垂仿真起始姿态

采用两侧 J7 的有效 +180° 零位约定，不改控制器编码器零点或厂家 URDF。
`configs/realman/calibration/hanging_start_20261111.json` 定义身体五关节为零、
左肩控制器 J2=-90°、右肩 J2=+90°，其余臂关节控制器角度为零。
经过当前映射，两臂 URDF 角度均为 `[0,-90,0,0,0,0,180]`°。
相机 CAD 原点位于各自腕部外侧约 84.16 mm；这验证安装侧向位置，
不是新的光轴或手眼外参标定。

控制器零位的平举姿态另见 `controller_zero_pose_20261116.json`：两臂控制器角度
全为 0°，映射到两臂 URDF `[0,0,0,0,0,0,180]`°。仿真路线从下垂姿态抬臂时，
水平路点必须保留 J7=180°，这样腕部相机位于前臂上方；J7=0° 会把相机转到前后方向，
与零位照片不符。咖啡流程结束时从该平举零位沿准备路径返回双臂自然下垂姿态。

离线复现（每次选择新的名称）：

```bash
MUJOCO_GL=egl PYTHONPATH=src OPENBLAS_NUM_THREADS=1 \
  .venv-v58/bin/python tools/realman/run_coffee_v58_hanging_zero.py --name zero180_trial
```

该入口保留原始 v58 输入，建立独立 case，保存运行源码快照；逐段采样准备路径，
通过位置伺服连续衔接原 v58 工作路线，并在退出时返回平举控制器零位。
完整运行之后再执行三杯交付及速度策略审计。`--prepare-only` 只准备和几何检查，
不表示动力学或任务成功。

本变体仍继承 v58 的临时身体范围：dt_joint 上界为 1.018853 rad，
厂家值为 0.17 rad。它验证起始姿态变更后的历史核心流程，不能用作
“厂家限位内端到端通过”或真机放行证据。

## SSH → MCP → 本地后端：接手入口

当前对话没有注册 `mcp__cap__*` 不代表无法连接机器人。RealBot-01 已有
单一机器人本地后端，可用仓库诊断客户端连接同一个实例：

```bash
# 从 ASPIRE 仓库根目录运行；输出前缀必须未被使用。
.venv-system2/bin/python scripts/realman/call_shared_mcp.py \
  cap_get_capabilities '{}' tmp/calibrate/current_capabilities_01
.venv-system2/bin/python scripts/realman/call_shared_mcp.py \
  cap_capture_joint_calibration '{}' tmp/calibrate/current_capture_01
```

连接脚本 `scripts/realman/connect_shared_mcp.sh` 使用
`ssh -T -p 7582 realman@139.224.22.149 /home/realman/aspire-control/connect_mcp.sh`。
客户端进行 MCP initialize，再调用工具；SSH 只是传输，动作仍由既有后端监督。
机器人服务为用户级 `aspire-realman-mcp.service`，策略在
`/home/realman/aspire-control/config/control_policy.json`。检查服务可使用
`ssh -p 7582 realman@139.224.22.149 'systemctl --user status aspire-realman-mcp.service'`。
不要另起机器人控制或相机所有者。不要把连接脚本当成 YAM Home 入口。

客户端第三个参数是新输出前缀，保存解析结果和 `.raw.json` 原始 MCP 响应；
调用前先写 pending_unknown，已有文件拒绝覆盖，未知动作结果不得重放。
工具参数也可用 `@参数文件.json`。工具名单以该 MCP 的 list_tools 为准。
采集结果的 `path` 是机器人端目录，可使用 `scp -P 7582 -r` 下载；
目录含四相机 PNG 和 sample.json。成功连接不能证明运动门控已满足。

2026-11-11 新采集确认身体零位约 [-.003,-.004,-.004,-.003,-.001]°。
操作者允许暂以 URDF 为正确假设，并确认零点两侧有活动空间、现场可急停。
微量测试可用正负映射均成立的近零交集，须明确标记临时假设，不能称为
已读取的控制器全范围。当前另外发现：`cap_stop_calibration(group="body")`
返回 `body stop ACK unknown: {'command': False, 'state': False}`。
因此 body.stop_verified 尚不成立，未发送身体微动；需查明并验证身体专用停止协议。
证据：`tmp/calibrate/11_11/live_steps/body_stop_check_01.raw.json`。

### 官方身体协议核查（2026-11-11）

官方依据：
https://develop.realman-robotics.com/wheelRobot/RealBot01/controlRobot/HeadandWaist/
及 https://develop.realman-robotics.com/wheelRobot/RealBot01/apiReference/rest/ 。

- 腰部为五自由度，ROS `/robot/command` 的外层 device 与 payload.device 都是 2。
- movej：五个毫度整数目标，v=1、r=0，另须 trajectory_connect=0。
- 腰部停止为 payload `{ "command": "set_stop_teach", "device": 2, "v": 5, "r": 0 }`。
  既有代码误用机械臂 set_arm_stop，不能据其失败断言机器人不支持停止。
- 驱动限位只读查询为 get_joint_drive_min_pos / get_joint_drive_max_pos，
  内外层 device 同为 2；运动前读取。此前“无控制器限位读取途径”的判断应纠正。
- 官方腰部示例约束单关节相对最大 0.2°；采样用此上限。
- /robot_slave/states.body.position 为毫度、约 2 Hz；/mcap/body 为 rad/rad/s，
  标称 5 ms。可进一步确认高速反馈的实际可用性。

以上是协议核查结果，不是当前后端已修复、已部署或已通过真机验证的声明。
后端需增加身体只读查询、修正停止命令及 movej 必需字段，再做故障测试和停止验收。

### 本机协议验证结果（2026-11-11，修正版）

`realman_actions` 的 body_zero.py / body_position_two 脚本已有 movej 到位记录；
其中 set_arm_stop 仅在异常分支调用，成功路径没有停止验收，不可据此复用其停止假设。
修正版 ASPIRE release 为 0377ebd84aa3fd62。首次服务重启后 ROS 通信未恢复，
限位/停止调用超时；随后实时状态恢复，重新进行独立只读和静止停止验收：

- 驱动下限原始值：[-93000,-70000,-85000,-20000,-48000]。
- 驱动上限原始值：[90000,140000,10000,20000,48000]。
- 停止返回 `{command: set_stop_teach, device: 2, stop_teach: true}`，
  两次新反馈间隔 0.502 s，静止检查通过。不是运动中制动距离试验。
- 证据为 live_steps/body_driver_limits_02.json 与
  live_steps/body_stop_after_state_recovery_01.json。

此前停止超时不能解释为设备拒绝官方协议；须先确认实时 ROS 状态链路。

### dt_joint 首次真机微动（2026-11-11）

在仅开放身体 index=2、五轴局部包络 ±0.25° 的策略下执行 +0.1° 和回原。
实测增量 +0.098°，回原五轴最大残差 0.003°，其他部件由后端持续检查。
完成后恢复 before_body_dt_20261111.json 观察策略。
证据目录：tmp/calibrate/11_11/live_steps/body_j3_cycle_dt01/。

胸/头相机分别获得 458/467 个单应性内点，场景中位垂直位移
-1.114/-1.057 px；回原残差分别 -0.108/-0.098 px。
这证实正向控制器步进造成可重复的上身相机视图变化。
图像位移包含平移与转动，尚不能仅凭光流严格确定控制器→URDF 符号；
旧棋盘参数 11x8 在本次图中未检测成功，不能沿用它伪造 PnP 方向结论。
尚未测试身体另外四轴，不将本结果标为全身方向标定完成。

### dt_joint 符号与限位结论（2026-11-11）

进一步裁剪棋盘 ROI 后，原 11x8 内角点可检测；旧的“未检测成功”仅是全图搜索结果。
前/后/回原 PnP 坐标残差 RMS 分别 0.124/0.141/0.129 px。
胸相机观测旋转 [-0.1021,0.0217,0.0054]°，控制器步进 +0.098°。
按胸相机 CAD 安装（Z 朝前、Y 朝上）转换到光学右/下/前坐标，
URDF dt 正方向预测相机绕光学 X 正转；实测为负转。
`q_urdf=-q_controller` 的旋转残差 0.0227°，同号假设残差 0.2013°。
这支持当前负号映射的粗标定，不支持简单翻转 dt 的映射来消除超限。
历史 controller-base 相机外参不用于该比较，其跨身体姿态/URDF frame 不在有效范围。
此结论依赖名义胸相机安装方向，非新高精度手眼标定。

真正冲突是限位坐标：实机驱动 dt [-85,+10]° 经负号映射为 [-10,+85]°；
厂家 URDF [-80.214,+9.740]° 未与实测符号相匹配。
控制器参考 -58.376° → URDF +58.376° 落在映射后的驱动范围内。
因此先前“超厂家 URDF 限位”不代表实机超限，应纠正这一解释。
原厂家文件保留；仿真派生模型同时修正 dt joint range 和 servo ctrlrange。
`run_coffee_v58_hanging_zero.py` 现从 `configs/realman/calibration/dt_joint_20261111.json`
读取该范围，重算模型/初态/路径哈希；不再用历史工作角度人为扩展上界。
其它身体关节方向尚未实测，不据此宣称全身标定或真机任务放行。
复核脚本：scripts/realman/verify_dt_direction.py。

### v58 新姿态退出路径修正（2026-11-13 至 2026-11-16）

`ServiceLifecycle.exit` 以前反向执行 `prepare_waypoints[:-1]`，会漏掉首个
`standing_hanging_effective_zero` 路点。此前确认的 1.571 rad 是双臂腕部 J7 相差 90°，
躯干最大倾角只有约 4.07°，不是机器人躺倒，也不是 dt_joint 限位换算造成。
2026-11-16 根据零位照片进一步将平举姿态明确为控制器零位：URDF 双臂 J7=180°，
并将服务期间的横向平举姿态确认为控制器零位。完整服务结束后应从该零位沿准备路径
返回双臂自然下垂的起始姿态；零位是工作/标定基准，不是 EXIT 终态。此前一轮仿真
错误地把平举姿态作为结束姿态，已按此契约修正退出路径、终态谓词和审计目标。新版本
的退出反向路段已从上一次通过的完整服务终态 checkpoint 独立续跑验证，经过 10,580
个逐步生命周期检查后落在下垂起始路点；最大关节误差 1.55e-13 rad，最大身体倾角
0.000034°。完整 v58 服务流程沿用上一轮 `audit_final.json` 通过的结果，没有在同一连续
仿真进程中重新跑完；合成视频由该完整服务视频与 checkpoint 后续的已验证退出片段组成。

先前报告的夹爪支撑连杆自碰撞是续跑检查脚本恢复夹爪伺服时引入的假象：它把
`actuator_biasprm[1]` 设为 1，而原位置伺服增益为 36，导致夹爪从 0.23 开度漂向闭合，
两侧接触垫发生碰撞。按运行参数恢复原偏置增益后，checkpoint 静态状态无该碰撞，
反向退出片段通过了生命周期碰撞与倾角检查；未修改 URDF 或碰撞几何。
退出片段证据：`artifacts/realman/coffee_service_20261102/v58_hanging_zero_zero_hanging_exit_20261116/exit_reverse_tpose_to_hanging_supervised/exit_segment_audit.json`。
这仍是仿真结果，不代表真实液流或真机放行。

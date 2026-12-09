# Air 3S 双侧锁扣实测驱动初拔

运行目录为 `LFD/`，使用 `.venv-teaching`。现场快照保存了两侧按压区域的解算与实机状态。临时目录对应下表归档。新一轮采集后更新输入和路径。

| 输入或输出 | 位置 |
| --- | --- |
| 平移工位后的当前准备采集 | [RGB-D 与设备回读](../../../real_robot_data/commissioning/20261208T035556.813373Z/) |
| 两侧锁扣图像与初始手工标记 | [双侧原始数据](../../../real_robot_data/commissioning/20261208T034339.066441Z/) |
| 本轮计划与遥测 | [归档](../../../real_robot_data/commissioning/20261208T040001.399187Z/) |
| 共用几何辅助程序 | [准备位源码](../20261208_shifted_station_alignment/) |
| 摘要与校验 | [开发结果](../../../results/air3s_bilateral_modelbased_extraction_20261208.md) · [清单](../../../results/air3s_bilateral_modelbased_extraction_20261208_manifest.json) |

从项目根目录只读检查规划和试跑终点。

```bash
python3 -m json.tool real_robot_data/commissioning/20261208T040001.399187Z/plan.json
python3 -m json.tool real_robot_data/commissioning/20261208T040001.399187Z/result.json
```

## 电池复位后的同工位复测

用[复位后的 RGB-D](../../../real_robot_data/commissioning/20261208T040405.398813Z/)配准前次的双侧锁扣区域并重算闭爪位。两份带 `repeat` 的源码为这轮实际执行版本。 [复测计划和现场遥测](../../../real_robot_data/commissioning/20261208T040628.043471Z/)

## 第三轮同工位试验

用[复位后的 RGB-D](../../../real_robot_data/commissioning/20261208T043600.152537Z/)配准前次的双侧锁扣区域并重算闭爪位。使用 `air3s_same_station_cycle_20261208.py` 调用相同的复测计划和控制程序。 [复测计划和现场遥测](../../../real_robot_data/commissioning/20261208T043641.434998Z/)

## 承托换抓取景及停机返回

以下现场快照分别用于回机尾取景、右侧取景、停点只读和复核返程。调用时从 `LFD/` 使用 `.venv-teaching`，依赖同级的[准备位源码](../20261208_shifted_station_alignment/)及[双侧拍摄辅助程序](../20261208_bilateral_latch_views/)。历史实机快照中的 `/tmp` 路径对应下方归档，现场重新运行需更新当前停点和输入。

| 项目 | 实际证据 |
| --- | --- |
| 左侧拍摄和机尾重拍 | [左斜侧 RGB-D](../../../real_robot_data/commissioning/20261208T053314.472693Z) · [机尾重拍 RGB-D](../../../real_robot_data/commissioning/20261208T054033.825391Z) |
| 右侧尝试与力保护停点 | [右侧照片与日志](../../../real_robot_data/commissioning/20261208T054515.062054Z) |
| 避开弱构型后的机尾回位 | [计划、照片及设备状态](../../../real_robot_data/commissioning/20261208T055051.452333Z) |
| 当天测量数据 | [视觉几何及验收边界](../../../real_robot_data/commissioning/20261208T055051.452333Z/regrasp_observations.json) |

从项目根目录读取历史返程计划和状态。

```bash
python3 -m json.tool real_robot_data/commissioning/20261208T055051.452333Z/plan.json
python3 -m json.tool real_robot_data/commissioning/20261208T055051.452333Z/result.json
```

### 小角度右斜视

先对张爪的高清图像区域做投影，再检查去程和返程的距离、关节余量及尺度化雅可比。验证后的实机版本和两次报告见 [现场源码](air3s_regrasp_right_oblique_20261208.py) · [首轮无动作筛查](../../../real_robot_data/commissioning/20261208T055618.528572Z/plan.json) · [右斜视 RGB-D](../../../real_robot_data/commissioning/20261208T055929.527213Z/right) · [回位设备状态](../../../real_robot_data/commissioning/20261208T060620.354483Z/result.json)。重跑需要使用现场最新起点和 RGB-D。历史结果可从工程根目录运行 `python3 -m json.tool real_robot_data/commissioning/20261208T060620.354483Z/result.json` 读取。

### 机尾垂直回位

从 `LFD/` 使用 `.venv-teaching` 运行当次 [直降现场源码](air3s_rear_vertical_descent_20261208.py)。输入为当前高位 RGB-D、右斜侧 RGB-D、实机 TCP、工作场景和力保护配置。归档的是一次受控回位，重新运行需与当前现场起点匹配。 [运行原始证据](../../../real_robot_data/commissioning/20261208T061103.972345Z)

### 三视角换抓定位与低速试夹

从 `LFD/` 使用 `.venv-teaching`。输入为本轮 RGB-D/TCP 和既有示教中的夹爪开度，接近与试夹均用工位实测做扫掠复核。历史命令的起点路径按 [本轮证据](../../../real_robot_data/commissioning/20261208T063643.108243Z) 对应。[左侧预计接触点](../../../real_robot_data/commissioning/20261208T063643.108243Z/left_contact_projection.png) · [右侧预计接触点](../../../real_robot_data/commissioning/20261208T063643.108243Z/right_contact_projection.png) · [最新实机图](../../../real_robot_data/commissioning/20261208T063643.108243Z/after_close/rgb/002.png) · [设备读数](../../../real_robot_data/commissioning/20261208T063643.108243Z/result.json)

### 复位后 80 mm 首拔

从 `LFD/` 使用 `.venv-teaching`。现场入口为 [双侧锁扣重新配准和 80 mm 拉出](air3s_reset80_unlock_and_pull_20261208.py)。输入为本次水平准备位的配对 RGB-D/TCP，以及两侧已实测锁扣区域。输出为闭爪状态、80 mm 轴向运动与相对退出反馈，停点保持夹持。 [现场准备位](../../../real_robot_data/commissioning/20261208T064312.503344Z) · [本轮停点](../../../real_robot_data/commissioning/20261208T064441.132285Z)

### 80 mm 停点的承托松爪

从 `LFD/` 使用 `.venv-teaching`，以本轮 80 mm 初拔停点为输入。先同步采集夹持与打开状态，再对同一尾部特征做深度复算。 [现场采集源码](air3s_reset80_supported_release_20261208.py) · [复算源码](air3s_reset80_support_observe_20261208.py) · [松爪前](../../../real_robot_data/commissioning/20261208T071045.149817Z/before_release/rgb/002.png) · [松爪后](../../../real_robot_data/commissioning/20261208T071045.149817Z/rgb/002.png) · [尾部复算](../../../real_robot_data/commissioning/20261208T071045.149817Z/support_observation.json)

### 80 mm 承托位左侧刷新

从 `LFD/` 使用 `.venv-teaching`，评估退离到左斜侧的净空和关节可操作度。停稳后结合当前后视及新取像更新上表面与左侧壳体。 [取景源码](air3s_reset80_left_photo_20261208.py) · [复算源码](air3s_reset80_left_measure_20261208.py) · [左斜侧图](../../../real_robot_data/commissioning/20261208T071623.130418Z/rgb/002.png) · [测量区域](../../../real_robot_data/commissioning/20261208T071623.130418Z/left_measurement_patches.png) · [平面复算](../../../real_robot_data/commissioning/20261208T071623.130418Z/left_measurement.json)

### 80 mm 承托位补拍右侧与张爪对中

右斜视方位角 13.3°，取得 3 组高清 RGB-D/TCP。电池右侧上缘和工装螺钉可见，候选接触区在世界 X 166–191 mm、Z 44–54 mm 的两个子区均无通过跨帧筛查的右侧深度点，当前闭爪候选筛查通过数为 0。后续将取景回程和抓取准备分别记录。在远端准备位先用当前图对齐电池轴线、横向中心和高度，量测确认后再沿电池轴向前进。 [右斜侧实拍](../../../real_robot_data/commissioning/20261208T072805.417877Z/right/rgb/002.png) · [右侧下部及闭爪筛查](../../../real_robot_data/commissioning/20261208T072805.417877Z/lower_flank_review.json) · [靠近前后对中量测](../../../real_robot_data/commissioning/20261208T073259.889491Z/near_center_review.json) · [横移后对中量测](../../../real_robot_data/commissioning/20261208T073623.525261Z/near_center_review.json) · [最终近景](../../../real_robot_data/commissioning/20261208T073623.525261Z/center_after.png)

[左侧返回](air3s_reset80_return_from_left_20261208.py) · [右侧取景](air3s_reset80_right_check_20261208.py) · [姿态复算](air3s_reset80_grasp_geometry_20261208.py) · [闭爪筛查](air3s_reset80_current_clearance_20261208.py) · [张爪运动](air3s_reset80_open_alignment_20261208.py) · [对中复算](air3s_reset80_center_review_20261208.py)

对中复算脚本接收两组采样目录和输出路径。从 `LFD/` 使用 `.venv-teaching/bin/python`，把本阶段源码目录加入 `PYTHONPATH`。对 RGB-D 后观察位到第一张近景的比较使用默认参数，对两张同分辨率近景的横移复核传入 `--local-trim`。现场运动脚本为试跑原版，依赖各自的现场临时目录和实时起始位读数。

### 80 mm 当前工位的接近与取景预检

80 mm 承托位维持当前对中结果。当前点云的宽夹持面包络筛查评估了 1080 个满足掌部初步余量的候选，张爪净空通过数为 0。代表性限制点在世界坐标约 (163, −612, 63) mm，右斜侧有重复深度，图像投影落在电池尾侧的相邻结构附近。右侧下半部候选接触面仍缺深度。为补齐取像，分别核对较大侧移和较小侧移的低位右斜视路径，共 912 个路线组合因可操作度或连续逆解中止。机械臂停留在上一轮张爪近景，当前未试夹。 [测量点投影](../../../real_robot_data/commissioning/20261208T074602.259433Z/probe_right.png) · [净空计算](../../../real_robot_data/commissioning/20261208T074602.259433Z/corridor.json) · [较大侧移预检](../../../real_robot_data/commissioning/20261208T074238.120304Z/plan.json) · [较小侧移预检](../../../real_robot_data/commissioning/20261208T074602.259433Z/plan.json)

### 80 mm 承托位固定腕姿右侧补拍

现场暂不方便补拍，改用腕部相机分段取景。机械臂张爪从近景退出，到已核验的右斜侧姿态后保持手腕朝向，沿世界 X 前移 42 mm、Z 降低 38 mm，向外侧横移 4 mm。新视角方位角 16.6°、俯角 28.8°，采集 3 组高清 RGB-D/TCP。靠近尾缘的区域（世界 X 156–166 mm、Z 44–54 mm）跨帧一致深度点由 14 增至 69。更靠里的目标区域（X 166–191 mm、Z 44–54 mm）仍无跨帧一致点。合并新图重算，1080 个候选的张爪接近均未通过。已退回机尾取景返回点，夹爪保持 3/255，实测最大雅可比条件数 11.75、单轴外力峰值 5.97 N。本轮完成取景和回位，未执行试夹。 [右侧取景](../../../real_robot_data/commissioning/20261208T074900.279833Z/contact_band_projection.png) · [深度复核](../../../real_robot_data/commissioning/20261208T074900.279833Z/lower_flank_comparison.json) · [停机读数](../../../real_robot_data/commissioning/20261208T074900.279833Z/result.json)

右斜视回程的停点为避让用返回点，当前后视实测机身横向中心相对 TCP 偏差 23.83 mm。以当前左右机身视觉传感器为对称参照，张爪保持前后距离、高度和朝向，实测横移 23.58 mm。用停稳后同步深度复核，机身中心横向余差 0.84 mm。已将观察位回程与正对机身的准备位作为两个独立停点记录。 [机尾对中后的相机画面](../../../real_robot_data/commissioning/20261208T075253.613042Z/after_center_marks.png) · [横向复核](../../../real_robot_data/commissioning/20261208T075253.613042Z/rear_center_review.json)

[取景源码](air3s_reset80_staged_camera_path_20261208.py) · [覆盖率复算](air3s_reset80_review_staged_view_20261208.py) · [横向对中源码](air3s_reset80_return_center_20261208.py)

### 80 mm 承托位接触点镜像

用户确认电池壳体左右对称。以配对后视尾面中心、上表面法向及纵轴建立当前电池中心面，把左斜视实测靠尾端侧区镜像到右侧。代表点沿电池轴约距尾面 18 mm。左代表点世界 Z 62.13 mm，右镜像点世界 Z 64.24 mm；两侧在电池局部坐标等高，世界 Z 的差来自当前横滚。早先右斜视三帧至镜像点的近邻距离为 2.98、0.46、4.06 mm，其中一帧提供局部右侧深度支持。原先世界 Z 44–54 mm 的覆盖统计对应较低搜索区。当前代表点位于尾侧斜过渡区，仍需将宽夹持面的接触宽度与打印件前沿包络一起核对。此次为离线复算。 [镜像复算](../../../real_robot_data/commissioning/20261208T075253.613042Z/mirror_contact_review.json) · [右斜视投影](../../../real_robot_data/commissioning/20261208T075253.613042Z/mirror_right_observation.png)

[镜像复算源码](air3s_reset80_mirror_contact_20261208.py)

### 首次换抓点与后视基准

按用户确定的流程，左右图只用于首次确认宽夹持面在电池外壳上的实际落点。现场确认后保留同一轮后视 RGB-D、TCP 与工具读数，在电池坐标系中保存夹持位姿。后续每次用当次后视重算电池中心、轴向和承托倾角，再变换到当前世界位姿。当前对照图的黄圈为尾侧过渡区候选，两侧宽夹持面的实际落点与基准后视仍待确认。 [左右候选对照](../../../real_robot_data/commissioning/20261208T075253.613042Z/contact_confirmation_view.png)

### 保持 80 mm 的换抓接近筛查

本轮保持用户确定的 80 mm 初拔。现场反馈约 85 mm 的退出量会加大电池尾端下倾，腕部跟随倾斜后更接近水平工作台。现有松爪量测中，尾部按钮下沉在约 85 mm 轮次为 6.94 mm，80 mm 轮次为 5.43 mm。以镜像接触点约束目标后，完全张爪接近的 729 个候选均未通过包络筛查。对两组实测端点包络插值，比较 3 种较小预开度下的 729 个候选，也未得到可用的张爪接近与闭爪组合。此项属于模型筛查，3 种中间开度未实机测量。本轮未新增动作，传统法二次换抓仍未首次成功。 [对称点约束筛查](../../../real_robot_data/commissioning/20261208T075253.613042Z/mirrored_grasp_screen.json) · [缩小预开度筛查](../../../real_robot_data/commissioning/20261208T075253.613042Z/partial_open_screen.json)

### 80 mm 承托位张爪接近

按用户要求保持 80 mm 初拔工况，先调整再换抓，若完成试夹则原位保持供用户观察。按左右镜像点和电池姿态执行张爪接近，世界 X 前进 60.99 mm、Z 抬高 6.23 mm，已停稳取得 3 组新的 RGB-D/TCP。观测点处指尖模型净空最小约 4.21 mm。后续候选夹持位在闭爪前段的模型包络与相邻结构测点重合，程序留在张爪观察位，回读 3/255。本轮未下发闭爪或拔出，首次稳定换抓尚待完成。 [张爪近景](../../../real_robot_data/commissioning/20261208T080821.590063Z/rgb/002.png) · [位姿与开度](../../../real_robot_data/commissioning/20261208T080821.590063Z/result.json)

[张爪接近源码](air3s_reset80_wide_pad_observation_20261208.py)

### 80 mm 承托位张爪直降

用户指出高位观察点无法夹持，并要求先到夹持位。先保持前后位置和腕部朝向，按已通过检查的短程张爪下降 4.92 mm，停稳采集 3 组 RGB-D/TCP。左右目标投影基于同一轮的左侧实测、后视中心面和已有右图交叉核对。当前停点的张爪模型最小余量约 3.50 mm，实际宽夹持面仍需向前与下降才能到达候选接触区。未下发闭爪。 [下降后候选点投影](../../../real_robot_data/commissioning/20261208T081217.554433Z/candidate_projection.png) · [位姿与开度](../../../real_robot_data/commissioning/20261208T081217.554433Z/result.json)

[张爪直降源码](air3s_reset80_open_pad_descent_20261208.py)

### 张爪停点轴向和实体指尖复核

在已张爪下降的停点复核轴向与横向。TCP 前进轴上扬 1.93°，本轮电池轴向量测上扬 1.92°。三帧以前端对称可见标记测打印指尖中线，候选接触对中点相对该中线的横向差中值 0.25 mm。实测对象为张爪时可见标记。对最终候选位的 4731 次评分中，最佳两指几何余量约 2.66 mm，当前未得到有效终点。本轮核对期间停留在张爪观察位。 [实体标记](../../../real_robot_data/commissioning/20261208T081217.554433Z/visible_fingertip_landmarks.png) · [轴向与中线复测](../../../real_robot_data/commissioning/20261208T081217.554433Z/descent_visual_axis_check.json) · [最终候选位筛查](../../../real_robot_data/commissioning/20261208T081217.554433Z/final_open_target_search.json)

### 80 mm 承托位张爪到位和夹持面修正

用户现场核对工作区，要求先到夹持候选位观察。保留在机保护，在局部预览路径调整几何筛查余量，选择比初始候选沿轴靠后 2 mm 的位置。前两次检查在发送运动前结束，后一预检有一处记录模块的导入遗漏，修正后重跑。执行张爪直线路径，实测前进 39.07 mm、下降 13.41 mm，单轴外力峰值 2.42 N，停稳拍摄。

现场观察到左侧间隙比右侧大、左侧夹持面低、两侧整体偏高。原几何使用 TCP 轴线与镜像候选估计左右关系，接近后未验收到实际宽夹持面，现场反馈优先用于调姿。执行两次张爪小调，横滚从 -2.88° 调至 -0.02°，累计下降 2.99 mm、向画面右 0.28 mm，轴向后收 1.74 mm。夹爪保持 3/255。实际两侧间隙及高度待用户复看，尚未合拢或拔出。 [首次到位读数](../../../real_robot_data/commissioning/20261208T082500.155647Z/result.json) · [前后对照](../../../real_robot_data/commissioning/20261208T083002.193137Z/before_after_fit.png) · [最后停点](../../../real_robot_data/commissioning/20261208T083002.193137Z/result.json)

### 现场第二次横移和降高

用户指出左侧间隙仍较大、两侧夹持面偏高。保留 80 mm 承托工况和已调平的横滚，张爪实测右移 0.44 mm、下降 2.64 mm，并后收 1.79 mm。前后 RGB-D 配准得到电池上表面特征相对机身特征的变化量约 0.24 mm，处于量测波动范围，未见电池改变承托位的证据。本轮保持张爪停稳，夹持面实际间隙和闭爪待验。 [调整前后对照](../../../real_robot_data/commissioning/20261208T083334.502672Z/before_after_fit.png) · [承托位置复核](../../../real_robot_data/commissioning/20261208T083334.502672Z/position_consistency.json)

### 80 mm 承托位原位闭爪接触检查

现场确认能通过紧配合空间后，以张爪状态右移 0.66 mm、下降 0.72 mm。到位误差 0.24 mm，超过当次 0.18 mm 停稳判据后按超时停机，随后以只读重新确认 IDLE 与张爪，并补采原始图。用户确认左右间隙相近，随后仅调整整体高度，实测下降 0.51 mm、横向跟踪差约 0.14 mm。

按用户指示原位低速、最低力设置分步闭爪。请求 108 时检测到接触，实际开度 104/255、gOBJ=2，故障字节 0x00。机械臂保持 IDLE，未下发拔出指令，留在接触状态供用户观察。该开度与 47 条成功 LfD 记录中 34 条的换抓回读相同。LfD 的力寄存器设置为 95，这次为 0。两片夹持面实体贴合、夹持稳定及成功后视基准待独立复核。 [右下修正读数](../../../real_robot_data/commissioning/20261208T084552.035631Z/stop_readback.json) · [降高后停点](../../../real_robot_data/commissioning/20261208T084708.052637Z/result.json) · [闭爪日志](../../../real_robot_data/commissioning/20261208T084935.841789Z/contact_events.jsonl) · [接触后图像](../../../real_robot_data/commissioning/20261208T084935.841789Z/rgb/002.png)

实机电池换抓在闭爪前分别复核两片实际宽夹持面相对电池的左右间隙、左右高差、整体高度和轴向。用当次图像核对应夹持面所在深度，记录 TCP 对中和实体夹持面对中两项结果。侧面被遮挡时保留状态为待核实，首次以侧视或现场确认匹配夹持面和外壳。首次实际贴合验收通过后保存同步后视与物体坐标夹持位姿，后续使用当轮后视重新求解。 [原位闭爪源码](air3s_reset80_stationary_first_contact_20261208.py)

### 80 mm 初拔后的换抓和完全脱仓

用户现场验收宽夹持面基本贴合。初始试夹略高，随闭爪实际落到外壳下方，最终保持 104/255。当前腕部前进方向与电池俯仰相差约 0.5°，未在导轨约束内转腕，始终保持当前夹持姿态并沿原导轨轴后拉。首先短拉 4.19 mm，夹爪读数稳定，腕部相机内电池标记移动小于 0.1 像素。

后拉到约 19.7 mm 时，高清标签跟踪丢失后停机。现场确认未滑移，重新取像并继续。后拉累计约 27.4 mm 时，标签跟踪报出转动并停机。用两个停点后视图核对电池尾部轮廓，主要尾部区域的图像相关度为 0.994、拟合旋转约 0.06°，说明停机时的局部纹理读数高估了转动。改用两处尾部区域跟踪并继续，从停点再后拉 17.36 mm。

换抓后 TCP 累计后退 44.80 mm。最终三组同步 RGB-D 量测仓口和电池尾部，用用户实测电池全长 118.35 mm 推算前端位置。较保守的轴向分离约 9.15 mm，电池完全越过仓口。机械臂 IDLE，夹爪回读 104/255、gOBJ=2，仍保持夹持，未执行回收放置。将闭爪前同步后视、接触后后视与用户验收的 TCP 变换关联，保存当前电池坐标系下的夹持参考。后视单视角在新样本的泛化与复现待单独验收。 [短拉日志](../../../real_robot_data/commissioning/20261208T085817.833449Z/motion_events.jsonl) · [标签跟踪中止](../../../real_robot_data/commissioning/20261208T085956.967474Z/motion_events.jsonl) · [最终保持图像](../../../real_robot_data/commissioning/20261208T090137.767176Z/final/rgb/002.png) · [脱仓量测](../../../real_robot_data/commissioning/20261208T090137.767176Z/exit_geometry.json) · [首轮成功后视基准](../../../real_robot_data/commissioning/20261208T090137.767176Z/successful_rear_grip_reference.json)

[起始短拉源码](air3s_reset80_finish_extraction_20261208.py) · [恢复拉拔源码](air3s_reset80_resume_finish_extraction_20261208.py) · [尾部跟踪最终路线源码](air3s_reset80_finish_tail_tracked_20261208.py) · [脱仓几何与后视基准复算](air3s_reset80_verify_full_extraction_20261208.py)

### 完全脱仓后保留搬运空间

用户现场确认电池已完全越过仓口，要求再留 10–20 mm 的移动空间。全图预检受桨叶位置变化影响而未下发动作。改用后部机身和电池尾壳两个稳定区域比对，通过后保持原抓取与腕姿沿直线再退 14.98 mm。停稳后的三组深度估计仓口与电池前端间约有 24.46 mm 的轴向间隙。夹爪在 104/255 保持接触，未松爪或执行回收放置。 [追加后退日志](../../../real_robot_data/commissioning/20261208T090628.462456Z/motion_events.jsonl) · [最终脱仓间隙](../../../real_robot_data/commissioning/20261208T090628.462456Z/exit_geometry.json) · [最终保持画面](../../../real_robot_data/commissioning/20261208T090628.462456Z/final/rgb/002.png)

[保持直线退离源码](air3s_reset80_after_exit_clearance_20261208.py) · [停点间隙复算](air3s_reset80_verify_after_exit_clearance_20261208.py)

## 完全脱仓后的白色亚克力板竖放

本轮现场程序从 `LFD/` 运行。上一轮成功换抓的 `T_battery_tcp_confirmed` 将电池平端和夹爪坐标关联。后续换落点时，先刷新支撑面、空位和邻近物体的观测，再重新计算悬停、直降及撤离路线。各落点均沿用高位转正、平端朝下直降、确认承托后松爪、竖直撤离。现场快照中标注的图像区域对应本轮白板，板子移位时需重新圈定测量区域。以下命令离线读取已量测的板面和最终反馈。

```bash
python3 -m json.tool ../real_robot_data/commissioning/20261208T092010.276521Z/board_target.json
python3 -m json.tool ../real_robot_data/commissioning/20261208T094048.125463Z/result.json
```

[搬运抬升](air3s_held_board_preview_20261208.py) · [高位竖直换姿](air3s_held_board_vertical_checked_20261208.py) · [板面量测源码](air3s_deposit_board_geometry_20261208.py) · [分级松爪及撤离源码](air3s_place_upright_on_acrylic_20261208.py) · [撤离后实拍](../../../real_robot_data/commissioning/20261208T094048.125463Z/placed/rgb/002.png)

现场规划默认仅读取机械臂并筛查，运行环境沿用 `.venv-teaching`。使用当次板面 RGB-D 配置和备用构型候选。历史运行目录用于核对，新的实机放置需要采集当前位姿和场景后重新生成输入。经检查才使用 `--execute`。当前默认连续直降，按板边及路径剩余净空接受有限横向跟踪误差，最多 3 mm。到板面后核对一次承托，再松爪、撤离并留图。 [本轮实机执行源码快照](../../../real_robot_data/commissioning/20261208T094048.125463Z/air3s_place_upright_on_acrylic_20261208.py)

```bash
export PYTHONPATH=.:../model_based/air3s/20261208_bilateral_contact_extraction:../model_based/air3s/20261208_shifted_station_alignment:../model_based/air3s/20261208_bilateral_latch_views:../model_based/air3s/20261207_continuous_partial_extraction:../model_based/air3s/20261207_continuous_partial_extraction/common
.venv-teaching/bin/python -B ../model_based/air3s/20261208_bilateral_contact_extraction/air3s_place_upright_on_acrylic_20261208.py -h
```

[高位换肘与直降计划](../../../real_robot_data/commissioning/20261208T093040.827499Z/plan.json) · [板面承托帧](../../../real_robot_data/commissioning/20261208T093908.307126Z/supported/rgb/002.png) · [原始运行日志](../../../real_robot_data/commissioning/20261208T094048.125463Z/motion_events.jsonl)

### 2026-12-09 复测

当轮 RGB-D 后视结合左右补拍和近景核对，执行一次张爪接近，原位闭到 105/255 并通过短拉检查。完整退仓估计间隙 25.90 mm。记录实际夹持变换与夹前后视原图，供后视单独定位验收。起始构型无法在关节余量内直降，先在高位换构型，再完成连续直降、承托松爪和竖直撤离。此轮结果覆盖有侧视辅助的传统旧电池取出与回收。 [实机细节](../../../PROJECT_STATUS.md) · [成功夹持变换](../../../real_robot_data/commissioning/20261209T061804.762709Z/successful_rear_grip_reference.json) · [放置读数](../../../real_robot_data/commissioning/20261209T064324.590087Z/result.json) · [撤离后实拍](../../../real_robot_data/commissioning/20261209T064324.590087Z/placed/rgb/002.png)

### 用当轮锁扣 RGB-D 计算闭爪高度

2026-12-09 复测时，第三轮闭爪目标 TCP 高度由 75.98 mm 降到 74.30 mm，相应的实际停点由 75.86 mm 降到 73.89 mm。目标变化来自把机身的后视配准高度变化直接作用于旧侧拍点云。现场观察尖端低于锁扣。新的规划入口按当前导轨建立坐标、从当轮两侧锁扣多帧配对 RGB-D 求公用接触高度，再用夹爪几何计算 TCP 目标。留存过往的标定、工具几何及机身特征参考。锁扣被遮挡时补当前视图。离线检查已用同轮左右视图求到共用接触区域，并核对历史侧拍输入新一轮时被拒绝。新的闭爪动作待下一次装回电池后验收。 [当轮高度规划](air3s_plan_current_latches_20261209.py) · [RGB-D 锁扣量测](air3s_current_latch_geometry.py)

在 `LFD/` 中沿用实机 `.venv-teaching` 和同目录上文的 `PYTHONPATH`。参数 `preparation` 是当前对齐后的后视快照，`--cycle-start` 是本轮开始时采集的快照，`--latch-observations` 是一个 JSON 文件。文件内用 `left`、`right` 两个对象分别给出 `capture`（相对该 JSON 目录或绝对路径）和 `polygon_uv`（实际按压面的像素多边形）。默认输出规划，加入 `--execute` 才执行张爪接近和闭爪。

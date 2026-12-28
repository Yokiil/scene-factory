# 从桌面照片生成与评测可交互 3D 场景

## 1. 识图、复核与保存布局（`assemble-photo`）

在项目根目录使用装有项目和 MuJoCo（`>=3.3,<3.4`）的 Python。下面的 `--infer` 会将照片发给已配置的多模态模型，默认最多两轮：首轮调用 `plan_photo` 输出完整实例框、角色与支撑关系；本地装配与物理沉降后，自动打包**原图、锚点局部 UV 标尺裁剪图、当前仿真视图、重投影中心偏差及物理审计报告**交给模型复核。用 `--photo-turns 1` 做单轮基线，`--photo-turns 3` 允许再修一次；`attempts.json` 保存各轮候选、指标与错误，`layout.json` 保存最优轮布局供离线确定性重放（`turn_progression` 记录首轮与选中轮对比）。支持 `--no-render` 在无离屏 OpenGL 环境下完成纯物理与 GLB 验收。

```powershell
python -m scene_factory assemble-photo --image .\photo.png --infer --output .\outputs\my_photo
```

已有 `generate` 多轮 Agent 模式同样可用（`edit_object` 支持 `move` / `remove` / `replace` 原位保内容物替换容器）。`--require-dynamic mug` 可重复指定必须可动的刚体名；`--allow-static` 仅放宽纯静态装饰场景的可动性要求，不放宽穿模检查，且静态场景 `training_eligible = False` 绝不进入 SFT 训练导出。

## 2. 本地确定性装配与五件套交付产物

示例实拍图保存在本地 `outputs/external_test_images`（Git 忽略）。`docs/photo_layouts/01..03.json` 是手工示范布局，用于离线确定性重放验收：

```powershell
python -m scene_factory assemble-photo --image outputs/external_test_images/03_real_cafe_multilayer_breakfast.png --layout docs/photo_layouts/03.json --output outputs/replay_03
```

每次运行统一输出标准五件套交付包：
- **`scene.xml`**：可独立由 MuJoCo 打开的自包含 MJCF，保留 `<freejoint/>` 可动刚体、多凸包内腔碰撞体、合理质量与拟合相机 `cam_overview`。
- **`scene.glb`**：自包含米制、Y 向上（glTF 2.0 标准）展示与编辑模型。库内网格资产直接从源 `.glb` 无损提取原始高细节几何、法线、`TEXCOORD_0` UV 与内嵌纹理贴图，并在节点 `extras` 中记录 `object_id`、`asset_id` 与 Z-up↔Y-up 变换契约；库外 `shape:box|ellipsoid|cylinder:WxDxH` 近似体支持 `material_crop` 单面原图色块贴图（减弱局部光照渐变）。导出后自动调用 `verify_glb_roundtrip` 从磁盘重读校验节点完整性与刚体中心对齐误差（`<= 2cm`）。
- **`comparison.png` 与 `views/`**：含同原图宽高比对照图 `comparison.png`，以及 `views/main.png`（主视角）、`views/left_30.png`（左偏 30°）、`views/right_30.png`（右偏 30°）、`views/topdown.png`（俯视）与 `views/reprojection_overlay.png`（三维刚体 2D 重投影框 vs 参考框对比叠层）。
- **`scene_graph.json`**：逐件记录资产来源（`library_mesh` vs `shape_proxy`）、二维框证据、尺度依据、世界位姿、支撑确认状态、可动性、置信度与未决项。
- **`quality.json`**：汇总 Physics Review V2 物理报告、相机内外参 `camera_params`、重投影 IoU/中心偏差/主锚点宽度占比误差/裁切告警 `reprojection`、GLB 回读核验 `glb_roundtrip` 以及粗略代理清单（若主要器皿/餐具仍使用 `shape:*` 粗代理则记入 `proxy_main_objects`，并将 `max_visual_grade` 封顶为 `"medium"`）。

## 3. 评测端隔离的纯图片盲测（`eval-photo`）

`docs/photo_eval_specs/01..03.json` 存放评测端专用标注（原图 SHA-256、关键实例与参考 2D 框、主盘宽度占比目标、可确认的 `on`/`inside` 关系、`verify_lift_separation` 独立抬升分离动作及不可确认遮挡白名单）。装配管线内置全通用的前景刚体主锚点优选、15 步 3D 针孔重投影宽度/中心闭环 `fit_camera`、`bbox_norm` 权威射线投影与视在尺度校准、主器皿 `shape:*` 自动网格升级、斜视角杯碟支撑拓扑归并及根部台面防穿模/弧面滚动摩擦真平衡落盘；评测器支持 `<=3` 跳有向物理传递支撑链（如 `food -> napkin -> plate`）与精确最大权二分图实例配对。

- **在线纯图片盲测**（严格隔离：模型仅接收原始 PNG 与通用任务指令，绝不接触 `photo_eval_specs` 或 `photo_layouts`；建议 `--runs 3` 每张图独立盲跑 3 次，所有失败运行均保留在分母与 `REPORT.md` 中）：
  ```powershell
  python -m scene_factory eval-photo --model gpt-6.2-sol --runs 3 --photo-turns 2 --output outputs/blind_eval
  ```
- **离线示范布局重放验收**：
  ```powershell
  python -m scene_factory eval-photo --layout-replay docs/photo_layouts --output outputs/replay_eval
  ```

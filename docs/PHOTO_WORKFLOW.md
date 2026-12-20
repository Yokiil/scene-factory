# 从桌面照片生成 3D 场景

## 1. 识图、复核与保存布局

在项目根目录使用装有项目和 MuJoCo 的 Python。下面的 `--infer` 会将照片发给已配置的多模态模型，可能产生费用。模型需要支持工具调用。默认最多两轮。首轮生成布局，本地装配后把原图、主体局部标尺、可用的模拟渲染、投影中心偏差及物理报告交给模型复核。若首轮装配失败，则反馈错误用于修复。用 `--photo-turns 1` 做单轮基线，`--photo-turns 3` 允许再修一次；底层网络重试另计。`attempts.json` 保存各轮候选和错误，`layout.json` 保存选中布局，可离线重放。每次测试建议用不同输出目录。

```powershell
python -m scene_factory assemble-photo --image .\photo.png --infer --output .\outputs\my_photo
```

已有 `generate` 多轮模式仍可用。加 `--image` 会生成对照和 GLB。`--require-dynamic mug` 可指定必须可动的物体名，可多次使用。`--allow-static` 适用于纯静态布景，静态结果不进入训练导出。旧版未带新验收记录的 Trace 也会被默认排除。

## 2. 本地装配与检查

下面的命令只读本地文件。示例图保存在开发机的 `outputs/external_test_images`，未纳入 Git。`docs/photo_layouts` 里的三个文件是手工标注，示范如何复现样片。这些图片没有用于测试在线模型识别率。

```powershell
python -m scene_factory assemble-photo --image outputs/external_test_images/03_real_cafe_multilayer_breakfast.png --layout docs/photo_layouts/03.json --output outputs/replay_03
```

`items` 按支撑顺序填写。网格资产和 `shape:ellipsoid:0.08x0.04x0.02` 等近似体可以混排，尺寸为米制全长。`surface_xy` 是相对支撑中心的米制偏移。`camera.anchor` 指向已放置的主体，`bbox_norm` 使用左上角为原点的归一化左右边界，按左、上、右、下排列。`azimuth_deg` 指定相机方位角（默认 -90° 正面，-45° 右前方），单个圆盘框不能确定方位角。圆形水平器皿可用长短轴估计俯角，其他形状建议给 `elevation_deg`。相机尺度依赖已知物体尺寸。

自动识图以 `bbox_norm` 或 `surface_uv` 为主。与主体共享支撑面的物体按透视射线求交，容器内物体使用归一化相对位置和凹腔联合排布。显式提供的手工 `surface_xy` 仍保留。近圆柱两直径相差不超过 2% 或 0.1 毫米时取均值。`--require-dynamic` 可重复指定，照片复核不能把已声明可动的对象冻结。`center_offsets_right_down` 是模拟几何中心相对模型自报图片框的归一化投影偏差，非人工真值或识别率。

`material_crop` 从原图提取一块材质贴到近似体，立式盒子贴局部 -Y 正面，其余近似体主要贴上表面。系统会减弱较大色块的亮度渐变，但不会恢复完全无阴影的纹理。贴图随 GLB 保存，分享前请核对裁剪区域。MJCF 使用简化颜色。桌面材质、隐藏面及食品轮廓均为估计。咖啡按固体近似，不做液体仿真。

## 3. 查看成品

- 用 Blender 导入 `scene.glb`，按物体名编辑。文件为米制、Y 向上。无限平面及透明碰撞代理不参与展示。原始资产的完整 PBR 材质未恢复。
- `scene.xml` 用于 MuJoCo，`scene_graph.json` 记录物体来源、变换和预期支撑。`comparison.png` 对比输入照片与 MuJoCo 渲染。`quality.json` 给出实际接触、未确认的支撑、近似体和物理检查状态。查看器必须有可用的离屏 GL 环境才能生成图片。
- `assemble-photo` 在无特殊报错但物理未通过、支撑未确认或交付不完整时返回 2。物理通过不代表视觉合格。默认训练导出只认证物理结果，不认证外观。

静态交叉检查针对独立固定结构的可碰撞几何，忽略同一固定结构内部；默认穿透阈值为 5 毫米。支撑关系根据最后 8 步中至少一半采样出现的受力接触及法线方向判定。`--allow-static` 只放宽纯静态任务的可动性要求，不放宽穿模检查。旧轨迹不具备新版物理审计标记，需要重新验证。

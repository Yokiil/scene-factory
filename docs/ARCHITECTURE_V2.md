# SceneFactory v2 架构说明

SceneFactory v2 是一个极简、独立、对 AI 友好可读的 **Scene-to-MJCF 引擎与单图三维场景装配器**：

> **输入「图片 + 文字」或「单张真实桌面照片」→ VLM/LLM 多轮工具自纠（或 1~3 轮照片布局反解复核）+ MuJoCo 客观物理裁判（Physics Review V2）→ 快速低成本输出高保真 MuJoCo XML、自包含米制 `scene.glb` 预览、Random 布局变体与可直接用于后训练的防作弊原生 Trace。**

---

## 核心设计原则

1. **场景生成与仿真执行彻底解耦**
   - `scene_factory/` 核心（`dependencies = []` 零必装第三方依赖）专注生成高保真、物理稳定、可随机化的 MuJoCo XML 与米制 Y-up `scene.glb` 展示包，对外通过 13 个 CLI 子命令、Python SDK 与 8 个标准 MCP 工具暴露给任意外部 Agent。
   - 机器人动态控制、轨迹回放、VLA 策略、Isaac 机械臂执行、Web 队列全部封存在 [`archive/v1/`](../archive/v1/README.md)，与核心零耦合。
2. **真 Agent + 严格物理防作弊门禁（可转高质量后训练 Trace）**
   - 不做“出一个 bad case 就焊死一段代码拦截”的脆弱规则树；提供 `full`（10 个正交工具闭环）与 `naked`（仅 `write_xml`/`edit_xml` 裸写快车道）双模式，以及面向单张桌面照片的 `assemble-photo` 受控复核管线。
   - **客观物理审计 V2（`physics_review_version = 2`）**：统一拦截零自由刚体静态退化、删 `<freejoint/>` 作弊、零步预览、禁用重力/碰撞、独立静态体穿模（`>5mm`）及未确认有向受力支撑；每一次运行自动落盘 `trace.json`（`scene_factory.agent_trace.v2`），仅认证 `training_eligible = True` 的真实物理稳定样本进入 `scene-factory export-sft` 后训练导出。
3. **Cordis 风格插件微内核管理约束的“准入与退出”**
   - 所有提示词引导或技术护栏均挂载在 `scene_factory/cordis/` 的可逆 `PluginScope` 内，由 [`config/cordis.toml`](../config/cordis.toml) 声明启用/退出。
   - 优先使用 `prompt_injection` 插件引导 Trace，而非代码硬拦截；每个插件强制标注 `added_for_model` 与 `exit_criteria`，模型升级后一键设 `enabled = false` 或 `--no-plugins` 即可退出旧约束，直接吃满模型红利。

---

## 系统分层与数据流

```mermaid
flowchart LR
    IN["图文输入 / 单张桌面照片"] --> AG["core/agent.py · photo.py\n多轮 VLM 循环 / 锚点透视反解复核"]
    CD["cordis/kernel.py\ncordis.toml 可逆插件准入/退出"] -. "prompt_injection / hooks" .-> AG
    AG --> TL["core/tools.py\n10 个核心工具"]
    TL --> AS["core/assets.py + glb.py + mjcf.py\n48 有效资产 / 43 网格 / 9 凹腔 / shape:* 代理"]
    TL --> VF["core/verifier.py + preview_glb.py\nPhysics Review V2 + 6-DoF 沉降 + PNG/GLB 导出"]
    TL --> RD["core/randomizer.py\n原地 MjModel Patch + 退火 Gibbs 随机化"]
    VF -- "客观物理事实 + UV 标尺/渲染图回传" --> AG
    AG --> OUT["scene.xml + scene.glb + comparison.png\nvariants/*.xml + trace.json"]
    OUT --> SFT["core/trace.py\ntraining_eligible 门禁 -> SFT/RL JSONL"]
    TL --> MCP["plugin_api/mcp_server.py\n8 个标准 MCP 工具入口"]
```

---

## 目录一览（`scene_factory/` 共 32 个 Python 模块）

| 路径 | 职责 |
| :--- | :--- |
| `scene_factory/core/agent.py` | 原生多模态多轮 Agent 主循环（`full` / `naked` 双模 + 过期渲染帧自动折叠 + 照片交付打包） |
| `scene_factory/core/llm.py` | 零依赖 OpenAI-compatible 多模态（图文）+ Tool Calling 客户端 |
| `scene_factory/core/tools.py` | **10 个核心工具**：`search_assets` / `insert_asset` / `edit_object` / `configure_camera` / `inspect_image_crop` / `settle_scene` / `write_xml` / `edit_xml` / `verify_xml` / `randomize_xml` |
| `scene_factory/core/assets.py` | 管理 `registry.jsonl`（51 条记录 / **48 个有效资产** / **43 个高精度网格** / **9 个凹腔容器**）与 `shape:*` 内联代理，生成 MJCF 片段 |
| `scene_factory/core/glb.py` | 零依赖二进制 `.glb` 解析、按色聚类减面、2.5D 凹腔提取与四级碰撞分解（`decomp_glb` / `coacd` / 径向凹器皿楔块 / 贪心体素盒） |
| `scene_factory/core/image_ops.py` | 纯标准库 RFC 2083 PNG 编解码、ROI 双线性裁剪放大与相机对齐 `[-1, +1]` UV 标尺叠加 |
| `scene_factory/core/photo.py` | 单张桌面照片转 3D 场景管线：圆盘锚点相机拟合、射线—支撑面透视投影、1~3 轮 UV 标尺视觉复核与 `quality.json` / `comparison.png` 打包 |
| `scene_factory/core/preview_glb.py` | 将可见 MuJoCo 几何导出为自包含米制 Y-up `scene.glb`（48° 折痕角法线平滑 + `material_crop` 原图色块单面贴图） |
| `scene_factory/core/mjcf.py` | 基础 XML 骨架、相机位姿计算、片段合并、内容寻址增量片段缓存 `FragmentCache` |
| `scene_factory/core/verifier.py` | 客观 MuJoCo 物理裁判 V2（5mm 穿透容差、独立静态体穿模审计、有向受力支撑确认、3 阶段 6-DoF `settle_xml_poses` 与无头安全离屏渲染） |
| `scene_factory/core/randomizer.py` | 单次编译原地 `MjModel` Patch + 联合/逐坐标退火 Gibbs 双阶段高密度无碰撞随机化器 |
| `scene_factory/core/trace.py` | 后训练 `agent_trace.v2` 录制与强制校验 `physics_review_version >= 2` & `training_eligible` 的 `export_sft_jsonl` 导出 |
| `scene_factory/core/eval_baseline.py` | 裸跑 vs 提示 vs 完整 Agent 的 5 阶 19 题（含凹盘拼盘与深碗斜靠餐具）碰撞率、几何合理性与 S-Space 方位对齐评测基准 |
| `scene_factory/cordis/` | 可逆插件微内核（`kernel.py` / `loader.py`）与三枚内置插件：`prompt_hints.py`、`spatial_check.py`、`xml_guard.py` |
| `scene_factory/plugin_api/mcp_server.py` | 零依赖标准 MCP (JSON-RPC 2.0 stdio) 服务端，暴露 **8 个工具**（含 `import_glb_asset`、`export_scene_glb`、`assemble_photo_scene`） |
| `scene_factory/spatial/` | `geometry.py`（解析球/圆柱有向距离 + 15 轴 OBB SAT + S-Space 投影）、`benchmark.py`（3 级 Minimal-Pair 生成器）、`sspace_probe.py`（6D 盒探针与激活引导） |
| `scene_factory/studio/server.py` | Precision 3D Studio 零构建依赖交互式三维工作台后端与 Three.js 前端资源 |
| `scene_factory/cli.py` | **13 个 CLI 子命令**：`generate` / `assemble-photo` / `eval-baseline` / `verify` / `randomize` / `assets` / `import-glb` / `plugins` / `export-sft` / `spatial-check` / `benchmark-xml` / `studio` / `mcp` |
| `archive/v1/` | 完整封存的旧版 `main`（v1 物理沙盒、Isaac 后端、精细装配、Web 与历史文档/测试） |

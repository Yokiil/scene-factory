<div align="center">

<img src="docs/images/logo.svg" alt="SceneFactory Logo" width="96" height="96" />

# SceneFactory

**Zero-Heuristic Scene-to-MJCF Engine · Analytical SE(3) + 3D OBB Solver · Reversible Cordis Governance · In-Place Randomizer**

面向具身智能仿真的低成本图文转 MuJoCo MJCF 自主智能体与确定性几何增广引擎

[![Version](https://img.shields.io/badge/Version-0.2.0%20(v2)-0ea5e9?style=flat-square)](CHANGELOG.md)
[![CI](https://img.shields.io/github/actions/workflow/status/Yokiil/scene-factory/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Yokiil/scene-factory/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B%20·%20Zero%20Core%20Deps-16a34a?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo%203.3%20%2B%20Offscreen%20GL-2563eb?style=flat-square)](scene_factory/core/verifier.py)
[![MCP](https://img.shields.io/badge/Protocol-MCP%20JSON--RPC%202.0-7c3aed?style=flat-square)](scene_factory/plugin_api/mcp_server.py)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)

[关键实证总览](#关键实证指标总览) · [Why SceneFactory](#项目定位why-scenefactory) · [核心创新与能力体系](#核心创新与能力体系) · [双模生成与几何治理流程](#双模生成与空间几何治理流程) · [系统架构](#系统架构) · [实证 Benchmark](#实证-benchmark-结果) · [界面与场景预览](#界面与生成场景预览) · [CLI 与 MCP 接入](#cli-命令与-mcp-协议接入) · [本地开发与验证](#本地开发与验证) · [文档索引](#文档与实证报告索引)

</div>

---

## 关键实证指标总览

| 维度 | 核心机制与模块 | 实测基线与对照结论 | 验证环境 |
| --- | --- | --- | --- |
| **v2.0 · 纯文件编辑裸跑 vs 完整闭环实证（4 阶 16 题 · 96 轮真实生成；基准现已扩至 5 阶 19 题）** | **零启发式双模内核 + 单图转 3D 复核管线**（[`agent.py`](scene_factory/core/agent.py) · [`photo.py`](scene_factory/core/photo.py) · [`tools.py`](scene_factory/core/tools.py) · [`eval_baseline.py`](scene_factory/core/eval_baseline.py)）：`naked` 模式仅暴露 `write_xml` / `edit_xml`（零仿真判断、零插件拦截）vs `full` 模式 **10 核心工具**闭环 + `assemble-photo` 锚点相机拟合与 UV 标尺复核 + **多轮过期渲染帧自动折叠**（详见 [96 场景实测报告](docs/BASELINE_EVALUATION.md) 与 [单图工作流](docs/PHOTO_WORKFLOW.md)） | **强推理模型 `gpt-6.2-sol`**：纯裸跑 `G0` 编译通过 **`100.0% (16/16)`** · `t=0` 碰撞率 **`0.0%`**（`>1mm` 严苛阈值仍为 **`0/16`**）· 图文 `S-Space` 方位一致率 **`100.0% (61/61)`** · 平均 **`2.12` 轮**，较 `G2` 省 **`87.9%`** 输入 Token（`79.7k` vs `660.6k`）<br/>**轻量模型 `deepseek-v4.1-flash`**：`G0` 裸跑因 MJCF Schema 幻觉编译率仅 **`62.5% (10/16)`**，接入无拦截 `G2` 闭环后跃升至 **`100.0% (16/16)`** 编译通过与 **`93.8% (15/16)`** 几何合理；同时精准捕获 **`32.8%`** 斜视景深轴（`Y` 轴）镜像反转盲区 | `gpt-6.2-sol`<br/>`deepseek-v4.1-flash-1017`<br/>MuJoCo `3.3.7` · 5 阶 19 题 |
| **零渲染纯 XML 运动学求解与 S-Space 空间探针 v2** | **静态三维几何引擎**（[`geometry.py`](scene_factory/spatial/geometry.py) · [`benchmark.py`](scene_factory/spatial/benchmark.py) · [`sspace_probe.py`](scene_factory/spatial/sspace_probe.py)）：免物理引擎、免 GPU 渲染，直接解析 `<default class>` / `childclass` 继承链、`<worldbody>` 静态构件、嵌套 `SE(3)` 变换与**解析球/圆柱有向距离 + 15 轴 `3D OBB/SAT`**，输出相机系 `S-Space`（`horizontal` / `vertical` / `distance`）投影 | 完整解剖 14 份未通过 MuJoCo 语法编译的裸跑 XML（实测内部三维 OBB 碰撞率 **`0.0%`**，100% 定位至标签层级与属性幻觉）<br/>生成 **4 级难度 Minimal-Pair 空间基准 v2**（含多尺度凹腔 `level4`、连续坐标回归、纵向参考系消歧、`compact_xml` 与 `<2cm` Near-Tie 去噪掩码）· 支持 `6D` 隐状态盒探针、Procrustes $R^2$ 对齐与右逆激活干预 $\Delta h = B\Delta p$ | Python `3.12` 纯标准库<br/>零第三方运行时依赖<br/>MuJoCo 接触距离交叉核验 |
| **零依赖 GLB 凹腔资产管线与退火 Gibbs 随机化** | **确定性几何增广与片段寻址**（[`glb.py`](scene_factory/core/glb.py) · [`assets.py`](scene_factory/core/assets.py) · [`randomizer.py`](scene_factory/core/randomizer.py) · [`mjcf.py`](scene_factory/core/mjcf.py)）：注册表 `51` 条记录 / **`48` 项有效刚体资产**（含 **`43` 项高精度多部件网格 `geometry.json`** 与 **`9` 项 2.5D 凹腔容器**）+ `shape:*` 内联代理 + 单次编译 `MjModel` 原地覆写与退火 Gibbs 采样 | 批量随机变体仅需 **`native_compiles = 1`** 次原生编译，联合扰动 + 逐坐标退火 Gibbs 双阶段突破高密托盘指数级拒绝瓶颈<br/>自动提取开放器皿凹腔并支持 `pack_inside` / `lean_on` 6-DoF 沉降烘焙 · 内置**有向支撑台面边界防越界约束** | MuJoCo 原地内存 Patch<br/>纯 Python OBB 无引擎回退<br/>跨种子 `SHA-256` 100% 可复现 |
| **Cordis 可逆微内核、Physics V2 门禁、Studio 与多协议交付** | **全栈解耦交付面**（[`cordis/`](scene_factory/cordis/) · [`verifier.py`](scene_factory/core/verifier.py) · [`preview_glb.py`](scene_factory/core/preview_glb.py) · [`eval_photo.py`](scene_factory/core/eval_photo.py) · [`studio/`](scene_factory/studio/) · [`mcp_server.py`](scene_factory/plugin_api/mcp_server.py)）：LIFO `PluginScope` 治理 · Physics Review V2 + 独立抬升分离验证 · 保留源资产原始 UV/纹理的米制 Y-up `scene.glb` 导出与回读核验 · **14 子命令 CLI** & **8 工具 MCP** | 所有提示词注入与安全护栏强制声明 `added_for_model` 与 `exit_criteria`，支持 `--no-plugins` 一键退出<br/>`training_eligible` 严格拦截零动态体/零步预览/静态穿模混入 SFT 数据 · `eval-photo` 隔离真值评测完整度/重投影构图/关系/抬升分离 · 全套 MuJoCo `3.3.7` 集成测试与独立 Wheel（含全部 43 组网格）冒烟测试 **100% 通过** | Ubuntu 24 (`xvfb` + `GL=disable`)<br/>Windows Python `3.12`<br/>GitHub Actions 双流水线 |

---

## 项目定位：Why SceneFactory

SceneFactory v2 从早期重耦合的集成式物理沙盒（已完整封存于 [`archive/v1/`](archive/v1/README.md) 与独立分支 `v1-archive`）彻底重构为**极简、独立、可审计的 Scene-to-MJCF 编译器与空间几何引擎**：像 Docker 构建容器镜像一样，只专注做好**“图文输入 → 高保真物理稳定 MuJoCo XML + 确定性随机变体 + 后训练原生轨迹”**这一件事。

| 维度 | 传统仿真场景脚本 / 硬拦截工作流 | SceneFactory v2 |
| --- | --- | --- |
| **职责边界与仿真解耦** | 场景生成与机械臂控制、特定仿真器 API、任务状态机死锁在同一单体仓库，外部 Agent 无法复用 | **彻底解耦**：核心零第三方依赖，输出标准自包含 MJCF XML 与保留源纹理的米制 Y-up `scene.glb`，通过 14 子命令 CLI / Python SDK / **8 工具 `MCP`** 随插随用 |
| **模型演进与约束治理** | 出一个 bad case 就焊死一段正则或坐标拦截函数，流程沦为脆弱规则树，底座模型升级也吃不到红利 | **真 Agent + Cordis 可逆微内核**：`full` 开放 **10 个正交工具**（`naked` 收敛至 2 个编辑原语）；提示与护栏按 `PluginScope` 热插拔，达标一键退出 |
| **几何诊断速度与容错** | 每次检查必须拉起完整物理仿真与离屏 GPU 渲染；一旦 XML 存在细微语法错误便直接崩溃，无几何反馈 | **毫秒级零渲染 `SE(3) + 解析球/柱 + 3D OBB/SAT` 静态预检**：无需引擎与 GPU，即使存在非致命 Schema 错误仍能精确解算三维穿模与悬空 |
| **跨模态空间方位一致性** | 仅依赖物理引擎判定“不穿模、不掉地”，对参考图前后景深（`Y` 轴）整体镜像颠倒完全失明 | **物理静置 + 相机系 `S-Space` + 圆盘锚点透视反解**：同步校验相机视角左右/高低/远近序列与照片锚点重投影偏差 |
| **多轮视觉上下文开销** | 每轮 `verify` 渲染图全量堆入历史消息，8~10 轮后请求体膨胀至数 MB 触发网关 TLS 断流且 Token 暴涨 | **双模分流 + 过期渲染帧自动折叠**：强模型走 2 轮裸写快车道（省 `88%` 输入 Token）；多轮闭环仅保留最新渲染视图，历史自动折叠为轻量引用 |
| **随机增广与后训练数据** | 每次随机采样重新拼接并编译整份 XML；运行日志与特定业务规则缠绕，且易混入全静态作弊样本 | **单次编译原地 Patch + 退火 Gibbs 采样**；自动产出 [`agent_trace.v2`](scene_factory/core/trace.py)，经 **Physics Review V2 (`training_eligible`)** 防作弊门禁导出高质量 SFT/RL JSONL |

---

## 核心创新与能力体系

### 1. 零启发式双模自主内核与多轮视觉载荷折叠（`scene_factory/core`）

- **零特判多轮多模态主循环**：[`agent.py`](scene_factory/core/agent.py) 移除一切类别白名单、硬编码槽位枚举与流程拦截器，支持任意 OpenAI-compatible 多模态（图像 + 文本）工具调用端点（[`llm.py`](scene_factory/core/llm.py) 自动完成根域名 `/v1/chat/completions` 归一化、指数退避容错重试、思考模型 `reasoning_content` 同轮回传与异常日志密钥自动脱敏）。
- **按模型能力分流的 `full` / `naked` 双运行模式与单图复核管线**：[`tools.py`](scene_factory/core/tools.py) 定义 **10 个正交核心工具**（`search_assets`、`insert_asset`、`edit_object`、`configure_camera`、`inspect_image_crop`、`settle_scene`、`write_xml`、`edit_xml`、`verify_xml`、`randomize_xml`）；开启 `--mode naked` 时严格收敛工具面至最基础文件编辑原语 `("write_xml", "edit_xml")`，为旗舰推理模型提供 **2 轮直出、节省 88% 输入 Token** 的极速生产通道；针对真实桌面照片，[`photo.py`](scene_factory/core/photo.py) 与 [`image_ops.py`](scene_factory/core/image_ops.py) 提供圆盘锚点相机拟合、射线—支撑面透视求交、纯标准库 PNG `[-1, +1]` UV 标尺裁剪及 1~3 轮视觉复核，并由 [`preview_glb.py`](scene_factory/core/preview_glb.py) 同步导出带 `material_crop` 色块贴图的米制 Y-up `scene.glb` 与 `comparison.png`。
- **多轮过期离屏渲染帧自动折叠（Superseded Render Compaction）**：在长程自纠闭环中，每当新一轮 `verify_xml` 产出最新多视角 PNG 渲染图时，[`agent.py`](scene_factory/core/agent.py) 自动将历史轮次已过期的 `data:image/png;base64,...` 大载荷从实时请求上下文中折叠剥离，仅保留初始参考图与当前最新渲染视图（同时在本地 `trace.json` 完整保留每轮 `sha256` 图像引用），彻底消除长程多模态请求触发反向代理体积超限（TLS EOF）的问题。

### 2. Cordis 可逆插件微内核与约束生命周期治理（`scene_factory/cordis`）

- **可逆 `PluginScope` 与 LIFO 干净卸载**：[`kernel.py`](scene_factory/cordis/kernel.py) 与 [`loader.py`](scene_factory/cordis/loader.py) 实现轻量响应式钩子注册表（`on_prompt`、`on_before_tool`、`on_after_tool`、`on_after_verify`）。所有约束插件在独立作用域中挂载并注册析构回调，`unmount` 或 `--no-plugins` 时按后进先出（LIFO）顺序 100% 还原运行时状态，零残余副作用。
- **强制准入/退出契约（Admission & Exit Governance）**：[`config/cordis.toml`](config/cordis.toml) 要求每个插件显式登记 `added_for_model`、`purpose` 与 `exit_criteria`，随仓内置三枚标准可退插件：
  - [`prompt_hints.py`](scene_factory/cordis/plugins/prompt_hints.py)（`mjcf_prompt_hints`）：感知当前 `naked` / `full` 模式与图文状态，按需注入半长（half-extent）支承计算、`<worldbody>` / `texrepeat` Schema 规范及斜视相机景深 $+Y$ 极性指引；
  - [`spatial_check.py`](scene_factory/cordis/plugins/spatial_check.py)（`xml_spatial_hint`）：监听 `write_xml` / `edit_xml` / `insert_asset` 实时工作区 XML，零渲染输出解析穿模轴向深度、悬空间隙与 `camera_sspace_order`（相机系左右/前后物体序列）；
  - [`xml_guard.py`](scene_factory/cordis/plugins/xml_guard.py)（`xml_safety_guard`）：全量覆盖 `write_xml` 与 `edit_xml`，提示非有限数值（`NaN`/`Inf`）并硬阻断外部绝对路径或 `../` 目录穿越引用。

### 3. 零渲染纯 XML 运动学求解器（`SE(3) + 3D OBB/SAT`）与 `S-Space` 探针（`scene_factory/spatial`）

- **完整 MJCF 继承链与世界系有向包围盒解析**：[`geometry.py`](scene_factory/spatial/geometry.py) 纯标准库直接解析 MuJoCo XML 中的多层 `<default class="...">` 与 `<body childclass="...">` 属性继承、`<worldbody>` 静态构件、内联网格顶点包络、`fromto` 胶囊/圆柱段以及任意层深父子嵌套旋转（`quat` / `euler` / `axisangle`），精确构建每个几何体的世界系 `GeomOBB`。
- **解析球/圆柱有向距离、15 轴三维分离轴定理（SAT）与旋转支撑面包含判定**：对球体与直立圆柱/盒子提供精确闭式有向距离（消除圆形器皿方形 OBB $(\sqrt{2}-1)r$ 对角线假阳性穿模），其余任意旋转体在 15 条候选分离轴（$3 + 3 + 9$ 叉积轴）上计算精确穿透深度与最小平移分离向量（MTV），并通过 `geom_contains_xy` 校验倾斜/旋转台面有向边界及器皿沿斜靠支撑。
- **对接 `mirros-lab/s-space` 的基准生成与隐状态干预算法**：[`benchmark.py`](scene_factory/spatial/benchmark.py) 自动构建三级难度（平铺原语 / 三层父子嵌套反捷径 / 旋转多凸包资产）Minimal-Pair 数据集及精确字符级 `xml_name_spans`；[`sspace_probe.py`](scene_factory/spatial/sspace_probe.py) 实现岭回归 6D 空间盒探针（中心 + 半长）、视觉与 XML 空间轴正交 Procrustes $R^2$ 子空间对齐度及右逆最小范数激活编辑向量计算。

### 4. 零依赖 GLB 凹腔资产管线与两阶段退火 Gibbs 随机化引擎（`glb` · `assets` · `mjcf` · `randomizer`）

- **中英双语检索、零依赖 GLB 解析与凹腔容器资产库**：[`assets.py`](scene_factory/core/assets.py) 与 [`glb.py`](scene_factory/core/glb.py) 管理 [`data/assets/registry.jsonl`](data/assets/registry.jsonl) 中 **51 条注册记录 / 48 项有效资产**，其中 **43 项携带经 `SOURCE.json` SHA-256 锁定的高精度多部件网格 `geometry.json`**（含全部 4 项 YCB 扫描资产 `bowl_001`、`plate_001`、`knife_001`、`mug_001`、Poly Haven CC0 家具餐厨及程序化甜点），通过 2.5D 高度场四向包络自动识别 **9 项开放凹腔容器（`cavity`）** 并生成径向斜切凸楔块碰撞体，同时支持库外物体 `shape:box|ellipsoid|cylinder:WxDxH` 内联代理与 `import-glb` 外部模型一键入库；[`mjcf.py`](scene_factory/core/mjcf.py) 的 `FragmentCache` 以资产几何哈希寻址缓存 MJCF 子树。
- **单次编译原地 `MjModel` 随机化与退火 Gibbs 高密采样**：[`randomizer.py`](scene_factory/core/randomizer.py) 仅调用 **1 次** `MjModel.from_xml_string`，原位覆写位姿/质量/摩擦并执行 `mj_setConst + mj_resetData + mj_forward` 筛查穿透；结合快速联合扰动与逐坐标退火 Gibbs 回退采样（`1.0 -> 0.5 -> 0.2`），在高密托盘/分格盒中保持高通过率与支撑边界留存。

### 5. Physics Review V2 防作弊裁判、6-DoF 沉降与后训练轨迹导出（`verifier` · `trace` · `eval_baseline`）

- **跨平台稳健 MuJoCo 物理审计 V2 与准静态沉降**：[`verifier.py`](scene_factory/core/verifier.py)（`physics_review_version = 2`）按 `5mm` 容差执行初始/静置穿透测量、独立固定结构 `mj_geomDistance` 穿模审计（`static_overlaps`）、末 8 步窗口真实受力有向支撑确认（`support_pairs`）、动态刚体防冻结/防零步预览审计及无头安全离屏 PNG 渲染；配套 `settle_xml_poses` 3 阶段 6-DoF 准静态沉降烘焙器皿盛放与斜靠平衡位姿。
- **5 阶 19 题离线评测与防作弊 SFT JSONL 流水线**：[`eval_baseline.py`](scene_factory/core/eval_baseline.py) 将生成期与评测期严格隔离（含 Tier 1~4 冻结 96-run 基准及 Tier 5 凹盘拼盘/深碗斜靠木勺跨模态任务）；[`trace.py`](scene_factory/core/trace.py) 强制要求 `training_eligible = True` 与分数门槛（如 `--min-score 0.8`），杜绝纯静态退化或未验证轨迹混入 SFT / RL 训练数据。

### 6. Precision 3D Studio 工作台与零依赖 MCP 协议服务（`studio` · `plugin_api`）

- **零构建依赖交互式三维工作台**：[`studio/server.py`](scene_factory/studio/server.py) 与内置 Three.js 视口（[`viewer.js`](scene_factory/studio/static/viewer.js)）提供实时 `3D 视口 / MuJoCo 离屏渲染 / XML 源码` 三态舞台，原生支持 `<default class>` 继承、`<material>` 着色、3D OBB 红色穿模包络框与分离轴箭头、嵌套 `SE(3)` 局部坐标轴架、多轮 Trace 回放、一键 `scene.glb` 导出、随机变体画廊、SFT 准入校验及 Cordis 插件热开关。
- **标准 JSON-RPC 2.0 `MCP` 服务端（8 工具）**：[`mcp_server.py`](scene_factory/plugin_api/mcp_server.py) 基于纯标准库 `stdio` 暴露 `search_assets`、`import_glb_asset`、`compose_assets_xml`、`spatial_check_xml`、`verify_mujoco_xml`、`randomize_mujoco_xml`、`export_scene_glb` 与 `assemble_photo_scene` 八大工具，可直接挂载至 Claude Code、Cursor、Codex 或自研 Agent 框架。

---

## 双模生成与空间几何治理流程

> 支持**强模型极速裸写快车道（`mode="naked"`）**与**多模态物理/视角自纠闭环（`mode="full"`）**双轨运行：Cordis 插件通过可逆 `PluginScope` 动态挂载；多轮闭环自动折叠过期 base64 渲染图控制带宽；生成产物经零渲染 `SE(3)+OBB` 与 MuJoCo 静置验证后，进入单次编译原地随机化与后训练 Trace 归档。

```mermaid
flowchart LR
    IN["图文多模态输入\nPrompt + Reference PNG"] --> CORDIS{"Cordis 可逆插件层\nconfig/cordis.toml\n--no-plugins 一键全退"}
    CORDIS -->|"mode='naked'\n强推理模型快车道"| NAKED["纯文件编辑原语\nwrite_xml · edit_xml\n2.1 轮直出 · 省 88% 输入 Token"]
    CORDIS -->|"mode='full' / assemble-photo\n多模态自纠与照片复核闭环"| FULL["10 核心工具循环\nsearch/insert/edit_object/settle\ncrop_uv · configure_camera · verify"]

    FULL --> SPATIAL["零渲染 XML 静态预检\nSE(3) + 解析球/柱 + 3D OBB/SAT\nS-Space 左右/前后序列"]
    SPATIAL --> MJ["MuJoCo Physics Review V2\n5mm 穿透 · 静态穿模 · 有向支撑\n多机位 PNG + Y-up scene.glb"]
    MJ --> COMPACT{"过期渲染帧自动折叠\n仅保留当前轮最新视图\n历史转为 sha256 引用"}
    COMPACT -->|"存在语法/穿模/方位偏差"| FULL

    NAKED & COMPACT --> OUT["物理稳定 scene.xml + scene.glb"]
    OUT --> RAND["原地 MjModel + Gibbs 随机化\nnative_compiles = 1\neuler 归一化 + 台面防越界"]
    OUT & RAND --> TRACE[("防作弊后训练轨迹库\ntraining_eligible 门禁\nexport-sft -> SFT/RL JSONL")]

    classDef fast fill:#ecfdf5,stroke:#10b981,color:#064e3b;
    classDef loop fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a;
    classDef check fill:#fffbeb,stroke:#f59e0b,color:#78350f;
    classDef store fill:#f5f3ff,stroke:#8b5cf6,color:#4c1d95;
    class IN,CORDIS,NAKED,OUT fast;
    class FULL,COMPACT,RAND loop;
    class SPATIAL,MJ check;
    class TRACE store;
```

---

## 系统架构

> 清晰解耦的五层架构：核心包零第三方运行时依赖，向上同时服务交互式 Web 3D 工作台、CLI 批处理评测与外部 `MCP` 客户端，向下兼容无引擎纯几何分析与完整 MuJoCo 物理仿真（旧版 v1 沙盒完全隔离于 `archive/v1/`）。

```mermaid
flowchart TB
    subgraph L1["1 · Client Surfaces & External Protocol Hosts"]
        STUDIO["Precision 3D Studio Web Workbench\nThree.js 3D OBB/SE(3) 视口 · MuJoCo 渲染对比 · GLB 导出 · Trace 时间线 · Cordis 热开关"]
        CLI["scene-factory CLI (14 Subcommands)\ngenerate · assemble-photo · eval-photo · eval-baseline · verify · randomize · import-glb · spatial-check · benchmark-xml · export-sft"]
        MCP["Zero-Dep MCP Server (JSON-RPC 2.0 stdio · 8 Tools)\nsearch_assets · import_glb_asset · compose_assets_xml · spatial_check_xml · verify_mujoco_xml · randomize_mujoco_xml · export_scene_glb · assemble_photo_scene"]
    end

    subgraph L2["2 · Zero-Heuristic Agent Loop, Photo Pipeline & Reversible Cordis Microkernel"]
        AGENT["SceneAgent, Photo Reconstructor & OpenAI-Compatible Multimodal Client\nfull (10 tools) / naked 双模 · 圆盘锚点相机拟合与 UV 标尺复核 · 过期渲染帧自动折叠"]
        KERNEL["CordisContext & Disposable PluginScope (LIFO Teardown)\nmjcf_prompt_hints · xml_spatial_hint (OBB + S-Space) · xml_safety_guard"]
    end

    subgraph L3["3 · Zero-Render Spatial Geometry & S-Space Engine"]
        GEOM["Analytical MJCF SE(3) + Sphere/Cylinder + 3D OBB/SAT Solver\ndefault/childclass 继承 · worldbody 静态件 · 旋转台面有向包含 · 相机系 S-Space 投影"]
        SSPACE["S-Space Benchmark & Inner-Programming Probes\n3-Level Minimal Pairs · 6D Ridge Box Probe · Procrustes R2 · Right-Inverse Steering"]
    end

    subgraph L4["4 · MuJoCo Objective Judge V2, GLB Exporter & Gibbs Randomizer"]
        VERIFY["Physics Review V2, 6-DoF Settle & Y-Up GLB Exporter\n5mm 穿透 · 静态穿模与有向支撑审计 · 3 阶段沉降烘焙 · Headless GL 预检 · scene.glb 贴图导出"]
        RANDOM["Single-Compile Joint + Annealed Gibbs Randomizer\nMjModel 数组直接覆写 · 高密逐坐标退火采样 · 高处台面防越界重采样"]
    end

    subgraph L5["5 · Zero-Dep GLB Asset Library, Fragment Cache & Post-Training Store"]
        DATA[("48 Active Assets (51 Registry) · 43 Multi-Part Meshes · 9 Concave Vessels · shape:* Proxies\nContent-Addressed FragmentCache · scene_factory.agent_trace.v2 (training_eligible) · SFT/RL JSONL")]
    end

    STUDIO <-->|"REST / Static"| AGENT
    STUDIO <--> GEOM & VERIFY & RANDOM
    CLI --> AGENT & GEOM & SSPACE & VERIFY & RANDOM
    MCP --> GEOM & VERIFY & RANDOM & DATA
    AGENT <--> KERNEL
    KERNEL -.->|"xml_spatial_hint"| GEOM
    AGENT --> GEOM & VERIFY & RANDOM & DATA
    SSPACE --> GEOM & DATA
    RANDOM --> GEOM & VERIFY
```

---

## 实证 Benchmark 结果

> 评测代码固化于 [`scene_factory/core/eval_baseline.py`](scene_factory/core/eval_baseline.py)，完整保留全部编译失败与边界样本（**零人工干预、零样本剔除**）。详细逐题诊断见 [`docs/BASELINE_EVALUATION.md`](docs/BASELINE_EVALUATION.md)。

### 1. 纯 LLM 裸跑（`G0`）vs Cordis 提示（`G1`）vs 完整多模态 Agent（`G2`）总表（16 题 · 96 次生成）

- **测试条件**：覆盖 4 阶渐进难度共 **16 道场景构建任务**（`Tier 1` 基础桌面 4 题 · `Tier 2` 多层堆叠与 $35^\circ$ 局部旋转 4 题 · `Tier 3` 参考图+文本跨模态重建 4 题 · `Tier 4` 高密极限压力集 4 题，含 $0.42\times 0.30\text{ m}$ 浅托盘摆满 **12 件自由刚体**、$28^\circ$ 旋转 $3\times 2$ 六宫格 $8\text{ mm}$ 薄壁收纳盒、$32^\circ/-24^\circ$ 复合旋转双层阶梯架、10 物件密集聚餐桌看图重建）。对比前沿推理模型 **`gpt-6.2-sol`** 与轻量高速模型 **`deepseek-v4.1-flash-1017`**。

| 模型与实验组 | 生成期可用工具 | 编译通过率 | 直接碰撞率 (`t=0`, `>5mm`) | 严苛微穿模 (`t=0`, `>1mm`) | 纯 XML OBB 碰撞率 (全集) | 悬空率 / 出界率 | 平均静置最大位移 | 图文 `S-Space` 方位一致率 | **端到端几何合理率** | 平均轮数 / 总输入+输出 Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **GPT `G0` 纯裸跑** | `write_xml`, `edit_xml` *(无插件)* | **`100.0%`** (`16/16`) | **`0.0%`** | **`0/16` (`0.0%`)** | **`0.0%`** | **`0.0% / 0.0%`** | `0.23 cm` | **`100.0%`** (`61/61`) | **`100.0%` (`16/16`)** | **`2.12` 轮** / **`79.7k + 62.0k`** |
| **GPT `G1` 裸跑+Cordis** | `write_xml`, `edit_xml` *(含插件)* | **`100.0%`** (`16/16`) | **`0.0%`** | **`0/16` (`0.0%`)** | **`0.0%`** | **`0.0% / 0.0%`** | `0.31 cm` | **`100.0%`** (`61/61`) | **`100.0%` (`16/16`)** | `2.19` 轮 / `93.2k + 60.1k` |
| **GPT `G2` 完整 Agent** | 完整工具闭环 + 渲染反馈 | **`100.0%`** (`16/16`) | **`0.0%`** | `1/16` (`6.2%`) | `6.2%` | **`0.0% / 0.0%`** | **`0.11 cm`** | **`100.0%`** (`56/56`) | **`100.0%` (`16/16`)** | `8.06` 轮 / `660.6k + 47.3k` |
| **DS `G0` 纯裸跑** | `write_xml`, `edit_xml` *(无插件)* | `62.5%` (`10/16`) | **`0.0%`** | **`0/10` (`0.0%`)** | **`0.0%`** | **`0.0% / 0.0%`** | `0.64 cm` | `85.2%` (`52/61`) | `62.5%` (`10/16`) | **`2.62` 轮** / `103.5k + 167.7k` |
| **DS `G1` 裸跑+Cordis** | `write_xml`, `edit_xml` *(早期提示)* | `50.0%` (`8/16`) | **`0.0%`** | **`0/8` (`0.0%`)** | **`0.0%`** | **`0.0% / 0.0%`** | `0.52 cm` | `85.2%` (`52/61`) | `50.0%` (`8/16`) | `2.56` 轮 / `102.4k + 177.3k` |
| **DS `G2` 完整 Agent** | 完整工具闭环 + 渲染反馈 | **`100.0%`** (`16/16`) | `6.2%` (`1/16`) | `1/16` (`6.2%`) | `6.2%` | **`0.0% / 0.0%`** | **`0.29 cm`** | `67.2%` (`41/61`) | **`93.8%` (`15/16`)** | `10.56` 轮 / `1.35M + 308.2k` |

### 2. 四阶难度分项端到端几何合理率（End-to-End Geometry Plausible Rate）

| 难度阶梯 | 代表考察点 | GPT `G0` 裸跑 | GPT `G1` Cordis | GPT `G2` Full | DS `G0` 裸跑 | DS `G1` Cordis | DS `G2` Full |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Tier 1` · 基础桌面（4 题）** | 多物体高度对齐、餐桌四周四椅留隙 | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | `50.0%` (`2/4`) | `25.0%` (`1/4`) | **`100.0%`** (`4/4`) |
| **`Tier 2` · 堆叠与旋转（4 题）** | 三层方块塔、双层架、$35^\circ$ 旋转桌面、边框托盘 | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | `75.0%` (`3/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) |
| **`Tier 3` · 图文重建（4 题）** | 参考图器皿方位、三层甜点架、二级叠放球体 | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | `25.0%` (`1/4`) | `25.0%` (`1/4`) | **`100.0%`** (`4/4`) |
| **`Tier 4` · 高密嵌套压力集（4 题）** | 12 物件极限托盘、$28^\circ$ 六宫格薄壁、复合旋转增高架、10 物件茶几 | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) | `50.0%` (`2/4`) | `75.0%` (`3/4`) |

### 3. 核心机制归因与典型失败分类学

1. **强模型推理红利验证（`G0` 裸跑省 `87.9%` 输入 Token 且 100% 零穿模）**：`gpt-6.2-sol` 在内部推理链中自主展开了二维旋转投影 $\mathbf{R}_z(\theta)$ 与轴向半长累加，即使面对占空比约 60% 的 12 物件浅托盘与 $8\text{ mm}$ 薄隔板六宫格也实现零 `>1mm` 初始穿透，证明不在主循环焊死繁琐流程拦截，才能在强模型上同时收获高精度与低成本。
2. **轻量模型裸跑真实死因拆解（Schema 语法幻觉而非基础算术失败）**：通过零渲染求解器 [`analyze_xml_spatial`](scene_factory/spatial/geometry.py) 审计 DeepSeek `G0/G1` 全部 **14 份未通过 MuJoCo 编译的 XML**，其内部三维坐标 OBB 碰撞率实为 **`0.0%`**；100% 失败源于严格仿真语法违规（虚构或错放 `texrepeat`/`fog`/`offwhite`/`filterparam` 属性占 **8 例**、将 `<light>`/`<camera>` 置于 `<worldbody>` 外占 **5 例**、内置贴图尺寸违规 **1 例**）。开放 `verify_xml` 客观反馈（`G2`）后编译率升至 **100%**，并成功自愈了“将 $0.42\text{ m}$ 茶几中心置 `z=0` 导致全桌器皿悬空半高 $21\text{ cm}$”的典型原点幻觉。
3. **跨模态视觉—三维景深轴（`Y` 轴）反转盲区**：在 5 道图文重建题中，`deepseek-v4.1-flash` 虽在 `G2` 拿到物理稳定高分，但成对物体前后左右一致率仅为 **`67.2% (41/61)`**，集中表现为斜视 2D 像素纵轴向右手世界系 $+Y$ 景深映射时的前后整体颠倒——直接印证了引入 [`spatial_check.py`](scene_factory/cordis/plugins/spatial_check.py) 相机系 `camera_sspace_order` 联合校验的必要性。

<details>
<summary><b>📌 评测局限与诚实边界说明（点击展开）</b></summary>

1. **原语建模与高保真网格的接触裕度差异**：在 `G0/G1` 裸跑模式下，模型使用原生 `box`/`cylinder`/`capsule` 组合建模，表面光滑规则，因此 `gpt-6.2-sol` 实现了 `0/16` 的 `>1mm` 穿模；而在 `G2` 完整模式下调用多凸包网格资产时，10 物件密集场景 `t4_img_cluttered_banquet` 存在 `3.0 mm`（GPT，小于 `5 mm` 容差，静置稳定）与 `30.9 mm`（DeepSeek，触发局部滑移判定失败）的多部件包络接触，说明高占空比异形网格紧排仍需结合局部碰撞分离轴微调。
2. **早期静态提示词未区分模式的影响**：表格中 `DS G1`（`50.0%`）记录的是初始未按 `naked` 模式裁剪工具名提示时的冻结实测值（当时静态提示提及了裸跑未开放的 `verify_xml` 造成干扰）；该问题已在提交 `cb9bf35` 的模式感知版 [`prompt_hints.py`](scene_factory/cordis/plugins/prompt_hints.py) 中修复，保留原值以确保历史对照完全诚实透明。
3. **推理延迟与 Token 权衡**：`gpt-6.2-sol` 单题裸跑虽然仅需 `2.12` 轮与 `79.7k` 总输入 Token，但因重度内部思考链（CoT），单题平均墙钟耗时约 `128s`；生产环境可根据实时性要求在“强模型单轮直出 + 末尾单次 `verify`”与“轻量模型 + `xml_spatial_hint` 快速自愈”之间按需切换。

</details>

---

## 界面与生成场景预览

<div align="center">
  <img src="docs/images/studio-workbench.png" alt="SceneFactory Precision 3D Studio 主工作台" width="92%" />
  <br />
  <sub><b>Precision 3D Studio 交互式三维工作台</b>（Three.js 多凸包网格视口、零渲染 SE(3)+OBB 碰撞/悬空诊断面板、多轮自纠 Trace 回放、随机变体画廊与 Cordis 插件热开关）</sub>
</div>

<br />

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/scene-crowded-tray.png" alt="Tier 4 高密度 12 物件浅托盘极限排布" />
      <br /><sub><b>Tier 4 · 12 物件浅托盘高密排布</b>（0.42×0.30m 内框紧凑容纳碗/杯/罐/盒/瓶共 12 自由刚体，零碰壁零穿模）</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/scene-dining-room.png" alt="多凸包餐桌椅对称布局与室内光影" />
      <br /><sub><b>Tier 1 · 多凸包餐厅对称布局</b>（高保真多部件网格桌椅、果盘刚体与室内墙裙装饰环境）</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/scene-rotated-organizer.png" alt="28度旋转六宫格薄壁收纳盒" />
      <br /><sub><b>Tier 4 · 28° 旋转六宫格薄壁收纳</b>（8mm 内外十字隔板局部坐标系投影，6 格独立刚体零穿模）</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/scene-compound-riser.png" alt="32度与-24度复合旋转双层阶梯增高架" />
      <br /><sub><b>Tier 4 · 复合旋转双层阶梯增高架</b>（32° 转角书桌叠加 -24° 双层架，跨三层高度精确支承）</sub>
    </td>
  </tr>
</table>

---

## CLI 命令与 MCP 协议接入

### 1. `scene-factory` 全部 14 个 CLI 子命令速览

| 子命令 | 核心用途 | 是否需要 LLM / MuJoCo |
| --- | --- | --- |
| `scene-factory generate` | 图文多模态生成 `scene.xml`、`scene.glb`、随机变体与后训练 `trace.json`（支持 `--mode full\|naked`、`--allow-static`、`--require-dynamic`） | 需 LLM；MuJoCo 可选 |
| `scene-factory assemble-photo` | 单张桌面照片转可交互 3D 场景：支持 `--layout` 本地确定性重放与 `--infer` 1~3 轮多模态复核，输出 `scene.xml` + 高保真纹理 `scene.glb` + 多视角 `views/` + `reprojection_overlay.png` + `quality.json` | `--layout` 无需 LLM；需 MuJoCo |
| `scene-factory eval-photo` | 基于隔离标注 [`docs/photo_eval_specs/`](docs/photo_eval_specs/) 执行纯图片在线盲测或 `--layout-replay` 验收，统计完整度、重投影误差、关系、物理沉降与独立抬升分离率 | `--layout-replay` 无需 LLM；需 MuJoCo |
| `scene-factory eval-baseline` | 批量运行 5 阶 19 题基准，输出离线碰撞率、几何合理性、S-Space 方位一致率与分阶 `REPORT.md` / `summary.json` | 需 LLM + MuJoCo |
| `scene-factory verify` | 独立编译任意 MJCF XML，执行 Physics Review V2 重力静置审计（支持 `--allow-static` / `--require-dynamic`）并导出多视角 PNG | 无需 LLM；需 MuJoCo |
| `scene-factory randomize` | 单次编译原地扰动 + 退火 Gibbs 采样并校验接触与台面边界，批量产出 `variant_*.xml` | 无需 LLM；支持纯 Python 回退 |
| `scene-factory spatial-check` | 零渲染纯 XML 解析嵌套 `SE(3)` 坐标、解析球/柱 + 3D OBB 碰撞对、悬空刚体与相机系 `S-Space` 坐标 | **纯标准库零依赖** |
| `scene-factory benchmark-xml` | 生成兼容 `mirros-lab/s-space` 的 4 级难度 Minimal-Pair 空间碰撞数据集 v2（支持 `--all-levels`、`compact_xml` 与 `--near-tie-tol`） | 无需 LLM；渲染可选 |
| `scene-factory assets` / `import-glb` | 中英双语检索本地 48 项有效资产（43 项高精度网格 / 9 项凹腔容器）；或将外部 `.glb` 零依赖转换为 `geometry.json` 注册入库 | **纯标准库零依赖** |
| `scene-factory plugins` | 查看 [`config/cordis.toml`](config/cordis.toml) 可逆插件准入与退出状态 | **纯标准库零依赖** |
| `scene-factory export-sft` | 按 `physics_review_version >= 2`、`training_eligible` 与客观分数阈值筛选 `trace.json`，导出标准 SFT / RL 训练 JSONL | **纯标准库零依赖** |
| `scene-factory studio` / `mcp` | 启动 `http://127.0.0.1:8788` 三维交互工作台；或启动 JSON-RPC 2.0 `stdio` MCP 插件服务（8 工具） | **零前端构建 / 零外部依赖** |

### 2. 常用工作流示例

```bash
# 1) 配置兼容端点（支持环境变量或 config/llm.json，切勿将密钥硬编码入库）
export SCENE_FACTORY_LLM_BASE_URL="https://api.openai.com/v1"
export SCENE_FACTORY_LLM_MODEL="gpt-4.1"
export SCENE_FACTORY_LLM_API_KEY="sk-..."

# 2) 单张真实桌面照片转可交互 3D 场景（--infer 在线识图复核 / --layout 本地确定性重放）
scene-factory assemble-photo --image photo.png --infer --output outputs/my_photo
scene-factory assemble-photo --image photo.png --layout docs/photo_layouts/03.json --output outputs/replay_03

# 3) 图文输入生成高保真 MuJoCo 场景 + 10 组免重编译随机布局变体
scene-factory generate \
  --prompt "一张木质餐桌，上面平稳摆放蓝色马克杯、陶瓷碗和餐盘，彼此留有间隙" \
  --image reference.png \
  --randomize 10 \
  --output outputs/dining_scene

# 4) 纯 LLM 裸跑（仅开放 write_xml / edit_xml，关闭全部 Cordis 插件）与基准评测
scene-factory generate --prompt "..." --mode naked --no-plugins --output outputs/naked_scene
scene-factory eval-baseline --mode naked --workers 4 --output outputs/eval_g0_naked

# 5) 零渲染 XML 静态几何检查、原地随机化与后训练 SFT 数据导出（无需 LLM）
scene-factory spatial-check outputs/dining_scene/scene.xml --crosscheck-mujoco
scene-factory randomize outputs/dining_scene/scene.xml --count 20 --xy-jitter 0.08 --yaw-jitter 30 --output outputs/variants
scene-factory export-sft outputs/ --min-score 0.85 --output outputs/sft_traces.jsonl

# 6) 启动 Precision 3D Studio 网页工作台（支持无 API Key 体验内置多轮物理自纠 Demo）
scene-factory studio --host 127.0.0.1 --port 8788
```

### 3. 作为标准 `MCP` 插件接入外部 Agent（Claude / Cursor / Codex / 自研框架）

在客户端 MCP 配置文件中注册 `scene-factory mcp`（零额外依赖）：

```json
{
  "mcpServers": {
    "scene-factory": {
      "command": "scene-factory",
      "args": ["mcp"]
    }
  }
}
```

暴露的 **8 个标准 MCP 工具**：`search_assets`（双语检索 48 项有效资产 / 43 项高精度网格 / 9 项凹腔容器）、`import_glb_asset`（零依赖外部 `.glb` 导入注册）、`compose_assets_xml`（支持 `relation` / `surface_uv` / `settle` 增量缓存拼装 MJCF）、`spatial_check_xml`（毫秒级零渲染 SE(3)+OBB 与 S-Space 检查）、`verify_mujoco_xml`（Physics Review V2 静置审计与离屏渲染）、`randomize_mujoco_xml`（两阶段退火 Gibbs 防越界随机变体生成）、`export_scene_glb`（导出自包含米制 Y-up `.glb` 预览）与 `assemble_photo_scene`（确定性照片布局转 3D 场景打包）。

### 4. 零依赖单文件 C++ `mjbin` 物理内核与 Go `mjclient` 并发池 SDK

[`native/mjbin/`](native/mjbin/) 将 MuJoCo `3.3.7` 静态编译为单个可执行文件（Windows `mjbin.exe` `3.59 MiB`，仅导入系统 `KERNEL32`/UCRT；Linux `musl` 纯静态 `mjbin-linux-amd64`），拷入任意空目录即可运行 `doctor` / `verify` / `settle` / `lift-check` / `randomize` / `spatial` / `step` / `render`（零 OpenGL 纯 CPU 软光栅）与 `serve` 常驻 NDJSON 服务；[`go/mjclient/`](go/mjclient/) 为纯 Go 标准库并发连接池（Context 超时强杀防串帧、子进程崩溃透明拉起）。协议、构建与对拍说明见 [`docs/MJBIN_SPEC.md`](docs/MJBIN_SPEC.md)。

| 调用方式（i9-13980HX · 150 步 `verify`） | 延迟 | 吞吐 |
| --- | ---: | ---: |
| Python 子进程 CLI | `703.98 ms/op` | `1.4 ops/s` |
| `mjbin verify` 单次 CLI | `7.61 ms/op` | `131 ops/s`（`92.5x`） |
| `mjbin serve` 单 worker（`MjModel` 缓存命中） | `1.64 ms/op` | `610 ops/s`（`430x`） |
| Go `mjclient.Pool` 16 路并发 `Verify` / `Step`(10 步) | `0.189 ms` / `27.4 μs` | `5,290` / `36,545 ops/s` |

```bash
python -B native/mjbin/build_portable.py --targets windows-amd64,linux-amd64   # 产出至 outputs/mjbin_dist/
MJBIN_PATH=outputs/mjbin_dist/mjbin.exe python -B -m pytest -q tests/test_mjbin_parity.py
cd go/mjclient && go test -v ./... && go test -bench=. -benchmem ./...
```

---

## 本地开发与验证

### 环境要求

- **OS**：Windows 11 / Linux / macOS
- **Python**：`>= 3.12`（核心包 `dependencies = []` 零第三方依赖）
- **可选物理与渲染扩展**：`mujoco>=3.3,<3.4`（无物理显示器 Linux 环境可配合 `xvfb-run` 或自动降级纯物理模式）

### 安装与全量门禁验证

```bash
# 1. 安装开发与 MuJoCo 物理验证依赖
python -m pip install -e ".[dev,mujoco]"

# 2. 静态检查、字节码编译与全套单元/MuJoCo 集成测试
python -m ruff check scene_factory tests
python -B -m compileall -q scene_factory tests
python -B -m pytest -p no:cacheprovider -q

# 3. 验证无 OpenGL 显示上下文时的物理回退保护
MUJOCO_GL=disable python -B -m pytest -p no:cacheprovider -q tests/test_verifier_and_randomizer.py

# 4. 构建独立自包含 Wheel（内含 51 条资产注册表与全部 43 组高精度多部件网格）
python -m pip wheel --no-deps -w dist .
```

---

## 目录结构

<details>
<summary><b>展开查看完整仓库模块分布 (`scene_factory/` · `config/` · `data/` · `docs/` · `archive/v1/`)</b></summary>

```text
scene-factory/
├─ .github/workflows/
│  └─ ci.yml                         # Ubuntu + Windows 双平台核心单测、脱离源码 Wheel 冒烟与 Xvfb MuJoCo 集成流水线
├─ config/
│  ├─ cordis.toml                    # Cordis 可逆插件准入/退出声明（含 added_for_model 与 exit_criteria）
│  └─ llm.example.json               # OpenAI-compatible 多模态模型配置模板（密钥通过环境变量注入）
├─ data/assets/
│  ├─ registry.jsonl                 # 51 条记录 / 48 项有效刚体资产元数据（尺寸/质量/摩擦/支撑面/标签）
│  └─ source/<asset_id>/             # 43 组高精度网格 geometry.json（含 9 个凹腔容器）与 SHA-256 锁定清单 SOURCE.json
├─ scene_factory/
│  ├─ core/
│  │  ├─ agent.py                    # 原生多轮多模态主循环（full/naked 双模 + reasoning 保真 + 过期渲染帧自动折叠）
│  │  ├─ llm.py                      # 零依赖 OpenAI-compatible 图文 + Tool Calling 客户端（自动重试与密钥脱敏）
│  │  ├─ tools.py                    # 10 正交核心工具执行器与裸跑文件编辑工具集隔离
│  │  ├─ assets.py                   # 双语资产目录、shape:* 内联代理与多部件 MJCF 片段构建器（兼容源码与独立 Wheel）
│  │  ├─ glb.py                      # 零依赖二进制 GLB 解析、聚类减面、2.5D 凹腔检测与四级碰撞分解器
│  │  ├─ image_ops.py                # 纯标准库 PNG 编解码、ROI 双线性裁剪缩放与 [-1,+1] UV 标尺绘制
│  │  ├─ photo.py                    # 单张桌面照片锚点相机反解、多视角/重投影叠层与五件套交付器
│  │  ├─ eval_photo.py               # 隔离真值的纯图片盲测与独立抬升分离/构图/关系离线评测器
│  │  ├─ preview_glb.py              # 保留源资产 UV/内嵌贴图的米制 Y-up scene.glb 导出与回读校验器
│  │  ├─ mjcf.py                     # 标准 MJCF 骨架、片段合并、精确补丁与 SHA-256 内容寻址 FragmentCache
│  │  ├─ verifier.py                 # Physics Review V2 裁判、3 阶段 6-DoF 沉降、纯标准库 PNG 编码与无头安全离屏渲染
│  │  ├─ randomizer.py               # 单次编译原地 MjModel + 退火 Gibbs 高密随机化引擎（有向台面防越界约束）
│  │  ├─ trace.py                    # scene_factory.agent_trace.v2 轨迹录制与 training_eligible 防作弊 SFT 导出器
│  │  └─ eval_baseline.py            # 5 阶 19 题碰撞率、几何合理性与 S-Space 跨模态方位对齐离线评测基准
│  ├─ cordis/
│  │  ├─ kernel.py                   # 可逆 PluginScope 微内核与 LIFO 析构钩子调度器
│  │  ├─ loader.py                   # TOML/JSON 声明式插件装载器与跨环境默认配置解析
│  │  └─ plugins/                    # prompt_hints.py（分模式提示）· spatial_check.py（OBB+S-Space）· xml_guard.py
│  ├─ spatial/
│  │  ├─ geometry.py                 # 零渲染 MJCF 继承链、嵌套 SE(3)、解析球/柱 + 3D OBB/SAT 与 S-Space 投影
│  │  ├─ benchmark.py                # 3 级难度 Minimal-Pair XML 空间碰撞基准生成器（含精确字符 Span）
│  │  └─ sspace_probe.py             # 6D 隐状态盒线性探针、跨模态 Procrustes R2 对齐与右逆激活干预
│  ├─ studio/
│  │  ├─ server.py                   # Precision 3D Studio 零依赖本地 HTTP 服务与内置自纠 Demo VLM
│  │  └─ static/                     # Three.js WebGL 视口（viewer.js）、多面板控制器（app.js）与样式
│  ├─ plugin_api/
│  │  └─ mcp_server.py               # 标准 JSON-RPC 2.0 stdio MCP 服务端（8 工具）
│  └─ cli.py                         # 统一命令行入口 `scene-factory`（14 子命令）
├─ docs/
│  ├─ ARCHITECTURE_V2.md             # SceneFactory v2 分层设计、设计哲学与 32 模块清单
│  ├─ BASELINE_EVALUATION.md         # GPT vs DeepSeek 4 阶 16 题（96 场景）裸跑与完整闭环实测报告
│  ├─ PHOTO_WORKFLOW.md              # 桌面照片转 3D 场景识图复核、本地装配与样片重放说明
│  ├─ IMAGE_TO_3D_ROADMAP.md         # 单张照片转可交互 3D 场景迭代路线图与验收标准
│  ├─ photo_layouts/                 # 01~03 桌面照片混合网格与代理材质贴图示范布局
│  └─ images/                        # Studio 工作台实机截图、生成场景离屏渲染图与矢量 Logo
├─ tests/                            # 覆盖 Cordis、Agent/Trace、MJCF/Assets、Spatial/S-Space、Studio、MCP 与基准的测试集
├─ archive/v1/                       # 完整归档封存的 v1 阶段代码与文档（旧物理沙盒、Isaac/Franka 验收、装配与队列）
├─ CHANGELOG.md
├─ THIRD_PARTY_NOTICES.md
└─ pyproject.toml
```

</details>

---

## 文档与实证报告索引

| 类别 | 文档 | 说明 |
| --- | --- | --- |
| **单文件 C++ 物理内核与 Go SDK** | [`docs/MJBIN_SPEC.md`](docs/MJBIN_SPEC.md) | `mjbin` CLI / `serve` NDJSON 协议、全静态跨平台构建、Python↔C++ 数值对拍与 Go 并发池实测吞吐 |
| **架构与设计理念** | [`docs/ARCHITECTURE_V2.md`](docs/ARCHITECTURE_V2.md) | 场景与仿真执行解耦、真 Agent 防作弊轨迹设计、Cordis 可逆插件微内核与 32 模块职责 |
| **照片转 3D 场景与路线图** | [`docs/PHOTO_WORKFLOW.md`](docs/PHOTO_WORKFLOW.md) · [`docs/IMAGE_TO_3D_ROADMAP.md`](docs/IMAGE_TO_3D_ROADMAP.md) | `assemble-photo` 识图复核、本地样片重放、`scene.glb` 交付说明及单图转 3D 迭代验收标准 |
| **96 场景实测基线报告** | [`docs/BASELINE_EVALUATION.md`](docs/BASELINE_EVALUATION.md) | `gpt-6.2-sol` 与 `deepseek-v4.1-flash` 在 `G0 裸跑 / G1 Cordis / G2 完整闭环` 下的编译率、`t=0` 碰撞率、微漂移与 `S-Space` 景深反转分析 |
| **约束治理与模型配置** | [`config/cordis.toml`](config/cordis.toml) · [`config/llm.example.json`](config/llm.example.json) | 可逆插件准入/退出条件声明与多模态兼容端点配置模板 |
| **版本演进与资产署名** | [`CHANGELOG.md`](CHANGELOG.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | `0.2.0 (v2)` 完整变更记录与随仓 CC0 / 原创三维资产许可说明 |
| **v1 历史阶段封存** | [`archive/v1/README.md`](archive/v1/README.md) · [`archive/v1/docs/README.md`](archive/v1/docs/README.md) | 早期集成式物理沙盒、Isaac Sim 6.0 Franka 闭环验收、精细装配与 Web 队列归档（独立分支 `v1-archive`） |

---

## 许可证

本项目代码采用 [MIT License](LICENSE) 开源；随仓提供的三维网格与视觉资产署名详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

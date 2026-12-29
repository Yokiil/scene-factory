# 文档索引

## 当前主线（SceneFactory v2）

- [MJBIN_SPEC.md](MJBIN_SPEC.md)：零依赖单文件 C++ MuJoCo 物理内核（`native/mjbin`）与纯标准库 Go 并发连接池 SDK（`go/mjclient`）协议契约、跨平台静态构建与实测吞吐基准
- [PHOTO_WORKFLOW.md](PHOTO_WORKFLOW.md)：桌面照片转 3D 场景识图复核、本地确定性装配、`scene.glb` 导出与样片复现指南
- [IMAGE_TO_3D_ROADMAP.md](IMAGE_TO_3D_ROADMAP.md)：单张照片转可交互 3D 场景的迭代方案、样片与多维验收口径
- [ARCHITECTURE_V2.md](ARCHITECTURE_V2.md)：Scene-to-MJCF 引擎分层架构（10 核心工具 / 48 有效资产 & 43 网格 / Physics Review V2 / Cordis 治理 / 14 CLI & 8 MCP 接口）
- [BASELINE_EVALUATION.md](BASELINE_EVALUATION.md)：纯 LLM 裸跑（`write_xml` / `edit_xml`）vs 提示引导 vs 完整多模态 Agent 的 4 阶 16 题（96 次生成）碰撞率与几何布局合理性实测报告（代码基准现已扩展至 5 阶 19 题）

## 历史阶段封存文档（v1）

- [../archive/v1/README.md](../archive/v1/README.md)：旧版 `main` 封存说明（独立分支见 `v1-archive`）
- [../archive/v1/docs/README.md](../archive/v1/docs/README.md)：v1 时期的物理沙盒、Isaac Sim 验收、精细装配、数据集与增量编译文档全集

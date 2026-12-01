# SceneFactory v1 Archive (`archive/v1/`)

本目录完整封存 `SceneFactory` 第一阶段（v0.1.0 发布及物理沙盒、Isaac Sim 机械臂闭环、精细装配与 JEV 适配阶段，对应提交 `379983f`）的全部源码、文档、配方、Schema、前端与测试套件，与根目录当前的 `SceneFactory v2`（极简 Scene-to-MJCF 引擎）完全解耦。

## 目录与资源说明

- **原始项目说明**：见 [`README_v1.md`](README_v1.md) 与 [`docs/README.md`](docs/README.md)。
- **共享三维资产库**：为避免在仓库内重复存储大型 `.glb` / `.usd` 二进制文件，v1 与 v2 共享仓库根目录下的 [`../../data/assets/`](../../data/assets/)。
- **独立可运行分支与标签**：若需在原始根目录布局下直接检出并运行 v1，可随时切换到永久封存分支 `v1-archive` 或标签 `v0.1-sandbox-archive`：

```bash
git checkout v1-archive
```

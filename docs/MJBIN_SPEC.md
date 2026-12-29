# `mjbin` + Go `mjclient` 零依赖单文件 MuJoCo 物理内核与并发池 SDK 规范

> [!NOTE]
> `mjbin` 将 `MuJoCo 3.3.7` C 源码、`nlohmann/json` 与内置纯 CPU 软光栅静态编译为**单个零外部依赖可执行文件**（Linux `musl` 纯静态 `mjbin-linux-amd64` / Windows 单文件 `mjbin.exe`），不依赖 Python、OpenGL、X11、GLFW、GPU 驱动或任何外部 `.dll`/`.so`，复制到任意空白目录即可运行；配套 `go/mjclient` 纯 Go 标准库 SDK 通过常驻 `mjbin serve` 进程池与内存 `mjVFS` + `MjModel` LRU 缓存，为 Go 3D Harness / RL Rollout 提供亚毫秒级高并发物理评估。

---

## 一、核心架构与五大设计决策

| 维度 | 设计选型 | 工程收益 |
| :--- | :--- | :--- |
| **1. 双模调用协议** | 单次 CLI（`mjbin verify scene.xml`）+ 常驻流式管道（`mjbin serve` NDJSON） | 命令行一秒交互调试；Go 训练期常驻 `N` 个子进程池按行收发 JSON，彻底消除 `fork/exec` 与 Python 解释器启动开销。 |
| **2. 纯内存 `mjVFS` 与 LRU 缓存** | `xml` 字符串直传（兼容 `xml_path`）+ `sha256 -> mjModel*` LRU 缓存（默认 `--cache-models 64`） | 零磁盘临时文件、零相对路径丢失；同场景重复验证/步进直接命中已编译 `mjModel` 并创建独立 `mjData`。 |
| **3. 零 OpenGL 纯 CPU 软光栅** | 剥离一切 OpenGL / EGL / OSMesa / X11 动态链接，内置 C++ Z-buffer + 双光源 Lambert/Blinn-Phong + PNG 编码器 | 彻底根治无显卡训练容器 `SIGABRT` 与 Windows OpenGL DLL 初始化失败（`WinError 1114`）。 |
| **4. 全静态跨平台单文件构建** | CMake + Zig C/C++17 工具链（`native/mjbin/build_portable.py`） | Windows 单文件仅依赖 OS 内核 `KERNEL32.dll` 等系统库；Linux `x86_64-linux-musl -static` 无 `PT_INTERP` 动态解释器，无视宿主机 `glibc` 版本。 |
| **5. 算子全覆盖（8 命令）** | `doctor` / `verify` / `settle` / `lift-check` / `randomize` / `spatial` / `step` / `render` (+ `serve`) | 1:1 数值对齐 SceneFactory V2 Python 引擎（Physics Review V2、3 阶段 6-DoF 沉降、抬升分离、退火 Gibbs 随机化、S-Space 坐标），并原生提供高频 `step` 接口。 |

---

## 二、目录分布

```text
scene-factory/
├── native/mjbin/
│   ├── CMakeLists.txt              # 静态编译 mujoco 3.3.7 核心 C 源码（零 OpenGL/GLFW 依赖）
│   ├── build_portable.py           # 一键构建 Windows / Linux musl 纯静态单文件二进制 -> outputs/mjbin_dist/
│   ├── third_party/                # 单头文件 json.hpp 等轻量 MIT/Zlib 依赖
│   └── src/
│       ├── mjbin_common.hpp        # 跨模块统一 C++ 接口声明
│       ├── main.cpp                # 单次 CLI 与 `serve` NDJSON 双模入口
│       ├── vfs_loader.{hpp,cpp}    # mjVFS 纯内存 XML 编译与 MjModel LRU 缓存
│       ├── ops_verify.cpp          # Physics Review V2 防作弊物理裁判（1:1 对齐 verifier.py）
│       ├── ops_settle.cpp          # 3 阶段 6-DoF Drop-and-Settle + 法向微松弛 + 240 步无阻尼真平衡烘焙
│       ├── ops_lift.cpp            # 广义力伺服竖直抬升分离检查（1:1 对齐 verify_lift_separation）
│       ├── ops_randomize.cpp       # 单次编译原位 Joint + 退火 Gibbs 高密防越界随机化
│       ├── ops_spatial.cpp         # 前向运动学世界位姿、S-Space 相机系坐标与 mj_geomDistance 成对距离
│       ├── ops_step.cpp            # RL / Rollout 高频控制步进与状态观测读出
│       └── cpu_raster.cpp          # 零 OpenGL 纯 CPU 软光栅多视角 PNG 渲染器
├── go/mjclient/
│   ├── go.mod                      # module github.com/Yokiil/scene-factory/go/mjclient（零第三方依赖）
│   ├── types.go                    # 全算子强类型请求/响应 Go Struct 定义
│   ├── cli.go                      # FindBinary 自动探测与单次 CLI 辅助封装
│   ├── pool.go                     # 并发安全常驻 WorkerPool（64 MiB 帧缓冲、Context 超时隔离、崩溃透明拉起）
│   └── pool_test.go                # 全算子契约单测、崩溃/超时容错测试与高并发 Benchmark
└── tests/
    └── test_mjbin_parity.py        # Python <-> C++ mjbin 全算子数值对拍与空目录隔离运行测试
```

---

## 三、CLI 与 `mjbin serve` NDJSON 协议规范

### 3.1 全局约定与退出码

- **单位与坐标系**：长度单位为米（`m`），角度为度（`deg`），四元数为 MuJoCo 原生 `[w, x, y, z]`，右手系 Z-up；相机系 S-Space 极性为 `[horizontal(+右), vertical(+下), distance(+近)]`。
- **标准流隔离**：`stdout` **仅输出合法 JSON**（CLI 支持 `--pretty`，`serve` 模式严格一行一帧紧凑 JSON）；日志与告警全部走 `stderr`。
- **CLI 退出码**：
  - `0`：执行成功且物理/几何判定通过（`verify` `settled_stable=true`、`lift-check` `passed=true`、`spatial` `assembly_valid=true`）；
  - `2`：仿真计算完成但物理/几何不达标（`stdout` 仍输出完整诊断 JSON）；
  - `1`：命令行参数非法、文件不可读或 XML 语法/编译致命错误。

### 3.2 命令行速查

```bash
# 0. 二进制健康与静态构建自检（任意空白目录直跑）
./mjbin doctor

# 1. Physics Review V2 物理验证（支持文件路径或 `-` 从 stdin 读入 XML）
./mjbin verify scene.xml --steps 150 --require-dynamic mug,saucer --require-support mug:saucer

# 2. 3 阶段 6-DoF 准静态沉降并输出稳态 XML
./mjbin settle raw_scene.xml --steps 550 --relax-penetration --out settled.xml

# 3. 竖直抬升分离检验（验证抬杯时咖啡随行、底碟静止）
./mjbin lift-check settled.xml --target mug --carried coffee --stationary saucer --height 0.12

# 4. 单次编译原位 Joint + 退火 Gibbs 随机变体生成
./mjbin randomize settled.xml --count 16 --seed 42 --xy-jitter 0.06 --yaw-jitter 25 --out-dir ./variants

# 5. 前向运动学世界坐标、S-Space 相机系坐标与 mj_geomDistance 有向距离
./mjbin spatial settled.xml --camera cam_front

# 6. 高频仿真步进
./mjbin step settled.xml --steps 50

# 7. 零 OpenGL 纯 CPU 软光栅多视角 PNG 渲染
./mjbin render settled.xml --cameras cam_overview,cam_front --width 640 --height 480 --out-dir ./views

# 8. 启动常驻 NDJSON 高速流式服务（内置 64 个编译态 MjModel LRU 缓存）
./mjbin serve --cache-models 64
```

### 3.3 `mjbin serve` NDJSON 信封格式

- **请求行（`stdin`）**：
  ```json
  {"id":"req_1","op":"verify","xml":"<mujoco>...</mujoco>","params":{"settle_steps":150,"required_dynamic":["mug"]}}
  ```
- **成功响应行（`stdout`）**：
  ```json
  {"id":"req_1","ok":true,"op":"verify","elapsed_us":420,"cache_hit":true,"result":{"compiled":true,"settled_stable":true,"training_eligible":true,"score":1.0,"...":"..."}}
  ```
- **异常响应行（`stdout`，进程永不因坏 XML 崩溃退出）**：
  ```json
  {"id":"req_2","ok":false,"op":"verify","error":"XML parse error: ..."}
  ```

---

## 四、Go `mjclient` 并发连接池接入示例

`go/mjclient` 仅依赖 Go 标准库（零第三方依赖），内置 64 MiB 超长内联网格帧读取、无锁 channel 借还、Context 超时强杀防串帧以及子进程意外退出自动透明拉起：

```go
package main

import (
	"context"
	"fmt"
	"runtime"
	"time"

	"github.com/Yokiil/scene-factory/go/mjclient"
)

func main() {
	// 自动探测 MJBIN_PATH / outputs/mjbin_dist / PATH 并预热常驻进程池
	pool, err := mjclient.NewPool("", runtime.NumCPU())
	if err != nil {
		panic(err)
	}
	defer pool.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	rep, err := pool.Verify(ctx, sceneXML, mjclient.VerifyOptions{
		SettleSteps:     150,
		RequiredDynamic: []string{"mug", "saucer"},
	})
	if err == nil && rep.TrainingEligible && rep.Score >= 0.8 {
		rnd, _ := pool.Randomize(ctx, sceneXML, mjclient.RandomizeOptions{Count: 8, Seed: 42})
		fmt.Printf("Verified (cache_hit=%v, %d us) -> %d variants\n",
			rep.Meta.CacheHit, rep.Meta.ElapsedUs, len(rnd.Variants))
	}
}
```

---

## 五、本机便携构建与实测性能基准

### 5.1 构建与全套验证命令

```bash
# 1. 一键构建本机与跨平台静态二进制（输出至 outputs/mjbin_dist/，Git 自动忽略）
python -B native/mjbin/build_portable.py --targets windows-amd64,linux-amd64 --dist-dir outputs/mjbin_dist

# 2. 运行 Go mjclient 单元测试、崩溃恢复测试与高并发压测
cd go/mjclient
go test -v ./...
go test -bench=. -benchmem ./...

# 3. 运行 Python <-> C++ mjbin 数值对拍与空白目录零依赖隔离测试
python -B -m pytest -p no:cacheprovider -v tests/test_mjbin_parity.py
```

### 5.2 实测吞吐与延迟基准（Windows x86_64 实机压测）

<!-- BENCHMARK_TABLE_START -->
测试环境：Windows 11 · Intel Core i9-13980HX（32 逻辑核）· `mjbin.exe` 单文件 `3,761,664 B`（`3.59 MiB`）· MuJoCo `3.3.7` · Go `1.23.6` · 场景为 4 刚体桌面（桌板 + 碟 + 杯 + 弧面苹果），`verify` 均为 `150` 步 Physics Review V2。

| 调用方式 | 单次延迟 | 吞吐 | 相对 Python 子进程 CLI |
| :--- | ---: | ---: | ---: |
| Python 子进程 `python -m scene_factory.cli verify`（含解释器 + `mujoco` 导入） | `703.98 ms/op` | `1.4 ops/s` | `1.0x` |
| Python 进程内 `verify_mujoco_xml(render=False)`（已导入、无子进程开销） | `3.42 ms/op` | `292 ops/s` | `205.6x` |
| C++ `mjbin verify scene.xml` 单次 CLI 冷启动 | `7.61 ms/op` | `131 ops/s` | `92.5x` |
| C++ `mjbin serve` 单 worker 顺序调用（`MjModel` LRU 命中，引擎内中位 `1,461 μs`） | `1.64 ms/op` | `610 ops/s` | `429.8x` |
| Go `mjclient.Pool.Verify` · 并发度 1（`BenchmarkPoolVerifyCached`） | `1.87 ms/op` | `535 ops/s` | `376.4x` |
| Go `mjclient.Pool.Verify` · 并发度 8 | `0.284 ms/op` | `3,521 ops/s` | `2,479x` |
| Go `mjclient.Pool.Verify` · 并发度 16 | `0.189 ms/op` | `5,290 ops/s` | `3,724x` |
| Go `mjclient.Pool.Step`（10 步）· 并发度 1 / 8 / 16 | `366 / 42.7 / 27.4 μs/op` | `2,729 / 23,404 / 36,545 ops/s` | — |

- Go 池每次调用仅 `~5.9 KB / 69 allocs`（`Verify`）与 `~6.3 KB / 52 allocs`（`Step`），16 路并发 `Verify` 吞吐约为 Python 进程内调用的 **`18.1x`**。
- 空目录隔离：仅拷贝单个 `mjbin.exe` 至全新临时目录，`PATH` 剥离至 `C:\Windows\System32`，`doctor` / `verify` / `settle` / `lift-check` / `randomize` / `spatial` / `step` / `render` / `serve` 全部运行通过（`tests/test_mjbin_parity.py::test_mjbin_doctor_and_isolated_empty_dir_execution`）。
- 数值对拍（`tests/test_mjbin_parity.py`，`3/3` 通过）：凹腔多凸包桌面场景与 `docs/photo_layouts/01..03` 的 `settled_stable` / `training_eligible` / `score` / `free_body_count` / `support_pairs` 完全一致，`initial_max_penetration_m` 误差 `< 1e-4 m`；`spatial` 世界坐标误差 `< 1e-4 m`、S-Space 坐标误差 `< 1e-3`；`lift-check` 抬升高度误差 `< 1.5 cm` 且穿模钩挂场景双端同判失败；`randomize` 5/5 变体合法且 `native_compiles = 1`；CLI 退出码 `0` / `2` / `1` 契约一致。
<!-- BENCHMARK_TABLE_END -->

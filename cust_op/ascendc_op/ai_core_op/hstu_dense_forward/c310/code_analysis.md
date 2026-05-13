# HSTU Dense Forward C310 代码分析

## 1. 论文核心架构

HSTU (Hierarchical Sequential Transduction Units) 出自论文 *"Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations"* (arxiv 2402.17152v3)。

核心包含三个子层：

| 公式 | 名称 | 操作 |
|------|------|------|
| Eq.1 | Pointwise Projection | `X' = f₁(XW₁ + b₁)` — 逐点投影，将输入映射到 Q/K/V/U |
| Eq.2 | Spatial Aggregation | `A = ϕ₂(QKᵀ + rab)` — 空间聚合，用 SiLU 替代 Softmax（Pointwise Aggregated Attention） |
| Eq.3 | Pointwise Transformation | `O = f₂(Norm(AV) ⊙ U(X))` — 逐点变换，门控输出 |

**关键创新**：用 SiLU 激活函数替代传统 Softmax，实现 Pointwise Aggregated Attention。

---

## 2. 代码文件组织

```
c310/
├── op_kernel/
│   ├── hstu_dense_forward.cpp                    # Dense 格式 kernel 入口
│   ├── hstu_jagged_forward.cpp                   # Jagged 格式 kernel 入口
│   ├── hstu_paged_forward.cpp                    # Paged 格式 kernel 入口
│   ├── hstu_dense_forward_kernel.h               # Dense kernel 类实现
│   ├── hstu_dense_forward_kernel_patten_bsnd.h   # 核心基类（~830行，共享基础设施）
│   ├── hstu_dense_forward_jagged_kernel.h        # Jagged kernel 类实现
│   ├── hstu_paged_forward_kernel.h               # Paged kernel 类实现（~820行）
│   ├── hstu_traitparams.h                        # 编译期 trait 参数配置
│   ├── hstu_kernel_tiling_key.h                  # 模板 tiling key 定义
│   ├── matmul_constexpr.h                        # 编译期 matmul 配置（90+ 条目）
│   └── regbase_silu.h                            # 寄存器级 SiLU 实现
├── op_host/                                       # (从 v220 复制) host 侧算子注册
└── run.sh                                         # 构建脚本
```

---

## 3. 类继承体系

```
HstuDenseForwardKernelPattenBsnd  ← 核心基类
    │   包含: Matmul 对象、GM 地址、UB 缓冲区、GlobalTensors
    │   方法: DoQkMatmulImpl(), VecScoreImpl(), DoSvMatmulImpl(), DoTransSvImpl(), InitPipe()
    │
    ├── HstuDenseForwardKernel     ← Dense 格式 kernel
    │       实现: Compute() — 4层循环 (batch, head, qSeqBlock, kSeqBlock)
    │       特点: 固定 shape，标准三段流水
    │
    ├── HstuDenseForwardJaggedKernel  ← Jagged 格式 kernel
    │       新增: seqOffsetQ/K, numContext/Target, BlockTaskAssign
    │       特点: 变长序列，动态任务分配，deterministic 模式同步
    │
    └── HstuDenseForwardPagedKernel   ← Paged 格式 kernel（推理用）
            新增: KV Cache 管理 (FetchKvMayFromCache, CopyFromKvCache, CopySeqFromGT)
            特点: Page-based KV 布局，支持部分命中/部分输入
```

---

## 4. 核心计算流程与论文公式映射

### 4.1 Dense Kernel Compute() 主循环

```
for batch:
  for head:
    for qSeqBlock:            // query 序列分块
      for kSeqBlock:          // key 序列分块
        ┌─────────────────────────────────────────────┐
        │ Stage 1: DoQkMatmul  →  Q · Kᵀ             │  ← Eq.2 的 QKᵀ 部分
        │ Stage 2: VecScore    →  SiLU + mask + bias   │  ← Eq.2 的 ϕ₂ 激活
        │ Stage 3: DoSvMatmul  →  Score · V            │  ← Eq.2 的 AV 部分
        │ Stage 4: DoTransSv   →  转置 + 门控输出       │  ← Eq.3 的 f₂(Norm(AV)⊙U)
        └─────────────────────────────────────────────┘
```

### 4.2 三段流水线 (Pipeline)

#### Stage 1: QK Matmul — `DoQkMatmulImpl()`
- **引擎**: Cube（矩阵乘单元）
- **操作**: Q · Kᵀ 矩阵乘法
- **优化**: Q 矩阵在 L1 Cache 中跨 K block 复用
- **对应论文**: Eq.2 中 QKᵀ 的计算

#### Stage 2: VecScore — `VecScoreImpl()`
- **引擎**: Vector（向量计算单元）
- **操作**:
  1. SiLU 激活: `silu(x) = x·α / (1 + exp(-x·α))` — 使用 `regbase_silu.h` 中的 `SiluCompute`
  2. Mask 应用: 因果掩码 (tril) / 无掩码 / 自定义掩码
  3. Bias 叠加: `DoBiasCopyOptional()` 对应论文中的 `rab^{p,t}` (Relative Attention Bias)
- **对应论文**: Eq.2 的 ϕ₂ 点wise聚合注意力

#### Stage 3: SV Matmul — `DoSvMatmulImpl()`
- **引擎**: Cube
- **操作**: Score · V 矩阵乘法
- **对应论文**: Eq.2 中 A·V 的聚合操作

#### Stage 4: TransSv — `DoTransSvImpl()`
- **引擎**: Vector
- **操作**: 输出转置 + 与 U(X) 逐元素乘法（门控）
- **对应论文**: Eq.3 的 `f₂(Norm(AV) ⊙ U(X))`

### 4.3 双缓冲 (Double Buffering)

```cpp
// 流水线重叠：当前 block 的 SV 计算与前一个 block 的 VecScore 重叠
lastVectorScore / lastSvMatmulArgs / lastLastSvMatmulArgs
```

---

## 5. 三种数据格式对比

| 特性 | Dense | Jagged | Paged |
|------|-------|--------|-------|
| **输入 shape** | 固定 `[B, S, N, D]` | 变长，带 offset | Page-based KV Cache |
| **序列长度** | 固定 S | 动态 (seq_offset_q/k) | 动态 + 缓存 |
| **任务分配** | 固定 4 层循环 | BlockTaskAssign 动态分配 | BlockTaskAssign + cache 管理 |
| **多核累加** | 直接写入 | Atomic Add | Atomic Add |
| **deterministic** | 不支持 | IBSet/IBWait 同步 | 不支持 |
| **KV 管理** | 直接从 GM 读取 | 直接从 GM 读取 | FetchKvMayFromCache() |
| **使用场景** | 训练 | 训练 (变长序列) | 推理 (M-FALCON) |
| **KV Cache** | 无 | 无 | `[page_num, 2, pageSize, num_head, head_dim]` |

### Paged KV Cache 三种情况
1. **全命中**: `CopyFromKvCache()` — 直接从 cache 读取
2. **全未命中**: `CopySeqFromGT()` — 从输入拷贝
3. **部分命中**: 合并 cache 中的旧数据 + 输入中的新 token

---

## 6. 关键优化技术

### 6.1 编译期 Tiling 配置
- `hstu_kernel_tiling_key.h` 定义 100+ 种 (blockM, blockN, blockK) 组合
- `matmul_constexpr.h` 的 `CfgList` 元组包含 90+ 个 `TileCfgT` 条目
- 编译期通过模板参数选择最优配置，零运行时开销

### 6.2 L1 Cache 复用
- Q 矩阵在遍历 K blocks 时驻留 L1 Cache
- 减少对外部存储的重复访问

### 6.3 Ping-Pong 缓冲
- Cube→Vector 数据传输使用 Ping-Pong buffer
- `CubeToVec` / `VecToCube` 两种传输类型
- 隐藏数据搬运延迟

### 6.4 寄存器级 SiLU
- `regbase_silu.h` 使用 `VF_CALL` 微指令实现
- 直接在寄存器上计算，避免中间结果的 store/load
- 公式: `silu(x) = x·α / (1 + exp(-x·α))`

### 6.5 Atomic Add 多核累加
- Jagged/Paged 模式下，多个核可能写入同一输出位置
- 使用 Atomic Add 保证累加正确性

### 6.6 GQA (Grouped Query Attention)
- 支持 headRatio 映射
- 多个 query head 共享同一组 KV head

---

## 7. 编译期参数配置 (`hstu_traitparams.h`)

```cpp
template<...maskedType, enableBias, typeTilingKey, deterministic, blockM, blockN, blockK...>
struct HstuTraitParams {
    // 数据类型
    qType, oType                    // 输入/输出数据类型
    // 掩码类型
    MASK_TRIL / MASK_NONE / MASK_CUSTOM
    // L1 Cache 策略
    L1CacheStrategy
    // 数据传输类型
    CubeToVec, VecToCube
    // UB 块元素数
    UB block elements
    // Matmul 配置
    QK/SV matmul configs
};
```

### Tiling Key 参数范围
| 参数 | 值域 |
|------|------|
| maskedType | 0=tril, 2=none, 3=custom |
| enableBias | 0/1 |
| typeTilingKey | 0=dense, 1=jagged, 2=paged |
| deterministic | 0/1 |
| blockM | 32, 64, 128, 256 |
| blockN | 32, 64, 128, 256, 512, 1024 |
| blockK | 64, 128, 256, 512 |

---

## 8. 构建流程 (`run.sh`)

```
1. 复制 v220/op_host 文件 → c310/op_host
2. 复制 c310/op_kernel 文件
3. 注入 #define SUPPORT_950
4. cmake + make + install
```

构建目标是华为昇腾 910B (c310) NPU 的 AscendC 算子。

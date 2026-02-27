# Vector Quantize PyTorch - Colab 抄写练习计划

## 概览

本计划将 `vector-quantize-pytorch` 仓库拆分为 **7 个 Colab 练习 Session**，由浅入深，逐步抄写并理解整个代码库。

**总代码量**: ~5,900 行 Python
**预计总时间**: 14-20 小时
**前置要求**: PyTorch 基础, einops 基础用法

---

## 依赖安装 (每个 Colab 开头复制)

```python
!pip install torch einops einx
```

---

## Session 1: Helper Functions + FSQ (入门)

**目标**: 熟悉代码风格，掌握最简单的量化方法
**预计时间**: 2-3 小时
**难度**: ★☆☆☆☆

### 1.1 通用 Helper Functions (~40行)

从 `vector_quantize_pytorch.py` 和 `finite_scalar_quantization.py` 中提取公共工具函数：

```
抄写内容:
- exists(val)
- default(val, d) / default(*args)
- identity(t)
- noop(*args, **kwargs)
- l2norm(t, dim, eps)
- safe_div(num, den, eps)
- pack_one(t, pattern) / unpack_one(t, ps, pattern)
- maybe(fn) 装饰器
- round_ste(z) — 直通估计器 (Straight-Through Estimator)
- floor_ste(z)
```

**关键概念**:
- Straight-Through Estimator (STE): 前向 round/floor, 反向直通梯度
- `z + (zhat - z).detach()` 这个 pattern 的原理

### 1.2 FSQ - Finite Scalar Quantization (~270行)

**源文件**: `finite_scalar_quantization.py`
**论文**: https://arxiv.org/abs/2309.15505

```
抄写顺序:
1. __init__() — 理解 levels, basis, codebook_size 的关系
2. bound() — tanh 边界 + round_ste
3. symmetry_preserving_bound() — 对称保持版本
4. quantize() — 核心量化 (含 noise dropout)
5. _scale_and_shift() / _scale_and_shift_inverse()
6. codes_to_indices() / indices_to_codes()
7. indices_to_level_indices()
8. forward() — 完整前向流程
```

**关键概念**:
- 无学习 codebook, 每个维度独立量化到 L 个 level
- `levels = [8,5,5,5]` → codebook_size = 1000
- `_basis` 用 cumprod 实现 mixed-radix 索引编码

### 1.3 验证练习

```python
# 在 Colab 中运行验证
fsq = FSQ(levels=[8, 5, 5, 5])
x = torch.randn(1, 100, 4)
out, indices = fsq(x)
print(f"输出形状: {out.shape}")       # [1, 100, 4]
print(f"索引形状: {indices.shape}")    # [1, 100]
print(f"索引范围: [0, {indices.max()}]") # [0, 999]

# 验证 indices ↔ codes 往返
codes = fsq.indices_to_codes(indices)
assert torch.allclose(out, codes, atol=1e-5)
```

---

## Session 2: LFQ - Lookup Free Quantization (进阶量化)

**目标**: 理解二进制量化 + entropy loss
**预计时间**: 2-3 小时
**难度**: ★★☆☆☆

**源文件**: `lookup_free_quantization.py` (~527行)
**论文**: https://arxiv.org/abs/2310.05737

### 2.1 Helper Functions (~20行)

```
抄写内容:
- entropy(prob, eps) — 信息熵计算
- mult (partial of torch.einsum)
```

### 2.2 LFQ 核心 (~500行)

```
抄写顺序:
1. __init__() — 理解 codebook_dim, binary codebook, 可学习温度
2. indices_to_codes() — 位操作: 索引 → 二进制 → {-1, +1}
3. quantize() — 核心: sign(z) 量化 + STE
4. forward() 第一部分 — 输入处理, project_in, 量化
5. forward() 第二部分 — entropy loss 计算 (per-sample + batch)
6. forward() 第三部分 — 输出处理, project_out
```

**关键概念**:
- 每个维度量化到 {-1, +1}, 无需 codebook lookup
- Entropy loss = diversity_loss + per_sample_entropy_loss
  - diversity: 鼓励所有 code 被使用 (batch 级别的熵要高)
  - per_sample: 每个样本的量化要确定 (sample 级别的熵要低)
- 位操作: `2^0, 2^1, ..., 2^(d-1)` 作为 basis 转换索引

### 2.3 验证练习

```python
lfq = LFQ(dim=64, codebook_size=65536)  # 2^16
x = torch.randn(1, 100, 64)
quantized, indices, entropy_loss = lfq(x)
print(f"量化输出: {quantized.shape}")    # [1, 100, 64]
print(f"索引: {indices.shape}")           # [1, 100]
print(f"Entropy loss: {entropy_loss:.4f}")
```

---

## Session 3: VectorQuantize 核心 (重点)

**目标**: 掌握经典 VQ-VAE 实现
**预计时间**: 3-4 小时
**难度**: ★★★☆☆

**源文件**: `vector_quantize_pytorch.py` (~1,663行)

### 3.1 基础设施 (~200行)

```
抄写顺序:
1. append_dims_to() — 广播辅助
2. cdist(x, y) — 欧几里得距离矩阵
3. log(t, eps) — 安全 log
4. sample_vectors(samples, num) — 随机采样向量
5. batched_sample_vectors(samples, num) — 批量版本
6. batched_bincount(x, minlength) — 批量 bincount
7. kmeans(samples, num_clusters, num_iters) — K-means 聚类
```

**关键概念**:
- `cdist` 用展开式 `||a-b||^2 = ||a||^2 + ||b||^2 - 2<a,b>` 实现
- K-means 用于 codebook 初始化

### 3.2 梯度技巧 (~80行)

```
抄写内容:
- straight_through(src, tgt) — 经典 STE (VQ-VAE 原版)
- rotate_to(src, tgt) — Rotation Trick (论文 2410.06424)
- directional_reparam(src, tgt) — Directional Reparameterization
```

**关键概念**:
- STE: 前向用 tgt, 反向梯度从 src 传
- Rotation Trick: 找旋转矩阵 R 使 R·src = tgt, 保持梯度方向性
- Directional Reparam: `tgt_norm * src / src_norm` 保持方向

### 3.3 EuclideanCodebook (~300行)

```
抄写顺序:
1. __init__() — 理解 embed, cluster_size, initted 等 buffer
2. init_embed_() — K-means 延迟初始化
3. expire_codes_() — 过期未使用的 code (替换为随机活跃 batch 向量)
4. update_with_ema() — EMA 更新 codebook
5. forward() — 完整流程: 距离计算 → 最近邻 → 更新 → 返回
```

**关键概念**:
- Exponential Moving Average 更新 (不用梯度直接更新 codebook)
- Laplace smoothing: `(N + eps) / (sum(N) + codebook_size * eps)`
- Dead code expiration: 使用频率低于阈值的 code 被替换

### 3.4 CosineSimCodebook (~100行)

```
抄写内容:
- 和 EuclideanCodebook 类似, 但用 cosine similarity
- L2 normalize embeddings
- 使用 einsum 计算相似度
```

### 3.5 VectorQuantize 主类 (~600行)

```
抄写顺序:
1. __init__() — 参数很多, 分组理解:
   - 基础: dim, codebook_size, codebook_dim
   - 多头: heads, separate_codebook_per_head
   - 距离: use_cosine_sim
   - 梯度: straight_through, rotation_trick, directional_reparam
   - 正则: commitment_weight, orthogonal_reg_weight
   - 过期: threshold_ema_dead_code, sample_codebook_temp
2. forward() — 核心前向 (分段抄写):
   a. 输入处理 (image_fmap, channel_first, 多头拆分)
   b. codebook_dim 投影
   c. codebook forward (距离 + 量化)
   d. 梯度估计 (STE / rotation / directional)
   e. commitment loss + orthogonal reg loss
   f. 输出重组
3. get_output_from_indices() — 从索引重建输出
```

### 3.6 验证练习

```python
vq = VectorQuantize(dim=256, codebook_size=512, rotation_trick=True)
x = torch.randn(1, 100, 256)
quantized, indices, commit_loss = vq(x)
print(f"量化输出: {quantized.shape}")
print(f"commit loss: {commit_loss:.4f}")

# 验证从索引重建
reconstructed = vq.get_output_from_indices(indices)
assert torch.allclose(quantized, reconstructed, atol=1e-5)
```

---

## Session 4: ResidualVQ + GroupedResidualVQ

**目标**: 理解残差量化架构
**预计时间**: 2-3 小时
**难度**: ★★★☆☆

**源文件**: `residual_vq.py` (~544行)

### 4.1 ResidualVQ (~350行)

```
抄写顺序:
1. __init__() — 多个 VectorQuantize 层堆叠
2. forward() — 核心循环:
   a. residual = x
   b. for each quantizer: quantize(residual), residual -= quantized
   c. 累积所有 quantized 输出
3. stochastic_sample_codes — 随机采样码本层数
4. get_output_from_indices() — 从多层索引重建
```

**关键概念**:
- 残差量化: 每层量化前一层的残差误差
- 层间共享 codebook 选项
- 随机深度: 训练时随机采样子集层

### 4.2 GroupedResidualVQ (~150行)

```
抄写内容:
- 将特征分组, 每组独立做 ResidualVQ
- 提高参数效率
```

### 4.3 验证练习

```python
rvq = ResidualVQ(dim=256, codebook_size=256, num_quantizers=8)
x = torch.randn(1, 100, 256)
quantized, indices, commit_loss = rvq(x)
print(f"量化: {quantized.shape}")     # [1, 100, 256]
print(f"索引: {indices.shape}")        # [8, 1, 100]  (num_quantizers, batch, seq)
print(f"loss: {commit_loss:.4f}")
```

---

## Session 5: SimVQ + 其他变体

**目标**: 学习简化版 VQ 和其他变体
**预计时间**: 2-3 小时
**难度**: ★★★☆☆

### 5.1 SimVQ (~209行)

**源文件**: `sim_vq.py`

```
抄写顺序:
1. __init__() — frozen random codebook + learnable transform
2. forward() — 量化流程 (使用 rotation trick)
3. 理解 implicit neural codebook 的设计
```

**关键概念**:
- 冻结随机 codebook, 学习变换网络
- 避免复杂的 codebook 更新机制
- 和 rotation trick 配合使用

### 5.2 BinaryMapper (~168行)

**源文件**: `binary_mapper.py`

```
抄写内容:
- 二进制映射量化 (VAE 的替代方案)
- KL loss 计算 + thresholding
- binary entropy
```

### 5.3 RandomProjectionQuantizer (~73行)

**源文件**: `random_projection_quantizer.py`

```
抄写内容:
- Xavier 初始化随机投影矩阵
- einsum 投影 + VQ 量化
- 非常短小, 适合快速抄写
```

### 5.4 LatentQuantize (~322行)

**源文件**: `latent_quantization.py`

```
抄写顺序:
1. __init__() — 可学习量化值 (不同于 FSQ 的固定值)
2. quantize() — 最近邻到可学习 grid point
3. forward() — 含 commitment + quantization loss
```

### 5.5 验证练习

```python
# SimVQ
sim_vq = SimVQ(dim=256, codebook_size=512, rotation_trick=True)
x = torch.randn(1, 100, 256)
quantized, indices, loss = sim_vq(x)

# LatentQuantize
lq = LatentQuantize(levels=[5, 5, 8], dim=256)
x = torch.randn(1, 100, 256)
quantized, indices, loss = lq(x)
```

---

## Session 6: Residual 变体 + Utils

**目标**: 完成所有残差变体和工具类
**预计时间**: 2-3 小时
**难度**: ★★★☆☆

### 6.1 ResidualLFQ + GroupedResidualLFQ (~299行)

**源文件**: `residual_lfq.py`

```
抄写内容:
- ResidualLFQ: LFQ 的残差版本
- GroupedResidualLFQ: 分组残差版本
- 和 ResidualVQ 结构类似, 但用 LFQ 作为基础量化器
```

### 6.2 ResidualFSQ + GroupedResidualFSQ (~346行)

**源文件**: `residual_fsq.py`

```
抄写内容:
- ResidualFSQ: FSQ 的残差版本
- GroupedResidualFSQ: 分组残差版本
```

### 6.3 ResidualSimVQ (~227行)

**源文件**: `residual_sim_vq.py`

```
抄写内容:
- SimVQ 的残差版本
```

### 6.4 Sequential Wrapper (~105行)

**源文件**: `utils.py`

```
抄写内容:
- QUANTIZE_KLASSES tuple
- Sequential 类: 包装量化器 + 普通层
- 处理多输出返回值
```

### 6.5 __init__.py (~40行)

```
抄写内容:
- 所有模块的导入和导出
```

---

## Session 7: Examples - VQ-VAE 实战

**目标**: 在 Colab 中跑通完整的 VQ-VAE 训练
**预计时间**: 2-3 小时
**难度**: ★★☆☆☆

### 7.1 VQ-VAE Autoencoder (~91行)

**源文件**: `examples/autoencoder.py`

```
抄写内容:
- SimpleVQAutoEncoder (用 Sequential 组合 Conv + VQ + Deconv)
- FashionMNIST 数据加载
- 训练循环 (reconstruction loss + commitment loss)
- 监控 active codebook 利用率
```

### 7.2 FSQ Autoencoder (~89行)

**源文件**: `examples/autoencoder_fsq.py`

```
对比 VQ-VAE 版本:
- 用 FSQ 替换 VectorQuantize
- 不需要 commitment loss
- 观察差异
```

### 7.3 LFQ Autoencoder (~108行)

**源文件**: `examples/autoencoder_lfq.py`

```
对比:
- 用 LFQ 替换
- 有 entropy loss
- 观察 codebook 利用率
```

### 7.4 SimVQ Autoencoder (~99行)

**源文件**: `examples/autoencoder_sim_vq.py`

---

## 练习建议

### 抄写方法
1. **先读后写**: 先通读整个文件, 理解结构, 再开始抄写
2. **分函数抄**: 每次抄一个函数/方法, 抄完立刻运行测试
3. **不看原码默写**: 理解后合上原码, 尝试默写, 对比差异
4. **注释先行**: 先写注释骨架, 再填充代码

### Colab Notebook 结构建议

每个 Session 的 Notebook 建议如下结构:
```
Cell 1: pip install + imports
Cell 2-N: 逐函数/类抄写, 每个 cell 一个完整单元
Cell N+1: 验证测试
Cell N+2: 个人笔记 / 关键理解点
```

### 重点关注的 Pattern
| Pattern | 出现位置 | 说明 |
|---------|---------|------|
| `z + (zhat - z).detach()` | FSQ, LFQ, VQ | Straight-Through Estimator |
| `einops.rearrange` | 全局 | 张量维度变换 |
| `pack_one / unpack_one` | 全局 | 处理不定形状输入 |
| `register_buffer` | Codebook | 不参与梯度的持久化张量 |
| `EMA update` | EuclideanCodebook | 无梯度 codebook 更新 |
| `is_img_or_video` + `rearrange` | VQ, FSQ, LFQ | 统一处理 1D/2D/3D 输入 |

### 核心论文对照阅读
| Session | 论文 |
|---------|------|
| 1 (FSQ) | [Finite Scalar Quantization](https://arxiv.org/abs/2309.15505) |
| 2 (LFQ) | [Language Model Beats Diffusion](https://arxiv.org/abs/2310.05737) |
| 3 (VQ) | [VQ-VAE](https://arxiv.org/abs/1711.00937), [Rotation Trick](https://arxiv.org/abs/2410.06424) |
| 4 (RVQ) | [SoundStream](https://arxiv.org/abs/2107.03312) |
| 5 (SimVQ) | [SimVQ](https://arxiv.org/abs/2411.02038) |

---

## 进度追踪

| Session | 内容 | 代码量 | 状态 |
|---------|------|--------|------|
| 1 | Helpers + FSQ | ~310行 | ⬜ |
| 2 | LFQ | ~527行 | ⬜ |
| 3 | VectorQuantize 核心 | ~1,663行 | ⬜ |
| 4 | ResidualVQ | ~544行 | ⬜ |
| 5 | SimVQ + 变体 | ~772行 | ⬜ |
| 6 | Residual 变体 + Utils | ~1,017行 | ⬜ |
| 7 | Examples 实战 | ~387行 | ⬜ |
| **总计** | | **~5,220行** | |

# baseline3_final：MoE-SSL 完整实验（与谭博讨论定稿）

> **仓库说明**：公开仓库只保留架构与训练代码（`model.py`、`tokenizer.py`、
> `panns_cnn6_gate.py`、`stage*.py` 等）。下文提到的评测脚本、`scripts/`、
> `results/` 与 `outputs/` 仅存在于完整实验目录，未上传 GitHub。

统一入口，便于从零重跑并整理结果。路径与 checkpoint 均通过 `config.py` 管理。

## 实验叙事

```
Stage1 SSL 对齐（无 MoE）
    → Stage2 feature-gate（mapper 池化特征 → MLP gate → 硬路由 + MAM）
        ├─ gate_only（冻结 mapper）          主方案 ~88% SVM
        └─ finetune_all（联合微调）          负面对照 ~80% SVM
    → 冻结 Stage1 mapper → Wav-Gate（CNN6 看原始音频）
        ├─ 纯 SSL（MAM）                     ESC 路由差（MAM ≠ oracle）
        └─ + Stage2 硬路由蒸馏               主方案 ~88% SVM，路由 ~99%+
    → Dataset 4-clf（CNN6 判数据集）        容量上界 ~99.7% test acc
```

**核心结论（论文用）**

| 问题 | 证据 |
|------|------|
| CNN6 能否从音频识别数据集？ | 4-clf test **~99.7%** → gating **容量足够** |
| 纯 SSL wav-gate 为何 ESC 路由差？ | MAM 目标 ≠ 下游 oracle，非容量问题 |
| 如何修复 wav-gate 路由？ | Stage2 feature-gate **硬路由蒸馏** |
| 能否 joint finetune？ | finetune_all **更差** → 必须 **冻结 mapper + 分阶段** |

Oracle 路由：ESC-50 / GTZAN → `beats`；SpeechCommandsV1 / FluentSpeechCommands → `whisper_large_v3`。

## 环境

```bash
cd /home/surf2025/mht/baseline3_final
source ../.venv/bin/activate
```

## 目录结构

```
baseline3_final/
  config.py                  # 数据路径、outputs/、results/ 常量
  model.py                   # Stage1SSLAligner, Stage2MoESSL, WavGateMoESSL
  stage1.py
  stage2_feature_gate.py
  stage_wavgate.py
  stage_dataset_clf.py
  eval_feature_gate_svm.py   # Stage2 下游 SVM
  eval_wavgate_svm.py        # Wav-gate 下游 SVM
  eval_dataset_clf.py        # 4-clf test acc（单独 JSON）
  eval_routing.py            # test split 路由 vs oracle
  eval_mapper_svm.py         # 单路 mapper 质量检查（可选）
  scripts/
    run_pipeline.sh          # 顺序跑全流程（前台）
    run_*_bg.sh              # 各阶段后台训练
    eval_all.sh              # 批量评测
  outputs/                   # 训练 checkpoint + log
  results/                   # 评测 JSON
```

## 训练流程

### 一键顺序跑（前台，耗时长）

```bash
bash scripts/run_pipeline.sh
```

### 分阶段后台跑（推荐）

```bash
bash scripts/run_stage1_bg.sh
# 等 Stage1 完成后：
bash scripts/run_stage2_gate_only_bg.sh
bash scripts/run_stage2_finetune_bg.sh      # 可选负面对照
bash scripts/run_wavgate_ssl_bg.sh
bash scripts/run_wavgate_distill_bg.sh      # 依赖 stage2_gate_only
bash scripts/run_dataset_clf_bg.sh
```

### 手动命令

```bash
# Step 1
python stage1.py --out_dir outputs/stage1

# Step 2a 主方案
python stage2_feature_gate.py --gate_only \
  --stage1_ckpt outputs/stage1/best_stage1_ssl.pt \
  --out_dir outputs/stage2_gate_only

# Step 2b 负面对照
python stage2_feature_gate.py \
  --stage1_ckpt outputs/stage1/best_stage1_ssl.pt \
  --out_dir outputs/stage2_finetune

# Step 3a 纯 SSL wav-gate
python stage_wavgate.py \
  --mapper_ckpt outputs/stage1/best_stage1_ssl.pt \
  --out_dir outputs/wavgate_ssl \
  --gate_balance_reg 0.0

# Step 3b feature-gate 蒸馏（主方案）
python stage_wavgate.py \
  --mapper_ckpt outputs/stage1/best_stage1_ssl.pt \
  --feature_gate_ckpt outputs/stage2_gate_only/best_stage2_ssl_moe.pt \
  --feature_gate_distill_reg 1.0 \
  --ckpt_by_route_acc \
  --out_dir outputs/wavgate_distill

# Step 4 4-clf 上界
python stage_dataset_clf.py --out_dir outputs/dataset_clf
```

## 评测

```bash
bash scripts/eval_all.sh
```

或单项：

```bash
# Stage2 SVM
python eval_feature_gate_svm.py \
  --encoder_ckpt outputs/stage2_gate_only/best_stage2_ssl_moe.pt \
  --dataset ESC-50

# Wav-gate distill SVM
python eval_wavgate_svm.py \
  --encoder_ckpt outputs/wavgate_distill/best_wavgate.pt \
  --dataset ESC-50

# test 路由（vs oracle）
python eval_routing.py \
  --encoder_type wavgate \
  --encoder_ckpt outputs/wavgate_distill/best_wavgate.pt

# 4-clf test（仅分类准确率）
python eval_dataset_clf.py \
  --clf_ckpt outputs/dataset_clf/best_dataset_clf.pt
```

## 结果文件说明

| 文件 | 内容 |
|------|------|
| `outputs/*/stage1_log.json` 等 | 训练 epoch 指标（train/val） |
| `outputs/wavgate_*/wavgate_log.json` | val 路由比例（**非 test**） |
| `results/*/ESC-50.json` 等 | **test** SVM 准确率 |
| `results/*/routing_test.json` | **test** 路由 vs oracle |
| `results/dataset_clf/test_acc.json` | **test** 4-clf 准确率 |

上界消融：SVM 时加 `--rep_mode concat_two_experts`。

## 与旧目录的关系

| 旧目录 | 对应 baseline3_final |
|--------|----------------------|
| `baseline3/` Stage1+Stage2 feature-gate | `stage1.py` + `stage2_feature_gate.py` |
| `baseline3_valid/` wav-gate exp4 | `stage_wavgate.py` → `outputs/wavgate_distill` |
| `baseline3_valid/` dataset 4-clf | `stage_dataset_clf.py` |
| `baseline3 copy/` 旧 legacy wav-gate | **不迁移**（checkpoint 与当前 PannsCnn6GatingNet 不兼容） |

**不要**混用不同目录训练的 checkpoint 做 eval。

## 默认超参

- `fixed_audio_len=160000`（10s @ 16kHz），wav-gate / 4-clf 训练与评测一致
- Stage2（gate_only / finetune）：`gate_entropy_reg=0.01`, `gate_balance_reg=0.03`
- Wav-gate SSL 对照：`gate_entropy_reg=0.01`, `gate_balance_reg=0.003`（对齐 exp2）
- Wav-gate distill 主方案：`feature_gate_distill_reg=1.0`, `gate_balance_reg=0.0`, `ckpt_by_route_acc`（对齐 exp4）

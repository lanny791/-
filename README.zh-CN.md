# PACE · 跨数据库运动质量评估

[English](README.md) · [论文表格与复现命令](REPRODUCIBILITY.md)

从骨架序列预测动作质量。模型在八个数据库之间共享运动编码器，通过组别条件调制与分组预测头适配不同的动作标签和评分量表。主系统融合六个神经网络成员与逐任务 ExtraTrees 的预测。留一库实验单独评估模型迁移到未参与训练的数据库时的表现。

## 目录

| 路径 | 用途 |
| --- | --- |
| `configs/` | 任务文件指纹、预处理规则和 22 个作业的参数 |
| `rehab/preprocess.py` | 从 Rehab-Pile 原始折目录构造任务数据 |
| `rehab/train.py`、`rehab/axes.py` | 骨架编码、运动学特征、受试者隔离与多任务训练 |
| `rehab/et.py`、`rehab/metrics.py` | 树模型和分类、回归指标 |
| `rehab/lodo.py`、`rehab/data9.py` | 留一库验证和 REHAB24-6 扩展验证 |
| `rehab/params.py` | 参数量和推理耗时 |
| `rehab/benchmark.py`、`rehab/stats.py` | 公开基线比较和任务级统计检验 |
| `rehab/supplement/` | 等模型数对照、训练样本口径对照和标签方向对照 |
| `rehab/gates/` | 共享与库特异适配器、序列及关节门控消融 |
| `tests/` | 使用合成数据的单元测试 |

## 安装

在仓库根目录运行命令。推荐 Python 3.12。补充实验和门控实验使用 Linux 进程锁与 CUDA。使用 GPU 时应先为当前驱动安装匹配的 PyTorch 2.7.1 构建。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m rehab.lodo --selftest
python -m rehab.stats --selftest
```

## 数据

请按数据集授权获取 Rehab-Pile。默认输入目录为 `data/rehabpile/`，每个任务对应同名的 NPZ 和 JSON 文件。NPZ 包含骨架坐标 `X`（样本、关节、坐标、时间）、标签 `y`、受试者编号 `subj` 和逐折测试掩码 `test`。分类任务另含 `classes`。JSON 记录骨架连接关系及适用的评分范围。

如已准备好 60 对文件，直接执行数据检查。若使用包含 `classification/` 与 `regression/` 的原始目录，先执行预处理。

```bash
python -m rehab.preprocess --raw data/raw --out data/rehabpile
python -m rehab check
python -m rehab list
```

检查覆盖 60 个任务、341 个任务与折的组合。重新压缩造成文件哈希变化时，程序另行核对数组内容和元数据。所有输入均需通过测试掩码指纹检查。训练时，同一库中任一任务的测试受试者均从该折的共享网络训练集中移除。

环境变量 `REHAB_DATA`、`REHAB_OUTPUT` 和 `REHAB_EXTRA` 分别指定任务数据、输出根目录和扩展数据目录。默认输出写入 `outputs/`。主作业按名称保存到 `outputs/main/`，已有目录会阻止同名作业覆盖。

## 主系统

```bash
python -m rehab run E1-m1 E1-m2 E1-m3 E1-m4 E1-m5 E1-m6 E2-et
python -m rehab ensemble
python -m rehab run E6-lodo-IRDS E6-lodo-KIMORE E6-lodo-UIPRMD
python -m rehab verify
```

`ensemble` 生成 S2。分类按等权融合神经网络与树模型的类别概率，回归按等权融合预测值并限制在任务评分范围内。`verify` 校验主系统与留一库作业的来源、预测覆盖和逐折指标。

每个任务先对有效折取算术平均，随后对 39 个分类任务等权平均。回归误差按数据库分别汇总。公开比较需要另行取得基线文件 `accuracy_ensemble.csv` 和 `balanced_accuracy_ensemble.csv`，两份文件均以 `dataset` 和 `fold` 标识任务与折。

```bash
python -m rehab.benchmark data/official_results
```

配对检验使用剔除 IRDS 和 KIMORE 后的 25 个可比分类任务。准确率和平衡准确率分别对九个模型的双侧符号检验进行 Holm 校正。39 项比较仅作描述统计。AUC 在项目内部评估。

## 消融、鲁棒性和扩展验证

```bash
python -m rehab run E3-film_none E3-head_task E3-inp_rel
python -m rehab run E4-frac25 E4-frac50 E4-frac75
python -m rehab run E5-rob-channels E5-rob-frames E5-rob-noise
python -m rehab run E8-params
```

E5 分别测试输入特征通道遮蔽、帧遮蔽和噪声扰动。E7 另需在 `data/rehab24/` 准备 `REHAB_clf_bn_E1` 至 `REHAB_clf_bn_E6` 的六对 NPZ 与 JSON 文件。

```bash
python -m rehab run E7-rehab-zero E7-rehab-joined
```

## 补充对照

先完成主系统的 `verify`。P0 在相同成员数下比较共享与逐库训练，P1 比较树模型的受试者排除范围，P2 比较留一库训练中的标签方向处理。双卡示例如下，单卡时将参数改为 `--gpus 0`。

```bash
python -m rehab.supplement.run check --gpus 0,1
python -m rehab.supplement.run run --gpus 0,1 --threads 4
python -m rehab.supplement.run status
python -m rehab.supplement.run audit
```

相同代码、输入与环境下重复执行 `run` 可从已校验的作业继续。运行状态位于 `outputs/supplement/`。

## 三种子预测头消融

先完成 E1-m1、E3-head_task 和补充对照 P0。以下命令复用已有预测，按 0、2、4 三个训练种子比较协议分组、逐任务预测头和三种等容量随机分组。随机分组只改变任务到预测头的映射，保留各任务原有的输入处理和条件编码。单卡顺序执行 88 个新增作业，已有完整预测时可直接运行 report。

```bash
python -m rehab.supplement.heads check
CUDA_VISIBLE_DEVICES=0 python -m rehab.supplement.heads run
python -m rehab.supplement.heads report
```

分类预测在完整输出上计算 Softmax，再提取任务有效类别。按折计算指标后取任务均值，结果及分组映射保存在 `outputs/heads/`。

## 配对统计与公开基准

将下方路径替换为补充对照 audit 生成的任务指标文件和 Rehab-Pile 的公开集成准确率表。默认读取 `outputs/heads/tasks.csv`，可通过 `--heads` 指定其他路径。每次运行需使用新的输出目录。

```bash
python -m rehab.paired --metrics path/to/task_metrics.csv --baseline path/to/accuracy_ensemble.csv --out outputs/paired
```

`matched25.csv` 汇总与公开基准相容的 25 项任务，外部比较仅使用准确率。全体 39 项分类任务按任务等权汇总。配对结果区分按库推断和任务级符号检验，组内多重比较采用 Holm 校正。`margins.csv` 仅供探索性分析。

## 预测误差复核

完成补充对照 audit 后执行以下命令。程序按折汇总三次重复的预测，比较逐库排除与逐任务排除下的融合结果，并输出类别分布、回归残差同向且树模型误差更大的比例，以及有效类别重新归一化的敏感性分析。输出路径须为新文件。

```bash
python -m analysis.diagnostics --out outputs/diagnostics.json
```

## 门控消融

使用 E1-m1 作为共同参照。B_fixed 使用固定比例的库特异适配器，C_gate 学习混合权重，D_shared 使用共享适配器。J0 和 J1 在关节池化前分别采用序列级和关节级门控。五个分支独立训练，均不参与 S2 融合。

```bash
CUDA_VISIBLE_DEVICES=0 python -m rehab.gates.run all
CUDA_VISIBLE_DEVICES=0 python -m rehab.gates.report
```

门控实验每次仅暴露一张 GPU。报告在 `outputs/gates/report/` 汇总各分支的预测、训练样本一致性和门控诊断。

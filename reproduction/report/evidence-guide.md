# AI 生成图像检测实验数据包

## 快速复核

在解压目录中使用 Python 3.12 的独立虚拟环境，运行以下命令。

```bash
python -m pip install -r replay-requirements.txt
python report/replay.py
```

无需 GPU 或原始照片。脚本以保存的特征、网络输出和数据清单为输入，调用原项目的特征标准化、训练及预测函数，复算三组 V5 测试并核对归档结果，重新拟合适配版逻辑回归，再生成对照结果。运行前请备份自行改动的四份 report 目录 CSV，运行会重写这些派生表。浮点运算顺序可能导致末位差异。原有阶段记录均保留。

## 文件索引

- 根目录为 CIFAKE 阶段。manifest.csv 是样本清单，metrics.csv 是结果表，predictions.csv 是逐图输出。各模型 CSV 给出逐轮损失、验证准确率和时间。
- highres 包含两个尺度的划分、训练曲线、配对统计及测试预测。
- jpeg/metrics.csv 对应图 3 的 96 个条件。0 表示跳过该轮编码。三份 *_scores.csv 共 9,600 次判定，测试图仍为 100 张。
- generators 记录新生成器的清单、裁剪和整图对照。相同文件名需结合来源识别。
- transfer 中的 samples.csv 对应 1,100 张图，external.csv 和 confirm.csv 各有 74 和 100 张。dev 中的 200 张生成图参与适配版训练。locked.json 为阈值和模型设置。inputs.npz、external_inputs.npz、confirm_inputs.npz 依次对应三份清单的行序。native 和 jpeg 为 558 维特征，base 和 stress 为原网络分数。
- report/metrics_all.csv 有 78 条汇总，scores_all.csv 有 13,884 条逐图预测，paired.csv 和 intervals.csv 分别为表 14 的配对统计和表 15 的 Wilson 区间。比率取值 0 到 1。所有小数均保留计算精度。
- references 存有项目原有的 25 篇扩展书目，编号与报告内的 14 条正式引文相互独立。

## 字段与试验边界

- pool 依次为 main（同来源新图）、external（外部探索）、confirm（独立复核）。condition 为 original（跳过额外预编码）或 recompressed（中心区域先编码 Q90）。卷积网络均在缩至 160 后执行 Q90。
- 真值及预测中 1 表示 AI，0 表示真实。status=archived 指原始记录中的 36 组，包含事后参考行。主比较只用 confirm 的 v4_default / original 与 adapted / recompressed。exploratory 为新增 42 组诊断，不应用来更新主结果。
- v4_default 采用默认阈值，v4 对原网络校准，v5 为基础融合版，native_only 为基础版仅统计分支，mixed 为 430 图 SVM，adapted 为 530 图适配版。adapted_no_cnn 去掉适配版网络分数，rbf_same 在相同 530 图上换成 SVM。
- no_quantiles、no_correlation、no_grid、no_spectrum 分别去除分位数、自相关、网格、频带特征后重训。no_aug 只用原裁剪拟合。各项均只在原校准集上定阈值。
- 截断后的网络分数乘 0.1 再与统计分支分数相加。scores_all 中同图跨条件匹配键为 pool、source、file。AUC 和 AP 使用原始连续分数。
- 配对检验采用双侧精确二项检验。复核图每类 50 张，同提示词会造成相关性，未校正多重比较。比例区间未包含训练波动。

## 版本与来源

项目代码、公开权重、完整图片下载及训练步骤见 [Coxx101/FALCON-Net](https://github.com/Coxx101/FALCON-Net/tree/c8c9d6b91617da13dcfb15e9fdcc1823a716ec5d/reproduction)。本包不重新分发原始图像和神经网络权重。图像源和版本见 references/references.md 及各阶段清单。replay.py 使用现有图像特征，不能替代从源图重新提取特征的端到端测试。

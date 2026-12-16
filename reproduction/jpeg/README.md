# JPEG 编码历史、误判与分支敏感性

[中文图表报告](JPEG-study.pdf) 展示本次固定训练和测试结果。表格和文件名中的 0 是跳过该次编码，绝不表示 JPEG 质量 0。查看实测值可直接打开 metrics.csv，无需安装训练环境。

## 实验协议

使用上一级 [高分辨率实验](../highres/README.md) 的 160 像素双分支模型、450 张图的既有划分和预处理。训练 300、验证 50、测试 100，三个集合互斥。抽取 512 像素中心视野，再用 Lanczos 缩至 160 像素。测试图像分别来自真实照片与 Stable Diffusion 生成图各 50 张。原始归档里这两组的格式恰好分别全是 JPEG 和 PNG，未消除早期编码造成的潜在偏差。

使用作者的 resnet.py。两个单分支模型均从头训练，进入第一层卷积前将另一分支的三个通道置零，保持分类器形状不变。相同的训练图、初始权重种子 42、批量 16、AdamW、学习率 0.0005、权重衰减 0.01、二元交叉熵与 6 轮预算。验证准确率最高的最早一轮用于评估。所有模型只用 Q90 输入训练。做编码对照时，权重与阈值不变。分支敏感性对应各自训练出来的检测器，不能解释为融合模型内部的因果贡献。

对同一份缩放后、尚未加入实验 JPEG 编码的 RGB 像素，先选跳过、Q75、Q90、Q95，再独立选择跳过、Q95、Q90、Q85、Q80、Q75、Q70、Q50。每一次都用 Pillow 4:2:0。第二次的各档都从该行的同一份像素开始。首轮 Q90 重建文件均与上一版本逐字节一致。每模型 32 个条件，其中 3 对编码路径完全相同（如 0 → 90 和 90 → 0），脚本共享这些计算结果。三模型共 96 个条件、9,600 条记录，独立测试样本仍为 100 张。只有 JPEG 质量档位与论文 Table VIII 部分重合，模型、数据与编码历史不同。

## 文件与统计口径

- inputs.csv 列出原始格式、源图尺寸、目标路径及编码前 RGB 哈希。data 中的 PNG 仅用于无损保存中间像素。
- both_scores.csv、inp_scores.csv 和 lvp_scores.csv 保存每张图的生成类分数与判定。分类阈值 0.5。标签 0 为真实，1 为生成。分数未经校准。
- metrics.csv 含混淆矩阵、准确率、误报率、漏检率、生成类 AP、ROC AUC。AP 使用 sklearn 的 average_precision_score。gain 与 loss 分别是同一首轮质量下相对跳过第二次编码，改对和改错的张数。翻转率等于两者之和除以 100。
- historical_errors.csv 复核 CIFAKE 与第二阶段的原预测。flips_q90_q50.csv 包含从 Q90 基准到再压缩 Q50 改判的全部图像。
- comparisons.csv 在相同编码条件下比较双分支和各单分支。history_contrasts.csv 固定第二档，以第一次 Q90 为参照，比较其他初次编码路径。分类正确率的变化用百分点表示。各配对 p 值为双侧精确 McNemar 检验，未做多重比较校正，仅作探索。
- sensitivity.csv 先对每张图在七档再压缩上的变化等权取均值，再跨图取平均。flip 是分类翻转率，abs_score_change 是分数绝对变化，accuracy_change 是正确率变化。inp_minus_lvp 为配对差。以原图为单位在两类内分别有放回抽样，每类 50 张，5,000 次重采样保留相同图像的所有版本和所有模型配对关系。区间为 2.5% 和 97.5% 分位数。它不衡量重新训练模型产生的变异。

## 复核

Python 3.12。安装上一级 requirements.txt 和本目录 requirements-extra.txt。进入本目录后，复核已有结果只需要以下命令。

```bash
python analysis.py
python sensitivity.py
```

如从完整项目包重新推理，请先运行 python evaluate.py。只评估一个模型时可以传入 both、inp 或 lvp。权重在 ../highres/160，重新训练单分支使用 python train_branches.py。训练、推理和统计均覆盖同名结果，建议在副本内进行。

若只使用 Git 历史，需要先按上一级 highres 说明从原始归档恢复数据和双分支权重，在本目录执行 python prepare.py /path/to/hr.zip 重建测试输入，再训练单分支、推理和统计。Git 不包含数据及模型权重。报告文字针对本次归档，重新训练后应核对数字再使用。report.py 生成归档版图表，Linux 默认使用 Noto Sans CJK，其他系统可用 CJK_REGULAR 和 CJK_BOLD 指定字体文件。

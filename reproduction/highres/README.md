# FALCON-Net 分辨率配对实验

## 研究设计

研究问题是同一视野保留更多像素是否有助于检测。数据来自 [Rhythm Ghai 的 AI vs Real Images Dataset](https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset)。按数据集说明，真实照片来自 Unsplash，生成图来自 Stable Diffusion。使用文件夹标签，未逐图独立核验。原始归档 SHA-256 见 prepare.py。

从动物、城市、食物、自然和人物五个主题中，每个主题每类抽取 45 张。先校正 EXIF 方向，再取中心 512×512 视野。排除短边不足 512 的图，以 64 位差异哈希剔除距离不超过 5 的相似裁剪，不能保证排除所有相似场景。每个主题每类分配 30 张训练、5 张验证、10 张测试，总计 300 / 50 / 100 张。每张原图只属于一个集合。

两组都将同一裁剪以 Lanczos 缩至目标大小，统一保存为 Q90、4:2:0 JPEG。两类来源分别为 JPEG 和 PNG，先前压缩、相机处理以及数据源差异仍可能泄露类别。测试的 Q95、Q75、Q50 分别从 Q90 基准单独生成。Q95 无法恢复基准已损失的信息。另将未缩放的 512 裁剪保存为同样的 Q90，直接输入 160 模型，仅评估跨尺寸迁移。

两组采用作者的 INP、LVP 和裁剪 ResNet，初始化种子 42，AdamW 学习率 0.0005、权重衰减 0.01，批量 16，训练 6 轮。以验证准确率最高的首轮为准，测试阈值 0.5。一次训练只改变输入尺寸，模型看到的局部纹理尺度也随之改变。旧 CIFAKE 实验的数据来源、规模和训练方案不同，不能用作分辨率对照。

## 复现

按项目根目录说明安装依赖，在 highres 目录执行。压缩包已有样本和权重，直接运行最后两条命令即可复核。仅用 Git 恢复时，先下载上述 Kaggle 原始归档。重新训练会覆盖本目录内的同名权重和日志。

```bash
python prepare.py /path/to/hr.zip
python native.py /path/to/hr.zip
python train.py
python evaluate_hr.py
python verify_hr.py
```

- 32 与 160 子目录分别保存划分、训练日志和权重。512 子目录仅含测试数据。
- metrics.csv 记录准确率、ROC AUC 和混淆矩阵。predictions.csv 按源图路径配对，1 表示生成类。
- paired.txt 按 metrics.csv 的行序从 0 编号。gain 为由错变对，loss 为由对变错。双侧精确 McNemar 检验仅描述本次配对样本，未校正多重比较。
- features.png 展示动物和城市场景两类各自首个测试样本的通道均值图，分数越高越倾向生成类。图像按列共享色标。


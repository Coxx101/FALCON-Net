# FALCON-Net 课程复现

[课程报告与结果表](report/) · [**整包下载（13.2 MB）**](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-all.zip) · [Word](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-report.docx) · [PDF](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-report.pdf) · [实验数据与复算代码](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-data.zip)

本目录收录五个阶段的代码、七份训练权重、数据清单、逐图预测、图表和报告。原始图像与训练集裁剪需从各阶段列出的数据源重建。下文及子目录文档中的项目根目录均指 `reproduction/`。版本标签保留各阶段实验快照，权重在后续提交中集中加入，请用 main 分支运行。

## 快速开始

使用 Python 3.12 和独立虚拟环境。从仓库根目录进入本目录，安装 CPU 版本依赖。V5 可直接检测短边至少 512 像素的自备图像，也可只用已保存的特征复算结果。

```bash
cd reproduction
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r jpeg/requirements-extra.txt
sha256sum -c weights.sha256
python transfer/predict.py /path/to/image.jpg
python transfer/verify.py
```

[V5 复核](transfer/README.md)中，预先选定的流程在 Z-Image-Turbo 和 Flickr2K 各 50 张图上准确率为 68%，原流程为 43%。样本量小，图像格式和来源有差异，不能据此判断任意图片真伪。参见[交互图表构建说明](viewer/README.md)。

## V1 CIFAKE 基线

下载下方列出的 CIFAKE 归档，在本目录重建样本后运行。

```bash
python sample.py /path/to/cifake.zip
python run.py data/test/REAL/0.jpg
python evaluate.py
```

上面的单图示例展示一次误判。输出为预测类别和生成类 sigmoid 分数，阈值 0.5，分数未经校准。请优先用 32×32 图片，其他大小会按原尺寸推理，效果没有验证。建议限制图片大小以免耗尽内存。

若要从头训练，请在项目副本中执行以下命令，会覆盖同名权重、日志、评估表和图。

```bash
python run.py
python evaluate.py
```

- run.py 提供训练、加载、输入预处理及推理。both、inp、lvp 分别代表双分支、仅频域、仅纹理。对应的 .csv 记录每轮训练情况，.pt 是最佳验证权重。
- evaluate.py 使用固定权重评估。metrics.csv 中 tn、fp、fn、tp 依次是真实正确、真实误报、生成漏检、生成正确。predictions.csv 按测试路径匹配同一张图片。0 为真实，1 为生成。
- features.png 固定展示每类前两张原图。INP 和 LVP 分别按 RGB 三通道均值绘制，每列共享色标。绿色表示正确，红色表示错误。accuracy.png 虚线是均衡测试集的 50% 参考线。
- manifest.csv 保存原始路径、标签和解码后 RGB 的 SHA-256。可选执行 python sample.py /path/to/cifake.zip 重新抽样，原始归档 SHA-256 为 1839206c1462371f5c885eda1660b448ea7abf52ee81fcc71e5e4651a4a11389。

## 来源及适用范围

[模型源码](https://github.com/humiaomiaohaha/FALCON-Net-Feature-Aggregation-of-Local-Patterns-for-AI-Generated-Image-Detection/tree/757238c106953b3e4d0165830e3942c4d6c35225) 的 networks/resnet.py 原样保存为 resnet.py。参考 Zhang 等，FALCON-Net，DOI 10.1109/TIFS.2026.3683286。另写 CPU 训练与评估入口。原代码 torch.meshgrid 可能提示未来版本需要 indexing 参数，在本次版本下不影响运行。

[数据集 CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)，Bird 与 Lotfi。真实图像来自 CIFAR-10，生成图像来自 Stable Diffusion。请遵守原数据及代码的授权要求。仅供课程研究，不能据此鉴定图像真伪。

## 高分辨率实验

参见 [高分辨率实验报告](highres/README.md)。上面的训练与评估命令仅适用于 CIFAKE。两个实验分别保存权重。Git 标签 v1.0-cifake 为基线，v2.0-highres 为配对实验。

## JPEG 编码历史与分支实验

第三阶段见 [实验说明](jpeg/README.md) 和 [中文报告](jpeg/JPEG-study.pdf)。Git 标签为 v3.0-jpeg。该阶段沿用 highres/160 中的双分支权重，另行训练 INP 与 LVP 单分支。全部预测和汇总在 jpeg 目录中。

## 新生成器测试

参见 [四组新生成器与 SDXL 对照](generators/README.md)，版本 v4.0-generators。

## V5 检测器

本轮改进、局限和复核见 [跨生成器实验](transfer/README.md)。在本目录运行 `python transfer/predict.py /path/to/image.jpg` 使用本轮独立复核选定的适配版。原有 run.py 不受影响。

## 参考文献与实验对照

[阅读 25 篇论文的用途说明及相关工作草稿](references/references.md) · [七页 PDF](references/references.pdf) · [BibTeX 引文](references/FALCON.bib)

[1] 为复现对象，[2] 对应 CIFAKE 数据集。其余论文用于解释方法、分析局限或设计对照。代码版本与 11 项数据来源在书目末尾单列。

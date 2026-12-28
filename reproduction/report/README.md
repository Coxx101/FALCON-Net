# 基于局部纹理与多域统计特征的 AI 生成图像检测研究

[**整包下载（13.2 MB）**](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-all.zip) · [Word](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-report.docx) · [PDF](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-report.pdf) · [实验数据与复算代码](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/report/FALCON-data.zip)

结构图　[PNG](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/figures/FALCON-V5.png) · [PDF](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/figures/FALCON-V5.pdf) · [SVG](https://raw.githubusercontent.com/Coxx101/FALCON-Net/v5.1-report/reproduction/figures/FALCON-V5.svg)

整包含 Word、PDF 和实验数据压缩包。结构图可单独下载。在 reproduction 目录执行 `sha256sum -c report/SHA256SUMS.txt` 可校验各文件。

[课程报告 PDF](FALCON-report.pdf) · [可编辑 Word](FALCON-report.docx) · [全部结果](metrics_all.csv)

在 reproduction 目录运行 `python -m pip install -r replay-requirements.txt`，再运行 `python report/replay.py`。请先备份本目录四份派生表的本地修改。脚本保留 transfer 中的原始记录。独立压缩包的目录约定与指标解释见 [数据说明](evidence-guide.md)。

V4 默认与 V5 预选流程的独立复核准确率为 43% 和 68%。新增的同训练集分类器对照、逐组消融、配对测试和区间为补充分析，不更改独立复核时选定的流程。

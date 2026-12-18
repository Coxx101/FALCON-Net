# 实验可视化

在 `reproduction/` 下执行以下命令，浏览器访问 [本地展示页](http://127.0.0.1:3000/)。构建脚本会复制静态图表、实验指标、报告和参考文献，无需下载数据或训练模型。

```bash
python viewer/build.py ../preview
python -m http.server 3000 --bind 127.0.0.1 --directory ../preview
```

页面展示已有结果，包含 JPEG 编码实验、新生成器对照、V5 独立复核与参考文献。

## 文献页

在项目根目录运行 `python references/build.py`，从 references/papers.json 和数据清单生成 Markdown、BibTeX 和网页。PDF 为静态快照，内容更改后需用浏览器将网页打印至 references/references.pdf，选择 A4、启用背景、关闭页眉页脚。再运行 `python viewer/build.py ../preview` 同步展示页和文件。

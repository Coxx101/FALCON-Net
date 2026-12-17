# JPEG 实验可视化

在项目根目录运行 `python viewer/build.py ../preview`。构建脚本将 96 组指标嵌入页面，复制报告、特征图和数据。若需提供归档下载，将 FALCON-v4.zip 与 FALCON-v4.bundle 复制至生成目录。用 `python -m http.server 3000 --directory ../preview` 启动。页面只展示已有结果，不做上传或实时推理。
V5 展示页为 transfer.html，构建后还需将 FALCON-v5.zip、FALCON-v5.bundle 和 transfer/README.md（命名为 transfer-notes.md）放在预览目录以提供下载。

## 文献页

在项目根目录运行 `python references/build.py`，从 references/papers.json 和数据清单生成 Markdown、BibTeX 和网页。PDF 为静态快照，内容更改后需用浏览器将网页打印至 references/references.pdf，选择 A4、启用背景、关闭页眉页脚。再运行 `python viewer/build.py ../preview` 同步展示页和文件。若需下载含文献的完整 Git 历史，在提交后运行 `git bundle create ../preview/FALCON-refs.bundle --all`。

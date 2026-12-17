# JPEG 实验可视化

在项目根目录运行 `python viewer/build.py ../preview`。构建脚本将 96 组指标嵌入页面，复制报告、特征图和数据。若需提供归档下载，将 FALCON-v4.zip 与 FALCON-v4.bundle 复制至生成目录。用 `python -m http.server 3000 --directory ../preview` 启动。页面只展示已有结果，不做上传或实时推理。
V5 展示页为 transfer.html，构建后还需将 FALCON-v5.zip、FALCON-v5.bundle 和 transfer/README.md（命名为 transfer-notes.md）放在预览目录以提供下载。

# 已训练检测器对新生成器的测试

Q90、双分支、固定阈值 0.5 时，SDXL 参照组检出 43/50。新图共 118/200 被检出，真实照片误报 20/50。四组新图均为公开数据，按数据提供方说明标记，未自行调用生成器或独立核验出处。该实验不包含再训练、调参或新阈值选择。

|生成器|中心裁剪 Q90|整图 Q90|中心裁剪 Q90 后再 Q50|
|---|---:|---:|---:|
|FLUX.1-dev|35/50|36/50|18/50|
|FLUX.2-dev|22/50|33/50|6/50|
|Qwen-Image|32/50|32/50|10/50|
|Nano Banana Pro|29/50|29/50|8/50|

## 数据与对照

- 最早的 [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) 使用 Stable Diffusion 1.4。此处使用的是第二阶段在 [SDXL 与 Unsplash](https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset) 上训练的三组检测器，每组权重均核对 SHA-256。沿用 50 张真实照片和 50 张 SDXL 测试图，逐图核对三种编码条件与旧记录的分类结果。
- [grspo 的 GenEval2](https://huggingface.co/datasets?author=grspo) 三个输出集使用同一组 50 个文件编号，逐条核对提示词。按仓库名，种子 42、引导系数 4、50 步，分辨率 1024×1024。用 Python 随机种子 42 从 800 条中无放回抽 50 条。两代 FLUX 在其中 17 对上仅第一代被检出、4 对仅第二代被检出。paired.csv 为相同提示词上的双侧精确 McNemar 检验，未校正多重比较，探索性使用。
- [Nano Banana Pro](https://huggingface.co/datasets/ash12321/nano-banana-pro-generated-1k) 从独立的 200 张样本中按种子 42 无放回抽取 50 张。与前三组的提示词没有配对关系。manifest.csv 记录来源仓库、版本、文件、已知提示词与哈希。模型标注取自发布者。
- 新图均为 1024×1024 PNG。主实验与旧版一致，中心裁剪 512×512，Lanczos 缩至 160×160。Q90 为统一 JPEG 编码，Q90-Q50 为解码后再次以 Q50 编码，两次均使用 4:2:0。no-extra 表示不额外编码。额外用冻结双分支直接将新图整张缩至 160×160 并编码 Q90。整图测试只计算检出，不混用旧的真实图计算准确率。裁剪改变视野和纹理尺度，不能用本实验推断新一代生成器一定更难检测。
- 每个检测器每种编码条件只用同一组 50 张真实照片估计误报率。summary.csv 每行的准确率、AUC 和 AP 由一组生成图与这批照片合并计算。recall 为生成图检出率，low、high 为 95% Wilson 区间。样本量小，真实照片原始格式为 JPEG，场景、生成风格及编码历史仍有偏差。

## 运行

在项目根目录安装 requirements.txt 和 jpeg/requirements-extra.txt。已有得分可直接执行 python generators/summarize.py。项目包中包含三组权重和无损保存的中心裁剪，python generators/test_new.py 会复核旧预测并重跑主测试。需要整张源图时依次执行以下命令，原始下载目录由用户指定。

```bash
python generators/fetch.py ../raw-generators
python generators/test_new.py
python generators/full_frame.py ../raw-generators
python generators/summarize.py
```

完整权重和裁剪存于项目包，Git 仅跟踪脚本、来源清单及结果。Git 单独恢复还需按此前说明重建训练和测试数据及模型。原始整图不随包分发。

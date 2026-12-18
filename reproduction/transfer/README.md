# V5 跨生成器测试与复核

## 最值得关注的结果

独立复核使用 [Z-Image-Turbo](https://huggingface.co/datasets/lrzjason/ZImageTurboGen) 和 [Flickr2K](https://huggingface.co/datasets/yangtao9009/Flickr2K) 各 50 张。两组在确认方案前均未参与模型拟合、调参和阈值选择。旧流程为 V4 原版默认阈值，新流程为 adapted 适配版、先编码 Q90，按外部探索结果选定并在 Git 提交 [5a8e49a](https://github.com/Coxx101/FALCON-Net/commit/5a8e49a2e1627c9b501c91e5ce40b39f572acb26) 中记录。

|流程|检出 / 50|漏检|误报 / 50|准确率|ROC AUC|
|---|---:|---:|---:|---:|---:|
|V4 原流程|26|24|33|43%|0.452|
|V4 同样增加 Q90 预编码|26|24|30|46%|0.433|
|V5 选定流程|29|21|11|68%|0.762|
|V5 不加预编码，事后对照|40|10|12|78%|0.888|

新流程多检出 3 张、少误报 22 张。因每类 50 张，单张就会使该类比率变化 2 个百分点。不能把少量检出变化推及所有生成器。事后对照说明统一 JPEG 未必在新来源上有益，保留预先选定的方案为本轮结论。Z-Image-Turbo 用同一提示词 a photo 的不同种子，来源为有损 WebP，照片为 PNG，模型也可能借助压缩历史、题材和设备差异。不可据此鉴定图片真伪。

## 方法

原 FALCON-Net 保留原权重和 160 像素 Q90 输入。新增路径在 512×512 中心区域计算亮度及两种色差信号的局部残差，用邻域均方根归一化。提取残差和绝对残差的自相关、8 像素周期的相位能量、频谱分带统计及局部噪声分位数。实际只使用解码后像素，文件名、图像元数据和来源不进入分类器。

每张训练图以原中心裁剪和 JPEG Q90 版本各出现一次，训练集内标准化后截断至正负 4 个标准差。主版本用类别平衡的逻辑回归，C=0.03。分数叠加原网络裁剪至 ±6 的 logit 的 0.1 倍。mixed 对照使用 RBF 核 SVM。推理时可选择在两条路径之前加入一次 JPEG Q90，训练增广与推理预编码是两个不同步骤。模型输出是判别分数，不能解读为生成概率。

- v4 是原双分支。default 为原来的 0.5 概率阈值，即 logit 0；cal 为重新校准的阈值。
- v5 基础版只用原有 150 张 SDXL 和 150 张 Unsplash 训练。native_only 不加入原网络分数。开发集用过另外两种生成器的旧图来选择配置，故不能声称从未见过任何相关数据。
- mixed 加入 V4 的 FLUX.1-dev 与 Qwen-Image 各 50 张，以及 DIV2K 照片 30 张。
- adapted 再加入 V4 的 FLUX.2-dev 与 Nano Banana Pro 各 50 张，共 530 个训练样本。包含四种生成器的训练样本，不能用四组新图的结果证明对未知生成器的泛化。

## 怎样看三组实验

**主测试**用了 200 张全新生成图和 160 张照片。生成器来源沿用 generators/manifest.csv 固定版本，换了 50 条不同于前次的提示词，三组 GenEval2 提示词逐条配对，Nano Banana Pro 独立抽取。照片包含 100 张未使用的 Unsplash 和 60 张 DIV2K。另用 50 张 Unsplash 与 10 张 DIV2K 的得分独立校准每版阈值，让各自误报 6 张，固定后用于所有测试。配置与阈值在终测前提交为 [0dd1f56](https://github.com/Coxx101/FALCON-Net/commit/0dd1f567a304ec6f1a394dfe7e00222e1696e54b)。

|流程（不加预编码）|检出 / 200|误报 / 160|AUC|
|---|---:|---:|---:|
|V4 默认|125|69|0.632|
|V4 校准|36|13|0.632|
|V5 基础版|192|33|0.963|
|仅新增特征|195|35|0.966|
|V5 混合版|162|15|0.940|
|V5 适配版|200|20|0.999|

仅新增特征的 AUC 略高于融合结果，没有证据表明本次提升来自融合本身。基础版 33 次误报中，DIV2K 占 26 次。以测试集 ROC 上同样 16 次误报作描述性比较，V4 检出 45 张，基础版检出 170 张，仅新增路径检出 183 张。ROC 对照使用测试标签找工作点，不能当成实际固定阈值表现。将 512 裁剪先统一 JPEG 编码，基础版同误报时检出 151 张，V4 为 47 张。主测试没有区分出所有潜在影响，尤其是 SDXL 源图和真实照片原本的格式差异、中心裁剪与新分支的输入分辨率优势。

**外部探索**使用 [Seedream 4.5](https://huggingface.co/datasets/ash12321/seedream-4.5-generated-2k) 50 张与 [Kodak](https://r0k.us/graphics/kodak/) 24 张。基础版在无额外编码时误报 23/24。适配版统一预编码后检出 48/50，误报 8/24，因此选择这个方案独立复核。此处的结果已用于选择，不是独立证据。

**最终独立复核**见开头。抽取 Flickr2K 时两张裁剪后像素完全相同，统计前按同一伪随机序列补抽一张。1,274 份 512 裁剪没有 SHA-256 完全重复，仍可能存在近似场景。源图身份依据发布者说明。该项目为小规模研究，未跨训练种子复跑，没有保证日常照片上的误报率。

## 运行与复核

在项目根目录使用 Python 3.12 与 requirements.txt、jpeg/requirements-extra.txt。用 CPU 版 torch 2.7.1 即可。输入短边至少 512 像素。选择适配版作为默认是为了忠实复现预先固定的确认方案。原项目 run.py 仍对应 CIFAKE。

```bash
python transfer/predict.py /path/to/image.jpg
python transfer/predict.py /path/to/image.jpg --variant v5 --original
python transfer/verify.py
```

verify.py 会从保存的特征和参数重算各表，比较结果后写回。main 分支包含单图推理所需的 highres/160/both.pt。inputs.npz、external_inputs.npz、confirm_inputs.npz 保存所需特征和原模型分数，其他 npz 保存新增模型参数。summary.csv、external_summary.csv、confirm_summary.csv 对应三组实验，相关 scores 文件含逐图输出。cal 为校准阈值，roc10 为描述性 ROC 对照。主表中每种生成器 AUC 对全部照片、每种照片来源 AUC 对全部生成图计算。

### 从源图重建

在项目副本内操作。设工作目录为 ../work。放入 [原始高分辨率归档](https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset) hr.zip 和 [DIV2K 验证集](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) div.zip。以下命令会下载公开样本及覆盖同名中间结果，需网络及约 4 GB 工作空间。注意上游数据授权。Flickr2K 只按范围请求特定样本。完整性校验依赖现有清单，请保留 CSV。

```bash
python generators/fetch.py ../work/gen
python transfer/fetch_test.py ../work/new
python transfer/prepare.py ../work
python transfer/features.py ../work cnn
python transfer/features.py ../work small
python transfer/features.py ../work native
python transfer/features.py ../work jpeg
python transfer/stress.py ../work
python transfer/compare.py ../work
python transfer/study.py ../work
python transfer/lock.py ../work
python transfer/evaluate.py
python transfer/external.py ../work
python transfer/eval_external.py ../work
python transfer/confirm.py ../work
python transfer/eval_external.py ../work --confirm
python transfer/verify.py ../work
```

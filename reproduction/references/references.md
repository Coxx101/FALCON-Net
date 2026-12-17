# AI 生成图像检测 · 文献与实验对照

[1] 为直接复现论文，[2] 为 CIFAKE 数据集对应论文，其余为理论、对照与扩展阅读。保留上一版编号，仅在正文引用实际使用的条目。

## 相关工作草稿

### 从局部纹理到频谱

FALCON-Net 将频域噪声与局部像素关系结合，用于区分真实和生成图像 [1]。已有研究从上采样引起的频谱差异 [6–7]、相邻像素关系 [12] 和残差统计 [14] 等角度描述图像中的细微结构。重采样本身也可能引入周期性相关 [15]。为考察缩放前后保留的线索，本项目从 512 像素中心区域提取归一化残差、自相关与频带统计，并与 160 像素检测分支对照。

### 为什么要控制 JPEG 历史

JPEG 二次压缩的痕迹与量化矩阵及分块对齐方式有关 [16–17]。当照片和生成图来自不同格式时，编码差异可能成为分类线索 [18–19]。为此，项目固定同一批测试图，分别改变初次编码和再次编码的质量，并同时记录真实照片误报率和生成图漏检率。该设计可以观察编码条件变化下的判别差异，但无法消除采集阶段的编码历史。

### 如何判断跨生成器泛化

不同生成器的频谱痕迹存在差异，保留原始采样尺度与使用多来源数据是两条可检验的路径 [20,22]。增加生成器也可能带来训练分布冲突 [24]。项目据此将同源新图和未参与方案选择的外部生成器分开报告，并保留固定阈值下的错误数量，避免把测试集上选择的 ROC 工作点当作部署效果。

## 核心方法与成像原理

[1] Zhang D, Hu M, Chen J, et al. [FALCON-Net: Feature Aggregation of Local Patterns for AI-Generated Image Detection](https://doi.org/10.1109/tifs.2026.3683286). IEEE Transactions on Information Forensics and Security, 2026, 21, pp. 3842–3855.

项目用途　直接复现的论文。第 IV-B 节表 I 给出分支消融，表 VIII 给出 JPEG、缩放和模糊测试。论文用 ACC 与 AP，项目另外报告 ROC AUC。

[2] Bird JJ, Lotfi A. [CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images](https://doi.org/10.1109/access.2024.3356122). IEEE Access, 2024, 12, pp. 15642–15650.

项目用途　对应 V1 数据来源。真实图来自 CIFAR-10，生成图由 Stable Diffusion 1.4 生成。32 像素实验与高分辨率实验应分别报告。

[3] He K, Zhang X, Ren S, et al. [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/cvpr.2016.90). CVPR, 2016, pp. 770–778.

项目用途　用于说明残差连接。项目沿用 FALCON-Net 代码的前两个残差阶段，不能写成使用完整的 ResNet-50。

[4] Ojala T, Pietikäinen M, Mäenpää T. [Multiresolution gray-scale and rotation invariant texture classification with local binary patterns](https://doi.org/10.1109/tpami.2002.1017623). IEEE Transactions on Pattern Analysis and Machine Intelligence, 2002, 24(7), pp. 971–987.

项目用途　解释中心像素与邻域比较的传统思路。V1 的 LVP 采用方向加权，和经典旋转不变 LBP 有区别。

[5] Lukáš J, Fridrich J, Goljan M. [Digital Camera Identification From Sensor Pattern Noise](https://doi.org/10.1109/tifs.2006.873602). IEEE Transactions on Information Forensics and Security, 2006, 1(2), pp. 205–214.

项目用途　提供传感器模式噪声的取证背景。项目没有采集同一设备的参考指纹，不能将 INP 图直接解释为设备身份。

## 频域检测与跨模型迁移

[6] Durall R, Keuper M, Keuper J. [Watch Your Up-Convolution: CNN Based Generative Deep Neural Networks Are Failing to Reproduce Spectral Distributions](https://doi.org/10.1109/cvpr42600.2020.00791). CVPR, 2020, pp. 7887–7896.

项目用途　讨论上采样与频谱分布偏差。可解释频域特征的研究动机，不能由此断定不同生成器都会留下同一种谱峰。

[7] Frank J, Eisenhofer T, Schönherr L, et al. [Leveraging Frequency Analysis for Deep Fake Image Recognition](https://proceedings.mlr.press/v119/frank20a.html). ICML · PMLR, 2020, 119, pp. 3247–3258.

项目用途　以频率分析识别合成图。适合与第 6 篇对读，区分频域表征方法和上采样伪影成因。

[8] Wang SY, Wang O, Zhang R, et al. [CNN-Generated Images Are Surprisingly Easy to Spot… for Now](https://doi.org/10.1109/cvpr42600.2020.00872). CVPR, 2020, pp. 8692–8701.

项目用途　讨论后处理与跨生成器迁移。对应 V3 的 JPEG 评估和 V5 训练时加入 Q90 图像的做法。

[9] Ojha U, Li Y, Lee YJ. [Towards Universal Fake Image Detectors that Generalize Across Generative Models](https://doi.org/10.1109/cvpr52729.2023.02345). CVPR, 2023, pp. 24480–24489.

项目用途　讨论未知生成器上的迁移。用于解释为何只在同一生成器上划分测试图不足以评估泛化。

[10] Wang Z, Bao J, Zhou W, et al. [DIRE for Diffusion-Generated Image Detection](https://doi.org/10.1109/iccv51070.2023.02051). ICCV, 2023, pp. 22388–22398.

项目用途　以扩散重建误差作为检测线索，可放入方法比较。项目没有训练或运行 DIRE。

## 基准、纹理与残差统计

[11] Zhu M, Chen H, Yan Q, et al. [GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f4d4a021f9051a6c18183b059117e8b5-Abstract-Datasets_and_Benchmarks.html). NeurIPS, 2023, 36, pp. 77771–77782.

项目用途　提供跨生成器检测基准的设计参照。项目使用自建小样本对照，未在完整 GenImage 上测试。

[12] Tan C, Liu H, Zhao Y, et al. [Rethinking the Up-Sampling Operations in CNN-Based Generative Network for Generalizable Deepfake Detection](https://doi.org/10.1109/cvpr52733.2024.02657). CVPR, 2024, pp. 28130–28139.

项目用途　研究上采样与局部像素关系。可以用来解释 NPR 与 FALCON-Net 的 LVP 各自如何利用邻域信息。

[13] Tan C, Zhao Y, Wei S, et al. [Learning on Gradients: Generalized Artifacts Representation for GAN-Generated Images Detection](https://doi.org/10.1109/cvpr52729.2023.01165). CVPR, 2023, pp. 12105–12114.

项目用途　使用梯度表征研究生成痕迹。V5 使用局部滤波残差，与该文方法不同，引用时用于对比。

[14] Fridrich J, Kodovský J. [Rich Models for Steganalysis of Digital Images](https://doi.org/10.1109/tifs.2012.2190402). IEEE Transactions on Information Forensics and Security, 2012, 7(3), pp. 868–882.

项目用途　以隐写分析中的残差统计为背景。V5 使用的是归一化残差、自相关和分位数，未实现完整的富模型。

[15] Popescu AC, Farid H. [Exposing digital forgeries by detecting traces of resampling](https://doi.org/10.1109/tsp.2004.839932). IEEE Transactions on Signal Processing, 2005, 53(2), pp. 758–767.

项目用途　说明重采样可能留下周期相关性。V5 的裁剪与缩放路径也会改变这些量，周期峰本身不能证明图像由 AI 生成。

## 二次压缩、编码偏差与多源训练

[16] Huang F, Huang J, Shi YQ. [Detecting Double JPEG Compression With the Same Quantization Matrix](https://doi.org/10.1109/tifs.2010.2072921). IEEE Transactions on Information Forensics and Security, 2010, 5(4), pp. 848–856.

项目用途　研究相同量化矩阵下的二次 JPEG 检测。可解释 V3 的 Q90 再到 Q90 对照，质量参数相同也要核对编码器与量化表。

[17] Bianchi T, Piva A. [Detection of Nonaligned Double JPEG Compression Based on Integer Periodicity Maps](https://doi.org/10.1109/tifs.2011.2170836). IEEE Transactions on Information Forensics and Security, 2012, 7(2), pp. 842–848.

项目用途　研究块网格错位的二次 JPEG。V3 两轮编码之间没有裁剪，未检验网格错位，适合放在局限性一节。

[18] Grommelt P, Weiss L, Pfreundt FJ, et al. [Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets](https://doi.org/10.1007/978-3-031-92089-9_6). Computer Vision – ECCV 2024 Workshops, 2025, pp. 80–95.

项目用途　直接讨论生成图检测数据集中的编码偏差。可解释真实源图全为 JPEG、生成源图全为 PNG 时的混杂风险。ECCV 2024 研讨会论文集于 2025 年出版。

[19] Guillaro F, Zingarini G, Usman B, et al. [A Bias-Free Training Paradigm for More General AI-generated Image Detection](https://doi.org/10.1109/cvpr52734.2025.01741). CVPR, 2025, pp. 18685–18694.

项目用途　图 2、图 3 讨论内容、格式与分辨率等偏差和数据对齐。统一重编码不能保证消除历史编码线索。

[20] Park J, Owens A. [Community Forensics: Using Thousands of Generators to Train Fake Image Detectors](https://doi.org/10.1109/cvpr52734.2025.00772). CVPR, 2025, pp. 8245–8257.

项目用途　图 1、表 2 探讨训练生成器多样性和跨基准效果。用于说明 V5 的混合训练动机，需同时披露已参与训练的生成器。

## 扩散检测、原始尺度与新研究

[21] Corvi R, Cozzolino D, Zingarini G, et al. [On The Detection of Synthetic Images Generated by Diffusion Models](https://doi.org/10.1109/icassp49357.2023.10095167). ICASSP, 2023, pp. 1–5.

项目用途　讨论扩散模型图像的取证线索。用于介绍从 GAN 向扩散生成器扩展的动机，与第 10 篇的重建路线对照。

[22] Karageorgiou D, Papadopoulos S, Kompatsiaris I, et al. [Any-Resolution AI-Generated Image Detection by Spectral Learning](https://openaccess.thecvf.com/content/CVPR2025/html/Karageorgiou_Any-Resolution_AI-Generated_Image_Detection_by_Spectral_Learning_CVPR_2025_paper.html). CVPR, 2025, pp. 18706–18717.

项目用途　图 2 展示 SPAI 的频谱学习，表 1 在多个真实图来源上报告表现。V5 采用固定 512 像素中心区域，保留局部采样密度，但没有覆盖任意分辨率整图。

[23] Li C, Wang X, Li M, et al. [Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated Image Detection in Challenging Scenarios](https://openaccess.thecvf.com/content/ICCV2025/html/Li_Bridging_the_Gap_Between_Ideal_and_Real-world_Evaluation_Benchmarking_AI-Generated_ICCV_2025_paper.html). ICCV, 2025, pp. 20379–20389.

项目用途　图 1、表 2 将场景与现实传播条件纳入评估。V3 模拟 JPEG 再编码，不能等同于完整社交平台传播测试。

[24] Qin Z, Ji Y, Tao R, et al. [Scaling Up AI-Generated Image Detection with Generator-Aware Prototypes](https://openaccess.thecvf.com/content/CVPR2026/html/Qin_Scaling_Up_AI-Generated_Image_Detection_with_Generator-Aware_Prototypes_CVPR_2026_paper.html). CVPR, 2026, pp. 43008–43017.

项目用途　图 1 分析增加生成器时可能出现的收益停滞或退化。适合与第 20 篇对读，不能单凭生成器数量推断检测能力。

[25] Li K, Ren W, Wang W, et al. [Detecting Compressed AI-Generated Images via Phase Spectrum Robustness](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Detecting_Compressed_AI-Generated_Images_via_Phase_Spectrum_Robustness_CVPR_2026_paper.html). CVPR, 2026, pp. 35427–35436.

项目用途　图 1、表 2 和表 4 对应压缩影响及扩散模型测试。该文研究傅里叶相位谱；V5 的 8 像素网格统计和频带能量不等同于该方法。

## 代码与数据来源

- [模型源码 · 固定提交 757238c](https://github.com/humiaomiaohaha/FALCON-Net-Feature-Aggregation-of-Local-Patterns-for-AI-Generated-Image-Detection/tree/757238c106953b3e4d0165830e3942c4d6c35225)　V1–V5 · networks/resnet.py

- [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)　V1 · CIFAR-10 与 SD 1.4

- [AI vs Real Images Dataset](https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset)　V2–V5 · Unsplash 与 SDXL

- [FLUX.1-dev](https://huggingface.co/datasets/grspo/GenEval2_FLUX.1-dev_seed42_guidance4.0_steps50_resolution1024x1024_num_images1/tree/a205c583b6fdabf3d91ca4bb3db19d7495fcc21b)　V4–V5 · GenEval2 配对提示词

- [FLUX.2-dev](https://huggingface.co/datasets/grspo/GenEval2_FLUX.2-dev_seed42_guidance4.0_steps50_resolution1024x1024_num_images1/tree/4725cb09754ce4cc6dc44500a030a34869ec403f)　V4–V5 · GenEval2 配对提示词

- [Qwen-Image](https://huggingface.co/datasets/grspo/GenEval2_Qwen-Image_seed42_guidance4.0_steps50_resolution1024x1024_num_images1/tree/1f6d401ead47fad153dd8b3c894f90b889750647)　V4–V5 · GenEval2 配对提示词

- [Nano Banana Pro](https://huggingface.co/datasets/ash12321/nano-banana-pro-generated-1k/tree/01f43edd35eb2f47f5ea77cfb223d173083d61ad)　V4–V5 · 独立样本

- [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)　V5 · 真实图与校准照片

- [Kodak](https://r0k.us/graphics/kodak/)　V5 · 外部探索照片

- [Seedream 4.5](https://huggingface.co/datasets/ash12321/seedream-4.5-generated-2k)　V5 · 外部探索生成图

- [Flickr2K](https://huggingface.co/datasets/yangtao9009/Flickr2K)　V5 · 独立复核照片

- [Z-Image-Turbo](https://huggingface.co/datasets/lrzjason/ZImageTurboGen)　V5 · 独立复核生成图

生成器身份依据发布者说明。项目在各阶段保存了样本清单、文件来源和校验值。上述链接指向实际使用的数据资源，可随项目报告另列。

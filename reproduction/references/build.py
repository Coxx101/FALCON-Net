"""Rebuild annotated HTML, Markdown and BibTeX from the checked catalogue."""
import json,html,re
from pathlib import Path
from html import escape as e
root=Path(__file__).resolve().parent
papers=json.loads((root/'papers.json').read_text())
assert len(papers)==25 and len({p['url'] for p in papers})==25
def bib(p):
    fields={'author':' and '.join(p['authors']),'title':'{'+p['title']+'}',
            'journal' if p['kind']=='article' else 'booktitle':p['venue'],'year':p['year'],
            'volume':p.get('vol'),'number':p.get('issue'),'pages':p['pages'].replace('-','--'),
            'doi':p.get('doi'),'url':p['url']}
    return '@'+p['kind']+'{'+p['key']+',\n'+',\n'.join('  '+k+' = {'+str(v)+'}' for k,v in fields.items() if v)+'\n}'
(root/'FALCON.bib').write_text('\n\n'.join(map(bib,papers))+'\n')
def short(p):
    people=[]
    for a in p['authors'][:3]:
        n,g=a.split(', ')
        people.append(n+' '+''.join(q[0] for q in re.split('[- ]',g)))
    return ', '.join(people)+(', et al.' if len(p['authors'])>3 else '.')
def venue(p):
    name=p['venue']
    for abbr in ['CVPR','ICCV','ICASSP']:
        if abbr in name:name=abbr
    if p['n']==7:name='ICML · PMLR'
    if p['n']==11:name='NeurIPS'
    v=name+', '+str(p['year'])
    if p.get('vol'):v+=', '+p['vol']
    if p.get('issue'):v+='('+p['issue']+')'
    return v+', pp. '+p['pages'].replace('-','–')+'.'
paras=[
('从局部纹理到频谱','FALCON-Net 将频域噪声与局部像素关系结合，用于区分真实和生成图像 [1]。已有研究从上采样引起的频谱差异 [6–7]、相邻像素关系 [12] 和残差统计 [14] 等角度描述图像中的细微结构。重采样本身也可能引入周期性相关 [15]。为考察缩放前后保留的线索，本项目从 512 像素中心区域提取归一化残差、自相关与频带统计，并与 160 像素检测分支对照。'),
('为什么要控制 JPEG 历史','JPEG 二次压缩的痕迹与量化矩阵及分块对齐方式有关 [16–17]。当照片和生成图来自不同格式时，编码差异可能成为分类线索 [18–19]。为此，项目固定同一批测试图，分别改变初次编码和再次编码的质量，并同时记录真实照片误报率和生成图漏检率。该设计可以观察编码条件变化下的判别差异，但无法消除采集阶段的编码历史。'),
('如何判断跨生成器泛化','不同生成器的频谱痕迹存在差异，保留原始采样尺度与使用多来源数据是两条可检验的路径 [20,22]。增加生成器也可能带来训练分布冲突 [24]。项目据此将同源新图和未参与方案选择的外部生成器分开报告，并保留固定阈值下的错误数量，避免把测试集上选择的 ROC 工作点当作部署效果。')]
sources=[
('模型源码 · 固定提交 757238c','https://github.com/humiaomiaohaha/FALCON-Net-Feature-Aggregation-of-Local-Patterns-for-AI-Generated-Image-Detection/tree/757238c106953b3e4d0165830e3942c4d6c35225','V1–V5 · networks/resnet.py'),
('CIFAKE','https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images','V1 · CIFAR-10 与 SD 1.4'),
('AI vs Real Images Dataset','https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset','V2–V5 · Unsplash 与 SDXL')]
import csv
with (root.parent/'generators/manifest.csv').open() as f:
    for name,repo,rev in dict.fromkeys((r['model'],r['repo'],r['revision']) for r in csv.DictReader(f)):
        sources.append((name,'https://huggingface.co/datasets/'+repo+'/tree/'+rev,'V4–V5 · '+('独立样本' if name=='Nano Banana Pro' else 'GenEval2 配对提示词')))
sources.extend([
('DIV2K','https://data.vision.ee.ethz.ch/cvl/DIV2K/','V5 · 真实图与校准照片'),
('Kodak','https://r0k.us/graphics/kodak/','V5 · 外部探索照片'),
('Seedream 4.5','https://huggingface.co/datasets/ash12321/seedream-4.5-generated-2k','V5 · 外部探索生成图'),
('Flickr2K','https://huggingface.co/datasets/yangtao9009/Flickr2K','V5 · 独立复核照片'),
('Z-Image-Turbo','https://huggingface.co/datasets/lrzjason/ZImageTurboGen','V5 · 独立复核生成图')])
title='AI 生成图像检测 · 文献与实验对照'
notice='[1] 为直接复现论文，[2] 为 CIFAKE 数据集对应论文，其余为理论、对照与扩展阅读。保留上一版编号，仅在正文引用实际使用的条目。'
md=['# '+title,notice,'## 相关工作草稿']+['### '+a+'\n\n'+b for a,b in paras]
body=['''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FALCON-Net · 参考文献</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f2;color:#193437;font:16px/1.65 Arial,"Noto Sans CJK SC",sans-serif}main{margin:auto;max-width:920px;padding:0 26px 48px}header,nav{display:flex;gap:18px;flex-wrap:wrap;align-items:center}header{justify-content:space-between;margin-top:22px;border-bottom:1px solid #cedbd6;padding-bottom:14px}a{color:#05675e;text-underline-offset:3px}nav{font-size:14px}section{margin:30px 0;background:white;padding:30px;border-radius:13px}small{font:bold 13px Arial;color:#086858;letter-spacing:1.4px}h1,h2,h3{line-height:1.4;margin:12px 0}h1{font-size:30px}h3{font-size:18px}p{margin:7px 0 12px}article{padding:14px 0;border-top:1px solid #dae3dd;break-inside:avoid}article p{color:#496166;font-size:14px;margin-bottom:0}article b{color:#a04121;font-size:14px}article a{font-weight:bold}aside{padding:13px 17px;background:#eaf3ef;font-size:14px;margin:16px 0}.src{padding:10px 0;display:flex;gap:10px;justify-content:space-between;border-top:1px solid #dae3dd}.src span{color:#476062;text-align:right}summary{cursor:pointer}a:hover{color:#a04121}
@media(max-width:610px){main{padding:0 12px}section{padding:18px}h1{font-size:25px}.src{font-size:13px}}
@page{size:A4;margin:16mm 17mm}
@media print{body{background:white;font-size:10.7pt;line-height:1.55}main,section{margin:0;padding:0;max-width:none}section+section{break-before:page}header{display:none}article{padding:11px 0}article p,article b,aside{font-size:9.7pt}a{text-decoration:none}h2{font-size:19pt}.src{padding:10px 0}*{-webkit-print-color-adjust:exact}}
</style><main><header><strong>FALCON-NET　/　V5</strong><nav><a href="transfer.html">实验结果</a><a href="references.pdf" download>PDF ↓</a><a href="FALCON.bib" download>BibTeX ↓</a><a href="references.md" download>Markdown ↓</a></nav></header>''']
def section(i,t):
    body.append(f'<section><small>FALCON-NET　 /　 RESEARCH NOTES　　 {i:02d}　/　07</small><h2>{t}</h2>')
section(1,title)
body.append('<p>'+notice+'</p><aside>建议先读 [18–19] 的编码偏差、[22] 的原分辨率频谱、[20,24] 的多源训练，以及 [25] 的压缩鲁棒性。</aside><h3>相关工作草稿</h3>')
for a,b in paras:body.append(f'<p><strong>{a}</strong></p><p>{b}</p>')
body.append('<aside>引用边界　V5 的特征组合、融合权重及测试数字来自本项目。相关文献只支持研究动机与对照设计。正文编号按本页书目，定稿时可随引用顺序重排。</aside></section>')
groups=['核心方法与成像原理','频域检测与跨模型迁移','基准、纹理与残差统计','二次压缩、编码偏差与多源训练','扩散检测、原始尺度与新研究']
for j,t in enumerate(groups):
    section(j+2,t);md.append('## '+t)
    for p in papers[5*j:5*j+5]:
        n=p['n'];url=p['url'];name=p['title'];desc=p['note']
        md.extend([f"[{n}] {short(p)} [{name}]({url}). {venue(p)}",'项目用途　'+desc])
        body.append(f'<article id="r{n}"><b>[{n}]　{p["topic"]}</b><br>{e(short(p))} <a href="{url}">{e(name)}</a>. {e(venue(p))}<p>{desc}</p></article>')
    body.append('</section>')
section(7,'代码与数据来源')
md.append('## 代码与数据来源')
for label,url,use in sources:
    md.append(f'- [{label}]({url})　{use}')
    body.append(f'<div class="src"><a href="{url}">{label}</a><span>{use}</span></div>')
last='生成器身份依据发布者说明。项目在各阶段保存了样本清单、文件来源和校验值。上述链接指向实际使用的数据资源，可随项目报告另列。'
body.append('<aside>'+last+'</aside></section></main></html>')
md.append(last)
(root/'references.md').write_text('\n\n'.join(md)+'\n')
(root/'references.html').write_text(''.join(body))

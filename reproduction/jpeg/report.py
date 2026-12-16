"""Build the Chinese visual report from the checked CSV tables."""
from pathlib import Path
import csv
import fitz
import os
import tempfile
from fontTools import subset
from fontTools.ttLib import TTFont

BASE=Path(__file__).resolve().parent
def read(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))

regular=os.getenv('CJK_REGULAR','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=os.getenv('CJK_BOLD','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
fonts=[fitz.Font(fontfile=path) for path in (regular,bold)]
navy='132C42'
teal='006A62'
red='B24D2B'
muted='466074'
line='D6E2E7'
pale='F0F5F7'
white='FFFFFF'
doc=fitz.open()
chars=set()

def rgb(c):
    return tuple(int(c[i:i+2],16)/255 for i in (0,2,4))

def rect(x,y,w,h,c):
    page.draw_rect(fitz.Rect(x,y,x+w,y+h),color=None,fill=rgb(c))

def text(x,y,s,size=11,c=navy,b=False,center=False):
    s=str(s)
    chars.update(s)
    w=fonts[b].text_length(s,fontsize=size)
    if center: x-=w/2
    if x+w>588 or x<7: raise ValueError((s,x,w))
    page.insert_text((x,y),s,fontname='FB' if b else 'FR',fontsize=size,color=rgb(c))

def start(number,title,sub):
    global page
    page=doc.new_page(width=595,height=842)
    for path,key in [(regular,'FR'),(bold,'FB')]:
        page.insert_font(fontname=key,fontfile=path)
    rect(36,32,20,4,teal)
    text(66,38,'FALCON-NET     /     JPEG 实验记录                                     V3.0     •     0'+str(number),10,teal,True)
    text(36,81,title,23,navy,True)
    text(36,107,sub,10,muted)
    rect(36,801,523,1,line)
    text(36,820,'课程复现    /    单次训练，固定测试样本    •    生成类记为正类，分类阈值 0.5',9,muted)

def section(y,s):
    text(36,y,s,14,navy,True)

def table(top,widths,labels,rows,h=26):
    assert sum(widths)==523
    for j,items in enumerate([labels]+rows):
        y=top+j*h
        rect(36,y,523,h,navy if not j else pale if j%2 else white)
        x=36
        for i,(w,s) in enumerate(zip(widths,items,strict=True)):
            text(x+w/2,y+h/2+3.5,s,10,white if not j else teal if not i else navy,not i or not j,True)
            x+=w
    rect(36,top+(1+len(rows))*h,523,.8,line)

def pct(x):
    return f'{float(x):.0%}'

def quality(q):
    return 'Q'+str(q) if q else '跳过'

def page1():
    start(1,'准确率上升时，哪类错误减少了？','双分支模型    /    160 × 160 像素    /    同一批 50 张真实照片和 50 张生成图')
    section(151,'从 Q90 到再次压缩至 Q50')
    for i,(big,cap,color) in enumerate([('73% → 83%','准确率 · 100 张',teal),('20 → 2','误报 · 50 张真实照片',teal),('7 → 15','漏检 · 50 张生成图',red)]):
        left=36+178*i
        rect(left,171,167,80,pale)
        text(left+12,207,big,19,color,True)
        text(left+12,233,cap,10,muted)
    text(36,280,'18 张原先误报的照片改判正确，8 张原先正确识别的生成图转为漏检。其余 74 张判断不变。')
    text(36,302,'净增 10 张正确，配对精确检验 p = 0.076。仅据这批样本，无法断言再次压缩会稳定提升准确率。',10,muted)
    section(346,'逐档复核双分支表现')
    rows=[]
    for q in second:
        r=metrics['both',90,q]
        rows.append(['基准' if not q else quality(q),pct(r['acc']),pct(r['fpr']),pct(r['fnr']),
                     f"{float(r['ap']):.3f}",f"{float(r['auc']):.3f}"])
    table(365,[88,87,87,87,87,87],['第二次编码','准确率','误报率','漏检率','AP','ROC AUC'],rows,25)
    text(36,614,'各档均从 Q90 独立生成。再编码到 Q85 时，50 张真实照片中有 32 张被误报，准确率降至 64%。',10,muted)
    section(658,'同样是 Q50，另一个数据集为何多答对了 12 张？')
    text(36,688,'CIFAKE 的 200 张测试图中，误报维持在 33 张，漏检从 23 张降至 11 张，准确率从 72% 升至 78%。',10.5)
    text(36,712,'这与上面的 160 像素模型方向不同。数据来源、训练协议与编码历史都变了，无法只归因于分辨率。',10.5)
    text(36,760,'误报率是被判成生成图的真实照片占比。漏检率是被判成真实照片的生成图占比。',9.5,muted)
    text(36,777,'AP 由生成类分数的精确率与召回率曲线计算。ROC AUC 衡量区分两类的排序表现。',9.5,muted)

def page2():
    start(2,'同一档 JPEG 质量，不同的编码历史','每格显示同一批 100 张图的准确率。行是第一次实验编码，列是第二次实验编码。')
    for j,(mode,label) in enumerate([('both','双分支'),('inp','仅 INP 频域噪声'),('lvp','仅 LVP 局部纹理')]):
        top=143+j*181
        section(top,label)
        for i,b in enumerate(second):
            text(120+58*i,top+24,quality(b),10,muted,True,True)
        for k,a in enumerate((0,75,90,95)):
            y=top+33+k*29
            text(58,y+18,quality(a),10,muted,True,True)
            for i,b in enumerate(second):
                acc=float(metrics[mode,a,b]['acc'])
                val=max(0,min(1,(acc-.4)/.5))
                color=''.join(f'{round(255*(x*(1-val)+y*val)):02x}' for x,y in zip(rgb('EFF6F6'),rgb('00534D')))
                rect(92+58*i,y,56,27,color)
                text(120+58*i,y+18,pct(acc),10.5,white if val>.50 else navy,True,True)
    text(36,697,'深色表示准确率更高。跳过表示不执行该次 JPEG 编码。两次都跳过时使用缩放后存为 PNG 的像素。',10,muted)
    text(36,726,'固定第二次 Q85 时，双分支模型先用 Q75 编码得到 81%，先用 Q90 编码则为 64%。',11,navy,True)
    text(36,749,'该差异提示编码历史值得控制。所有真实源图原为 JPEG，所有生成源图原为 PNG，无法排除来源偏差。',10,muted)
    text(36,771,'每次均使用 Pillow 的 JPEG 4:2:0 色度抽样。质量参数不同于压缩比例。',10,muted)

def page3():
    start(3,'哪个分支更容易改变判断？','固定初次编码 Q90，每张原图与七种独立再编码版本分别配对。三个模型使用相同划分和训练预算。')
    section(151,'同一批图像的判别结果')
    labels={'both':'双分支','inp':'仅 INP','lvp':'仅 LVP'}
    rows=[]
    for m in labels:
        for b in (0,50):
            r=metrics[m,90,b]
            rows.append([labels[m],'Q90' if not b else 'Q90 → Q50',pct(r['acc']),pct(r['fpr']),
                         pct(r['fnr']),f"{float(r['ap']):.3f}"])
    table(170,[90,107,85,85,85,71],['模型','编码路径','准确率','误报率','漏检率','AP'],rows,26)
    section(395,'判别翻转率与不确定性')
    sensitivity={(r['mode'],r['metric']):r for r in read('sensitivity.csv') if r['q1']=='90'}
    def rate(r,k):
        return float(r[k])*100
    for j,m in enumerate(labels):
        y=427+34*j
        text(36,y,labels[m],11,navy,True)
        r=sensitivity[m,'flip']
        a,c,b=[rate(r,k) for k in ('lower','mean','upper')]
        x=118
        rect(x,y-6,245,3,pale)
        rect(x+a*2.45,y-6,(b-a)*2.45,3,teal)
        page.draw_circle((x+c*2.45,y-4.5),4.6,fill=rgb(teal),color=None)
        text(380,y,f'{c:.1f}%   [ {a:.1f}%, {b:.1f}% ]',11,navy,True)
    r=sensitivity['inp_minus_lvp','flip']
    lo,mid,hi=[rate(r,k) for k in ('lower','mean','upper')]
    text(36,530,f'INP 减 LVP 的翻转率差为 {mid:+.1f} 个百分点，配对 95% 区间为 [ {lo:+.1f}, {hi:+.1f} ]。',11,teal,True)
    text(36,553,'图中横轴从 0% 到 100%。每张图先计算七个版本里改变判断的比例，再对 100 张图取平均。',10,muted)
    text(36,572,'区间由每类分层、按原图配对重采样 5,000 次得到。它不包含更换训练随机种子产生的波动。',10,muted)
    section(618,'如何解读')
    text(36,647,'区间包含零，单凭这批样本无法确定两者的翻转率有稳定差异。翻转既可能纠错，也可能引入新错误。',10.5)
    text(36,669,'因此要同时看误报率、漏检率和准确率。分支在这里指独立训练的模型，不能据此拆分融合模型的因果贡献。',9.8)
    text(36,712,'训练使用 300 张，验证使用 50 张，测试使用 100 张。每个模型训练 6 轮，按验证准确率选权重。',10,muted)
    text(36,733,'场景包括动物、城市、食物、自然和人物。固定随机种子 42，AdamW 学习率 0.0005，批量 16。',10,muted)
    text(36,754,'数据来自 Rhythm Ghai 的 AI vs Real Images Dataset。模型源于 Zhang 等人的 FALCON-Net。',10,muted)
    text(36,775,'本实验属于小样本课程扩展，不能直接与原论文的跨数据集平均值比较。',10,muted)

def page4():
    start(4,'同一次再压缩，判断向两个方向改变','双分支模型    /    每类选取测试清单中最先发生翻转的两张图。分数为 sigmoid 输出，未经概率校准。')

    from PIL import Image
    from prepare import compress,V2
    paths={r['source']:r['path'] for r in read('../highres/160/manifest.csv') if r['split']=='test'}
    flips=[r for r in read('flips_q90_q50.csv') if r['mode']=='both']
    for j,(label,caption,col) in enumerate([('0','真实照片 · 从误报到正确',teal),('1','生成图像 · 从正确到漏检',red)]):
        y=145+j*296
        section(y,caption)
        text(256,y,'Q90',10,muted,True,True)
        text(433,y,'Q90 → Q50',10,muted,True,True)
        for i,r in enumerate([f for f in flips if f['truth']==label][:2]):
            top=y+12+i*132
            src=V2/paths[r['source']]
            original=src.read_bytes()
            second_image=compress(Image.open(src).convert('RGB'),50)
            rect(36,top,523,126,pale)
            text(45,top+45,'样本 '+str(2*j+i+1).zfill(2),10,col,True)
            text(45,top+66,src.stem,9,navy)
            text(45,top+88,'生成类分数',9,muted)
            for k,(data,score) in enumerate([(original,r['before']),(second_image,r['after'])]):
                cx=256+k*177
                page.insert_image(fitz.Rect(cx-47,top+5,cx+47,top+99),stream=data)
                text(cx,top+116,('生成' if float(score)>=.5 else '真实')+f'   {float(score):.4f}',10,navy,True,True)
    text(36,744,'示例只用于观察翻转。完整清单见 flips_q90_q50.csv，全部样本分数见各模型的 scores 文件。',10,muted)
    text(36,768,'两列图像均由同一张 Q90 测试图得到，未改变大小。显示时的缩放可能掩盖细微像素差异。',10,muted)

if __name__=='__main__':
    metrics={(r['mode'],int(r['q1']),int(r['q2'])):r for r in read('metrics.csv')}
    second=(0,95,90,85,80,75,70,50)
    page1()
    page2()
    page3()
    page4()
    doc.set_metadata({'title':'FALCON-Net | JPEG 编码历史与误判分析'})
    # Embed only used glyphs, selecting Simplified Chinese from the Noto collection.
    with tempfile.TemporaryDirectory(dir=BASE) as folder:
        paths=[]
        for idx,path in enumerate((regular,bold)):
            font=TTFont(path,fontNumber=2 if path.lower().endswith('.ttc') else 0)
            sub=subset.Subsetter()
            sub.populate(text=''.join(sorted(chars)))
            sub.subset(font)
            dest=str(Path(folder)/f'{idx}.otf')
            font.save(dest)
            paths.append(dest)
        regular,bold=paths
        fonts=[fitz.Font(fontfile=path) for path in paths]
        doc.close()
        doc=fitz.open()
        page1()
        page2()
        page3()
        page4()
        doc.set_metadata({'title':'FALCON-Net | JPEG 编码历史与误判分析'})
    doc.save(BASE/'JPEG-study.pdf',garbage=4,deflate=True)

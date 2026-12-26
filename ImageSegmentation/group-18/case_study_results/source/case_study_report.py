"""Analyze paired fixed-weight predictions and render reproducible case figures."""
import argparse
import csv
from collections import Counter
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mu
from io_utils import atomic_json, sha

LABELS = {'T0':'完整流程', 'T1':'关闭几何残差', 'T2':'门控固定为 1', 'T3':'仅全图推理', 'T4':'关闭 NMS'}


def read(path):
    return json.loads(Path(path).read_text())


def greedy_match(overlap, threshold):
    """Predictions are score-sorted; every prediction and GT can match at most once."""
    matched, used = {}, set()
    for p in range(overlap.shape[0]):
        eligible = [g for g in range(overlap.shape[1]) if g not in used and overlap[p,g] >= threshold]
        if eligible:
            g = max(eligible, key=lambda g:overlap[p,g])
            used.add(g)
            matched[g] = p
    return matched


def analyze(out):
    manifest, gt = read(out/'manifest.json'), read(out/'ground_truth.json')
    threshold = manifest['display_score_threshold']
    annotations = {r['id']:[] for r in gt['images']}
    for ann in gt['annotations']:
        if not ann.get('iscrowd',0):
            annotations[ann['image_id']].append(ann)
    assert greedy_match(np.ones((2,1)),.5)=={0:0}, 'Duplicate predictions must not match a GT twice'
    assert len(greedy_match(np.array([[.8,.9]]),.5))==1
    rows, image_rows, summaries = [], [], {v:Counter() for v in LABELS}
    for i, image_id in enumerate(manifest['image_ids']):
        anns = annotations[image_id]
        local = [dict(index=i,image_id=image_id,gt_id=a['id'],source_annotation_id=a['source_annotation_id'],
                      area=float(a['area']),bbox=mu.toBbox(a['segmentation']).tolist(),variants={}) for a in anns]
        for variant in LABELS:
            predictions = sorted((p for p in read(out/variant/'images'/f'{i:05d}.json') if p['score']>=threshold),
                                 key=lambda p:p['score'], reverse=True)
            overlap = mu.iou([p['segmentation'] for p in predictions],[a['segmentation'] for a in anns],[0]*len(anns))
            overlap = np.asarray(overlap).reshape(len(predictions),len(anns))
            matches = {t:greedy_match(overlap,t) for t in (.5,.75)}
            image_record = dict(index=i,image_id=image_id,variant=variant,GT=len(anns),
                                predictions=len(predictions),TP50=len(matches[.5]),
                                FP50=len(predictions)-len(matches[.5]),FN50=len(anns)-len(matches[.5]),
                                TP75=len(matches[.75]))
            image_rows.append(image_record)
            summaries[variant].update({k:image_record[k] for k in ('GT','predictions','TP50','FP50','FN50','TP75')})
            for g, row in enumerate(local):
                best = int(overlap[:,g].argmax()) if len(predictions) else None
                selected = matches[.5].get(g,best)
                if selected is not None and overlap[selected,g] <= 0:
                    selected = None
                pred = predictions[selected] if selected is not None else None
                entry = dict(matched50=g in matches[.5],matched75=g in matches[.75],
                             best_iou=float(overlap[best,g]) if best is not None else 0.,
                             iou=float(overlap[selected,g]) if selected is not None else 0.,
                             score=pred['score'] if pred else None,
                             candidate_id=pred['_candidate_id'] if pred else None,
                             view=pred['_view'] if pred else None,
                             overlapping_candidates50=int((overlap[:,g]>=.5).sum()))
                row['variants'][variant] = entry
        rows.extend(local)
    atomic_json(out/'instance_comparisons.json',rows)
    atomic_json(out/'matching_summary.json',dict(score_threshold=threshold,iou_threshold=.5,
                                                matching='score-ordered one-to-one; non-crowd GT',
                                                results={v:dict(s) for v,s in summaries.items()}))
    for name, content in [('image_comparisons.csv',image_rows)]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(content[0]));writer.writeheader();writer.writerows(content)
    flattened=[]
    for row in rows:
        item={k:row[k] for k in ('index','image_id','gt_id','source_annotation_id','area')}
        for v,value in row['variants'].items():
            item.update({f'{v}_{k}':x for k,x in value.items()})
        flattened.append(item)
    with (out/'instance_comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flattened[0]));writer.writeheader();writer.writerows(flattened)
    return rows


def select_cases(rows):
    cases,used_images,used_gt=[],set(),set()
    def pick(kind,other,direction,small=False,duplicate=False,both_matched=False):
        choices=[]
        for row in rows:
            if row['gt_id'] in used_gt or (small and row['area']>1024):continue
            base,alt=row['variants']['T0'],row['variants'][other]
            if both_matched and not (base['matched50'] and alt['matched50']):continue
            if duplicate:
                delta=alt['overlapping_candidates50']-base['overlapping_candidates50']
                if delta<2 or not base['matched50']:continue
                rank=(delta,base['iou'])
            elif direction=='gain':
                delta=base['iou']-alt['best_iou']
                if delta<.08 or not base['matched50']:continue
                rank=(not alt['matched50'],delta,base['iou'])
            else:
                delta=alt['iou']-base['best_iou']
                if delta<.08 or not alt['matched50']:continue
                rank=(not base['matched50'],delta,alt['iou'])
            choices.append((row['image_id'] not in used_images,rank,row))
        if not choices:return
        row=max(choices,key=lambda r:(r[0],r[1]))[2]
        used_images.add(row['image_id']);used_gt.add(row['gt_id'])
        cases.append(dict(case_id=f'case_{len(cases)+1:02d}',kind=kind,other=other,
                          direction=direction,**row))
    pick('小目标：几何残差的作用','T1','gain',small=True)
    pick('空间门控的作用','T2','gain')
    pick('小目标：四角裁剪视野的作用','T3','gain',small=True)
    pick('NMS 去重与候选保留','T4','gain')
    pick('同一目标的跨视野重复预测','T4','gain',duplicate=True)
    pick('几何残差改善掩码贴合','T1','gain',both_matched=True)
    pick('失败案例：完整模型不如关闭几何','T1','regression')
    pick('失败案例：完整模型不如固定门控','T2','regression')
    return cases


def set_plot_style():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager,rcParams
    candidates=font_manager.findSystemFonts()
    font=next((p for p in candidates if 'NotoSansCJK-Regular' in p),None)
    if font is None:font=next((p for p in candidates if 'NotoSerifCJK-Regular' in p),None)
    if font:
        name=font_manager.FontProperties(fname=font).get_name();rcParams['font.family']=[name,'DejaVu Sans']
    rcParams['axes.unicode_minus']=False
    rcParams['pdf.fonttype']=42
    import matplotlib.pyplot as plt
    return plt


def crop_box(bbox):
    x,y,w,h=bbox
    side=int(min(700,max(96,max(w,h)*1.7)))
    cx,cy=x+w/2,y+h/2
    left=max(0,min(1024-side,int(cx-side/2)));top=max(0,min(1024-side,int(cy-side/2)))
    return left,top,left+side,top+side


def draw_contour(ax,mask,color,width=1.4):
    if mask.any() and not mask.all():ax.contour(mask.astype(float),levels=[.5],colors=[color],linewidths=width)


def render_case(out,case,records,gt_lookup,plt):
    from matplotlib.patches import Rectangle
    record=records[case['index']]
    manifest=read(out/'manifest.json')
    root=Path(manifest['data_root'])
    rgb=np.array(Image.open(root/record['file_name']).convert('RGB'))
    depth=np.array(Image.open(root/record['depth_file_name'])).astype(np.float32)*record['depth_scale_m']
    gtmask=mu.decode(gt_lookup[case['gt_id']]['segmentation']).astype(bool)
    x,y,x2,y2=crop_box(case['bbox']);sl=np.s_[y:y2,x:x2]
    patch=rgb[sl];target=gtmask[sl]
    fig=plt.figure(figsize=(18,9),layout='constrained')
    grid=fig.add_gridspec(2,5,height_ratios=[1,1])
    ax=fig.add_subplot(grid[0,:2]);ax.imshow(rgb)
    ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor='#ffcf00',linewidth=2))
    ax.set_title(f"RGB 整图定位 | image_id={case['image_id']}");ax.axis('off')
    ax=fig.add_subplot(grid[0,2]);ax.imshow(patch)
    draw_contour(ax,target,'#00ed65',2)
    ax.set_title(f"GT #{case['gt_id']}\n原生面积 {case['area']:.0f} px");ax.axis('off')
    ax=fig.add_subplot(grid[0,3:]);d=depth[sl];valid=d>0
    lo,hi=np.quantile(d[valid],[.02,.98]) if valid.any() else (0,1)
    im=ax.imshow(np.ma.masked_where(~valid,d),cmap='viridis',vmin=lo,vmax=max(hi,lo+.0001))
    draw_contour(ax,target,'#ffcf00',1.3)
    ax.set_title('局部深度（米）与 GT 轮廓');ax.axis('off');fig.colorbar(im,ax=ax,shrink=.7)
    for col,variant in enumerate(LABELS):
        ax=fig.add_subplot(grid[1,col]);ax.imshow(patch)
        predictions=read(out/variant/'images'/f"{case['index']:05d}.json")
        chosen=case['variants'][variant];candidate=next((p for p in predictions if p['_candidate_id']==chosen['candidate_id']),None)
        if candidate and chosen['iou']>0:
            mask=mu.decode(candidate['segmentation']).astype(bool)[sl]
            rgba=np.zeros((*mask.shape,4));rgba[mask]=[.1,.55,1.,.28];ax.imshow(rgba)
            draw_contour(ax,mask,'#218aff',1.5)
        if case['kind']=='同一目标的跨视野重复预测':
            gt_rle=gt_lookup[case['gt_id']]['segmentation']
            duplicates=[p for p in predictions if p['score']>=manifest['display_score_threshold']
                        and mu.iou([p['segmentation']],[gt_rle],[0])[0,0]>=.5]
            for p in duplicates[:6]:draw_contour(ax,mu.decode(p['segmentation']).astype(bool)[sl],'#ff7233',1.)
        draw_contour(ax,target,'#00ed65',1.8)
        status='TP@0.50' if chosen['matched50'] else 'FN@0.50'
        score=f"{chosen['score']:.3f}" if chosen['score'] is not None else '—'
        view=chosen['view'] or '—'
        ax.set_title(f"{variant} {LABELS[variant]}\n{status} | IoU={chosen['iou']:.3f} | score={score}\n视野={view} | 重叠候选={chosen['overlapping_candidates50']}",fontsize=10)
        ax.axis('off')
    fig.suptitle(f"{case['case_id']}  {case['kind']}\n同一 T4 权重的推理干预；绿色=GT，蓝色=预测；显示分数≥0.25；FN 面板显示最佳重叠候选",fontsize=14)
    target_path=out/'figures'/f"{case['case_id']}_{case['image_id']}"
    fig.savefig(target_path.with_suffix('.png'),dpi=160)
    fig.savefig(target_path.with_suffix('.pdf'))
    plt.close(fig)
    case['figure']=str(target_path.with_suffix('.png').relative_to(out))
    case['pdf']=str(target_path.with_suffix('.pdf').relative_to(out))
    case['crop_xyxy']=[x,y,x2,y2]


def metrics_plot(out,metrics,plt):
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    variants=list(LABELS);x=np.arange(len(variants));keys=['AP','AP50','AP75','APs']
    for j,k in enumerate(keys):
        vals=[metrics[v]['mask_metrics'][k] for v in variants]
        bars=axes[0].bar(x+(j-1.5)*.19,vals,.19,label=k)
        axes[0].bar_label(bars,fmt='%.1f',fontsize=7)
    axes[0].set_xticks(x,variants);axes[0].set_ylim(0,105);axes[0].set_ylabel('Mask AP (%)');axes[0].legend(ncol=4)
    axes[0].set_title('同一 128 张验证图，固定 T4 权重')
    for j,k in enumerate(['AP','APs']):
        baseline=metrics['T0']['mask_metrics'][k]
        vals=[metrics[v]['mask_metrics'][k]-baseline for v in variants[1:]]
        bars=axes[1].bar(np.arange(4)+(j-.5)*.32,vals,.32,label=k)
        axes[1].bar_label(bars,fmt='%+.2f',fontsize=9)
    axes[1].axhline(0,color='#444',linewidth=.8);axes[1].set_xticks(np.arange(4),variants[1:])
    axes[1].set_ylabel('相对 T0 的变化（百分点）');axes[1].legend();axes[1].set_title('组件关闭后的指标变化')
    fig.savefig(out/'figures/metrics.png',dpi=160);fig.savefig(out/'figures/metrics.pdf');plt.close(fig)


def render_extras(out,cases,records,gt_lookup,plt):
    thumbs=[]
    for c in cases:
        image=Image.open(out/c['figure']).convert('RGB')
        image.thumbnail((1080,560));thumbs.append(image)
    canvas=Image.new('RGB',(2160,560*((len(thumbs)+1)//2)),'#eeeeee')
    for i,image in enumerate(thumbs):canvas.paste(image,((i%2)*1080,(i//2)*560))
    canvas.save(out/'figures/contact_sheet.jpg',quality=92)
    duplicate=next((c for c in cases if c['kind']=='同一目标的跨视野重复预测'),None)
    if duplicate:
        c=duplicate;r=records[c['index']];root=Path(read(out/'manifest.json')['data_root'])
        rgb=np.array(Image.open(root/r['file_name']).convert('RGB'))
        gt_rle=gt_lookup[c['gt_id']]['segmentation'];gtmask=mu.decode(gt_rle).astype(bool)
        x,y,x2,y2=c['crop_xyxy'];sl=np.s_[y:y2,x:x2]
        predictions=read(out/'T4/images'/f"{c['index']:05d}.json")
        items=[p for p in predictions if p['score']>=.25 and mu.iou([p['segmentation']],[gt_rle],[0])[0,0]>=.5]
        count=min(12,len(items));fig,axes=plt.subplots((count+3)//4,4,figsize=(14,3.3*((count+3)//4)),layout='constrained',squeeze=False)
        for i,ax in enumerate(axes.flat):
            ax.axis('off')
            if i>=count:continue
            p=items[i];overlap=mu.iou([p['segmentation']],[gt_rle],[0])[0,0]
            ax.imshow(rgb[sl]);draw_contour(ax,mu.decode(p['segmentation']).astype(bool)[sl],'#218aff',1.5)
            draw_contour(ax,gtmask[sl],'#00ed65',1.2)
            ax.set_title(f"{p['_candidate_id']}\nscore={p['score']:.3f}, IoU={overlap:.3f}",fontsize=10)
        fig.suptitle(f"image_id={c['image_id']}，GT={c['gt_id']}：关闭 NMS 后与同一 GT 重叠的候选\n共有 {len(items)} 个，完整流程保留 {c['variants']['T0']['overlapping_candidates50']} 个；绿色=GT，蓝色=各候选",fontsize=14)
        fig.savefig(out/'figures/duplicate_candidates.png',dpi=160)
        fig.savefig(out/'figures/duplicate_candidates.pdf');plt.close(fig)


def report(out,cases):
    manifest=read(out/'manifest.json');metrics=read(out/'metrics.json')['results']
    summary=read(out/'matching_summary.json')
    lines=['# 128 张验证图：固定权重对照与案例', '',
           f"共 {manifest['images']} 张验证图、{manifest['instances']} 个有效实例，来自 128 个不同场景；抽样种子 {manifest['selection_seed']}。",'',
           '所有组加载同一份 `train_full_2048/latest.pth`（1500 更新），没有重新训练。这里的 T0–T4 是本次固定权重实验的显示别名，与原计划中需要重训的同名组不同；没有将任何一组当作原版 RGB 训练基线。','',
           '| 别名 | 设置 | mAP@[.50:.95] | AP50 | AP75 | APs |',
           '| --- | --- | ---: | ---: | ---: | ---: |']
    for v in LABELS:
        m=metrics[v]['mask_metrics'];lines.append(f"| {v} | {LABELS[v]} | {m['AP']:.2f}% | {m['AP50']:.2f}% | {m['AP75']:.2f}% | {m['APs']:.2f}% |")
    lines.extend(['','![指标对比](figures/metrics.png)','',
                  '上述 AP 使用全部预测分数，COCO 标准、原生 1024×1024、maxDets=100；仅有一个 component 类，AP=mAP。128 图子集分数不代表完整验证集或测试集成绩。','',
                  'T1 直接跳过几何残差；T2 保留几何分支并将四层 gate 固定为 1；T3 只保留完整模型的全图输出；T4 对完整模型五视野候选按原始分数取前 100，跳过 NMS。T0/T3/T4 来自同一次前向预测。训练时 dropout、定向裁剪及未启用的质量头不在本次干预范围内。','',
                  '案例采用显示分数≥0.25、IoU≥0.50 的按分数顺序一对一匹配；每个预测/GT 最多匹配一次。FN 面板显示分数门槛以上的最佳重叠候选，它可能有非零 IoU，但不满足当前匹配条件。IoU 不等于单实例 AP。','',
                  '| 组别 | TP50 | FP50 | FN50 |', '| --- | ---: | ---: | ---: |'])
    for v in LABELS:
        s=summary['results'][v];lines.append(f"| {v} | {s['TP50']} | {s['FP50']} | {s['FN50']} |")
    lines.extend(['','[全部案例总览](figures/contact_sheet.jpg)；[重复候选逐项放大](figures/duplicate_candidates.png)。','','## 具体案例',''])
    for c in cases:
        other=c['other'];base=c['variants']['T0'];alt=c['variants'][other]
        lines.extend([f"### {c['case_id']}：{c['kind']}",'',
                      f"image_id={c['image_id']}，GT={c['gt_id']}，原生面积={c['area']:.0f} px。T0：IoU={base['iou']:.3f}，{'TP' if base['matched50'] else 'FN'}；{other}：IoU={alt['iou']:.3f}，{'TP' if alt['matched50'] else 'FN'}。",'',
                      f"![{c['kind']}]({c['figure']})",'',f"[PDF]({c['pdf']})",''])
    lines.extend(['## 复现与文件','',
                  '- `manifest.json`：权重、代码、统计文件和标注的哈希以及固定设置。',
                  '- `selection.json` / `images.json`：固定 128 图 ID 与仅图片元数据。',
                  '- `metrics.csv` / `metrics.json`：五组 COCO 掩码指标。',
                  '- `cases.json` / `cases.csv`：已选案例及所有组的对应实例信息。',
                  '- `instance_comparisons.csv` / `.json`：全部 GT 的逐组 IoU、分数、来源视野及匹配结果。',
                  '- `image_comparisons.csv` / `matching_summary.json`：按固定显示分数统计的 TP/FP/FN。',
                  '- `raw/` 与 `T*/images/`：各干预的五视野候选和最终预测，保留候选 ID。',
                  '- `worker_00/reference_check.json`：完整模型与之前评估入口的预测一致性检查。','',
                  '从项目根目录重新评分与生成图件：','',
                  '```bash','bash maskdino/run_corex.sh python maskdino/case_study_fixed.py score --output maskdino/outputs/case_study_val128_fixed',
                  'bash maskdino/run_corex.sh python maskdino/case_study_report.py --output maskdino/outputs/case_study_val128_fixed','```',''])
    (out/'REPORT.md').write_text('\n'.join(lines))
    rows=[]
    for c in cases:
        r={k:c[k] for k in ('case_id','kind','other','direction','image_id','gt_id','area','figure','pdf')}
        for v,x in c['variants'].items():r.update({f'{v}_{k}':x[k] for k in ('iou','score','matched50','view','overlapping_candidates50')})
        rows.append(r)
    with (out/'cases.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    metric_rows=''.join('<tr><td>'+v+'</td><td>'+LABELS[v]+'</td>'+''.join(f'<td>{metrics[v]["mask_metrics"][k]:.2f}%</td>' for k in ['AP','AP50','AP75','APs'])+'</tr>' for v in LABELS)
    cards=''.join(f'<article><h2>{html.escape(c["case_id"]+"："+c["kind"])}</h2><p>image_id={c["image_id"]} · GT={c["gt_id"]} · 面积={c["area"]:.0f}px</p><a href="{c["pdf"]}"><img loading="lazy" src="{c["figure"]}" alt="{html.escape(c["kind"])}"></a></article>' for c in cases)
    (out/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MaskDINO 128 图案例</title><style>body{max-width:1500px;margin:32px auto;padding:0 24px;font:16px/1.7 system-ui;color:#19283a;background:#f5f7fb}article,table{background:white;border-radius:12px;padding:18px;margin:24px 0}table{border-collapse:collapse;width:100%}th,td{padding:10px;text-align:left;border-bottom:1px solid #ddd}img{width:100%;height:auto}p{color:#475569}h1,h2{line-height:1.3}a{color:#125bbb}</style><h1>MaskDINO：128 张验证图的固定权重对照</h1><p>所有组共用同一份 T4 权重；T0–T4 为本页显示别名，未重新训练。128 个不同验证场景，3743 个有效实例。案例使用 score≥0.25、IoU≥0.50 一对一匹配。</p><table><tr><th>组别</th><th>设置</th><th>mAP</th><th>AP50</th><th>AP75</th><th>APs</th></tr>'+metric_rows+'</table><img src="figures/metrics.png" alt="指标对比">'+cards+'<article><h2>重复候选的逐项证据</h2><img loading="lazy" src="figures/duplicate_candidates.png" alt="同一GT的重复候选"></article><p><a href="REPORT.md">完整报告</a> · <a href="metrics.csv">指标 CSV</a> · <a href="cases.csv">案例 CSV</a></p></html>')
    atomic_json(out/'report_provenance.json',dict(report_source_sha256=sha(__file__),case_count=len(cases),
                                                 score_threshold=manifest['display_score_threshold'],matching_selfcheck='passed'))


def main(a):
    out=a.output.resolve()
    assert (out/'metrics.json').exists(),'Run score first'
    rows=analyze(out);cases=select_cases(rows)
    assert cases,'No qualifying cases found'
    (out/'figures').mkdir(exist_ok=True)
    records=read(out/'images.json')['images'];gt={a['id']:a for a in read(out/'ground_truth.json')['annotations']}
    plt=set_plot_style()
    metrics_plot(out,read(out/'metrics.json')['results'],plt)
    for c in cases:render_case(out,c,records,gt,plt)
    render_extras(out,cases,records,gt,plt)
    atomic_json(out/'cases.json',cases)
    report(out,cases)
    print(json.dumps(dict(status='completed',cases=len(cases),output=str(out),
                          examples=[dict(case=c['case_id'],image_id=c['image_id'],kind=c['kind']) for c in cases]),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())

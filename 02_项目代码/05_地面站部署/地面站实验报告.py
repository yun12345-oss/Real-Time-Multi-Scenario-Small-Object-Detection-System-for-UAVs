"""凌瞰 · 地面站实验报告

根据当前会话的实测记录生成离线 HTML 报告。
"""
def write(folder,gpu,rows):
    s="""<!doctype html><meta charset=utf-8><title>凌瞰 · 计算预算验证</title>
<style>body{max-width:1120px;margin:5% auto;padding:0 3%;color:#153042;font:16px/1.7 "Microsoft YaHei",sans-serif}header{color:#087868;font-weight:bold;letter-spacing:2px}h1{font-size:32px;margin:6px 0}p{color:#496272}table{width:100%;border-collapse:collapse;text-align:right;margin:24px 0}td,th{padding:12px 6px;border-bottom:1px solid #deeaeb}th{background:#edf4f6;font-size:14px}td:first-child,th:first-child{text-align:left}.bar{display:flex;align-items:center;gap:18px;margin-bottom:16px}.bar b{width:100px}i{background:#1a9384;height:21px;border-radius:3px}small{font-size:14px;color:#527080}section{margin:32px 0;padding:22px;background:#f1f7f6;border-radius:10px}h2{font-size:20px}</style>
<header>凌瞰　 /　 EDGE PROFILING</header><h1>自适应检测的计算预算对照</h1>"""
    s+=f'<p>{gpu}　·　V11 TensorRT FP16　·　1920 × 1280　·　batch 1</p>'
    s+='<section><h2>检测吞吐量　<small>帧 / 秒，越高越好</small></h2>'
    def name(r):return str(r['budget'])+' ms' if r['budget'] else '固定单路'
    for r in rows:
        s+=f"""<div class=bar><b>{name(r)}</b><i style="width:{min(70,r['fps']*1.25)}%"></i>{r['fps']:.2f} FPS</div>"""
    s+='</section><table><tr>'+''.join('<th>'+k+'</th>' for k in ['预算','均值 ms','P95 ms','P99 ms','≤40 ms','复检帧','CPU %','GPU %','显存 MiB','功耗 W','温度 °C'])+'</tr>'
    for r in rows:
        s+='<tr><td>'+name(r)+'</td>'+''.join('<td>'+str(r[k] if r[k]!=None else '—')+('%' if k=='under40_pct' else '')+'</td>' for k in ['mean','p95','p99','under40_pct','extra','cpu_pct','gpu_pct','vram_mib','watts','temp_c'])+'</tr>'
    s+='''</table><h2>读数说明</h2><p>每组按相同顺序处理随包航拍样例的 150 帧，测试当前设备的计算开销。原 700 帧实验单独存放在评测模块中。固定单路也统计场景特征，但不复检。预算控制额外计算的频率，不能保证单帧耗时低于预算。40 ms 是 25 FPS 的时间参考。</p>
<p>检测时间含场景分析、预处理、推理、复检及融合。吞吐量为总检测帧数除以总检测耗时，不含解码、绘制、图传或界面刷新。资源为整机 CPU 及整卡 GPU 的周期采样值按检测帧取平均。显存包含其他进程，功耗仅为 GPU 读数。</p>
<p>这是本机侧部署性能验证。没有模拟 Jetson 硬件，没有测量飞行器能耗，本表也不评价检测精度。不同负载、温度和供电条件都会影响结果。</p>'''
    (folder/'report.html').write_text(s,encoding='utf8')

def session_report(folder,summary):
    import json
    import numpy as np
    from html import escape
    samples=[]
    with (folder/'frames.jsonl').open(encoding='utf8') as f:
        for line in f:
            d=json.loads(line)
            samples.append([d['t'],d['ms'],d['lag'],d['age'],d['fps'],d['density'],d['action'],d['recovered']])
    if not samples:return
    page="""<!doctype html><meta charset=utf-8><title>凌瞰 · 地面站实测</title>
<style>body{font:16px/1.65 'Microsoft YaHei UI',sans-serif;max-width:1100px;margin:42px auto;padding:0 28px;color:#18324a}h1{margin:8px 0}h2{font-size:19px;margin:30px 0 5px}p{color:#4d6276}header{color:#087568;letter-spacing:2px;font-weight:bold}.cards{display:flex;gap:14px;flex-wrap:wrap}.cards div{padding:16px 22px;min-width:130px;flex:1;background:#eff7f5;border-top:3px solid #169c87}b{font-size:24px;display:block}small{font-size:14px;color:#537084}svg{width:100%;height:auto}img{max-width:100%;border-radius:9px}section{break-inside:avoid}</style>
<header>凌瞰　 /　 LIVE SESSION</header><h1>图传与检测实测记录</h1>"""
    a=summary['actions']
    page+=f"""<p>本机地面站　·　记录编号 {escape(folder.name)}　·　全图 {a.get('single',0)} 帧　 /　局部复检 {a.get('roi',0)} 帧　 /　翻转复检 {a.get('flip',0)} 帧</p><div class=cards>"""
    for label,v in [('处理帧数',summary['frames']),('图传中位数',summary['transport_ms'].get('p50')),('检测 P95',summary['detect_ms'].get('p95')),('发送至标框中位数',summary['send_to_boxes_ms'].get('p50')),('重连次数',summary['reconnects'])]:
        value='—' if v is None else str(v)+(' ms' if '数' not in label or '中位' in label else '')
        page+=f'<div>{label}<b>{value}</b></div>'
    page+='</div>'
    end=max(.1,samples[-1][0])
    for index,title,ref,unit in [(4,'处理帧率',25,'FPS'),(1,'单帧检测耗时',40,'ms'),(2,'图传延迟',None,'ms')]:
        values=[x[index] for x in samples if x[index]!=None]
        if not values:continue
        scale=max(max(values),ref or 1)*1.08
        page+=f'<section><h2>{title}　<small>{unit}　·　横轴为运行秒数，竖线表示恢复连接</small></h2><svg viewBox="0 0 1040 162">'
        def y(v):return 133-v*126/scale
        for k in [0,.5,1]:
            yy=y(k*scale)
            page+=f'<path stroke="#dfe7eb" d="M55 {yy}H1020"/><text x="2" y="{yy+5}" fill="#597082" font-size="13">{k*scale:.1f}</text>'
        if ref:page+=f'<path stroke="#ce8125" stroke-dasharray="5 3" d="M55 {y(ref)}H1020"/>'
        prev=-1;d='';rec=0
        for row in samples:
            t=row[0];v=row[index];x=55+965*t/end
            if row[7]>rec:
                page+=f'<path stroke="#c46250" d="M{x:.2f} 5V134"/>';rec=row[7]
            if v is not None:d+=('M' if t-prev>.5 else 'L')+f'{x:.1f} {y(v):.1f} '
            prev=t
        page+=f'<path stroke="#138778" stroke-width="1.4" fill="none" d="{d}"/>'
        for k in range(6):page+=f'<text x="{55+193*k}" y="154" fill="#557083" text-anchor="middle" font-size="13">{end*k/5:.1f}</text>'
        page+='</svg></section>'
    page+=f"""<p>有效接收 {summary['received']} 帧，接入同步阶段另丢弃 {summary['sync_discarded']} 帧，队列覆盖 {summary['queue_skipped']} 帧。队列覆盖与网络丢包分别统计，当前未测量网络包丢失率。</p>
    <p>图传延迟从模拟机端送入编码器开始，至本机接收端解码完成。发送至标框含检测和绘制，不含显示器刷新。处理帧率按最近最多 51 帧计，橙线分别为 25 FPS 和 40 ms。图表最多显示前 15,000 个已处理帧，断流期间没有检测样本。</p>"""
    for img in sorted(folder.glob('frame_*.jpg'))[:3]:
        page+=f'<h2>检测画面　{img.stem}</h2><img src="{img.name}">'
    (folder/'session.html').write_text(page,encoding='utf8')

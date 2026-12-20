"""Generate paired tables, figures and the final development-panel report."""
from collections import Counter
import csv
from fractions import Fraction
import numpy as np
from plan3_fit import (D, DIAG, M, BASE, F, CNN, SHAPES, PANEL, SPECTRAL, MAN, ex, read, write, run,
                       location, path_of, OUT, POOLS, STAGES)
from plan3_score import (GROUPS, KEYS, CELLS, eligible, conditions, winner7, all_scores, model_name,
                         Score, LEGACY, MAIN)


def csvout(name,rows):
    with (DIAG/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pc(v):
    return f"{100*float(v):.2f}%"


def rate(a):
    return f"{a.n:,}/6,216（{pc(a.n/6216)}）"


def cname(cell):
    return "/".join(cell)


def cellscore(a,c):
    idx=GROUPS["cell"][c]
    return f"{cname(c)} {pc(a.cells[c])}（{len(a.ok&idx)}/{len(idx)}）"


def flags(a):
    return dict(config=a.name,condition=a.protocol,trainable=a.params,epochs=40,seeds="42/7/123",
                window_ms=150,training_pool=a.pool,extra_training=a.pool=="mix_hist08")


def shift(a,b,c):
    idx=GROUPS["cell"][c]
    return len(a.ok&idx)-len(b.ok&idx)


def decline(a,b):
    return sorted((c for c in CELLS if a.cells[c]<b.cells[c]),key=lambda c:a.cells[c]-b.cells[c])[:3]


def contrast(scores):
    out=[]
    def add(label,plus,minus):
        row=dict(contrast=label,plus=" + ".join(a.name for a in plus),minus=" + ".join(a.name for a in minus))
        row["net"]=sum(a.n for a in plus)-sum(a.n for a in minus)
        row["pp"]=row["net"]/62.16
        for c in CELLS:
            idx=GROUPS["cell"][c]
            row[cname(c)]=sum(len(a.ok&idx) for a in plus)-sum(len(a.ok&idx) for a in minus)
        assert sum(row[cname(c)] for c in CELLS)==row["net"]
        out.append(row)
    w=winner7(scores).model
    for m in [BASE,F,"P8_frozen",CNN,w]:
        add("换训练池 "+model_name(m),[scores[M,m]],[scores["old",m]])
    for t in ("old",M):
        for label,a,b in [("学习前端",BASE,F),("固定位置","P8_frozen",F),("新增读数",w,BASE),("DPF 与 CNN",BASE,CNN)]:
            add(t+" "+label,[scores[t,a]],[scores[t,b]])
    add("训练池与新读数的交互",[scores[M,w],scores["old",BASE]],[scores[M,BASE],scores["old",w]])
    add("同维数对照",[scores[M,w]],[scores[M,"Dup12"]])
    add("局部峰谷位置",[scores[M,"Kphys12"]],[scores[M,"Kgrid12"]])
    csvout("方法对照",out)
    out=[]
    for label,pools in [("替换 110×70 / 1.0 与补充 150×100 / 1.0",("old","replace_b","old_plus_h",M)),
                        ("加回 52 旧片与 55 新片",(M,"mix_plus_b","mix_plus_g","mix_abc")),
                        ("150×100 / 1.0 旧片与新片",("mix_no_h","replace_b","replace_bc",M))]:
        x,y,z,both=[scores[p,BASE] for p in pools]
        for a,b in [(y,x),(z,x),(both,y),(both,z)]:
            add(label,[a],[b])
        add(label+" 交互",[both,x],[y,z])
    for p in POOLS:
        add("相对 mix_c",[scores[p,BASE]],[scores[M,BASE]])
    if ("mix_hist08",BASE) in scores:
        add("面板外训练材料",[scores["mix_hist08",BASE]],[scores[M,BASE]])
    csvout("训练池对照",out)


def validate_same(scores):
    checks=[]
    for shape,names in [("110x70",[M,"mix_plus_b","mix_plus_g","mix_abc","old_plus_h"]),
                        ("110x70",["old","replace_b"]),("150x100",[M,"replace_b","replace_bc","mix_no_h"])]:
        idx=GROUPS["shape"][shape]
        b=scores[names[0],BASE]
        for p in names[1:]:
            train=lambda name:[i for i in POOLS[name] if PANEL[i]["shape"]!=shape]
            assert train(p)==train(b.pool)
            a=scores[p,BASE]
            delta=sum(a.pred[j]!=b.pred[j] for j in idx)
            checks.append(dict(fold=shape,reference=b.pool,pool=p,n_train=len(train(p)),n=len(idx),diff=delta))
    csvout("同训练序列核查",checks)
    if any(r["diff"] for r in checks):
        raise ValueError("Inspect identical fold predictions")


def tables(scores):
    b=scores[M,BASE]
    rows,cellrows,pairrows,recs,bands,details=[],[],[],[],[],[]
    for a in sorted(scores.values(),key=lambda x:x.rank,reverse=True):
        common=flags(a)
        df=a.metrics
        worst=" | ".join(cellscore(a,c) for c in a.worst)
        drops=" | ".join(f"{cname(c)} {100*float(a.cells[c]-b.cells[c]):+.2f} pp" for c in decline(a,b))
        bad=" | ".join(f"{cname(c)} {pc(v)}" for c,v in df["sub"].items() if v<Fraction(3,10))
        rows.append(dict(**common,correct=a.n,n=6216,pct=100*a.n/6216,pass30=not a.low,lt30=a.low,lt40=a.warn,
            min_pct=float(a.floor)*100,worst3_pct=float(a.w3)*100,worst=worst,drops=drops,weak_device_cells=bad,
            all_wrong=sum(not v for v in df["recording"].values()),gain=len(a.ok-b.ok),loss=len(b.ok-a.ok),net=a.n-b.n,
            A=pc(df["device"]["A"]),B=pc(df["device"]["B"]),device_gap_pp=float(abs(df["device"]["A"]-df["device"]["B"]))*100,
            seed42=pc(df["seed"][42]),seed7=pc(df["seed"][7]),seed123=pc(df["seed"][123]),
            fit_seconds=sum(a.seconds),n_new=len(a.seconds),first3_est_min=sum(a.seconds[:3])*9/60 if len(a.seconds)>=4 else ""))
        for t in GROUPS:
            for c,idx in GROUPS[t].items():
                plus=len((a.ok-b.ok)&idx)
                minus=len((b.ok-a.ok)&idx)
                ok=len(a.ok&idx)
                row=dict(**common,group=t,key=cname(c) if isinstance(c,tuple) else c,correct=ok,n=len(idx),pct=100*ok/len(idx),
                         fixed=plus,broken=minus,still_right=ok-plus,still_wrong=len(idx)-ok-minus,net=plus-minus)
                if t in ("cell","sub"):
                    cellrows.append(dict(**row,shape=c[0],mm=c[1],device=c[2] if t=="sub" else "pooled"))
                if t=="recording":
                    r=PANEL[KEYS[min(idx)][1]]
                    hist=Counter(a.pred[k] for k in idx)
                    recs.append(dict(**row,shape=r["shape"],mm=r["thickness"],device=r["device"],cohort=r["cohort"],
                                     **{"to_"+h:hist[h] for h in ex.CLASSES}))
                else:
                    pairrows.append(row)
        for (seed,shape),front in a.fronts.items():
            if not front:
                continue
            for h in ex.CLASSES:
                fc=run.coincidence_hz(float(h)/1000)
                widths=front["width_oct"]
                centres=front["centre_hz"]
                hits=[j+1 for j,(c,w) in enumerate(zip(centres,widths)) if abs(np.log2(fc/c))<=w/2]
                bands.append(dict(**common,seed=seed,shape=shape,mm=h,fc_hz=fc,covered=bool(hits),bands=hits,
                                  centres_hz=centres,width_oct=widths,additional_probes_hz=front.get("probe_hz",[])))
        for seed,path in enumerate(a.paths):
            f=read(path)
            details.append(dict(config=a.name,seed=f["seed"],shape=f["fold"],correct=f["n_correct"],n=f["n"],
                 n_train=f["n_train"],steps_epoch=f.get("train_batches_per_epoch",(f["n_train"]+31)//32),
                 tail=f.get("batchnorm_tail",[]),seconds=f.get("seconds"),condition=a.protocol,
                 file=path.relative_to(ex.ROOT).as_posix(),source=f.get("reused_from",f.get("prediction_source","trained"))))
    for name,rs in [("总榜",rows),("逐格计数",cellrows),("配对变化",pairrows),("录音去向",recs),("频带覆盖",bands),("逐折索引",details)]:
        csvout(name,rs)
    return rows


def progress():
    done=[]
    for pair in LEGACY+MAIN:
        root=D if pair in LEGACY else OUT
        if (location(*pair,root)/"summary.json").is_file():
            done.append(Score(*pair))
    for a in sorted(done,key=lambda a:a.n,reverse=True):
        if not a.legacy or a.key==(M,BASE):
            print(a.name,a.protocol,rate(a),cellscore(a,a.worst[0]),"lt30",a.low)
    return done


def report(scores):
    import plan3_figures as plots
    validate_same(scores)
    contrast(scores)
    rows=tables(scores)
    ranked=sorted(scores.values(),key=lambda x:x.rank,reverse=True)
    reference=scores[M,BASE]
    a=eligible(ranked)
    absolute=ranked[0]
    w=winner7(scores)
    dpf=eligible([q for q in ranked if q.model!=CNN])
    ctl=max((q for q in ranked if q.model in (CNN,F,"P8_frozen")),key=lambda x:x.rank)
    plots.heatmaps(a,reference)
    if a.name!=absolute.name:
        plots.heatmaps(absolute,reference,"总分首位")
    if not (DIAG/"固定前端读数.json").exists():
        plots.fixed_focus()
    challenger=next(q for q in ranked if q.key in MAIN and not q.low and q.key!=("replace_b",BASE))
    if a is reference:
        plots.heatmaps(challenger,reference,"新增")
    plots.focus(scores[M,"R12"] if a is reference else a,reference)
    d="diagnostics/plan3"
    lines=[]
    put=lines.append
    put("# 钢板四分类 · 面板搜索第三批报告\n")
    put("固定开发面板 2,072 片 · 113 段源录音 · 九折留一板形 · 种子 42 / 7 / 123 · 40 轮末轮 · 150 ms 共同窗。"
        "除明确标注外，DPF 用四窄带 4n/p050，前端学习峰值 lr 1e-3，冻结前端有效 lr 0。"
        "CNN 无 DPF 前端，网络和各分类头峰值 lr 3e-3。文中一个正确次数对应一片在一个种子下的判定。\n")
    put(f"**合格首位 {a.name}**（{a.protocol}）得 {rate(a)}，最低格为 {cellscore(a,a.worst[0])}。"
        f"与第二批 mix_c/L8（学习 lr 1e-3，5,402/6,216）相比，救回 {len(a.ok-reference.ok)} 次，"
        f"新错 {len(reference.ok-a.ok)} 次，净增 {a.n-5402:+} 次（{(a.n-5402)/62.16:+.2f} 个百分点）。"
        + (f"到 90% 还差 {5595-a.n} 次正确。" if a.n<5595 else "已达 90% 目标。")+"\n")
    put(f"全榜首位为 {absolute.name}（{absolute.protocol}），{rate(absolute)}。"
        f"要求每格至少 30% 的总分代价为 {absolute.n-a.n} 次。"
        f"最佳合格 DPF 为 {dpf.name}，冻结或 CNN 对照中总分最高的是 {ctl.name}（{ctl.protocol}），{rate(ctl)}。\n")
    put(f"**本批新增主矩阵里，过线且得分最高的是 {challenger.name}**（{challenger.protocol}），{rate(challenger)}。"
        "五种新谱形读数都出现了低于 30% 的格子。两组重要交换发生在 0.8 和 1.0 mm 之间，详见第 4 节。\n")
    put("| 合并格下限 | 最高分配置 | 条件 | 总分 | 最差合并格 |")
    put("|---|---|---|---|---|")
    for h in (0,30,40,50):
        q=eligible(ranked,h)
        put(f"| {h}% | {q.name} | {q.protocol} | {rate(q)} | {cellscore(q,q.worst[0])} |" if q else f"| {h}% | 无 | — | — | — |")
    clean=eligible([q for q in ranked if q.pool!="mix_hist08"])
    put(f"\n只取面板内材料训练时的合格首位为 {clean.name}（{clean.protocol}），{rate(clean)}。"
        "准入按 36 个合并格的未舍入召回率。设备差和单种子表现只作描述。\n")
    put(f"![设备与合并热图]({d}/热图.png)\n")
    put(" · ".join(f"[{x}]({d}/{x}.png)" for x in ("A","B","合并","净变化","重点录音"))+
        f" · [总榜与低分子格]({d}/总榜.csv) · [封存清单]({d}/封存清单.json)\n")
    put("## 1. 全部完整配置\n")
    put("按正确次数降序排列。旧 replace_b 仅保留在第二批档案，此表用三折修复版。原来只跑部分板形的配置不进榜。"
        "mix_hist08 如出现，表示额外使用了面板外 61 片训练材料。\n")
    put("| 排名 | 训练池 / 模型 | 前端 | 总分 | 新对 / 新错 | <30 / <40 格数 | 最低三格（%） | 全错录音 |")
    put("|---:|---|---|---|---|---|---|---:|")
    for i,q in enumerate(ranked,1):
        low="、".join(f"{cname(c)} {100*float(q.cells[c]):.1f}" for c in q.worst)
        put(f"| {i} | {q.name} | {q.protocol} | {rate(q)} | {len(q.ok-reference.ok)} / {len(reference.ok-q.ok)} | "
            f"{q.low} / {q.warn} | {low} | {sum(not v for v in q.metrics['recording'].values())} |")
    put(f"\n[逐格计数]({d}/逐格计数.csv) · [逐折与原始文件索引]({d}/逐折索引.csv) · [第 2 批基线](第二批报告.md)\n")
    put("## 2. 改善和损失集中在哪里\n")
    if a is reference:
        put(f"入选配方与第二批相同，[每格净变化均为零]({d}/净变化.png)。下图给出本批新增主矩阵合格首位 {challenger.name} 相对第二批的实际变化。\n")
        put(f"![新增配置逐格变化]({d}/新增净变化.png)\n")
    else:
        put(f"![相对第二批的净变化]({d}/净变化.png)\n")
    put("| 评测子集 | 第二批基准 | 合格首位 | 新对 | 新错 | 净增 |")
    put("|---|---:|---:|---:|---:|---:|")
    for t in ("thickness","cohort","seed","device","shape"):
        for k,idx in sorted(GROUPS[t].items()):
            n=len(idx)
            old=len(reference.ok&idx)
            new=len(a.ok&idx)
            put(f"| {k} | {old}/{n} | {new}/{n} | {len((a.ok-reference.ok)&idx)} | {len((reference.ok-a.ok)&idx)} | {new-old:+} |")
    if decline(a,reference):
        put("\n相对第二批召回率下跌最多的格子为 "+"、".join(cellscore(a,c)+f"（{100*float(a.cells[c]-reference.cells[c]):+.2f} pp）"
            for c in decline(a,reference))+"。")
    put("\n合格首位的设备子格中低于 30% 的有 "+("、".join(cname(c)+" "+pc(v) for c,v in a.metrics["sub"].items() if v<Fraction(3,10)) or "零格")+"。"
        f"[全部配对变化]({d}/配对变化.csv)\n")
    put("## 3. 数据与方法的贡献\n")
    put("L8 为原八维学习前端，F8 为网格冻结，P8 为理论位置冻结。CNN 与 DPF 共用对齐功率谱、训练扰动和测试 ID，"
        "在输入归一化前仅保留有效共同窗。两者参数量不同。换池时每个模型均跑满 40 轮，优化步数随池大小变化。\n")
    put("| 模型 | 前端 | old | mix_c | 换池净增 | 可训练参数 |")
    put("|---|---|---|---|---:|---:|")
    for m in (BASE,F,"P8_frozen",CNN,w.model):
        x,y=scores["old",m],scores[M,m]
        put(f"| {model_name(m)} | {x.protocol} | {rate(x)} | {rate(y)} | {y.n-x.n:+} | {x.params:,} |")
    for t in ("old",M):
        l,f,p,cnn,z=[scores[t,m].n for m in (BASE,F,"P8_frozen",CNN,w.model)]
        put(f"\n在 {t} 上，L8 相比 F8 为 {l-f:+} 次，P8 相比 F8 为 {p-f:+} 次。"
            f"L8 相比 CNN 为 {l-cnn:+} 次，{w.model} 相比 L8 为 {z-l:+} 次。")
    delta=w.n-reference.n-(scores["old",w.model].n-scores["old",BASE].n)
    gains=[scores[M,m].n-scores["old",m].n for m in (BASE,F,"P8_frozen",CNN)]
    put(f"\n**论文可支持的比较。** 同一次换池，L8、F8、P8 和 CNN 分别变化 "
        + "、".join(f"{v:+d}" for v in gains)+" 次。"
        f"可学习前端相对冻结原网格的优势因此扩大了 {gains[0]-gains[1]} 次。"
        "训练材料的作用随模型而异。两套 L8 使用相同方法，换池增益不能单独列为新方法的贡献。"
        "CNN 只代表这里测试的具体结构和训练设置。\n")
    put(f"\n换用 mix_c 后，新读数相对 L8 的净收益变化了 {delta:+} 次。"
        "新读数代表是从同一面板的五组实验中选出，交互差只解释这一轮结果。"
        f"[方法对照及逐格差值]({d}/方法对照.csv)\n")
    put("## 4. 物理读数和全错录音\n")
    put("R 测带内高低频比，D 测两侧衰减斜率差，Z 测能量重心偏移，K 测中心相对两侧的凸凹。"
        "Kphys 采用第一条参考带和三个可观测吻合频率，Kgrid 采用原网格。Dup12 复制四个相对能量以控制输入维度。\n")
    put("| mix_c 读数 | 总分 | 110×70 / 0.8 | 150×100 / 1.0 | 200×80 / 1.0 | 1.0 类净增 |")
    put("|---|---|---|---|---|---:|")
    for m in [BASE,*SPECTRAL,"Dup12","RD16","Klearn12"]:
        if (M,m) not in scores:
            continue
        q=scores[M,m]
        vals=" | ".join(pc(q.cells[c]) for c in (("110x70","0.8"),("150x100","1.0"),("200x80","1.0")))
        ii=GROUPS["thickness"]["1.0"]
        put(f"| {model_name(m)} | {rate(q)} | {vals} | {len(q.ok&ii)-len(reference.ok&ii):+} |")
    put(f"\n五组均未过线，按预定规则只取总分最高的 {w.model} 回到旧池做归因。"
        f"它相对 Dup12 的差为 {w.n-scores[M,'Dup12'].n:+} 次，"
        f"Kphys12 相对 Kgrid12 的差为 {scores[M,'Kphys12'].n-scores[M,'Kgrid12'].n:+} 次。"
        "半高宽覆盖按各折实际中心和宽度算。0.5 mm 理论频率超出奈奎斯特频率。"
        f"[逐折频带覆盖]({d}/频带覆盖.csv) · [合成测试和重心偏置]({d}/合成测试.json)\n")
    rec="1211_110x70_0.8_7"
    for m in ("R12","Z12"):
        q=scores[M,m]
        put(f"\n{m} 在 110×70 / 0.8 多判对 {shift(q,reference,('110x70','0.8'))} 次，"
            f"同板形 1.0 却少判对 {-shift(q,reference,('110x70','1.0'))} 次。"
            f"全板 1.0 类净变化 {len(q.ok&GROUPS['thickness']['1.0'])-len(reference.ok&GROUPS['thickness']['1.0']):+} 次。\n")
    with (DIAG/"录音谱形.csv").open(encoding="utf-8-sig") as fp:
        focus=list(csv.DictReader(fp))
    put("\n**为什么带内读数没有带来普遍改善？** 在 110×70 这一折，第四带的两项静态读数按设备分得更开。"
        "先对每段录音取读数中位数，再对各小组的录音等权取中位数。\n")
    put("| 第四带 | A / 0.8（5 段） | B / 0.8（2 段） | A / 1.0（6 段） |")
    put("|---|---:|---:|---:|")
    by_rec={r["recording"]:r for r in PANEL.values()}
    for m in ("R12","Z12"):
        for view in ("fixed","learned"):
            vals=[]
            for dev,h in (("A","0.8"),("B","0.8"),("A","1.0")):
                nums=[float(r["median"]) for r in focus if r["view"]==view and r["model"]==m and r["band"]=="4"
                      and by_rec[r["recording"]]["device"]==dev and by_rec[r["recording"]]["thickness"]==h]
                vals.append(f"{np.median(nums):.3f}")
            put("| "+m+(" 固定初值" if view=="fixed" else " 学习后")+" | "+" | ".join(vals)+" |")
    put("\n下图所示的 17 kHz 附近滚降与设备分组有关。这里设备与采集场次、板件来源没有完全分开，"
        "上述描述性差异不能证明硬件是错因。"+("下图右侧将基准与 R12 配对，直接查看两种厚度的交换。" if a is reference else "")+"\n")
    idx=GROUPS["recording"][rec]
    counts=Counter(a.pred[i] for i in idx)
    put(f"已核实标签的 {rec} 保留全部 10 片。第二批 30 次全错，合格首位判对 {len(idx&a.ok)}/30。"
        +"四类预测次数依次为 "+"、".join(str(counts[h]) for h in ex.CLASSES)+"。下图深色统一初值与橙色学习读数分别汇总切片及切片×种子。"
        "对于固定的 K 探针，软时间窗仍可学习。\n")
    put(f"![重点录音]({d}/重点录音.png)\n\n[逐录音去向]({d}/录音去向.csv) · [读数中位数与四分位距]({d}/录音谱形.csv)\n")
    put("## 5. 数据减法、回退和交叉效应\n")
    put("| L8 训练池 | 片数 | 总分 | 110×70 整折净增 | 150×100 整折净增 | 其余七折净增 |")
    put("|---|---:|---|---:|---:|---:|")
    for p in [*POOLS,"mix_hist08"]:
        if (p,BASE) not in scores:
            continue
        q=scores[p,BASE]
        v=[len(q.ok&GROUPS["shape"][s])-len(reference.ok&GROUPS["shape"][s]) for s in ("110x70","150x100")]
        put(f"| {p} | {len(POOLS[p]) if p in POOLS else 2026} | {rate(q)} | {v[0]:+} | {v[1]:+} | {q.n-reference.n-sum(v):+} |")
    put("\n留出板形自身的材料不会进入该折训练。同序列核验中，所有配对的预测标签均逐条一致。"
        f"[训练池两因素对照]({d}/训练池对照.csv) · [相同序列核查]({d}/同训练序列核查.csv)\n")
    count=lambda p:scores[p,BASE].n
    shared=scores["shared_only",BASE]
    common=GROUPS["cohort"]["shared"]
    gap=len(shared.ok&common)-len(reference.ok&common)
    put(f"只用共有片时，在共有片上的净变化为 {gap:+} 次，在旧、新独有片上合计 {shared.n-reference.n-gap:+} 次。"
        f"仅从 mix_c 去掉实际使用的 102 片旧独有材料时，全板净变化为 {count('mix_no_old')-reference.n:+} 次。\n")
    put(f"只在旧版替换 110×70 / 1.0，净增 {count('replace_b')-count('old'):+} 次。"
        f"先加入 150×100 / 1.0 的补录再做同样替换，净增 {reference.n-count('old_plus_h'):+} 次。"
        "这两个改动放在一起效果更好。\n")
    put(f"在 mix_c 上单独加回旧 52 片、新 55 片、两者全加，正确次数分别变化 "
        f"{count('mix_plus_b')-reference.n:+}、{count('mix_plus_g')-reference.n:+}、{count('mix_abc')-reference.n:+}。"
        "这部分变化全部来自 110×70 以外的八折。\n")
    put("## 6. 条件实验、实施偏差与封存\n")
    for pair,go,why in read(DIAG/"条件判定.json"):
        status="执行" if go else "未触发"
        if go and tuple(pair) not in scores:
            status="窗口不足，跳过"
        put(f"- {pair[0]}/{pair[1]}　{status}。{why}。")
    if ("mix_hist08",BASE) in scores:
        h=scores["mix_hist08",BASE]
        c=("110x70","0.8")
        put(f"\n**补回四段历史录音。** 仅在训练池追加 210 方板和 280×130 的 61 片 0.8 mm 录音，"
            f"原八维学习前端得 {rate(h)}，全板相对 mix_c 净变化 {h.n-reference.n:+} 次。"
            f"目标格 {cellscore(h,c)}，净变化 {shift(h,reference,c):+} 次。"
            f"最低格为 {cellscore(h,h.worst[0])}。这次补回效果只适用于这四段材料。\n")
    rep=read(DIAG/"复现核查.json")
    put(f"\n共列出 {len(ranked)} 个完整配置，实际新增 {sum(len(q.seconds) for q in ranked)} 折，"
        f"逐折耗时加总 {sum(sum(q.seconds) for q in ranked)/3600:.2f} 小时。并行任务有重叠，耗时加总不代表墙钟时间。"
        "计划中的 96 点帧移修正为历史实现的 128 点，44.1 kHz、1,024 点 STFT，有效末帧 148.03 ms。"
        "replace_b 的 280×130 折按 31+2 处理单片尾批，三种子总正确数从 5,100 变为 5,092。\n")
    put(f"入选配方固定种子 42、110×70 折复现，判对 {rep['reproduced']}/{rep['n']}，逐片差异 {len(rep['differences'])} 次，"
        f"前端数值最大绝对差 {max(rep['max_abs_difference'].values(),default=0):g}。"
        "封存内容包括源码、环境、切片顺序、参数、逐折预测与文件哈希。保留完整重训入口。\n")
    put("这里报告封存的开发面板成绩。未来独立确认需在看结果前锁定物理板编号、采集批次、设备、样本量及评分协议，"
        "用相应留出模型一次性评分。重复采集同一批板只检验跨场次表现。\n")
    put("第三批扩展了共享前端代码。第二批冻结时的源码已按原路径备份在 [legacy](diagnostics/plan3/legacy/) 中。"
        "原第二批验证器比对当前工作区源码，第三批验证器按备份校验第二批源码，并核查原有折文件和本批全部正式结果。\n")
    put("~~~powershell\n$env:OMP_NUM_THREADS='1'\npython experiments/steel_dataset_search/plan3.py --verify-frozen\n"
        "python experiments/steel_dataset_search/plan3.py --reproduce-frozen\n~~~")
    (D/"第三批报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    progress()

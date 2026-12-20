"""Generate a single evidence report from verified tables."""
from plan5_base import *

def md(header,rows):
    return '\n'.join(['| '+' | '.join(header.split())+' |','|'+'---|'*len(header.split())]+
        ['| '+' | '.join(str(k) for k in row)+' |' for row in rows])
def pic(name):
    return f'![{name.split("/")[-1]}](plan5/{name}.png)'
def cond(m):
    lr=settings(m)[0]
    return '冻结 0' if not lr else '学习 '+format(lr,'.0e').replace('e-0','e-')
def evaluate():
    b=csv('几何/单带')
    g=csv('几何/带对')
    traj=csv('几何/参数轨迹')
    t=csv('评测/总表').set_index('model')
    v=csv('评测/分层')
    base=t.loc['L8']
    stats=[]
    for m in LR+['p025','p075']:
        for s,h in FOLDS:
            mask=(g.model==m)&(g.pair==3)&(g.beta==.25)&(g.seed==s)&(g['shape']==h)
            z=g[mask].set_index('epoch')
            ref=g[(g.model=='L8')&(g.pair==3)&(g.beta==.25)&(g.epoch==40)&(g.seed==s)&(g['shape']==h)].iloc[0]
            u=v[(v.level=='seed+shape+target')&(v.seed==s)&(v['shape']==h)&(v.model==m)]
            pp=u.delta_pp.mean()
            change=abs(np.log2(z.loc[40,'cross']/FC['1.0']))-abs(np.log2(ref.cross/FC['1.0']))
            stats.append(dict(model=m,seed=s,shape=h,delta_pp=pp,cross_distance_delta_oct=change,
                        higher_but_farther=(pp>0 and change>0),lower_but_closer=(pp<0 and change<0),
                        gap_delta=z.loc[40,'contrast_gap']-ref.contrast_gap))
    table('评测/布局反例',stats)
    summary=traj.groupby(['model','epoch','band'])[['centre','width','start','end','move_oct','effective_frames','total_weight']].quantile([.25,.5,.75]).rename_axis(['model','epoch','band','quantile']).reset_index()
    table('几何/轨迹统计',summary)
    score=csv('评测/初值干预')
    effects=[]
    for m,q in score.groupby('model'):
        z=q[q.target.isin(['0.8','1.0'])]
        mm=z.groupby('target')[['margin_loss','n']].sum()
        by=(z.margin_loss/z.n).groupby(z['shape']).mean()
        effects.append(dict(model=m,margin=(mm.margin_loss/mm.n).mean(),delta_pp=q.delta_pp.mean(),
                 positive=(by>0).sum(),negative='、'.join(by[by<0].index),**by.to_dict()))
    table('判别/起点对照',effects)
    return pd.DataFrame(effects).set_index('model'),pd.DataFrame(stats)

def report():
    effects,counter=evaluate()
    scores=csv('评测/总表').set_index('model')
    grid=csv('几何/三四带汇总')
    bands=csv('几何/单带')
    u=grid[(grid.beta==.25)&(grid.epoch==40)].set_index('model')
    b=bands[(bands.beta==.25)&(bands.epoch==40)]
    scan=scores[scores.index.isin(LR)]
    best=scan.index[0]
    pos=list(scan.index).index('L8')+1
    src=csv('声学/留一板形')
    ac=src[(src.subset=='all')&(src.measure=='decay')&(src['drop']=='none')].set_index(['control','smooth'])
    main=csv('判别/总表')
    primary=main[(main.type=='physical')&(main['lambda']==.5)&(main.kind=='DE')].set_index(['pair','mode'])
    loss=primary.loc[(3,'contrast')]
    low=primary.loc[(1,'contrast')]
    alt=primary.loc[(2,'contrast')]
    level=primary.loc[(3,'level')]
    span=csv('几何/三起点')
    span0=span[span.measure=='cross']
    records=csv('声学/录音覆盖')
    lines=['# 钢板四分类第五批报告','2026-12-12　阶段 20–23　｜　固定 mix_c，留一板形，三种子 42 / 7 / 123。全文分类总分只用新旧去重并集的 **36 格等权宏平均召回率**。默认 L8 为 route_0、4n/p050、前端学习峰值 lr 1e-3。']
    add=lines.append
    add('## 五项判断')
    add(f"**1　模型使用相邻带反差，尚不能归因于吻合效应。** L8 的第三、第四带交点在 {int(u.loc['L8','hit'])}/27 折接近 1.0 mm 理论位置。反差削弱一半，1.0 与 0.8 的有符号间隔损失 {loss.primary:.3f}，但第一、第二带损失达 {low.primary:.3f}。实测衰减在理论频率下移 0.15 oct 后比原尺度更集中。")
    cls0=csv('判别/逐类')
    def main34(q):
        return q[(q.kind=='DE')&(q['mode']=='contrast')&(q['lambda']==.5)&(q.pair==3)&(q.type=='physical')]
    cl=main34(cls0).set_index('target')
    one=cl.loc['1.0']
    add(f"**直接看 1.0 mm，证据更弱。** 干预后 {int(one.broken)} 次由对变错、{int(one.rescued)} 次由错变对。1.0 相对 0.8 的平均间隔增加 {-one.loss:.3f}，而 0.8 相对 1.0 的平均间隔下降 {cl.loc['0.8','loss']:.3f}。两类平均值掩盖了相反方向。")
    lead=scan.loc[best]
    add(f"**2　学习率。** 1e-3 在含冻结基线的六点扫描中排第 {pos}，得分 {scan.loc['L8','score']:.2f}%。"+(f"第二名是 {cond(scan.index[1])}，低 {-scan.iloc[1].delta_pp:.3f} 个百分点。没有额外的调优增益。" if best=='L8' else f"本次最高为 {best}（{cond(best)}），相对 L8 {lead.delta_pp:+.3f} 个百分点。差值仅列入调优专题。"))
    add(f"**3　起点。** 三起点的交点跨度在 {int(span0.shrink.sum())}/27 折收缩，末轮与初始跨度比中位数 {span0.ratio.median():.3f}。p025、p050、p075 末轮命中分别为 "+'、'.join(str(int(u.loc[k,'hit'])) for k in INIT)+' 折。三个起点不足以检验从理论位置两侧收敛。')
    add(f"相同学习峰值 lr 1e-3 下，p025 得分 {scores.loc['p025','score']:.2f}%，相对 p050 高 {scores.loc['p025','delta_pp']:.3f} 个百分点，最低格召回率却由 {scores.loc['L8','minimum']:.2f}% 降至 {scores.loc['p025','minimum']:.2f}%。")
    add('**4　正式协议。** 保留主方案 C 与统一竞争方案 B。十路线同用学习峰值 lr 1e-3 / 冻结 0、40 轮、4n/p050。扫描不进入选型。[机器可读协议](plan5/protocol.json)供第六批启动时固定指纹。')
    add('**5　执行边界。** 新增 162/162 折，数值失败 0 折。复用 L8、F8、P8、仅学带、仅学窗各 27 折。第五批无剩余训练。第六批尚未运行，普通矩阵预计新增 486 折，嵌套最多新增 1,080 次拟合，按计划串行约 6.9–11.6 小时。独立验证待数据，未启封。')
    add('## 20　先验与同协议基准')
    add('本次检查基于已经看过的开发面板。几何交点、两处薄弱格和两带读数的初步方向在[预设](plan5/预设.json)登记。设计者给出薄板频率尺度、合理边界、能量与衰减、带形与压缩候选、评价规则。训练使用厚度标签与由物理常数限定的频率范围，普通路线没有逐带拟合理论频率的监督。P8 单独提供理论位置。候选库和 route_0 来自已有研究经验，未进行非专家使用者实验。')
    add('训练池 108 段、1,965 片，每折剔除测试板形。评测 113 段、2,072 片，三种子共 6,216 个 ID × 种子键。每个种子先等权平均 9×4 格召回率，再平均种子。个别格内补录不改变该格权重。物理量按片到录音、录音到格、种子再到板形逐层平均。未知会话未补造。')
    def ranking(order):
        return md('模型 前端峰值lr 等权分% 相对L8百分点 最低格 低于30%格数 全错段',[[m,cond(m),f'{q.score:.3f}',f'{q.delta_pp:+.3f}',f'{q.lowest}（{q.minimum:.2f}%）',q.lt30,q.all_wrong] for m,q in scores.loc[order].iterrows()])
    add(ranking(OLD))
    t=scores.score
    add(f"全冻结到联合学习增加 {t.L8-t.F8:.3f} 个百分点。固定时间窗时学带增加 {t.learn_bands-t.F8:.3f}，固定频带时学窗增加 {t.learn_windows-t.F8:.3f}，交互差 {t.L8-t.learn_bands-t.learn_windows+t.F8:+.3f}。因此主要增益来自频带学习，不能单独归给中心频率。")
    hist=csv('评测/历史消融').sort_values('score',ascending=False).iloc[0]
    add(f"历史消融 {hist.model}（学习峰值 lr 1e-3）为 {hist.score:.3f}%，比 L8 高 {hist.delta_pp:.3f} 个百分点。L8 作为结构完整且可解释的参照保留。[同口径重训与遮挡](plan5/评测/历史消融.csv) · [组合边际贡献](plan5/评测/历史组合贡献.csv)")
    add(pic('评测/L8'))
    add('## 21A　测量条件与数学检验')
    add('**中心与交点对应不同问题。** 按原始 513 个等 Hz 点归一化，DC 取过渡函数的零极限。Q 是带内平滑阶跃的加权均值，K 是对应导数的加权均值。单带位移导数为 −K，双带差导数为 K₃−K₄。用导数两侧符号和端点核对极值，95% 平台取包含全局最大值的连续区域。阶跃用严格高于阈值的离散质量，平台边界受约 43 Hz 的网格间隔影响。')
    z=b[b.model=='L8']
    add('理论频率由 run.coincidence_hz 计算。'+ '，'.join(f'{k} mm 约 {FC[k]/1000:.3f} kHz' for k in reversed(C))+'。0.5 mm 超过奈奎斯特，未计实测命中。')
    add(f"L8 带 3、4 中心中位数为 {z[z.band==3].centre.median()/1000:.3f}、{z[z.band==4].centre.median()/1000:.3f} kHz，落在 1.0 mm 理论值 ±5% 的中心分别为 {int(z[z.band==3]['center_hit1.0'].sum())}、{int(z[z.band==4]['center_hit1.0'].sum())} 折。交点中位数 {u.loc['L8','cross']/1000:.3f} kHz，该处权重仅为各自峰值的 {100*u.loc['L8','weak']:.1f}%、{100*u.loc['L8','weak_right']:.1f}%。有限差分最大误差 {bands.derivative_error.max():.2g}。")
    add(md('宽度oct 1.0反差 0.8反差 逐折差中位 95%平台kHz',[[q.beta or '阶跃',f"{q['Q1.0']:.3f}",f"{q['Q0.8']:.3f}",f'{q.contrast_gap:.3f}',f'{q.left/1000:.2f}–{q.right/1000:.2f}'] for _,q in grid[(grid.model=='L8')&(grid.epoch==40)].iterrows()]))
    syn=csv('几何/合成正功率')
    ss=syn[(syn.pair==3)&(syn.thickness=='1.0')]
    add('合成谱在每折取训练 D、E 的中位与四分位差定量级。通过原功率池化、对数、软窗和闪光参考，记录相对无过渡基线的三四带差变化。衰减率增大预期 D 降低，初始对数功率升高预期 E 升高。')
    add(md('输入 ΔD中位每秒 ΔE中位 预期方向折数',[[k,f'{v.deltaD.median():.3f}',f'{v.deltaE.median():.3f}',str(int(((v.deltaD if k.startswith("rate") else v.deltaE)*(-1 if k.startswith("rate") else 1)*(1 if k.endswith("+") else -1)>0).sum()))+'/27' if k[-1] in '+-' else '对照'] for k,v in ss.groupby('case')]))
    add('合成前向可检验方向，Q 不等同于真实网络输出。即使权重交点接近理论位置，宽平台与弱响应也不支持精确定位。[原索引与频率排序](plan5/几何/单带.csv) · [驻点与端点](plan5/几何/带对.csv) · [合成前向](plan5/几何/合成正功率.csv)')
    add(pic('几何/权重与平滑'))
    add('## 21B　真实录音的独立判断')
    add('**现有材料无法区分厚度相关过渡与固定频率因素。** 主量取 10–145 ms 的逐频率 log 功率斜率。右减左使用相对频率对数的 ±[0.05, 0.25] oct 两窗。曲线离散度为三个厚度均值在每个位置的总体标准差再沿位置平均，越小越集中。错置用两种循环排列，不改标签。')
    meta=read(OUT/'声学/验收.json')
    add(f"三厚度相对轴 {min(meta['xi']):.3f}–{max(meta['xi']):.3f}。所有负对照统一到 {min(meta['common']):.3f}–{max(meta['common']):.3f}，避免右端超出支持。偏移窗沿用移动前 ±0.4 oct 的宽带趋势。原分辨率下两侧使用真实频点，跨厚度曲线比较仅在支持内插值。")
    add(md('对齐 离散度原始 离散度平滑 0.8右减左 1.0右减左 1.5右减左',[[k,f'{q.spread:.3f}',f"{ac.loc[(k,1),'spread']:.3f}",*[f'{q[h]:+.3f}' for h in C[1:]]] for (k,n),q in ac.iterrows() if n==0]))
    loa=src[(src.measure=='decay')&(src.subset=='all')&(src.smooth==0)&(src['drop']!='none')].pivot(index='drop',columns='control',values='spread')
    focus=csv('声学/对照')
    x=focus[(focus.control=='true')&(focus.measure=='decay')&(focus.smooth==0)&(focus.subset=='all')]
    add(md('厚度mm 右减左每秒 正向板形 去趋势后 左斜率 右斜率',[[q.thickness,f"{q['diff']:+.3f}",f'{q.positive}/9',f'{q.detrended:+.3f}',f'{q.left:.2f}',f'{q.right:.2f}'] for _,q in x.iterrows()]))
    add(f"逐一剔除板形，原理论尺度离散度低于固定频率共 {int((loa.true<loa.fixed).sum())}/9 次，低于两种错置共 {int((loa.true<loa[['cycle+','cycle-']].min(axis=1)).sum())}/9 次，低于下移对照共 {int((loa.true<loa['shift-']).sum())}/9 次。")
    loo1=src[(src.measure=='decay')&(src.subset=='all')&(src.smooth==0)&(src.control=='true')&(src['drop']!='none')]
    add('1.0 mm 的两侧衰减差仅在 '+str(int(x[x.thickness=='1.0'].positive.iloc[0]))+' 个板形为正。分别去掉 '+'、'.join(loo1[loo1['1.0']<0]['drop'])+' 后，九板形的正均值都会转负。')
    dd=csv('声学/17k双设备').groupby('device').mean(numeric_only=True)
    cov=csv('声学/逐片覆盖')
    bg=focus[(focus.control=='true')&(focus.measure=='decay')&(focus.smooth==0)&(focus.subset=='background')&(focus.thickness=='1.0')].iloc[0]
    add(f"10–40、40–90、90–145 ms 各有 {int(cov.frames0.min())}、{int(cov.frames1.min())}、{int(cov.frames2.min())} 帧。前 9 帧至少 3 帧有效的有 {records.reliable.sum()}/2072 片、{(records.reliable>0).sum()}/113 段，1.0 mm 右减左 {bg['diff']:+.3f}/s。原切片中 {int((cov.full_scale>0).sum())} 片出现接近满刻度样点，仅作风险提示，未剔除。")
    add(f"在 16 个双设备格内，比较 15.5–17 与 17–18.5 kHz 的早期对数功率，右减左在 A 为 {dd.loc['A','early']:.2f}、B 为 {dd.loc['B','early']:.2f}。这与固定频响差异相容。设备、板件、场次仍有混杂。测量对象为声压功率谱，不能直接推断辐射效率或板面振动。")
    add(pic('声学/双轴'))
    add(pic('声学/板形对照'))
    add('[原分辨率量与残差](plan5/声学/逐片原分辨率.csv.gz) · [逐板形九格方向](plan5/声学/板形两侧.csv) · [留一复核](plan5/声学/留一板形.csv) · [来源分层](plan5/声学/来源复核.csv) · [录音覆盖](plan5/声学/录音覆盖.csv)')


    add('## 21C　固定分类器如何使用反差')
    raw=csv('判别/厚度对比')
    counts=raw.groupby('measure').below.sum()
    add(f"1.0 mm 同时低于 0.8 和 1.5 mm 的板形数，D₄−D₃ 为 {counts.originalD}/9，E₄−E₃ 为 {counts.originalE}/9。改用统一初始软窗后分别为 {counts.commonD}/9、{counts.commonE}/9。时间采样不能单独解释这些反例。")
    add(pic('判别/同窗'))
    add('主检验在训练折 BN 前保留两带均值，将样本差距向本折训练均值收缩一半。独立干预 D 与 E，另做联合干预。对真实 1.0 取其相对 0.8 的 logit 间隔，真实 0.8 反向计算。两类各自按片与种子求均值后等权。正损失表示判别间隔缩小。')
    test=main[(main['lambda']==.5)&(main.kind=='DE')&(main.type=='physical')]
    add(md('带对 操作 间隔损失 正损失板形 等权变化百分点 异常比例%', [[f'{q.pair}–{q.pair+1}','反差' if q.mode=='contrast' else '共同水平',f'{q.primary:+.3f}',f'{q.positive_shapes}/9',f'{q.delta_pp:+.3f}',f'{q.outlier_pct:.2f}'] for q in test.itertuples()]))
    margin=main[(main['lambda']==.5)&(main.pair==3)&(main['mode']=='contrast')&(main.type=='physical')].set_index('kind')
    spec=csv('判别/特异性')
    add(f"第三、第四带单动 D 损失 {margin.loc['D','primary']:.3f}，单动 E 损失 {margin.loc['E','primary']:.3f}。联合反差损失大于共同水平的板形占 {(spec.minus_level>0).sum()}/9，大于第一、第二带占 {(spec.minus12>0).sum()}/9，大于第二、第三带占 {(spec.minus23>0).sum()}/9。主检验反向板形为 "+'、'.join(spec[spec.primary<0]['shape'])+'。')
    boot=csv('判别/整板形区间')
    add('整板形配对重抽 10,000 次，种子 42。九个板形训练折互有重叠，2.5%–97.5% 分位区间仅作描述。')
    add(md('间隔损失或损失差 下界 上界',[[name,f'{q.lo:+.3f}',f'{q.hi:+.3f}'] for name,q in zip(['3–4','3–4 减 2–3','3–4 减 1–2','3–4 减共同水平'],boot.itertuples())]))
    controls=main[(main.kind=='DE')&(main['mode']=='contrast')&(((main.type=='matched')&(main['lambda']==.5))|(main.type=='donor'))]
    add(md('对照 带对 间隔损失 等权变化百分点 异常比例%',[[('等范数' if q.type=='matched' else '五段供体'),f'{q.pair}–{q.pair+1}',f'{q.primary:+.3f}',f'{q.delta_pp:+.3f}',f'{q.outlier_pct:.2f}'] for q in controls.itertuples()]))
    orig=main[main.type=='original'].iloc[0]
    add(f"训练读数按折标准化，排除同录音后取训练近邻距离第 95 百分位作阈值。原始输入超阈值 {orig.outlier_pct:.2f}%，主检验后 {loss.outlier_pct:.2f}%。每片以同操作下 3–4 带的标准化改变量为范数参照。按未动读数与共同水平在训练折匹配五个不同录音，覆盖全部样本，分别前向再平均。其他带对仍有明显作用。共同水平干预的整体等权降幅也提示其影响其他类别，不能把两类间隔当作四类总分。")
    cls=csv('判别/逐类')
    q=cls[(cls.kind=='DE')&(((cls['mode']=='contrast')&(cls['lambda']==.5)&(cls.type=='physical')&(cls.pair==3))|(cls.type=='original'))]
    add(md('真实mm 干预前核对 干预后核对 救回 新错 主要错向变化',[[h,f'{int(y.ok)}/{y.n}',f'{int(x.ok)}/{x.n}',int(x.rescued),int(x.broken),'、'.join(f"到{c} {int(x['to'+c]-y['to'+c]):+d}" for c in C if c!=h)] for h,g0 in q.groupby('target') for x,y in [(g0[g0.type=='physical'].iloc[0],g0[g0.type=='original'].iloc[0])]]))
    dev=main34(csv('判别/逐设备')).pivot(index='device',columns='target',values='loss')
    add('分设备观察也能看到反向变化。'+ '；'.join(f"设备 {k} 的 0.8 和 1.0 间隔损失分别为 {r['0.8']:+.3f} 和 {r['1.0']:+.3f}" for k,r in dev.iterrows())+'。')
    add(pic('判别/反差与水平'))
    add('[主检验、等值与交换压力测试](plan5/判别/总表.csv) · [逐格净变化](plan5/判别/逐格.csv) · [设备与错向](plan5/判别/逐设备.csv) · [录音读数](plan5/判别/录音读数.csv) · [各板形特异性](plan5/判别/特异性.csv)')
    add('## 22A　route_0 步长专题')
    add('以下只改变前端峰值学习率。分类头峰值 3e-3，初始 p050。以未舍入等权分排序，同分依次看最低格、最差三格均值、原 1e-3。推荐只限此扫描，不改变正式协议。')
    add(ranking(scan.index))
    tr=csv('几何/参数轨迹')
    tr=tr[tr.epoch==40]
    def edges(m,param):
        return int(tr[tr.model==m].edge.fillna('').str.contains(param).sum())
    add(f"每个设置有 27 折 × 4 带。峰值 lr 1e-3、3e-3 和 1e-2 时，末轮宽度贴边数分别为 {edges('L8','width')}、{edges('lr003','width')} 和 {edges('lr01','width')}。1e-2 另有 {edges('lr01','start')} 个起点贴边。判据为物理值距边界的相对差小于 1e-5。较大的参数移动或更多贴边都没有带来更高的等权分。")
    add(md('方案 交点中位kHz 交点命中 带3中心命中 带4中心命中 反差之差 分高但更远 分低但更近',[[m,f'{u.loc[m,"cross"]/1000:.3f}',int(u.loc[m,'hit']),*[int(b[(b.model==m)&(b.band==i)]['center_hit1.0'].sum()) for i in [3,4]],f'{u.loc[m,"contrast_gap"]:.3f}',int(q.higher_but_farther.sum()),int(q.lower_but_closer.sum())] for m in LR for q in [counter[counter.model==m]]]))
    add('命中分别按 ±5% 计算，每列 27 折。最后两列对照同种子同板形 L8 的四类等权分与交点到理论值的绝对 log₂ 距离。反例表明分类改善不能由接近理论位置单独解释。[全部折与反例](plan5/评测/布局反例.csv) · [逐种子与逐板形配对](plan5/评测/分层.csv) · [物理轨迹](plan5/几何/参数轨迹.csv) · [轨迹四分位数](plan5/几何/轨迹统计.csv)')
    add(pic('评测/学习率'))
    add('## 22B　固定峰值 lr 1e-3，改变初始中心')
    add(ranking(INIT))
    add(f"相对 p050，p025、p075 的等权分变化分别为 {scores.loc['p025','delta_pp']:+.3f}、{scores.loc['p075','delta_pp']:+.3f} 个百分点。这里不按分数重新选择正式初始网格。")
    a0=grid[(grid.epoch==0)&(grid.beta==.25)].set_index('model')
    add(md('起点 初始kHz 末轮kHz 保留 移入 移出 未中 间隔损失 正向板形',[[m,f'{a0.loc[m,"cross"]/1000:.3f}',f'{u.loc[m,"cross"]/1000:.3f}',*[(span0[m]==v).sum() for v in ['保留','移入','移出','未中']],f'{effects.loc[m,"margin"]:+.3f}',f'{effects.loc[m,"positive"]}/9'] for m in INIT]))
    add('交点与中心分开核查。三起点均用 D、E 的 3–4 带主干预，变化来自固定头读数替换。不同初始化未接受理论位置监督。')
    add('主干预间隔损失为负的板形分别为 '+ '。'.join(m+' 下 '+(effects.loc[m,'negative'] or '无') for m in INIT)+'。')
    add(md('测量 跨度收缩折数 初始跨度中位oct 末轮跨度中位oct 末初比中位',[[k,int(v.shrink.sum()),f'{v.start.median():.4f}',f'{v.end.median():.4f}',f'{v.ratio.median():.3f}'] for k,v in span.groupby('measure')]))
    add(pic('几何/起点'))
    add('[逐折三起点](plan5/几何/三起点.csv) · [各起点干预方向](plan5/判别/起点对照.csv) · [初始和末轮三对反差](plan5/几何/带对.csv)')
    add('## 23　可写结论和复现')
    add('可写为“在给定的可微测量库内，频带学习提高了留出板形上的等权召回率。L8 学到了跨越 1.0 mm 理论尺度的相邻频带，分类器使用跨带信息。真实录音中的过渡位置和分类器的反差依赖均缺乏足够的特异性。” 仍需考虑通道、模态峰谷、其他频段和时间窗的影响。不能声称恢复真实吻合点，不能把历史选型称为独立验证。')
    add('十路线含对数高斯、升余弦、平滑矩形与 log、sqrt、可学幂组成的九格，另列 route_4 无压缩。统一榜精确同分并列，再按最低格、最差三格均值、较少可学量、路线编号展示。嵌套种子 42，内层 32 格、外层 36 格等权。精确并列依次按冻结 0/1/2/6/7/9、学习 0/1/2/3/5/6/7/8/9，先核验冻结等价性。未开展十路线胜负判断。')
    secs=[read(folder(m)/'summary.json')['seconds'] for m in NEW]
    add('各组均 27 折，累计单折工时分别为 '+'、'.join(f'{k} {v:.0f} 秒' for k,v in zip(NEW,secs))+'。各折 OneCycle 实测峰值、步数与哈希见各组 summary.json。原 L8 27 折回放读数、标准化读数和分数最大绝对差均为 0。')
    add('版本 1，项目根目录运行。已完成折按代码、环境、ID 和配置校验复用。独立协议保持原状。谱图经项目路径接口加载。')
    add('~~~powershell\npython -X utf8 experiments/steel_dataset_search/plan4.py --verify-frozen\npython -X utf8 experiments/steel_dataset_search/supplement4.py --verify\npython -X utf8 experiments/steel_dataset_search/plan5.py --resume\npython -X utf8 experiments/steel_dataset_search/plan5.py --verify\n~~~')
    add('[参数与既有观察](plan5/预设.json) · [环境与回放](plan5/预检.json) · [分层判定核账](plan5/评测/分层.csv) · [混淆矩阵](plan5/评测/混淆.csv) · [全错录音](plan5/评测/全错录音.csv) · [文件哈希](plan5/文件哈希.json)')
    output=D/'第五批报告.md'
    temp=output.with_suffix('.tmp')
    temp.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    temp.replace(output)

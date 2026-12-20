"""Build the single handoff report and its integrity manifest."""
from steel4_base import *
from steel4_figures import figures,bands,ops,names,short,desc
from steel4_verify import REPORT,INDEX,audit_results,inventory
from steel4_mechanism import TESTS
def tab(header,rows):
    return '\n'.join(['| '+' | '.join(str(x) for x in r)+' |' for r in [header,['---']*len(header),*rows]])
def pct(x):return f'{x:.2f}'
def pp(x):return f'{x:+.2f}'
def caption(m):return short(m) if m in names else f'{m}（{"lr 0" if frozen(m) else "峰值 lr 1e-3"}）'
def image(n):return f'![{n}](plan6/图/{n}.png)'
def image_row(n):return ' · '.join(f'[{i}](plan6/图/{i}.png)' for i in n)
def ordinary_text(t,leaders):
    out=[];a=out.append
    a('## 1　固定管线在开发面板上的比较')
    a('每个配置使用种子 42、7、123，各自留一板形，覆盖并集 P 的 2,072 片。每个种子先将 36 格召回率等权，再平均三个种子。下表分数单位为 %，差值单位为百分点。学指学习前端峰值 lr 1e-3，冻指冻结前端 lr 0。L8 为 route_0/learned，F8 为 route_0/frozen。R8 是另一条路线。')
    a(tab(['名次','配置','带形','压缩','前端 lr','42','7','123','均值','相对 L8','学减冻','最低格','末三格均值','低于 30% 格数'],
        [[int(q['rank']),q['candidate'],bands[q['band']],ops[q['compression']],'0' if not q['lr'] else '1e-3',
        *[pct(q[k]) for k in ['seed42','seed7','seed123','score']],pp(q['delta_L8']),pp(q['learning_gain']) if q['lr'] else '—',
        q['min_cell']+' '+pct(q['minimum']),pct(q['last3']),q['lt30']] for q in t.to_dict('records')]))
    a('全榜含高斯无压缩对照 route_4，核心榜排除该路线。以原始分子、分母计算有理数，精确同分共享名次。最低格、最差三格均值、可学习标量数和路线编号只用于排版。小分差仅供描述。')
    a(image('十路线'))
    a('### 同一结构学习前端的收益')
    d=csv('普通/逐板形收益');u=csv('普通/逐种子收益');e=csv('普通/参数边界')
    lines=[]
    for i,m in enumerate(ALL[::2]):
        sh=d[d.route==i].set_index('shape').delta_pp
        sd=u[u.route==i].set_index('seed').delta_pp
        z=e[e.candidate==m]
        lines.append([m.split('/')[0],*[pp(sd[s]) for s in SEEDS],int((sh>0).sum()),sh.idxmin()+' '+pp(sh.min()),sh.idxmax()+' '+pp(sh.max()),
            f'{int(z.edge_n.sum())}/{int(z.params.sum())}（{100*z.edge_n.sum()/z.params.sum():.1f}%）',
            f'{z.alpha.median():.3f}' if z.alpha.notna().any() else '—'])
    a(tab(['路线','42','7','123','增益为正的板形数 / 9','最小差','最大差','触界标量 / 全部','α 中位数'],lines))
    a('上表为同 ID 配对的学习减冻结，触界按末轮与上下界的相对距离小于 1e-5 统计。幂路线的学习收益包括指数变化。形状和压缩的对照限定在另一个因素不变时，冻结幂只在全榜列出，因子分析用对应的平方根。')
    ct=csv('普通/固定因子比较')
    a(tab(['状态','压缩','高斯','升余弦','矩形'],[[state,ops[op],*[pct(t[(t.state==state)&(t.compression==op)&(t.band==k)].score.iloc[0]) for k in bands]] for state in ['learned','frozen'] for op in (['log','sqrt','power'] if state=='learned' else ['log','sqrt'])]))
    a('高斯无压缩减高斯 log 分别为'+'、'.join(caption(v.a)+' '+pp(v.a_minus_b)+' 个百分点' for v in ct[ct.factor=='identity_vs_log'].itertuples())+'。')
    a('[固定因子比较](plan6/普通/固定因子比较.csv) · [逐格计数与主要错向](plan6/普通/逐格.csv) · [同 ID 配对](plan6/普通/配对.csv) · [逐板形差值](plan6/普通/逐板形收益.csv) · [触界](plan6/普通/参数边界.csv)')
    a('### 弱格与错误去向')
    v=csv('普通/逐格');w=csv('普通/领先者对照')
    lines=[]
    for m in dict.fromkeys([L8,*leaders]):
        q=t[t.candidate==m].iloc[0]
        z=w[w.candidate==m]
        for idx,pair in enumerate(q.worst.split(';')):
            g,c=pair.split('/')
            sub=v[(v.candidate==m)&(v['shape']==g)&(v.target==c)]
            other=max([k for k in C if k!=c],key=lambda k:sub['to'+k].sum())
            lines.append([m,pair,pct(sub.recall.mean()),other,pct(100*sub['to'+other].sum()/sub.n.sum())])
        if m!=L8:a(f'{m} 相对 L8，在 6,216 次配对中改对 {z.rescued.sum()} 次、改错 {z.broken.sum()} 次、错转另一错 {z.rerouted.sum()} 次。这些次数只用于审计。')
        a(f'{m} 三种子均未正确判出任何切片的源录音为 '+(q.all_wrong if pd.notna(q.all_wrong) else '0 段')+'。')
    a(tab(['配置','最弱三格','召回 %','主要误判到 mm','占该真类格 %'],lines))
    a('每行混淆矩阵先按该板形、种子与真类归一，再等权平均。对角线均值与总分一致。[完整排名与全错录音](plan6/普通/总表.csv) · [改对改错](plan6/普通/领先者对照.csv) · [混淆矩阵](plan6/普通/混淆.csv)')
    for m in dict.fromkeys([L8,*leaders]):a(image(model(m)))
    return out

def nested_text(t):
    out=[];a=out.append
    v=csv('嵌套/外折');freq=csv('嵌套/频次')
    a('## 2　只用八种板形选型，留到第九种评测')
    a('内外层均取 seed 42，训练固定 40 轮。冻结 lr 0，学习峰值 lr 1e-3。各候选共享 150 ms 有效窗、四带八读数、四类分类头。AdamW 头部峰值 lr 3e-3、权重衰减 1e-3，前端权重衰减 0。OneCycleLR，pct_start 0.15，批量 32，保留尾批。对每一外折 g，逐一再排除 h，按 T 原顺序取剩余七种板形训练，在 P[h] 评测。八种 h 的 32 格等权。每个菜单按协议顺序取精确最大值的首项。四套规则先一起锁定，再引用 T 去掉 g 后训练的普通折，拼接 P 全并集 2,072 条唯一预测，外层 36 格等权。')
    ref=t.set_index('menu').score
    lines=[]
    for r in t.itertuples():
        k=r.menu
        count=freq[(freq.menu==k)&(freq.n>0)]
        lines.append([names.get(k,k),pct(r.score),pp(r.score-ref[L8]),int(r.close) if k in names else '—',int(r.ties) if k in names else '—',
            '、'.join(f'{q.candidate} × {q.n}' for q in count.itertuples()) or '固定'])
    a(tab(['选择规则或固定参照','外层 %','相对 L8 / 百分点','前两名差 <0.5 点','首位并列','九次选择'],lines))
    a('联合为唯一主结果。六学习减六冻结为 '+pp(ref.same6-ref.frozen)+' 个百分点，比较相同六种结构的两套选型流程，各折仍可能选择不同路线。九学习减六学习为 '+pp(ref.learned-ref.same6)+' 个百分点，显示额外三个幂候选在当前面板的影响。六冻结、六学习均限路线 0、1、2、6、7、9，九学习另含 3、5、8。联合精确并列时冻结排在前面。普通核心领先配置经过三种子事后比较，引用的是其 seed 42 分数。内层训练量较少及选型波动均会影响差值。')
    a(image('嵌套'))
    lines=[]
    for _,q in v[v.menu=='joint'].iterrows():
        lines.append([q.g,q.candidate,q.second,pct(q.first_score),pct(q.gap_pp),*[pct(q[c]) for c in C],pct(q['outer']),pct(q.minimum),pp(q['delta_'+L8]),'外测' if q.outer_extra else '内验'])
    a(tab(['外留','首位','次位','内分 %','差 / 点',*C,'外均 %','最低 %','比 L8 / 点','107 片'],lines))
    a('110×70 留出时，内验共 1,741 片，训练池外 107 片全在外测。其余八折各在内验出现一次，均不进入拟合。这 107 片为 0.8 mm 新录音 55 片和 1.0 mm 旧录音 52 片，按各自所在格正常计分。')
    a('[内层有理数分数](plan6/嵌套/内层排序.csv) · [选择锁](plan6/嵌套/选择锁.json) · [四菜单外折](plan6/嵌套/外折.csv) · [流程逐板形差值](plan6/嵌套/配对.csv) · [外折引用](plan6/嵌套/候选引用.csv)')
    a(image('联合'))
    return out

def mech_text(t):
    out=[];a=out.append
    a('## 3　任务三，改变频带形状后是否保留相同的判别方向')
    a('学习前端峰值 lr 1e-3，冻结 lr 0。并集 P 上按种子 42、7、123 和九板形等权，每个变化量都以该真实厚度的全部样本为分母，单位为百分点。route_0 只读[已有任务一、二](readout_comparison/README.md)，不计入新增复核。两个新带形均预先指定。')
    def at(m,test,c):return t[(t.candidate==m)&(t.test==test)&(t.target==c)].iloc[0]
    def item(h,m):
        r=t[(t.hypothesis==h)&(t.candidate==m)].iloc[0]
        return f'{pp(r.delta)}，下降 {r.neg}/9'+('，错向 '+pp(r['to1.0']) if h=='H1' else '')
    a(tab(['学习态','高斯 R0 已知','升余弦 R1','矩形 R9'],[[h,*[item(h,m) for m in [L8,ALL[2],ALL[18]]]] for h in ['H1','H2']]))
    a('H1 削弱第 3–4 带时间斜率 D 的个体反差，要求 0.8 mm 召回下降且 0.8→1.0 净占比上升。H2 削弱第 2–3 带 D 和相对水平 E 的联合反差，要求 1.0 mm 召回下降。')
    a(image('干预'))
    lines=[]
    for m in t.candidate.unique():
        for h in ['H1','H2']:
            r=t[(t.hypothesis==h)&(t.candidate==m)].iloc[0]
            lines.append([m,h,pp(r.delta),*[pp(r['to'+k]) for k in C],
                f'{r.neg}/{r.zero}/{r.pos}',r.seeds, r.seeds_to1 if h=='H1' else '—',int(r.consistent),r.exceptions if pd.notna(r.exceptions) else '无'])
    a(tab(['配置','假设','召回差',*['→'+c for c in C],'降/平/升','召回方向','→1.0 方向','符合板形数','未满足的板形'],lines))
    a('方向依次对应种子 42、7、123，0 表示不变。按板形先平均三种子再记方向。各列净变化之和为零，召回变化等于救回率减新增错误率。')
    lines=[]
    for m in t.candidate.unique():
        lines.append([m,pp(at(m,'D_3_50','1.0')['to0.8']),pp(at(m,'E_3_50','0.8').delta),
              pp(at(m,'E_3_50','0.8')['to1.0']),*[pp(at(m,k,'1.0').delta) for k in ['D_2_50','E_2_50','DE_2_50']]])
    a(tab(['配置','H1 反向 1.0→0.8','仅 E 的 0.8 召回','仅 E 的 0.8→1.0','H2 仅 D','H2 仅 E','H2 联合'],lines))
    a('联合干预在两组通道同时操作，分类头含非线性，两个单项损失不能直接相加。冻结对照也保留全部样本。[共同判对者的转错率](plan6/机制/共同判对.csv)仅作条件分析，空分母记 NA。')
    geom=csv('机制/布局')
    lines=[]
    for m in t.candidate.unique():
        v=geom[geom.candidate==m]
        left=v[v.channel==1]
        lines.append([m,' / '.join(f'{v[v.channel==i].hz.median()/1000:.2f}' for i in range(1,5)),
            *[f'{v[v.channel==i].overlap.median():.5g}' for i in [2,3]],
            *[int((v[v.channel==i].half_gap_hz>0).sum()) for i in [2,3]],
            int(left.between34.sum()),int((~left.ordered).sum())])
        if left.compression.iloc[0]!='log':
            alpha=left.alpha.median() if left.alpha.notna().any() else None
            a(f'{m} 采用{bands[left.band.iloc[0]]}带，'+dict(sqrt='平方根压缩',identity='无压缩',power='幂压缩')[left.compression.iloc[0]]+(f'，末轮 α 中位数 {alpha:.3f}' if alpha is not None else '')+'。两项干预只描述变换后时间斜率与变换后相对水平，不据此推断对数能量衰减。')
    a('### 测量覆盖与解释边界')
    a(tab(['配置','中心中位数 kHz，原编号 1–4','重叠 23','重叠 34','半高有隙 23','半高有隙 34','理论频率在 34 间','中心非递增'],lines))
    a(f'各配置共 27 折。所有中心均保持原顺序，学习态三种带形的 2–3 和 3–4 带在全部 27 折均有半高区间空隙。尤其是第 3–4 带，矩形的重叠中位数低于百万分之一，而高斯约为 1.25%。重叠为归一化离散核逐点最小值之和的中位数，半高有隙按两离散半高区间分离计折。1.0 mm 理论频率为 {FC["1.0"]:.1f} Hz。保留原通道顺序，不拟合交点。中心间夹住理论值也可能存在响应空隙，因此仅解释对应通道，不主张同一绝对频段或同一物理过渡。')
    a('从 BN 之前读取八维值。对相邻通道保留其平均值，将差值与训练折无扰动均值差各取一半，其他通道和分类头不变。训练统计使用 float64，头在 eval 下用 float32 回放。原样及零强度检查后，仅做半强度干预。按本折训练标准差计算八维改变量 L2 范数，标准差为零即报错。不同路线的标准化扰动并不等大，因此不按损失大小排名。干预还会改变与邻带的关系，不能推出声学因果。')
    a('[逐折布局和窗参数](plan6/机制/布局.csv) · [离散权重](plan6/机制/归一权重.csv.gz) · [回放与范数四分位](plan6/机制/回放与范数.csv) · [逐格干预](plan6/机制/干预逐格.csv) · [板形与种子方向](plan6/机制/方向.csv) · [各项对照四列变化](plan6/机制/复核.csv)')
    return out

def engineering(end):
    lock=read(LOCK)
    audit=read(AUD/'普通验收.json');inn=read(AUD/'内层验收.json')
    check=read(AUD/'机制验收.json')
    fp=csv('审计/冻结配对')
    start=datetime.fromisoformat(lock['started'])
    elapsed=(datetime.fromisoformat(end)-start).total_seconds()/60
    return [f"""## 4　审计与复跑

本批锁定于 {lock['started']}，普通验收于 {audit['done']}，内层计数完成于 {inn['when']}，本轮报告核算于 {end}。从锁定到报告核算实耗 {elapsed:.1f} 分钟，包含代码检查、训练、推理、出图和首遍复核。设备为 {lock['environment']['gpu']}，三进程共享 GPU。训练不含提前停止，普通每折 40 轮，新增 486 折，引用 54 折。每个配置有 6,216 个唯一的种子与样本组合，普通逐格表共 2,160 行。

三组冻结配对 (3,6)、(8,7)、(5,2) 均核对 27 折。指数保持 0.5，读数和 logits 最大绝对差分别为 {fp.reading_max.max():.4g}、{fp.logits_max.max():.4g}，按 atol=rtol=1e-5 逐元素核验。预测不一致 {audit['mismatches']} 次，同头替换翻转 {fp.pow_head_flips.sum()+fp.sqrt_head_flips.sum()} 次。冻结候选按预定平方根代表进入嵌套。

内层 110×70 与 150×100 同时排除时剩 1,482 片。冻结 route_0 与学习 route_3 双向拟合的模型、BN、训练批序、扰动随机状态、读数、logits 和预测均通过核验。完成 {inn['unique_fits']} 次有效拟合，另有 {inn['extra_trials']} 次反向校验。保留 1,080 个有向引用、4,320 行分类计数、135 项候选得分及 36 个选择。独立排序进程只读取内层白名单计数和协议，按 g 隔离。测试覆盖累计数排序反转、精确并列、显示并列、缺格拒绝、模拟外测置换及其他外折交换。

机制新增回放 {check['new']} 折，归档引用 54 折，新增回放 logits 最大绝对误差 {check['max_error']:.4g}。没有据干预更改选择或排名。普通与嵌套训练无失败折，未发生需修复的数值异常。普通训练和嵌套均未因得分重抽种子或跳过折。旧协议与封存档按哈希复核，未启动阶段 26，未启封独立数据。

### 输入与锁

- [协议锁](plan6/协议锁.json) 所引原协议 SHA-256 为 `{digest(PROTOCOL)}`
- T 为 mix_c 的 108 段 1,965 片，指纹 `{P['training_fingerprint']}`
- P 为 113 段 2,072 片，指纹 `{P['fixed_panel']}`
- [分折与顺序哈希](plan6/审计/划分.csv)覆盖 9 外折和 72 有向内折。各折训练、内验与外测分区的板形、样本、内容哈希及源录音均互斥。
- [算子装配](plan6/审计/装配.csv) · [历史复用](plan6/审计/复用.csv) · [冻结配对](plan6/审计/冻结配对.csv) · [双向验证](plan6/审计/共用拟合验证.json) · [内折引用](plan6/审计/内折引用.csv)
- [验收记录](plan6/验收.json) · [新增文件 SHA-256 清单](plan6/文件哈希.json)

### 命令

从项目根目录运行。已有结果只检查时执行切换目录和最后一行。重建时按顺序运行，训练中断后重复相应命令，完整折按指纹复用。选择锁存在时只校验，不以新结果替换。代码或输入指纹不同先核查依赖。分析与作图入口分离，训练指纹不包含绘图代码。

```powershell
Set-Location -LiteralPath "experiments/steel_dataset_search"
python steel4_routes.py preflight
python steel4_routes.py matrix --first
python steel4_routes.py matrix --resume
python steel4_routes.py audit
python steel4_nested.py pilot
python steel4_nested.py inner --resume
python steel4_nested.py select
python steel4_nested.py outer
python steel4_routes.py mechanisms
python steel4_routes.py report
python steel4_routes.py verify
```"""]


def opening(t,n,h):
    l=t.set_index('candidate')
    q=n.set_index('menu').score
    assert t.iloc[0].candidate==L8 and t.iloc[0].core_rank==1 and t.iloc[1].candidate==ALL[2]
    assert q.joint==q.learned==q.same6 and t.learning_gain.min()>0
    assert (h[(h.candidate.isin([ALL[2],ALL[18]]))&h.hypothesis.notna()].expected==True).sum()==4
    best=l.loc[L8]
    w=csv('嵌套/外折')
    loss=w[(w.menu=='joint')&(w.g=='150x100')]['delta_'+L8].iloc[0]
    return ['# 钢板四分类第六批报告｜固定路线、嵌套选型与跨带形干预',
    '2026-12-12 至 12-13　·　mix_c，4n/p050，未见板形，测试并集 2,072 片，9 板形 × 4 厚度等权。普通与干预用种子 42、7、123 等权，嵌套只用 42。学习前端峰值 lr 1e-3，冻结前端 lr 0。',
    f'**1　固定路线选谁？** 全榜、九路线核心榜和学习态第一均为 L8（route_0/learned，高斯 log），{best.score:.2f}%，与固定 L8 差 0。第二名 route_1/learned 为 {l.loc[ALL[2],"score"]:.2f}%，低 {best.score-l.loc[ALL[2],"score"]:.2f} 个百分点，但其最低格高于 L8。按预定主指标保留 L8。',
    f'**2　学习有多大收益？** 十条路线的三种子均值均高于同路线冻结。高斯、升余弦、矩形三条 log 路线分别增加 {l.loc[L8,"learning_gain"]:.2f}、{l.loc[ALL[2],"learning_gain"]:.2f}、{l.loc[ALL[18],"learning_gain"]:.2f} 个百分点。三条路线在 100sq 均出现负收益。',
    f'**3　每次重选能超过固定方案吗？** 联合嵌套得 {q.joint:.2f}%，低于同种子固定 L8（{q[L8]:.2f}%）{q[L8]-q.joint:.2f} 个百分点，高于固定 F8（route_0 冻结，{q[F8]:.2f}%）{q.joint-q[F8]:.2f} 个百分点。联合、九学习和六学习逐折选中相同配置。六学习比六冻结高 {q.same6-q.frozen:.2f} 个百分点，增加幂候选没有改变选择。',
    f'**4　哪里容易误判？** L8 最低格为 110×70 的 0.8 mm（{best.minimum:.2f}%），主要错到 1.0 mm。留出该板形时，池外 107 片全部进入外测，不能参与选型。联合选型在 150×100 上比固定 L8 低 {-loss:.2f} 个百分点，约占总差距的 {-loss/9/(q[L8]-q.joint)*100:.0f}%。这一折 1.0 mm 最常错到 1.5 mm。',
    '**5　机制能推广多远？** 两种新增 log 带形均重现 H1 和 H2。削弱高频斜率差会增加 0.8→1.0 混淆，削弱中间两带联合反差会降低 1.0 mm 召回。冻结态也同向，且个别板形反转。论文宜限定为本开发面板上固定分类头对相应通道的依赖，不能归因于学习独有的声学因果机制。','---']

def report():
    figures()
    checks=audit_results()
    t=csv('普通/总表');n=csv('嵌套/总表');h=csv('机制/复核')
    text=opening(t,n,h)
    text+=ordinary_text(t,checks['leaders'])
    text+=['三种带形在学习和冻结下均由 log 取得该带形最高分。学习态 sqrt 的最高分来自升余弦，log 和幂的最高分来自高斯。由此不能把高斯优势推广到每种压缩。所有 30 个路线与种子组合的学习减冻结均为正，逐板形仍有例外。']
    text+=nested_text(n)
    rare=csv('嵌套/逐格')
    r=rare[(rare.candidate=='joint')&(rare['shape']=='150x100')&(rare.target=='1.0')].iloc[0]
    text+=[f'联合选择五折为高斯、三折为升余弦、一折为矩形，均为学习态 log。四个未选 L8 的外折全部低于各自固定 L8。150×100 在内层选择矩形时领先次名 3.56 个百分点，但外层真实 1.0 mm 只判对 {r.correct}/{r.n}，另有 {r["to1.5"]} 片错到 1.5 mm。内层领先幅度不足以保证该板形获益。',
    '本次嵌套只评价已固定的候选、训练池和超参数下的选择流程。开发面板已用于早期探索，未重新验证 mix_c 的选择、频带数与学习率，也未验证独立数据或非专家使用。']
    text+=mech_text(h)
    x=csv('机制/方向')
    opposite=x[(x.candidate==ALL[18])&(x.test=='DE_2_50')&(x.group=='shape')&(x.value=='100sq')&(x.target=='1.0')].delta.iloc[0]
    text+=[f'两种新学习路线的 H1 在 210sq 和 280×130 均无变化。H2 在升余弦的 150sq 不变，矩形的 100sq 则上升 {opposite:.2f} 个百分点。H1 的两项方向和 H2 的召回下降均在两个新增学习路线的三个种子平均各板形后逐种子成立。冻结态总体同向，支持把可微学习的分类收益与通道依赖分开表述。']
    end=now()
    text+=engineering(end)
    tmp=REPORT.with_suffix('.tmp')
    tmp.write_text('\n\n'.join(text)+'\n',encoding='utf8')
    tmp.replace(REPORT)
    write(O/'验收.json',dict(checked=end,checks=checks,training=read(LOCK)['started'],images=[rel(p) for p in sorted((O/'图').glob('*.png'))]))
    write(INDEX,dict(files=inventory(),when=now(),excluded=rel(INDEX)))
    print('sealed',now(),len(read(INDEX)['files']))



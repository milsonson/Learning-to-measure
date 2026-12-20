from plan8_stats import *
REPORT=D/'第八批报告.md'
def line(row):return '| '+' | '.join(str(v) for v in row)+' |'
def block(header,rows):return '\n'.join([line(header),line(['---']*len(header)),*[line(r) for r in rows]])
def text_report():
    t=df('主结果').set_index('model')
    scores=t.score
    pairs=df('配对')
    limits=df('参考线')
    extra=df('描述差')
    shapes=df('逐板形').pivot(index='shape',columns='model',values='recall')
    trains=df('训练')
    effects=df('干预摘要')
    params=df('参数移动')
    freq=df('实测频响')
    sw=df('转移等权')
    z=df('转移')
    peak=pd.read_csv(O/'经典/峰诊断.csv')
    def ci(r):return (f'{r.estimate:+.4f}' if abs(r.estimate)<.005 else f'{r.estimate:+.2f}')+f'［{r.low:+.2f}, {r.high:+.2f}］'
    def result(m):
        r=limits[(limits.right==m)&(limits.line==2)].iloc[0]
        d=r[str(r.worst_class)]
        decision='在本面板满足预定简化参考线' if r.passes else '当前预算下有明确简化代价' if r.low>2 else '点估计接近，跨板形稳定性证据不足' if r.estimate<=2 and r.high>2 else '未满足参考线'
        caveat='，超过单类 5 pp 参考线' if d>5 else ''
        return f'原 L8 减简化系统为 **{ci(r)} pp**。{decision}。损失最大的类别是 {r.worst_class} mm（{d:+.2f} pp{caveat}），损失最大的板形是 {r.worst_shape}（{r.max_loss:+.2f} pp）。'
    def exceptions(m):
        x=shapes.L8-shapes[m]
        return f'{m} 在 {x.idxmin()} 相对表现最好，原系统减该方法为 {x.min():+.2f} pp，九个板形有 {(x<0).sum()} 个由该方法领先。'
    def training(m):
        v=trains[trains.model==m]
        return [m,f'{v.seconds.sum()/60:.1f}',f'{v.train.mean():.2f}',f'{v.test.mean():.2f}',f'{(v.train-v.test).mean():+.2f}',*[f'{v[k].mean():.4f}' for k in ['loss_1','loss_35','loss_40']]]
    def group(m):
        return [m,status(m),int(t.loc[m,'seeds']),*[f'{t.loc[m,k]:.2f}' for k in ['score','recording',*C,'minimum','bottom3']],t.loc[m,'worst']]
    def compare(m):
        u=sw[(sw.left=='L8')&(sw.right==m)].set_index('target')
        g=z[(z.left=='L8')&(z.right==m)]
        return [m,*[f'{g[k].sum()/3:.1f}' for k in ('both','neither','left_only','right_only')],*[f"{u.loc[c,'right_swap']-u.loc[c,'left_swap']:+.2f}" for c in C[1:3]]]
    def e(m,task,k):return ci(effects[(effects.model==m)&(effects.task==task)&(effects.metric==k)].iloc[0])
    def movement(m):
        p=params[params.model==m]
        return [m,*[f"{p[p.key==key].delta.abs().mean()*scale:.3f}" for key,scale in [('centre_hz',1),('width_oct',1),('start_s',1000),('length_s',1000)]]]
    def classical_row(m):
        counts=Counter(valid(m,None,h)['winner']+1 for h in G)
        return '、'.join(f'候选 {k} 在 {v} 折入选' for k,v in sorted(counts.items()))
    stages=read(O/'审计/27折.json')
    old=read(LOCK)
    end=max(valid(m,s,h)['ended'] for m in NN for s,h in ORDER)
    mins=(datetime.fromisoformat(end)-datetime.fromisoformat(old['start'])).total_seconds()/60
    terms=pd.read_csv(O/'分类头/贡献.csv',dtype={'target':str})
    avg=terms.groupby(['target','shape','seed'])[list(terms.loc[:,'D1':'E4'])].mean().groupby('target').mean()
    delta=avg.loc['0.8']-avg.loc['1.0']
    u=delta.abs().idxmax()
    errs=pd.read_csv(O/'分类头/公式误差.csv')
    retries=sum(r['status']!='ok' for m,h in product(A,G) for r in valid(m,None,h)['inner'])//4
    return f"""# 钢板四分类第八批｜八个读数能否直接加权判厚度？

2026-12-13 · mix_c 已见开发面板 · [执行计划](../../{PLAN.name}) · [执行锁](plan8/执行锁.json) · [逐格计数](plan8/统计/逐格.csv)

以下分差均为左减右，单位为百分点（pp），括号内为九板形重抽的 95% 区间。L8、band_stats、leaf44 和 sinc44 以及 joint_lin 的前端学习峰值 lr 均为 1e-3。F8、P8、F8_lin 和手工特征冻结或固定 lr 0。重训头使用同折 L8 学习 lr 1e-3 后的前端，当前冻结 lr 0。

1. **经典声学能做到什么程度？** 固定七带衰减和能量（third_DE）为 {scores.third_DE:.2f}%，共振峰（peak8）为 {scores.peak8:.2f}%。原 L8 为 {scores.L8:.2f}%，与七带方案差 {ci(pairs.iloc[0])} pp。{exceptions('third_DE')}
2. **通用波形前端是否接近？** SincNet 风格短录音适配版为 {scores[W]:.2f}%，原 L8 减它为 {ci(pairs.iloc[1])} pp。第七批 leaf44 为 {scores.leaf44:.2f}%。这个比较只覆盖两套短录音适配和当前预算。
3. **部署时能否换成四条线性公式？** {result(L)}
4. **训练时能否直接用线性头？** {result(J)} 线性头下，学习前端减固定前端为 {ci(pairs.iloc[6])} pp。

**论文建议保留两层 MLP。** 在同一套冻结读数上，重训 MLP 为 {scores[M]:.2f}%，重训线性头为 {scores[L]:.2f}%。从初始网格直接学习线性头和前端也只有 {scores[J]:.2f}%。最大损失集中在 280×130，但即使逐一删去一个板形，两条路径的平均损失仍至少为 {pairs.iloc[2].omit_min:.2f} 和 {pairs.iloc[5].omit_min:.2f} pp。线性头下学习增益的区间跨零，尚不能确认学习前端能稳定改善这一简化系统。

## 1　同一面板上的结果

训练池 108 段源录音、1,965 片，评测面板 113 段、2,072 片。每折训练只取训练池中非留出板形，评测取面板中的整个留出板形。仅供评测的 107 片从未进入内选或训练。每格按片求召回，同板形四个厚度等权，多个种子先平均，最后九板形等权。录音列先在每段源录音内平均。最低格和后三格取种子平均后的 36 格。表中召回率均为百分数。

{block(['模型','前端状态','份数','主分','录音','0.5','0.8','1.0','1.5','最低','后三格','最低格'],[group(m) for m in [*OLD,*A,W,M,L,J,FIX]])}

[逐板形](plan8/统计/逐板形.csv) · [逐类](plan8/统计/逐类.csv) · [逐种子](plan8/统计/种子.csv) · [录音等权](plan8/统计/录音等权.csv) · [混淆](plan8/统计/混淆.csv) · [全表及区间](plan8/统计/主结果.csv)

![外部对照](plan8/图/外部.png)

## 2　七个事先指定的比较

{block(['族','左','右','差值及区间','正/平/负','删一范围','原始 p','族内 Holm','七项 Holm'],[[r.family,r.left,r.right,ci(r),f'{r.wins}/{r.ties}/{r.losses}',f'{r.omit_min:.2f} 至 {r.omit_max:.2f}',f'{r.p:.5f}',f'{r.holm:.5f}',f'{r.holm7:.5f}'] for r in pairs.itertuples()])}

[配对原值](plan8/统计/配对.csv)按板形重抽 20,000 次（随机种子 42）。双侧符号翻转枚举 512 种组合且包含相等情形，假设差值对称。各折训练样本重叠，区间只反映开发面板对板形构成的敏感性。切片和种子不能当作独立重复。较大的 p 值不能证明等效。[其余差值和区间](plan8/统计/描述差.csv)均作描述。

L8 相对 third_DE 的重抽区间下端为正，但双侧符号翻转的族内校正 p 为 {pairs.iloc[0].holm:.4f}，未达到 0.05。两者使用不同的统计方法。论文宜报告观察到的差距和反例，保留对经典声学方案竞争力的讨论。

### 2.1　经典与波形方法

peak8 对 10 ms 后的平均功率谱按突出度选峰，缺峰槽占 {100*peak.missing.sum()/(8*len(peak)):.2f}%，最弱板形为 {shapes.peak8.idxmin()}。third_DE 使用 7 个间距及半高全宽均为 1/3 倍频程的高斯带，软窗从 10 ms 开始并截于共同窗，读出 7 个对数功率斜率和 7 个相对闪光能量。两者无增广。它们分别是共振测厚思路的适配和共享测量假设的强对照，不能代表所有模态方法或认证滤波器。

每条管线在外折训练板形中再留一板形，用 32 格精确分数选择，平分取计划中靠前者。1,296 次内拟合，18 次外层重拟合。候选号按计划从 1 起，原表从 0 起。peak8 的结果为{classical_row(A[0])}。third_DE 的结果为{classical_row(A[1])}。[候选计数与排名](plan8/经典/)保留所有候选。外层评测各一份，未再从两个方案中选优。

sinc44 在相同 7,552 点波形上用 40 个 1,103 点实核，绝对值最大池化到 15 个时刻，接第七批 20,868 参数时序头。与 leaf44 同时改变滤波、池化和压缩。leaf44 减 sinc44 为 {ci(extra.iloc[2])} pp。低、高截止相对初始化平均绝对移动分别为 {params[(params.model==W)&(params.key=='low')].delta.abs().mean():.1f}、{params[(params.model==W)&(params.key=='high')].delta.abs().mean():.1f} Hz。按低截止排序，内部空隙累计平均每折 {freq.gap.sum()/27:.1f} Hz，和此前覆盖区重叠累计 {freq.overlap.sum()/27:.1f} Hz。距边界或最小带宽不足 0.01 Hz 的通道共 {freq.boundary.sum()} 个。[实测响应](plan8/统计/实测频响.csv)给出相对峰值 −3 dB 范围，完整幅频值见各折 JSON。名义边界不等于实际通带。

![幅频响应](plan8/图/频响.png)

## 3　八维读数与分类头

{block(['来源','原 MLP','类中心','逻辑回归','浅树','RBF-SVM'],[[m,f'{scores[m]:.2f}',*[f"{scores[m+'__'+k]:.2f}" for k in HEADS]] for m in FR])}

![换头](plan8/图/换头.png)

新头基于[同折干净读数](plan8/读数/)，训练侧标准化，无增广、不选型。L8 和 band_stats 的新头是监督学习后换头，已学前端在该折训练时见过标签，三种子各一套。F8、P8 三种子读数相同，各保留一套。归档 MLP 均为三种子。L8 重放读数、旧头分数和预测，F8、P8 核对读数，band_stats 用独立双精度公式核对标准差和均值，未回放缺失的旧头权重。SVM 保留原生预测，四列决策分不作概率。不能从该表单独归因于非线性。

L8 的清洁读数用逻辑回归得到 {scores.L8__logit:.2f}%，用固定 RBF-SVM 得到 {scores.L8__svm:.2f}%。这支持继续研究非线性决策边界。逻辑回归优于带扰动训练的线性头，说明拟合方式也会改变结果。这些诊断不参与模型选择。

### 3.1　从原系统到重新训练的头

原系统减重训线性头 {pairs.iloc[2].estimate:+.2f} pp，分解为原系统减重训 MLP {pairs.iloc[4].estimate:+.4f} pp，加上重训 MLP 减重训线性头 {pairs.iloc[3].estimate:+.2f} pp。等式在每个板形用未舍入数核对。前一项包含重训影响，后一项同时包含隐藏层、dropout 和优化难度。{exceptions(L)} {exceptions(J)}

{block(['简化路径','主分损失','0.5','0.8','1.0','1.5','1 pp','2 pp','3 pp'],[[m,*[f'{r[k]:+.2f}' for k in ['estimate',*C]],*['满足' if v else '未满足' for v in limits[limits.right==m].passes]] for m in (L,J) for r in [limits[limits.right==m].iloc[0]]])}

判定要求区间上端不超过相应参考线，且单类点损失均不超过 5 pp。2 pp 为讨论用工程假设，未经应用方确认，不作正式非劣效声明。[参考线全表](plan8/统计/参考线.csv)

![简化路径](plan8/图/简化.png)

### 3.2　错分是否相同

左侧固定为 L8。前四列为每种子平均片数，每行分母 2,072，确定性右侧逐种子配对后平均。末两列为右侧减左侧的错向率变化（按板形等权，pp）。[逐格转移](plan8/统计/转移.csv)按格归一后可还原主分差，[汇总表](plan8/统计/转移等权.csv)还包含其他主要配对。

{block(['右侧','都对','都错','仅左对','仅右对','0.8→1.0','1.0→0.8'],[compare(m) for m in [A[1],W,L,M,J]])}

### 3.3　0.8 与 1.0 mm 的判别

推断时将无仿射 BN 按保存方差和 ε 折叠，得到每类八个系数和截距。[线性公式](plan8/分类头/线性公式.csv)附频带位置和尺度。全部线性头逐片双精度复算的最大绝对误差为 {errs.error.max():.3g}，预测一致。对重训线性头，用各折训练均值作原点并同步移动截距。0.8 减 1.0 的间隔中，两类平均贡献差绝对值最大的项为 {u}（{delta[u]:+.3f}）。[逐片贡献](plan8/分类头/贡献.csv)各项加截距等于间隔，跨折同号通道的中心可能不同。

沿用[原读数干预](readout_comparison/README.md)，保持两带均值，把带间差值向训练均值收缩一半。H1 改 D3、D4，H2 改 D2、D3 及 E2、E3。以下为干预后减干预前（pp），只作描述。线性头的实际间隔变化已与系数差乘读数变化核对。[逐种子和板形](plan8/分类头/干预.csv) · [区间](plan8/统计/干预摘要.csv)

{block(['模型','H1 0.8 召回','H1 0.8→1.0','H2 1.0 召回'],[[m,e(m,'H1','delta'),e(m,'H1','swap'),e(m,'H2','delta')] for m in ['L8',M,L]])}

H1 在原头和新 MLP 上都伴随 0.8 mm 召回下降和向 1.0 mm 错分增加。换成线性头后，两项点估计方向都改变，且区间跨零。H2 在三种头上均对应 1.0 mm 召回下降。这些是对预测依赖的干预，不能直接推断声学因果。

![贡献和干预](plan8/图/干预.png)

## 4　从头训练与计算预算

两种头的学习收益之差 (L8−F8)−(joint_lin−F8_lin) 为 {ci(extra.iloc[0])} pp。两阶段线性头减从头联合线性头为 {ci(extra.iloc[3])} pp。比较同一通道相对初值的平均绝对移动，位置相近与预测改善应分别判断。joint_lin 的 108 个通道实例中，有 {int(df('同通道与触界').query("field == 'width_oct'").joint_boundary.sum())} 个带宽触界。[同通道配对与边界](plan8/统计/同通道与触界.csv)记录两种头下的参数。[逐折物理参数](plan8/统计/参数移动.csv)

{block(['前端','中心 Hz','宽度 oct','起点 ms','长度 ms'],[movement(m) for m in ('L8',J)])}

下表训练与外测为每折按片准确率再对 27 折平均，专用于检查拟合情况。耗时为各折累计分钟，重训两项还须另加一次原 L8 训练。部署从 16+4,996 个参数降至 16+36 个，BN 另存 8 个均值、8 个方差和计数器。参数减少无法推出推断耗时同比减少。

{block(['模型','分钟','训练 %','外测 %','差 pp','第 1 轮','第 35 轮','第 40 轮'],[training(m) for m in ['L8','F8','leaf44',*NN]])}

重训线性头和从头联合线性头在训练集上的拟合也明显弱于 MLP，第 35 到 40 轮平均损失变化已小。sinc44 的训练集准确率很高，外测落差大，未见板形迁移是这里更明显的困难。

![训练](plan8/图/训练.png)

[训练历史](plan8/统计/训练.csv)只取第 40 轮。原协议交叉熵、AdamW、OneCycleLR，头峰值 lr 3e-3，衰减 1e-3，前端无权重衰减。四谱模型逐步对齐批顺序、噪底和倾斜；两重训支路的前端输出及 BN 统计一致。归档模型只按协议和分布比较。固定预算下的结果不能证明理论不可线性分离。

## 5　复核与复现

报告初次生成时厚度标签被解析成浮点数，查表失败。验收脚本首次核对汇总文件时路径拼接错误。已分别修正字符串索引和路径拼接并重新执行，不涉及拟合或计分。

从锁定到最后一折约 {mins:.1f} 分钟（{old['start'][11:19]} 至 {end[11:19]}，北京时间），CPU 部分与神经训练重叠。内层收敛重试 {retries} 次。未按外测结果改模型、种子、训练轮次或比较。执行锁固定拟合代码、计划及统计族，后续统计、制图、验收脚本另列最终哈希。[输入和审计](plan8/审计/) · [模型与逐片输出](plan8/results_mix_c/common_window/) · [验收](plan8/验收.json) · [文件哈希](plan8/文件哈希.json)

在 experiments/steel_dataset_search 下顺序执行以下命令。

```powershell
python plan8.py preflight
python plan8.py first
python plan8.py classical --resume
python plan8.py heads --resume
python plan8.py neural --resume
python plan8.py stats
python plan8.py report
python plan8.py verify
```

本批只支持对已见开发面板的判断。测量参数可解释，分类决策对读数的依赖可检验。不能据此解释全部隐藏层、排除板形或设备信息、确定唯一物理机制，或声称已验证独立新实体泛化。既有正式路线和论文数字保持不变。
"""


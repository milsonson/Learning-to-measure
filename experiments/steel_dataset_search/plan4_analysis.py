"""All scores are reconstructed from saved predictions."""
from plan4_attribution import *
from plan4_guard import PARENT
SCOPE={'并集':('-',6216),'旧版':('new_only',5688),'新版':('old_only',5754)}
def csv(name):
    return pd.read_csv(OUT/(name+'.csv'))
def md(df):
    return '| '+' | '.join(df.columns)+' |\n|'+'---|'*len(df.columns)+'\n'+'\n'.join(
        '| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in df.values.tolist())+'\n'
def result(m):
    folds=[read(path(m,*f)) for f in FOLDS]
    df=pd.concat([frame(j) for j in folds],ignore_index=True)
    assert not df.duplicated(['seed','id']).any()
    for s,t in df.groupby('seed'):
        assert set(t.id)==set(PANEL)
    assert df.ok.sum()==read(RESULT/m/'summary.json')['n_correct']
    return df,folds

def stats(df,ref,m,params):
    assert df[['seed','id','target']].equals(ref[['seed','id','target']])
    t=df.assign(rescued=df.ok&~ref.ok,broken=~df.ok&ref.ok,delta=df.ok.astype(int)-ref.ok.astype(int),
                old=ref.prediction,model=m)
    rows=[]; levels=[]; matrices=[]; seedrows=[]
    for scope,(omit,n) in SCOPE.items():
        u=t[t.cohort!=omit]
        assert len(u)==n
        row=dict(model=m,scope=scope,condition='学习 lr 1e-3',n=n,correct=u.ok.sum(),pct=100*u.ok.mean(),
                 parameters=params,rescued=u.rescued.sum(),broken=u.broken.sum(),delta=u.delta.sum())
        for keys,prefix in [(['cell'],''),(['cell','device'],'device_'),(['cell','device','recording'],'rec_')]:
            g=u.groupby(keys)
            v=g[['ok','rescued','broken','delta']].sum()
            v['n']=g.size()
            v['pct']=100*v.ok/v.n
            v['delta_pp']=100*v.delta/v.n
            v['errors']=v.n-v.ok
            v['direction']=u[u.ok==False].groupby(keys).prediction.agg(lambda x:x.value_counts().idxmax())
            for c in C:
                v[c]=g.prediction.agg(lambda x:(x==c).sum())
            levels.append(v.reset_index().assign(model=m,scope=scope,level='+'.join(keys)))
            for k in [10,30,40]:
                row[prefix+'lt'+str(k)]=(v.pct<k).sum()
            if not prefix:
                assert len(v)==36 and v.ok.sum()==u.ok.sum() and v.n.sum()==n
                worst=v.nsmallest(3,'pct')
                row.update(min_cell=worst.index[0],min_pct=worst.pct.iloc[0],last3=worst.pct.mean(),macro36_pct=v.pct.mean(),
                    worst='、'.join(f'{i} ({r.ok}/{r.n})' for i,r in worst.iterrows()))
                for key in ('rescued','broken','delta','delta_pp'):
                    top=v.nlargest(3,key) if key in ('rescued','broken') else v.nsmallest(3,key)
                    row[key+'_cells']='、'.join(f'{i} ({z:+.2f})' for i,z in top[key].items())
            if prefix=='rec_':
                row['all_wrong']=(v.ok==0).sum()
        rows.append(row)
        matrices.append(u.groupby(['cell','target','old','prediction']).size().reset_index(name='n').assign(scope=scope,model=m))
        seedrows.append(u.groupby('seed').agg(n=('ok','size'),correct=('ok','sum'),delta=('delta','sum')).reset_index().assign(model=m,scope=scope))
    return rows,levels,matrices,seedrows

def ranking(models):
    ref,_=result(BASE)
    rows=[]; levels=[]; matrices=[]; seeds=[]; bands=[]
    for m in models:
        df,folds=result(m)
        for j in folds:
            for i in range(4):
                bands.append(dict(model=m,seed=j['seed'],fold=j['fold'],band=i+1,
                    swapped=j['band_order']!=[1,2,3,4],**{k:v[i] for k,v in j['frontend_learned'].items()}))
        r,l,c,s=stats(df,ref,m,folds[0]['effective_parameters'])
        rows.extend(r); levels.extend(l); matrices.extend(c); seeds.extend(s)
    save('频带窗口',pd.DataFrame(bands))
    tab=pd.DataFrame(rows)
    tab['original']=tab.model==BASE
    tab=tab.sort_values(['scope','correct','min_pct','last3','parameters','original'],
                        ascending=[True,False,False,False,True,False],kind='stable')
    tab['rank']=tab.groupby('scope').cumcount()+1
    save('三口径总榜',tab)
    levels=pd.concat(levels,ignore_index=True)
    save('分层',levels)
    save('全错源录音',levels[levels.recording.notna()&(levels.ok==0)])
    save('错向转移',pd.concat(matrices))
    seeds=pd.concat(seeds)
    save('逐种子',seeds)
    dep=csv('依赖总表').set_index('model')
    retrain=[]
    for m,d in dep.iterrows():
        r=tab[(tab.model==m)&(tab.scope=='并集')].iloc[0]
        v=levels[(levels.scope=='并集')&(levels.model==m)&(levels.level=='cell')].set_index('cell')
        retrain.append(dict(model=m,removed=d.removed,mask_loss=d.loss,shap=d['shap'],unrestricted=d['any'],
            same=d.same,retrain_loss=-r.delta,correct=r.correct,n=r.n,mask_focus=-d['110x70/0.8'],
            retrain_focus=v.loc['110x70/0.8','delta'],
            **{f'seed{q.seed}':-q.delta for q in seeds[(seeds.scope=='并集')&(seeds.model==m)].itertuples()}))
    rt=pd.DataFrame(retrain)
    save('重训消融',rt)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    fig.suptitle('并集 6,216 次判定 · 前端学习 lr 1e-3')
    for ax,subset,title in zip(axes,[rt.iloc[:6],rt.iloc[6:]],['整组与整带删除','单项删除']):
        ax.grid(color='#dce4e5',lw=.65)
        ax.set_axisbelow(True)
        for q in subset.itertuples():
            ax.scatter(q.mask_loss,q.retrain_loss,color='#087e86',s=42)
            ax.annotate(q.removed,(q.mask_loss,q.retrain_loss),xytext=(5,6),
                        textcoords='offset points',fontsize=9)
        ax.set(xlabel='固定模型遮挡损失（次）',ylabel='重训损失（次）',title=title,
               xlim=(0,subset.mask_loss.max()*1.36),ylim=(0,subset.retrain_loss.max()*1.15))
    plot('遮挡与重训')
    base=tab[tab.scope=='并集']
    best=base.iloc[0].model
    bestg=base[base.model.str.startswith('G')].iloc[0].model
    for m in dict.fromkeys([BASE,best,bestg]):
        u=levels[(levels.scope=='并集')&(levels.model==m)]
        mat=u[u.level=='cell'].set_index('cell').pct
        mat.index=pd.MultiIndex.from_tuples([tuple(k.split('/')) for k in mat.index])
        fig,ax=plt.subplots(figsize=(6,6))
        matrix(ax,mat.unstack().round(1),f'{m} · 并集 % · 学习 lr 1e-3')
        plot(m+'_逐格')
        r=u[(u.cell=='110x70/0.8')&u.recording.notna()].set_index('recording')
        ax=r[list(C)].plot.barh(stacked=True,figsize=(8,4),color=['#8992af','#14877c','#eab052','#bc5154'])
        ax.set(xlabel='判定次数',ylabel='',title=f'{m} · 110×70 / 0.8 · 学习 lr 1e-3')
        plot(m+'_逐段')
    contrasts=[]
    for scope in SCOPE:
        t=tab[tab.scope==scope].set_index('model').correct
        for label,x,y in [('G+E vs D+E','G4_E4',BASE),('G vs D','G4only','D4only'),
                           ('E with D',BASE,'D4only'),('E with G','G4_E4','G4only')]:
            v=levels[(levels.scope==scope)&(levels.level=='cell')].copy()
            v['mm']=v.cell.str.split('/').str[-1]
            ct=v.groupby(['model','mm']).ok.sum().unstack()
            contrasts.append(dict(scope=scope,contrast=label,delta=t[x]-t[y],pp=100*(t[x]-t[y])/SCOPE[scope][1],
                                  **(ct.loc[x]-ct.loc[y]).to_dict()))
        interaction=t.G4_E4-t.L8-t.G4only+t.D4only
        contrasts.append(dict(scope=scope,contrast='interaction',delta=interaction,pp=100*interaction/SCOPE[scope][1]))
    save('算法差值',pd.DataFrame(contrasts))
    return tab,levels,rt,[best,bestg]

def report(models):
    tab,levels,rt,selected=ranking(models)
    best,bestg=selected
    union=tab[tab.scope=='并集']
    new=union[union.model!=BASE].iloc[0]
    gate=read(OUT/'追加判据.json')
    channel=csv('通道分数')
    phys=csv('通道变化')
    devices=csv('双设备')
    def score(r):
        return f'{r.correct}/{r.n}（{r.pct:.2f}%）'
    def triple(m):
        return [score(tab[(tab.model==m)&(tab.scope==s)].iloc[0]) for s in SCOPE]
    lines=['# 钢板四分类第四批报告', '固定 mix_c，前端学习，峰值 lr 1e-3，分类头峰值 lr 3e-3，40 轮。三种子 × 九板形，每片每种子判一次。三范围共享录音，均为开发结果。论文主范围待定。']
    add=lines.append
    add('## 1　总正确数')
    add(f'原冠军 L8，本批新增首位 {new.model}（相差 {new.delta:+d} 次），合并首位 **{best}**。历史 38 组在三个范围均由 L8 领先，故合并比较保留该基准。')
    leaders=list(dict.fromkeys([BASE,new.model,best,*tab[tab['rank']==1].model]))
    add(md(pd.DataFrame([[m,*triple(m)] for m in leaders],columns=['模型',*SCOPE])))
    for scope in SCOPE:
        section=tab[tab.scope==scope]
        tied=section[section.correct==section.correct.max()]
        add(scope+'最高正确数由 '+ '、'.join(tied.model)+' 取得。'+
            (f'按最低格、最差三格均值及有效参数依次比较后，{section.iloc[0].model} 排首位。' if len(tied)>1 else ''))
    add('## 2　总分首位的薄弱格')
    v=tab[tab.model==best]
    add(md(v[['scope','worst','lt10','lt30','lt40','all_wrong']].set_axis(['范围','最低三格','低于10%','低于30%','低于40%','全错段'],axis=1)))
    for r in v.itertuples():
        low=levels[(levels.scope==r.scope)&(levels.model==best)&(levels.level=='cell')&(levels.pct<10)]
        for q in low.itertuples():
            rec=levels[(levels.scope==r.scope)&(levels.model==best)&(levels.cell==q.cell)].recording.dropna()
            add(f'{r.scope} {q.cell} 判对 {q.ok}/{q.n}，最大错向 {q.direction} mm，涉及 '+ '、'.join(rec)+'。')
        for lim in (30,40):
            eligible=tab[(tab.scope==r.scope)&(tab.min_pct>=lim)]
            desc='本批含 L8 无满足项' if eligible.empty else f'{eligible.iloc[0].model} 判对 {score(eligible.iloc[0])}，少 {r.correct-eligible.iloc[0].correct} 次'
            add(f'{r.scope}最低格至少 {lim}% 时，{desc}。')
    add('## 3　八项读数')
    add('并集 6,216 次判定，正损失表示判对次数减少。贡献为正确数 Shapley，组合项列所含读数贡献之和。重点格是 110×70 / 0.8，末两列用净增。')
    add(md(rt[['removed','mask_loss','shap','unrestricted','same','retrain_loss','mask_focus','retrain_focus']].round(2).set_axis(
        ['遮挡','遮挡损失','贡献','随机供体损失','同设备损失','重训损失','遮挡重点格','重训重点格'],axis=1)))
    add('## 4　逐频率衰减')
    comp=[BASE,'G4_E4','D4only','G4only']
    ct=channel.pivot(index='model',columns='case',values='correct')
    rows=[]
    for m in comp:
        u=devices[devices.model==m]
        rows.append([m,*[int(ct.loc[m,k]) for k in ['clean','roll20','noise25']],round(100*u.A_minus_B.mean(),2)])
    add(md(pd.DataFrame(rows,columns=['模型','干净 /6216','滚降20 dB /6216','噪底−25 dB /6216','双设备格 A−B 百分点'])))
    add(f"固定 L8 第四带在 17 kHz 滚降 20 dB 后，录音级绝对变化中位数 D 为 {gate['D4']:.6g}/s，G 为 {gate['G4']:.6g}/s。双设备差先在格内等权平均录音，再等权平均 {gate['devices']} 格。设备与场次、板件混杂。")
    add('## 复核与解释')
    add('### 第四带在全板和局部的作用')
    dep=csv('依赖总表').set_index('model')
    detail=csv('遮挡分层')
    focus=detail[(detail.level=='cell')&(detail.cell=='110x70/0.8')].set_index('model')
    check=rt.set_index('model')
    add('全板遮挡整带时，第二带净损失最大，第四带次之。供体替换和两项贡献之和也给出这一顺序。只看单项，E2 遮挡损失最大，D2 的平均边际贡献最大。两种度量回答的问题不同。')
    group=rt[rt.model.str.startswith('drop_band_')].sort_values('retrain_loss',ascending=False)
    add('重新训练后，各带删除损失从大到小为'+ '、'.join(f'{q.removed}（{q.retrain_loss} 次）' for q in group.itertuples())+
        '。第一带在当前分类器中的遮挡损失最小，删除重训损失却最大。保留通路可以重新学习中心和时间窗，固定分类器的依赖程度不能直接预测可替代性。')
    for m in ['drop_D4','drop_E4','drop_band_4','drop_D3']:
        q=focus.loc[m]
        d=check.loc[m]
        add(f"遮挡 {d.removed} 后，110×70 / 0.8 判到 1.0 的次数从 121 变为 {int(q['after1.0'])}，判到 1.5 从 78 变为 {int(q['after1.5'])}。同板形 1.0 的正确次数变化为 {-int(dep.loc[m,'110x70/1.0']):+d}。删除后重训，全板净增 {-d.retrain_loss:+d} 次，0.8 重点格净增 {d.retrain_focus:+d} 次。")
    add('全错段 1211_110x70_0.8_7 中，误判为 1.0 的 7 次以 D3 的负贡献中位数最突出，误判为 1.5 的 23 次以 D2 最突出。D4 在两组都将分差推向真类。该解释依赖训练折 BN 均值和固定错类。供体替换的中间 80% 范围反映抽样波动，不能当作跨设备泛化区间。')
    add('### 三种范围的权重')
    original=levels[(levels.model==BASE)&(levels.level=='cell')]
    old=original[original.scope=='旧版'].set_index('cell')
    both=original[original.scope=='并集'].set_index('cell')
    mid=(old.n*both.pct).sum()/old.n.sum()
    add(f'将 L8 的旧版各格正确率换成并集值，保留旧版权重，得到 {mid:.4f}%。格内变化贡献 {mid-100*old.ok.sum()/old.n.sum():+.3f} 个百分点，再换权重贡献 {100*both.ok.sum()/both.n.sum()-mid:+.3f} 个百分点。顺序会影响分摊。')
    audit=read(OUT/'复现核验.json')
    add(f"27 折 L8 逐片预测均与旧档一致。全遮挡仍判对 {audit['empty']}/6216，逐片贡献加和最大绝对误差 {audit['margin_error']:.3g}。完整录音级分析见[全错录音对照](diagnostics/plan4/全错录音对照.md)。")
    add('![遮挡](diagnostics/plan4/遮挡损失.png)\n\n![重训](diagnostics/plan4/遮挡与重训.png)')
    for m in dict.fromkeys([BASE,best,bestg]):
        add(f'### {m}\n\n![逐格](diagnostics/plan4/{m}_逐格.png)\n\n![逐段](diagnostics/plan4/{m}_逐段.png)')
    add('### 三范围算法差值')
    add(md(csv('算法差值').round(3).fillna('')))
    bands=csv('频带窗口')
    med=bands.groupby(['model','band'])[['centre_hz','width_oct','start_s','length_s']].median().reset_index()
    save('前端中位数',med)
    add('### 频带与时间窗')
    add('以下按原带号列 27 折中位数。起点和窗长以秒计，拟合只使用共同有效帧。')
    add(md(med[med.model.isin(comp)].round(5)))
    add('### 强噪声和滚降下的预测变化')
    add(md(channel[channel['case'].isin(['roll20','noise25'])][['model','case','clean','correct','loss','broken','rescued','flip_pct','shift']].round(3)))
    add('分数均以 6,216 为分母。shift 为真类相对当前最强错类的分差变化中位数。完整分层见[逐段通道对照](diagnostics/plan4/通道逐段.csv)和[双设备表](diagnostics/plan4/双设备.csv)。')
    method=[]
    for m,control in [('G4_E4',BASE),('G4only','D4only')]:
        delta=ct.loc[m,'clean']-ct.loc[control,'clean']
        method.append(f'{m} 相对 {control} 的干净判对次数变化为 {delta:+d}/6216（{100*delta/6216:+.3f} 个百分点）。')
    method.append(lines[[i for i,x in enumerate(lines) if x.startswith('固定 L8 第四带')][0]])
    method.append('固定前端的读数稳定性与端到端分类准确率分开评价。'+
                  ('G4_E4 在干净并集上超过 L8。' if ct.loc['G4_E4','clean']>ct.loc[BASE,'clean'] else 'G4_E4 在干净并集上未超过 L8。')+
                  ('开发排序首位使用逐频率衰减。' if best.startswith('G') else '开发排序首位沿用原有衰减算法。')+
                  '人工频响干预不能证明实际更换设备后的因果收益。论文评测范围仍待讨论。')
    method.append(f"G4only 比 D4only 在 −25 dB 噪底下额外净损失 {gate['extra_loss']} 次，阈值 32 次。前帧不足 3 帧的判定为 {gate['fallback']}/6216。"+('触发两组加权重训。' if gate['trigger'] else '未同时满足追加条件，跳过加权重训。'))
    if gate['trigger']:
        method.append(f"回退比例 {100*gate['fallback']/6216:.2f}%。加权分支在干预后重新估计信噪权重，固定频率权重的抵消推导不直接适用。")
        for weighted,plain in [('Gw4_E4','G4_E4'),('Gw4only','G4only')]:
            delta=ct.loc[weighted]-ct.loc[plain]
            method.append(f"{weighted} 相对 {plain} 的正确次数变化为干净输入 {delta.clean:+d}、滚降 {delta.roll20:+d}、强噪声 {delta.noise25:+d}（各 6,216 次判定）。")
    flips=channel[channel['case']=='roll20'].set_index('model').flip
    method.append(f'仅用斜率时，G 的滚降翻转数为 {flips.G4only} 次，D 为 {flips.D4only} 次。保留 E 时，换用 G 后滚降翻转数从 {flips.L8} 次升至 {flips.G4_E4} 次。读数的稳定性没有延伸到完整分类器。')
    test=read(OUT/'算子测试.json')
    method.append(f"两个等权频点的功率衰减率分别为 10 和 70/s。交换 10∶1 的增益后，D 从 {test['two_bins_D_G'][0][0]:.3f} 变为 {test['two_bins_D_G'][1][0]:.3f}/s，G 均为 −40/s。时变增益 exp(8t) 使 G 改变约 {test['torch.float64agc']:.2f}/s。")
    method.append('固定响应抵消只适用于正功率下的固定权重 G。硬截止和加性噪声会破坏前提，E 保留对相对能量的依赖。弱频点权重、原算法能量加权及采集差异各自的因果作用仍需专门对照。')
    method.append('实现顺序为功率转 float32、逐频点加 1e-10 取自然对数、逐带加权、按各自软窗拟合斜率，再与原 E 拼接。训练使用 mix_c、4n/p050、150 ms、学习前端峰值 lr 1e-3、40 轮、种子 42/7/123。详见[通道分数](diagnostics/plan4/通道分数.csv)与[读数变化](diagnostics/plan4/通道变化.csv)。')
    add('\n\n'.join(method))
    (D/'逐频率衰减_原理与验证.md').write_bytes((OUT/'训练前.md').read_bytes()+('\n## 训练后验证\n\n'+'\n\n'.join(method)).encode())
    add('### 文件与复现')
    add('[三口径总榜](diagnostics/plan4/三口径总榜.csv) · [分层与错向](diagnostics/plan4/分层.csv) · [供体抽样范围](diagnostics/plan4/依赖总表.csv) · [逐折中心与窗](diagnostics/plan4/频带窗口.csv) · [推导](逐频率衰减_原理与验证.md) · [封存清单](diagnostics/plan4/封存清单.json)')
    add('在项目根运行 `python -X utf8 experiments/steel_dataset_search/plan4.py --verify-frozen` 核验，换用 `--reproduce-frozen` 重训总分首位和最佳 G 类的种子 42、110×70 折。')
    (D/'第四批报告.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    return selected

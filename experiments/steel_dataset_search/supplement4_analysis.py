"""Read paired folds, verify provenance and compute contrasts in counts."""
from supplement4_fit import *
import pandas as pd
REPORT=D/'第四批追加报告.md'
SCOPES={'并集':('-',6216),'旧版':('new_only',5688),'新版':('old_only',5754)}
LABEL=dict(zip(MODELS,'ABCD'))
CONDITION=dict(zip(MODELS,['全部冻结 lr 0','仅频带学习 lr 1e-3','仅时间窗学习 lr 1e-3','全部学习 lr 1e-3']))
FOCUS=['110x70/0.8','110x70/1.0','150x100/1.0']
def save(name,t):
    t.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def paired(a):
    check_pair()
    data=[]
    for s,h in FOLDS:
        base=read(target('L8',s,h))
        f.indices(a,h)
        frame=pd.DataFrame([{**PANEL[q['id']],'seed':s} for q in base['predictions']])
        for m in MODELS:
            j=read(target(m,s,h))
            if m in TRAINABLE:
                assert j['complete'] and all(j[k]==v for k,v in identity(a,m,s,h).items())
                assert j['frontend_init']==base['frontend_init'] and j['frontend_trainable_parameters']==8
                assert all((v>0)==(k.startswith('head.') or k[9:] in TRAINABLE[m]) for k,v in j['changes'].items())
                assert j['n_train']==len(f.ids(h))
            assert [(v['id'],v['target']) for v in j['predictions']]==list(zip(frame.sample_id,frame.thickness))
            frame[LABEL[m]]=[int(q['target']==q['prediction']) for q in j['predictions']]
            assert frame[LABEL[m]].sum()==j['n_correct'] and j['n']==len(frame)
        data.append(frame)
    df=pd.concat(data,ignore_index=True)
    assert len(df)==6216 and not df.duplicated(['sample_id','seed']).any()
    assert df.D.sum()-df.A.sum()==386
    df['cell']=df['shape']+'/'+df.thickness
    for m in TRAINABLE:
        folds=[]
        for s,h in FOLDS:
            path=target(m,s,h)
            j=read(path)
            folds.append(dict(sha256=digest(path),**{k:j[k] for k in ['fold','seed','seconds','n','n_correct']}))
        summary=dict(model=m,condition=CONDITION[m],n=6216,n_correct=int(df[LABEL[m]].sum()),folds=folds)
        path=RESULT/m/'summary.json'
        if path.exists():
            assert read(path)==summary
        else:
            write(path,summary)
    return df

def contrasts(t):
    A,B,C1,D1=[int(t[k].sum()) for k in 'ABCD']
    assert (D1-C1)-(B-A)==(D1-B)-(C1-A)
    return {'D-A':D1-A,'B-A':B-A,'D-C':D1-C1,'C-A':C1-A,'D-B':D1-B,'D-B-C+A':D1-B-C1+A}
def scores(df):
    rows=[]; strata=[]; effects=[]; wrong=[]
    for scope,(omit,n) in SCOPES.items():
        t=df[df.cohort!=omit]
        assert len(t)==n
        for group,v in [('all',t),*t.groupby('shape'),*t.groupby('seed')]:
            d=contrasts(v)
            effects.append(dict(scope=scope,group=group,n=len(v),**d,**{k+'_pp':100*z/len(v) for k,z in d.items()}))
        for m,label in LABEL.items():
            a=t.assign(correct=t[label],rescued=(t[label]>t.D),broken=(t[label]<t.D))
            meta=dict(scope=scope,model=m,arm=label,condition=CONDITION[m])
            for group,num in [('cell',36),('shape',9),('seed',3)]:
                b=a.groupby(group).agg(n=('correct','size'),correct=('correct','sum'),L8=('D','sum'),rescued=('rescued','sum'),broken=('broken','sum'))
                assert len(b)==num and b.n.sum()==n and b.correct.sum()==a.correct.sum()
                b['delta']=b.correct-b.L8
                b['pct']=100*b.correct/b.n
                b['delta_pp']=100*b.delta/b.n
                b['new_lt30']=(b.pct<30)&(100*b.L8/b.n>=30)
                assert (b.delta==b.rescued-b.broken).all()
                if group=='cell':
                    worst=b.nsmallest(3,'pct')
                strata.append(b.rename_axis('name').reset_index().assign(**meta,level=group))
            rec=a.groupby(['cell','device','recording']).correct.agg(['sum','size'])
            failed=rec[rec['sum']==0]
            for (cell,dev,r),q in failed.iterrows():
                wrong.append(dict(**meta,cell=cell,device=dev,recording=r,n=q['size']))
            rows.append(dict(**meta,n=n,correct=a.correct.sum(),pct=100*a.correct.mean(),rescued=a.rescued.sum(),
                broken=a.broken.sum(),delta=a.correct.sum()-a.D.sum(),delta_pp=100*(a.correct.mean()-a.D.mean()),
                min_pct=worst.pct.min(),bottom3_pct=worst.pct.mean(),parameters={'A':0,'B':8,'C':8,'D':16}[label],
                all_wrong=len(failed),worst='、'.join(f'{k} {int(q.correct)}/{int(q.n)}' for k,q in worst.iterrows())))
    tab=pd.DataFrame(rows).sort_values(['correct','min_pct','bottom3_pct','parameters'],ascending=[False,False,False,True])
    tab['rank']=tab.groupby('scope').cumcount()+1
    tab=pd.concat([tab[tab.scope==s] for s in SCOPES])
    levels=pd.concat(strata,ignore_index=True)
    effects=pd.DataFrame(effects)
    save('四组比较',tab)
    save('分层净变化',levels)
    save('全错录音',pd.DataFrame(wrong))
    save('条件收益',effects)
    return tab,levels,effects

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,r))+' |' for r in rows])
def report(a):
    data=paired(a)
    tab,levels,effects=scores(data)
    main=tab[tab.scope=='并集'].set_index('arm')
    cells=levels[(levels.level=='cell')&(levels.scope=='并集')]
    e=effects[(effects.scope=='并集')&(effects.group=='all')].iloc[0]
    simpler=next(k for k in main.index if k in 'BC')
    r=main.loc[simpler]
    losses=cells[cells.arm==simpler].nsmallest(3,'delta')
    damage='、'.join(f'{q["name"]}（{q.delta:+d}）' for _,q in losses.iterrows())
    lines=['# 钢板四分类第四批追加报告','## 1　频带与时间窗']
    add=lines.append
    add(f"并集第一为 **{main.iloc[0].model}**。同池 L8 全前端学习（峰值 lr 1e-3）相对 F8 全冻结（lr 0）多判对 {e['D-A']} 次，提升 {e['D-A_pp']:.2f} 个百分点。较高的八参数方案 {r.model}（{r.condition}）相对 L8 净变化 {r.delta:+d} 次，救回 {r.rescued} 次，新增错误 {r.broken} 次。损失最大的格为 {damage}。")
    add(table(['方案','前端条件','并集正确数','准确率','相对 L8'],[[q.model,q.condition,f'{q.correct}/{q.n}',f'{q.pct:.2f}%',f'{q.delta:+d}'] for q in main.itertuples()]))
    add(f"固定时间窗与学习时间窗时，学习频带分别带来 {e['B-A']:+d}、{e['D-C']:+d} 次变化。固定频带与学习频带时，学习时间窗分别带来 {e['C-A']:+d}、{e['D-B']:+d} 次变化。交互差为 {e['D-B-C+A']:+d} 次。")
    if e['B-A']>e['C-A'] and e['D-C']>e['D-B']:
        add(f"两种条件下频带学习的增益都更大。仅学频带保留了联合学习相对全冻结增量的 {100*e['B-A']/e['D-A']:.1f}%。从联合学习简化到仅学频带，前端可学标量从 16 个降为 8 个，正确数变化 {main.loc['B','delta']:+d} 次。")
    if e['C-A']*e['D-B']<0 or e['B-A']*e['D-C']<0:
        add('其中一个因素的收益在另一因素改变训练状态后反向，需按条件解读。')
    add('## 2　独立封存验证')
    add('**独立验证待数据，尚未评分**。已锁定原 mix_c/L8 的 27 折。技术回放逐片一致，5,402/6,216（前端学习，峰值 lr 1e-3），仅用于验证推理链路。')
    add('[四组比较](supplement4/四组比较.csv) · [条件收益](supplement4/条件收益.csv) · [分层净变化](supplement4/分层净变化.csv) · [全错录音](supplement4/全错录音.csv) · [验证协议](supplement4/验证协议.json) · [技术回放](supplement4/开发回放.json)')
    add('---\n\n## 配对结果')
    add('A 为 F8，B 仅学习频带，C 仅学习时间窗，D 为 L8。A 前端冻结 lr 0，B、C、D 的可学前端峰值 lr 均为 1e-3，分类头均为 3e-3。共同有效窗 150 ms，软窗初始长度 0.2 s。各范围来自同一组预测，三种子判定相关。按总正确数、最低格、最低三格均值、较少可学参数依次排序。论文主评测范围待定。')
    add(table(['范围','方案','正确数','准确率','救回','新错','整段全错数','最低三格'],[[q.scope,q.arm,f'{q.correct}/{q.n}',f'{q.pct:.2f}%',q.rescued,q.broken,q.all_wrong,q.worst] for q in tab.itertuples()]))
    keys=list(contrasts(data))
    add('### 收益（次数 / 百分点）')
    add(table(['范围',*keys],[[q.scope,*[f"{q[k]:+d} / {q[k+'_pp']:+.2f}" for k in keys]] for _,q in effects[effects.group=='all'].iterrows()]))
    for s in SCOPES:
        t=effects[(effects.scope==s)&effects.group.isin(SHAPES)]
        u=effects[(effects.scope==s)&(effects.group=='all')].iloc[0]
        exception=t[t['B-A']<t['C-A']]
        add(f'**{s}**　仅学频带低于仅学时间窗的板形及正确数差为 '+
            ('、'.join(f"{q.group}（{q['B-A']-q['C-A']:+d}）" for _,q in exception.iterrows()) or '无')+'。')
        if u['C-A']*u['D-B']<0:
            add(f"在{s}上，时间窗学习的收益随频带训练条件反转。频带冻结时变化 {u['C-A']:+d} 次，频带可学时变化 {u['D-B']:+d} 次。")
    windows=effects[(effects.scope=='并集')&effects.group.isin(SHAPES)].set_index('group')['C-A']
    add(f'并集上仅学时间窗与全冻结的正确总数相同，各板形的变化相互抵消。{windows.idxmin()} 少判对 {-windows.min()} 次，{windows.idxmax()} 多判对 {windows.max()} 次。')
    add('交互差等于两种时间窗条件下学习频带收益的差，也等于两种频带条件下学习时间窗收益的差。该对照同时改变中心和宽度，不能分离中心频率的单独效应。小差值也无法证明方法等效。')
    add('### 重点格与新增低分格')
    focus=levels[(levels.level=='cell')&(levels.name.isin(FOCUS)|levels.new_lt30)]
    add(table(['范围','格','方案','正确数','相对 L8','新增低于 30%'],[[q.scope,q.name,q.arm,f'{q.correct}/{q.n}',f'{q.delta:+d}','是' if q.new_lt30 else ''] for q in focus.itertuples()]))
    add('### 资格与技术范围')
    add('按[录音清单](../recordings_inventory.md)、[第三批协议](../../钢板四分类_面板搜索第三批_执行计划.md)和现有封存登记核查。124 段中有 113 段属于开发面板，另 9 段已替换、1 段用于对照、1 段为未采用候选。另列的 6 段非正式测试录音缺少规范场次和板形信息，预实验切片与演示音频也不符合条件。没有具备实物板号、会话、闪光事件及从未参与开发的整批用途证明的登记。未启封、未重新切分旧片、未安排复测。')
    add('### 执行与复核')
    add('完成 54/54 折新增训练。A、D 引用旧档，未重复训练。以下命令在项目根执行。实际首折用两个并行进程，其余折用三个进程，示例按分区依次调用相同命令。统一入口默认续跑，不触发独立评分。')
    add('~~~powershell\npython -X utf8 experiments/steel_dataset_search/plan4.py --verify-frozen\npython -X utf8 experiments/steel_dataset_search/supplement4_fit.py lock\n0..1 | ForEach-Object { python -X utf8 experiments/steel_dataset_search/supplement4_fit.py $_ 2 pilot }\n0..2 | ForEach-Object { python -X utf8 experiments/steel_dataset_search/supplement4_fit.py $_ 3 }\npython -X utf8 experiments/steel_dataset_search/supplement4.py --replay\npython -X utf8 experiments/steel_dataset_search/supplement4.py --resume\npython -X utf8 experiments/steel_dataset_search/supplement4.py --verify\n~~~')
    add('独立入口默认关闭。仅对资格证明完整的登记批次，依次使用 `--check-manifest 清单.csv`、`--lock-independent 清单.csv`、`--score-independent 清单.csv`。本次未对真实独立数据调用这三步。[空白清单](supplement4/独立清单模板.csv)中的路径均相对 paths.steel_dir()，用途填 independent，转码副本去重后 transcode_of 留空。扩展片同时填 onset_frame 与 norm_peak。provenance 指向预先登记的 JSON，须包含 batch、registered_at、reviewer、source_record、完整 sample_ids 及值为 true 的 independent_session、no_prior_use、no_event_overlap、originals_only。历史登记没有统一的跨设备事件编号，独立性还需依靠来源记录审核；仅凭哈希无法证明。')
    REPORT.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    print(main[['model','correct','delta','worst']].to_string(),flush=True)


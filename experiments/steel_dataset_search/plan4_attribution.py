from plan4_fit import *
import pandas as pd
from math import comb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
ABL=MODELS[1:15]
BITS=np.arange(256)[:,None]>>np.arange(8)&1
W=np.array([[(1 if row[i] else -1)/8/comb(7,int(row.sum()-row[i])) for i in range(8)] for row in BITS])
def save(name,df):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def frame(j):
    df=pd.DataFrame(j['predictions'])
    df['seed']=j['seed']
    for k in ('shape','recording','device','cohort'):
        df[k]=[PANEL[i][k] for i in df.id]
    df['cell']=df['shape']+'/'+df.target
    df['ok']=df.target==df.prediction
    assert df.ok.sum()==j['n_correct']
    return df
def matrix(ax,x,title):
    v=max(abs(x.to_numpy()).max(),1)
    ax.imshow(x,cmap='RdBu_r',vmin=-v,vmax=v,aspect='auto')
    ax.set_xticks(range(len(x.columns)),x.columns)
    ax.set_yticks(range(len(x)),x.index)
    for (i,j),z in np.ndenumerate(x.to_numpy()):
        ax.text(j,i,f'{z:g}',ha='center',va='center',color='white' if abs(z)>.56*v else '#182631')
    ax.set_title(title)
def plot(name):
    plt.tight_layout()
    plt.savefig(OUT/(name+'.png'),dpi=175,bbox_inches='tight')
    plt.close()
def donors(tr,df):
    pool={}
    for i in tr:
        r=PANEL[list_ids[i]]
        pool.setdefault(r['recording'],[]).append(i)
    recs=df.drop_duplicates('recording')
    for seed in range(4100,4130):
        for mode in ('any','same'):
            rng=np.random.default_rng(seed)
            samples={}
            for r in recs.itertuples():
                choices=[k for k,v in pool.items() if mode=='any' or PANEL[list_ids[v[0]]]['device']==r.device]
                if choices:
                    samples[r.recording]=int(rng.choice(pool[rng.choice(choices)]))
            yield seed,mode,samples
list_ids=list(PANEL)
@torch.no_grad()
def fold(a,j,net,tr,te):
    df=frame(j)
    z=torch.tensor(df.standardised.tolist(),device='cuda')
    head=net.head.mlp
    combos=head(z[:,None]*torch.tensor(BITS,dtype=z.dtype,device='cuda')).cpu().numpy()
    logits=np.array(df.logits.tolist())
    np.testing.assert_allclose(combos[:,255],logits,atol=1e-5,rtol=1e-5)
    pred=combos.argmax(2)
    assert (np.array(C)[pred[:,255]]==df.prediction).all()
    y=np.array([C.index(t) for t in df.target])
    ii=np.arange(len(y))
    logits[ii,y]=-np.inf
    alt=logits.argmax(1)
    margin=combos[ii,:,y].astype(float)-combos[ii,:,alt]
    phi=margin@W
    error=abs(phi.sum(1)-margin[:,255]+margin[:,0]).max()
    assert error<=1e-6
    df['alt']=np.array(C)[alt]
    df['margin']=margin[:,255]
    df['bias']=margin[:,0]
    df[SLOTS]=phi
    for k in ABL:
        b=run.PANEL4[k]
        df[k]=np.array(C)[pred[:,b]]
        df[k+'_delta']=margin[:,b]-margin[:,255]
    bank=torch.cat([net.head.norm(net.frontend(a.data['x'][idx].float(),a.data['fit_mask'][idx].float()))
                    for idx in np.array_split(tr,16)])
    lookup={v:i for i,v in enumerate(tr)}
    masks=torch.tensor([mask(m) for m in ABL],device='cuda')
    records=[]
    draws=[]
    for seed,mode,samples in donors(tr,df):
        records.extend(dict(seed=j['seed'],fold=j['fold'],draw=seed,mode=mode,recording=r,
                            donor=list_ids[v],source=PANEL[list_ids[v]]['recording']) for r,v in samples.items())
        draws.append([lookup[samples[r]] if r in samples else -1 for r in df.recording])
    draws=np.array(draws)
    valid=draws[1::2]>=0
    repl=[]
    for idx in np.array_split(draws,6):
        inputs=z[:,None]*masks+bank[idx][:,:,None]*(1-masks)
        repl.append(head(inputs).argmax(-1).cpu().numpy())
    repl=np.concatenate(repl)
    repl[~valid.repeat(2,axis=0)]=-1
    return df.drop(columns=['readings','standardised','probability','logits']),pred,repl,records,error

def analyse(a):
    rows=[]; preds=[]; draws=[]; donors_all=[]; errors=[]; audits=[]
    for s,h in FOLDS:
        j,net=fit(a,BASE,s,h,True)
        df,pred,repl,records,err=fold(a,j,net,*indices(a,h))
        rows.append(df); preds.append(pred); draws.append(repl); donors_all.extend(records); errors.append(err)
        audits.append(dict(seed=s,fold=h,**j['audit']))
    assert sum(q['stored'] for q in audits)==2388
    df=pd.concat(rows,ignore_index=True)
    assert len(df)==6216 and not df.duplicated(['seed','id']).any()
    assert [df.ok[df.cohort!=k].sum() for k in ['new_only','old_only','-']]==[5093,5098,5402]
    save('判别贡献_逐片',df)
    save('替换供体',pd.DataFrame(donors_all))
    save('录音贡献',df.groupby(['cell','device','recording'])[SLOTS+['margin','bias']].quantile([.25,.5,.75]).reset_index())
    y=np.array([C.index(t) for t in df.target])
    scores=np.concatenate(preds)==y[:,None]
    groups={'all':df.index,**df.groupby('target').groups,**df.groupby('cell').groups}
    values=pd.DataFrame({k:scores[idx].sum(0) for k,idx in groups.items()})
    shap=pd.DataFrame(values.T.to_numpy()@W,index=values.columns,columns=SLOTS)
    assert abs(shap.sum(1)-values.iloc[-1]+values.iloc[0]).max()<=1e-6
    save('组合评分',values.rename_axis('bits').reset_index())
    save('正确数贡献',shap.rename_axis('group').reset_index())
    write(OUT/'复现核验.json',dict(folds=audits,margin_error=max(errors),empty=int(values['all'][0])))
    repl=np.concatenate(draws,axis=1)
    summary=[]; detail=[]; sampled=[]
    for n,k in enumerate(ABL):
        loss=df.ok.astype(int)-(df[k]==df.target).astype(int)
        slots=np.flatnonzero(1-np.array(mask(k)))
        row=dict(model=k,removed='+'.join(SLOTS[i] for i in slots),loss=int(loss.sum()),
                 shap=shap.loc['all'].iloc[slots].sum(),rescued=(loss<0).sum(),broken=(loss>0).sum())
        for key,idx in groups.items():
            row[key]=loss.loc[idx].sum()
        for mode,arr in zip(['any','same'],[repl[::2,:,n],repl[1::2,:,n]]):
            valid=arr>=0
            losses=((valid & df.ok.to_numpy()).sum(1)-(arr==y).sum(1))
            row[mode]=losses.mean()
            row[mode+'_p10'],row[mode+'_p90']=np.quantile(losses,[.1,.9])
            row['coverage']=valid.mean()
            for r,q in enumerate(arr):
                cm=np.zeros((4,4),int)
                broken=(q>=0)&df.ok.to_numpy()&(q!=y)
                np.add.at(cm,(y[broken],q[broken]),1)
                sampled.append(dict(model=k,mode=mode,draw=r+4100,loss=losses[r],
                                    **{C[i]+'>'+C[l]:cm[i,l] for i,l in np.ndindex(4,4)}))
        summary.append(row)
        tmp=df.assign(loss=loss,rescued=loss<0,broken=loss>0,flip=df[k]!=df.prediction,
                      shift=df[k+'_delta'],abs_shift=df[k+'_delta'].abs())
        for c in C:
            tmp['before'+c]=df.prediction==c
            tmp['after'+c]=df[k]==c
        for keys in [['cell'],['device'],['cell','device'],['cell','device','recording'],['cell','recording','prediction']]:
            stats=tmp.groupby(keys)
            t=stats[['loss','rescued','broken','flip','ok',*['before'+c for c in C],*['after'+c for c in C]]].sum()
            t['n']=stats.size()
            t['delta']=stats['shift'].median()
            t['abs_delta']=stats['abs_shift'].median()
            detail.append(t.reset_index().assign(model=k,level='+'.join(keys)))
    tab=pd.DataFrame(summary)
    for i in range(4):
        tab.loc[i+2,'interaction']=tab.loss[i+2]-tab.loss[i+6]-tab.loss[i+10]
    save('依赖总表',tab)
    detail=pd.concat(detail,ignore_index=True)
    save('遮挡分层',detail)
    save('未翻转大变化',detail[(detail.level=='cell+device+recording')&(detail.flip==0)&(detail.abs_delta>=1)])
    save('替换错向',pd.DataFrame(sampled))
    fig,ax=plt.subplots(figsize=(6,5))
    matrix(ax,tab.set_index('removed').loc[SLOTS,list(C)],'遮挡净损失（次） · L8 学习 lr 1e-3')
    plot('遮挡损失')
    sub=df[df.cell=='110x70/0.8']
    target=sub[sub.recording=='1211_110x70_0.8_7']
    assert len(target)==30 and target.prediction.value_counts().to_dict()=={'1.0':7,'1.5':23}
    report='# 110×70 / 0.8 mm 录音对照\n\nL8 学习 lr 1e-3。重点段 30 次全错，7 次判到 1.0，23 次判到 1.5。正贡献推向真类，负贡献推向原最强错类。按片和种子取中位数，各列中位数不要求相加。\n\n'
    for keys in [['recording'],['recording','prediction']]:
        g=sub.groupby(keys)
        t=g[['margin','bias',*SLOTS]].median()
        t.insert(0,'n',g.size())
        report+='\n~~~\n'+t.round(3).to_string()+'\n~~~\n'
    (OUT/'全错录音对照.md').write_text(report,encoding='utf8')
    print('verified 256 combinations, attribution and replacements',max(errors),flush=True)

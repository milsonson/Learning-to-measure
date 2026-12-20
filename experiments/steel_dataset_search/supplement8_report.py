from supplement8 import *
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
stat=O/'统计'
def table(name,x):
    stat.mkdir(exist_ok=True)
    x.to_csv(stat/(name+'.csv'),encoding='utf-8-sig',index=False)
def trees(write):
    rows=[];totals=[];raw={};predcount=0
    for m,k in product(FR,ALG):
        key=m+'__'+k;folds=[];nc=n=0
        for mm,s,h in JOBS:
            if mm!=m:continue
            p=dest(m,s,h,k);j=read(p);check(j,m,s,h,k)
            folds.append(dict(seed=s,shape=h,path=rel(p),sha=digest(p),n=j['n'],n_correct=j['n_correct'],seconds=j['seconds'],train=j['train_accuracy']))
            n+=j['n'];nc+=j['n_correct']
            df=pd.DataFrame(j['predictions'])
            df['right']=df.target==df.prediction
            df['rec']=df.id.map(b.rec)
            for c,g in df.groupby('target'):
                rows.append(dict(model=key,seed=s or 0,shape=h,target=c,n=len(g),correct=g.right.sum(),recall=g.right.mean()*100,recording=g.groupby('rec').right.mean().mean()*100))
        predcount+=n
        sub=pd.DataFrame(rows[-len(folds)*4:])
        cell=sub.groupby(['shape','target']).recall.mean()
        summ=dict(model=key,n_correct=nc,n=n,folds=folds,score=cell.mean(),recording=sub.recording.mean(),worst='/'.join(cell.idxmin()),minimum=cell.min(),minutes=sum(r['seconds'] for r in folds)/60)
        folder=p.parents[2]/'summary.json'
        if write:save(folder,summ)
        else:assert read(folder)==summ
        totals.append({a:v for a,v in summ.items() if a!='folds'})
    assert predcount==33152 and len(rows)==576
    new=pd.DataFrame(rows)
    old=pd.read_csv(b.O/'统计/逐格.csv',dtype={'target':str});old['recall']=100*old.correct/old.n
    allrows=pd.concat([old,new])
    cells=allrows.groupby(['model','shape','target']).recall.mean().unstack()
    unit=cells.mean(axis=1).unstack().loc[:,G]
    pairs=[]
    idx=np.random.default_rng(42).integers(9,size=(20000,9))
    for k in ALG:
        x='L8__'+k
        for a,c in [(x,z+'__'+k) for z in ['F8','P8','band_stats']]+[(x,'L8__svm'),('L8',x)]:
            d=(unit.loc[a]-unit.loc[c]).to_numpy();v=(9*d.mean()-d)/8
            low,high=np.quantile(d[idx].mean(1),[.025,.975])
            diff=cells.loc[a].mean()-cells.loc[c].mean()
            pairs.append(dict(left=a,right=c,delta=d.mean(),lo=low,hi=high,wins=sum(d>0),ties=sum(d==0),losses=sum(d<0),omit_min=v.min(),omit_max=v.max(),**{f'class_{t}':diff[t] for t in C},**dict(zip(G,d))))
    pairs=pd.DataFrame(pairs)
    if write:
        for name,x in [('主分',pd.DataFrame(totals)),('逐格',new),('配对',pairs),('逐板形',unit.reset_index()),('逐类',cells.groupby(level=0).mean().reset_index())]:table(name,x)
    return unit,pairs
def svm():
    out=[]
    for s,h in ORDER:
        ls=[]
        for m in ['L8','band_stats']:
            j=read(b.location(m+'__svm',s,h));b.check_pred(j,h)
            assert j['train_hash']==b.f.hash_ids(train_ids([h])) and j['seed']==s
            ls.append(np.array([r['prediction'] for r in j['predictions']]))
        a,c=ls;y=np.array([b.label(i) for i in ids(h)])
        for t in C:
            z=y==t
            out.append(dict(seed=s,shape=h,target=t,n=z.sum(),same=sum(z&(a==c)),both=sum(z&(a==y)&(c==y)),neither=sum(z&(a!=y)&(c!=y)),only_L8=sum(z&(a==y)&(c!=y)),only_stats=sum(z&(a!=y)&(c==y)),**{m+u:sum(z&(r==u)) for m,r in [('L8_',a),('stats_',c)] for u in C}))
    df=pd.DataFrame(out)
    assert df.n.sum()==6216
    rates=df.iloc[:,4:].div(df.n,axis=0)*100
    np.testing.assert_allclose(rates.only_L8.mean()-rates.only_stats.mean(),86.91227998917061-86.9246102864697,atol=1e-9)
    return df,rates.mean(),rates.groupby(df.target).mean()
def phys():
    frames=[]
    for m,s,h in JOBS:
        if not s:continue
        f=pd.read_csv(O/'衰减'/m/str(s)/(h+'.csv.gz'),dtype={'target':str})
        assert f.id.tolist()==np.repeat(ids(h),4).tolist() and f.band.tolist()==list(range(1,5))*len(ids(h))
        assert f.target.tolist()==[b.label(i) for i in f.id] and f.source.tolist()==[b.rec(i) for i in f.id]
        assert f.model.eq(m).all() and f.seed.eq(s).all() and f['shape'].eq(h).all()
        frames.append(f)
    f=pd.concat(frames,ignore_index=True)
    assert len(f)==49728
    np.testing.assert_allclose(f.Vy,f.Vr+f.D**2*f.Vt,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(f.S**2,f.Vy+1e-8,atol=1e-10)
    np.testing.assert_allclose(f.E,f.mu-f.ref,atol=1e-10)
    good=(f.Vt>1e-12)&(f.Vy>1e-12)
    f['R2']=(1-f.Vr/f.Vy).where(good)
    f['absD']=f.D.abs();f['err']=(np.sqrt(f.Vy/f.Vt)-f.absD).abs().where(good)
    f['negative']=100*(f.D<0);f['sigma_t_ms']=1000*np.sqrt(f.Vt)
    f['high']=((f.R2>=.8)*100).where(good)
    return f
cols=['R2','negative','err','absD','sigma_t_ms','high','center']
def aggregate(f,extra=[]):
    a=f.groupby(['model','shape','seed','target','source','id']+extra)[cols].mean()
    for key in ['id','source','seed']:
        a=a.groupby([c for c in a.index.names if c!=key]).mean()
    return a
def corr(f):
    groups=['model','shape','seed','band']
    g=f.groupby(groups+['target','source'])[['S','absD','mu','E','ref']].mean().reset_index()
    ans=[]
    for keys in (groups,groups+['target']):
        for name,x in g.groupby(keys):
            def rho(a,c):
                return x[a].rank().corr(x[c].rank()) if min(x[a].nunique(),x[c].nunique())>1 else np.nan
            ans.append(dict(**dict(zip(keys,name)),n=len(x),S_D=rho('S','absD'),M_E=rho('mu','E'),ref_sd=x.ref.std()))
    return pd.DataFrame(ans)
def plot(f,unit):
    folder=O/'图';folder.mkdir(exist_ok=True)
    a=np.array([[unit.loc[m+k].mean() for k in ['','__svm','__rf','__hgb']] for m in FR])
    fig,ax=plt.subplots(figsize=(8,4));ax.imshow(a,cmap='GnBu',vmin=60,vmax=95,aspect='auto')
    ax.set(xticks=range(4),xticklabels=['原 MLP','RBF-SVM','随机森林','梯度提升树'],yticks=range(4),yticklabels=['L8 学习','F8 冻结','P8 冻结','统计学习'],title='未见板形宏召回率 (%)  ·  同行比较读头，同列比较测量布局')
    for (i,j),v in np.ndenumerate(a):ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>80 else 'black',fontsize=14)
    ax.set_xlabel('来源学习峰值 lr 1e-3，冻结 lr 0  ·  换头时均冻结 lr 0')
    fig.tight_layout();fig.savefig(folder/'换头.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(m,g) in zip(axs,f.groupby('model')):
        ax.scatter(g.absD,np.sqrt(g.Vy/g.Vt),s=2,alpha=.1,color='#086e82')
        t=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([0,t],[0,t],'--',color='#b34021')
        ax.set(xlim=(0,t),ylim=(0,t),title=m+' 同带同窗',xlabel='斜率绝对值 (1/s)',ylabel='由标准差反推的幅值 (1/s)')
    fig.tight_layout();fig.savefig(folder/'幅值.png',dpi=155);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8));samples=[]
    g=f[(f.model=='band_stats')&(f.seed==42)&(f.band==2)]
    avg=g.groupby('source').R2.mean()
    for ax,p in zip(axs,[.1,.5,.9]):
        src=(avg-avg.quantile(p)).abs().idxmin()
        u=g[g.source==src].sort_values('id')
        r=u.loc[(u.R2-avg[src]).abs().idxmin()];h=r['shape']
        y=pd.read_csv(O/'衰减/band_stats/42'/(h+'-curve.csv.gz'),index_col='id').loc[r.id].to_numpy()
        q=read(data('band_stats',42,h)[1])['physical'];start=q['start_s'][1]
        t=np.arange(52)*128/44100;w=expit((t-start)/.005)*expit((start+q['length_s'][1]-t)/.005)
        line=r.mu+r.D*(t-np.average(t,weights=w))
        ax.plot(t*1000,y,label='原曲线');ax.plot(t*1000,line,label='拟合');ax.plot(t*1000,y-line,label='残差')
        ax.fill_between(t*1000,0,w,alpha=.3,color='gray',label='窗权重')
        ax.set(title=f'P{p*100:.0f}   {h}   R²={r.R2:.2f}',xlabel='时间 (ms)')
        samples.append(dict(p=p,id=r.id,source=src,shape=h,R2=r.R2))
    axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(folder/'实测.png',dpi=160);plt.close(fig);table('样例',pd.DataFrame(samples))
def report():
    unit,pairs=trees(True)
    rows=[]
    for k in ALG:
        for s,h in ORDER:
            j=read(dest('L8',s,h,k))
            y=[p['prediction'] for p in j['predictions'] if p['target']=='1.0']
            rows.append(dict(model=k,seed=s,shape=h,n=len(y),**{c:100*y.count(c)/len(y) for c in C}))
    table('1mm错向',pd.DataFrame(rows).sort_values(['model','seed','shape'],key=lambda v:v.map({'rf':0,'hgb':1}) if v.name=='model' else v.astype(str)))
    print(unit.mean(axis=1).to_string(),flush=True)
    print(pairs.iloc[:,:10].round(3).to_string(index=False),flush=True)
    sv,r,by=svm()
    table('SVM转移',sv);table('SVM错向',by.reset_index())
    print(r.iloc[:5],by.loc[['0.8','1.0'],['L8_0.8','stats_0.8','L8_1.0','stats_1.0']],flush=True)
    f=phys()
    a=aggregate(f);u=a.groupby(level=0).mean()
    band=aggregate(f,['band']).groupby(level=['model','band']).mean()
    table('同窗汇总',u.reset_index());table('按带',band.reset_index())
    table('衰减逐格',a.reset_index());table('分厚度',a.groupby(level=['model','target']).mean().reset_index())
    table('分板形',a.groupby(level=['model','shape']).mean().reset_index())
    table('分位数',f.groupby('model')[['R2','err','ref','sigma_t_ms','center']].quantile([.1,.25,.5,.75,.9]).reset_index())
    co=corr(f);table('相关',co)
    c=co[co.target.isna()].groupby('model')[['S_D','M_E','ref_sd']].median()
    print(u.round(4),band.round(3),c,co.groupby(['model',co.target.isna()])[['S_D','M_E']].count(),flush=True)
    print('missing',f.R2.isna().sum(),flush=True)
    plot(f,unit)
def verify():
    assert read(LOCK)['inputs']==integrity()
    unit,pairs=trees(False)
    wrong=pd.read_csv(stat/'1mm错向.csv')
    assert len(wrong)==54
    for _,row in wrong.iterrows():
        j=read(dest('L8',row['seed'],row['shape'],row['model']))
        y=[r['prediction'] for r in j['predictions'] if r['target']=='1.0']
        assert len(y)==row['n']
        for c in C:assert abs(row[c]-100*y.count(c)/len(y))<1e-9
    saved=pd.read_csv(stat/'配对.csv')
    pd.testing.assert_frame_equal(saved,pairs,check_dtype=False)
    sv,r,by=svm()
    pd.testing.assert_frame_equal(sv,pd.read_csv(stat/'SVM转移.csv',dtype={'target':str}))
    f=phys()
    # Independent regrouping from raw prediction counts.
    z=pd.read_csv(stat/'逐格.csv',dtype={'target':str})
    for m,k in product(FR,ALG):
        key=m+'__'+k
        for h in G:
            part=z[(z.model==key)&(z['shape']==h)]
            assert len(part)==(12 if m in ('L8','band_stats') else 4)
            for row in part.itertuples():
                pred=read(dest(m,row.seed,h,k))['predictions']
                ys=[p['prediction'] for p in pred if p['target']==row.target]
                assert row.n==len(ys) and row.correct==ys.count(row.target)
            np.testing.assert_allclose(unit.loc[key,h],100*(part.correct/part.n).mean())
    for p in pairs.itertuples():
        d=(unit.loc[p.left]-unit.loc[p.right]).values
        np.testing.assert_allclose(np.quantile(np.random.default_rng(42).choice(d,(20000,9)).mean(1),[.025,.975]),[p.lo,p.hi])
    u=aggregate(f).groupby(level=0).mean()
    np.testing.assert_allclose(pd.read_csv(stat/'同窗汇总.csv',index_col=0).values,u.values)
    files=[x for x in O.rglob('*') if x.is_file() and x.name not in ['验收.json','文件哈希.json']]
    files.extend([D/'supplement8.py',D/'supplement8_report.py',D/'第八批补做报告.md'])
    assert len(list(O.rglob('result.json')))==144 and len(list(O.rglob('summary.json')))==8
    assert len(list((O/'图').glob('*.png')))==3
    hashes={rel(x):digest(x) for x in files}
    if (O/'文件哈希.json').exists():assert read(O/'文件哈希.json')==hashes
    else:save(O/'文件哈希.json',hashes)
    audit=dict(trees=144,cells=len(z),predictions=int(z.n.sum()),layouts=54,bands=len(f),missing=int(f.R2.isna().sum()),max_error=float(abs(f.Vy-f.D**2*f.Vt-f.Vr).max()),upstream='unchanged',manifest=digest(O/'文件哈希.json'))
    if (O/'验收.json').exists():assert read(O/'验收.json')==audit
    else:save(O/'验收.json',audit)
    print(audit)

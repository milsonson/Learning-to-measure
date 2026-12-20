"""Paired resampling on existing held-out units. No model fitting."""
from plan7 import *
from fractions import Fraction as Q
GEAR=[str(i) for i in range(80,221,20)]
def tab(name,rows):
    p=OUT/(name+'.csv');p.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig',float_format='%.12g')
def load(name):return pd.read_csv(OUT/(name+'.csv'),dtype={'unit':str,'target':str})
class Units:
    def __init__(self,prism):
        self.names=GEAR if prism else G
        n=len(self.names)
        self.w=np.array([47 if i=='160' else 48 for i in GEAR] if prism else [1]*n)
        self.idx=np.random.default_rng(42).integers(n,size=(20000,n))
        self.sign=np.array(list(product([-1,1],repeat=n)))
        self.drop=np.array([np.delete(np.arange(n),i) for i in range(n)])
    def calc(self,x,test=False):
        assert len(x)==len(self.w)
        v=np.array(x,float)*self.w
        def score(i):return v[i].sum(-1)/self.w[i].sum(-1)
        est=v.sum()/self.w.sum()
        lo,hi=np.quantile(score(self.idx),[.025,.975])
        d=score(self.drop)
        ret=dict(estimate=est,low=lo,high=hi,omit_min=d.min(),omit_max=d.max(),influence=self.names[np.argmax(abs(d-est))])
        if test:
            t=[a*int(w) for a,w in zip(x,self.w)]
            from math import lcm
            scale=lcm(*(q.denominator for q in t))
            ints=np.array([int(q*scale) for q in t],object)
            ret['p']=float(np.mean(abs(self.sign@ints)>=abs(sum(ints))))
        return ret
steel=Units(False);prism=Units(True)
def tests():
    for u in (steel,prism):
        x=[Q(i,13) for i in range(len(u.w))]
        z=u.calc([a-a for a in x],True)
        assert z['p']==1 and z['high']==z['low']==0
        y=u.calc(x,True);rev=u.calc([-a for a in x],True)
        assert y['p']==rev['p'] and abs(y['high']+rev['low'])<1e-10 and y==u.calc([sum([a]*3)/3 for a in x],True)
        try:u.calc(x[:-1])
        except AssertionError:pass
        else:raise ValueError('missing unit accepted')
    assert prism.calc([int(k=='160') for k in GEAR])['estimate']==47/383
def control(m):
    m=m.split('@')[0]
    if m in ALL:return m.split('/')[1],lr(m)
    if m in ['CNN','manual','order','order_aug','expert']:return 'no trainable frontend','NA'
    if m=='cnn_aug':return 'frozen spectrum',0
    if m in ['joint','same6','frozen','learned']:return 'nested',{'frozen':0,'learned':.001}.get(m,'0/.001')
    if m=='P8':return 'frozen theoretical',b.settings(m)[0]
    if m in MODELS or m in ('D4only','E4only',*b.NEW):return 'learned',b.settings(m)[0]
    return m,b.NEW.get(m,(.001,))[0]
def label(m):
    state,l=control(m)
    return f'{m} [{state} lr={l}]'
def steelcells(m):
    rows=[];trans=[];diag=[];refs=[]
    for s,h in FOLDS:
        p=source(m,s,h);j=read(p)
        if m in MODELS:validate(j,m,s,h,digest(LOCK7))
        pred=j['predictions']
        assert [(r['id'],r['target']) for r in pred]==[(k,PANEL[k]['thickness']) for k in ids(h)],m
        assert sum(v['target']==v['prediction'] for v in pred)==j['n_correct']
        if m in MODELS:
            base=b.paired('L8',s,h)['predictions']
            refs.append(dict(seed=s,fold=h,n=j['n'],n_correct=j['n_correct'],source=rel(p),sha256=digest(p)))
            diag.append(dict(model=m,seed=s,shape=h,train=j['train_accuracy'],loss1=j['history'][0]['train_loss'],loss40=j['history'][-1]['train_loss'],
                seconds=j['seconds'],**j['parameters'],**{k:j['frontend_learned'][k] for k in j['frontend_learned']},draws=j.get('snr_tilt_actual_quantiles')))
            for r,t in zip(pred,base):
                a=r['prediction']==r['target'];z=t['prediction']==r['target']
                trans.append(dict(model=m,seed=s,shape=h,id=r['id'],target=r['target'],L8=t['prediction'],new=r['prediction'],rescued=int(a and not z),broken=int(z and not a)))
        for c in C:
            items=[r for r in pred if r['target']==c]
            cnt=Counter(r['prediction'] for r in items)
            rec={}
            for r in items:rec.setdefault(PANEL[r['id']]['recording_sha256'],[]).append(r['target']==r['prediction'])
            rows.append(dict(candidate=m,seed=s,shape=h,target=c,n=len(items),correct=cnt[c],source=rel(p),recording_mean=np.mean([np.mean(l) for l in rec.values()]),**{'to'+k:cnt[k] for k in C}))
    return rows,trans,diag,refs
def prism_data():
    rows=[]
    def insert(m,p,folds):
        for r in folds:
            h=str(r.get('group',r.get('held_out_gear')))
            assert h in GEAR and r['n']==(47 if h=='160' else 48)
            rows.append(dict(candidate=m,seed=r.get('seed','single'),shape=h,n=r['n'],correct=r['n_correct'],source=rel(p),choice=r.get('chosen',r.get('selected_model'))))
    for m in ALL:
        p=RP/model(m)/'summary.json';j=read(p)
        assert j['epochs']==40 and j['frontend_lr']==lr(m),(m,j['frontend_lr'])
        insert(m,p,j['folds'])
    p=PR/'blackbox/logfreq_dilation/summary.json'
    insert('cnn_aug',p,read(p)['folds'])
    for p in HAND.rglob('result.json'):
        j=read(p);assert j['aggregated_feature_dim']==306
        insert('manual',p,[j])
    p=PR/'classical/prism.json'
    for m,k in zip(['order','order_aug','expert'],['tacholess_order_tracking','tacholess_order_tracking_dilation','order_tracking_sidebands_comb_dilation']):
        insert(m,p,read(p)['sets'][k]['folds'])
    p=PR/'nested_routes/prism.json';j=read(p)
    assert len(j['candidates'])==15 and j['seed']==42
    for v,k in zip(j['folds'],j['selection']['all']['chosen'],strict=True):
        assert j['candidates'][np.argmax(v['inner_accuracy'])]==k
        n,d=v['chosen_test'];insert('joint',p,[dict(seed=42,group=v['outer'],n=d,n_correct=n,chosen=k)])
    df=pd.DataFrame(rows)
    assert not df.duplicated(['candidate','shape','seed']).any()
    for m,n in zip(['manual','order','order_aug','expert','cnn_aug',L8,F8,'joint'],[763,339,354,371,1106,1092,1100,362]):
        z=df[df.candidate==m]
        assert z.correct.sum()==n and z.n.sum()==(383 if m in ['order','order_aug','expert','joint'] else 1149)
    assert j['selection']['all']['n_correct']==362 and j['selection']['all']['n']==383
    return df

def holm(rows):
    for family,ls in families.items():
        block=sorted([r for r in rows if r['family']==family],key=lambda r:r['p'])
        assert len(block)==len(ls)
        high=0
        for i,r in enumerate(block):
            high=max(high,min(1,(len(block)-i)*r['p']))
            r['holm']=high
def compare(u,values,meta,fam,a,b,vec=None):
    if vec is None:vec=[x-y for x,y in zip(values[a],values[b],strict=True)]
    t=meta[a].copy()
    if fam!='S5' and not b.startswith(('D_','DE_','E_')):
        t['source']+=' | '+meta[b]['source']
        for k in ['state','frontend_lr','seeds']:t[k]=str(t[k])+' | '+str(meta[b][k])
    return dict(**t,family=fam,left=a,right=b,direction='after-before' if ':' in b else 'left-right',
        **u.calc(vec,fam in families),wins=sum(x>0 for x in vec),ties=sum(x==0 for x in vec),losses=sum(x<0 for x in vec),
        **{k:float(v) for k,v in zip(u.names,vec)})
def summarize(df,u):
    steelcase=u is steel
    values={};meta={};main=[];units=[]
    for m,z in df.groupby('candidate'):
        state,l=control(m)
        ss=[s for s in [*SEEDS,'single'] if s in set(z.seed)]
        assert ss in [SEEDS,[42],['single']]
        hdr=dict(scope='steel mix_c P' if steelcase else 'prism 383',state=state,frontend_lr=l,seeds='/'.join(map(str,ss)),
            unit='shape' if steelcase else 'gear',denominator='36 cells / 2072' if steelcase else '383',
            source='统计/钢板计数.csv#'+m if steelcase else '统计/棱柱计数.csv#'+m)
        byseed={};rec=[]
        for s in ss:
            subset=z[z.seed==s]
            assert len(subset)==(36 if steelcase else 8)
            byseed[s]=[];rec_s=[]
            for h in u.names:
                q=subset[subset['shape']==h]
                if steelcase:assert dict(zip(q.target,q.n))==denom(h)
                else:assert len(q)==1
                v=sum(Q(100*int(k),int(n)) for k,n in zip(q.correct,q.n))/len(q)
                byseed[s].append(v)
                if steelcase:rec_s.append(q.recording_mean.mean()*100)
            if steelcase:rec.append(rec_s)
        vec=[sum(c)/len(c) for c in zip(*byseed.values())]
        values[m]=vec;meta[m]=hdr
        if m in [L8,F8]:
            values[m+'@42']=byseed[42];meta[m+'@42']=dict(hdr,seeds='42')
        for i,h in enumerate(u.names):
            q=z[z['shape']==h]
            units.append(dict(**hdr,model=m,name=h,n_per_seed=q.n.sum()//len(ss),score=float(vec[i]),
                **{str(s):float(byseed[s][i]) for s in ss},recording_mean=np.mean(rec,0)[i] if rec else None))
        main.append(dict(**hdr,model=m,**u.calc(vec),correct=int(z.correct.sum()),total=int(z.n.sum()),
            **{str(s):float(np.average(np.array(byseed[s],float),weights=u.w)) for s in ss},recording_mean=np.mean(rec) if rec else None))
    pairs=[]
    for fam in (['S1','S2','S3','S4'] if steelcase else ['P1']):
        for a,b1 in families[fam]:pairs.append(compare(u,values,meta,fam,a,b1))
    desc=[(L8,ALL[i*2]) for i in [1,9,4]]
    desc+=[(ALL[2*i],ALL[2*j]) for i,j in [(0,6),(0,3),(1,7),(1,8),(9,2),(9,5)]]
    if steelcase:desc+=[(L8,m) for m in b.NEW]
    else:desc+=families['S3']
    for a,b1 in desc:pairs.append(compare(u,values,meta,'description',a,b1))
    return main,units,pairs
def mechanisms():
    z=csv('机制/干预逐格')
    rows=[]
    for m,block in z.groupby('candidate'):
        for code in [k for _,k in families['S5'][:3]]+['E_3_50:0.8:delta','D_2_50:1.0:delta','E_2_50:1.0:delta']:
            test,c,measure=code.split(':')
            df=block[(block.test==test)&(block.target==c)]
            vec=[];den=[];counts=[]
            for h in G:
                q=df[df['shape']==h]
                n=denom(h)[c]
                assert set(q.seed)==set(SEEDS) and len(q)==3 and (q.n==n).all()
                net=q.after-q.before if measure=='delta' else q[measure]
                vec.append(Q(100*int(net.sum()),3*n));den.append(n);counts.append(int(net.sum()))
            state,l=control(m)
            hdr=dict(scope='steel mix_c P',state=state,frontend_lr=l,seeds='/'.join(map(str,SEEDS)),unit='shape',
                denominator=str(den)+' x3',source=rel(O/'机制/干预逐格.csv'),net_counts=str(counts))
            fam='S5' if (m,code) in families['S5'] else 'description'
            rows.append(compare(steel,{}, {m:hdr},fam,m,code,vec))
    return rows
def crosscheck(df):
    scope=pd.read_csv(D/'diagnostics/plan4/scopes/逐格.csv',dtype={'mm':str})
    dec=pd.read_csv(D/'supplement4/分层净变化.csv')
    for m in ['CNN','P8',L8,F8,'learn_bands','learn_windows']:
        name={L8:'L8',F8:'F8'}.get(m,m)
        q=df[df.candidate==m].groupby(['shape','target'])[['correct','n']].sum()
        if m not in ('learn_bands','learn_windows'):
            z=scope[(scope.config=='mix_c/'+name)&(scope.scope=='并集')].set_index(['shape','mm'])
            assert (q.values==z.sort_index()[['correct','n']].values).all()
        if m not in ('CNN','P8'):
            z=dec[(dec.model==name)&(dec.scope=='并集')&(dec.level=='cell')].set_index('name')
            assert len(z)==36
            for (h,c),row in q.iterrows():assert tuple(row)==tuple(z.loc[h+'/'+c,['correct','n']])
def collect(include=True):
    ordinary=csv('普通/逐格')
    merged=[];diag=[];trans=[];summaries={}
    for m in [*ALL,*extra,*(MODELS if include else [])]:
        rows,t,d,refs=steelcells(m)
        merged.extend(rows);diag.extend(d);trans.extend(t)
        if m in MODELS:
            z=pd.DataFrame(rows)
            cm=np.array([[(q['to'+k]/q.n).mean() for k in C] for c in C for q in [z[z.target==c]]])
            score=(z.correct/z.n).mean()
            assert abs(cm.trace()/4-score)<1e-12 and sum(v['n'] for v in refs)==6216
            summaries[m]=dict(model=m,folds=refs,n_correct=int(z.correct.sum()),n=6216,macro=score*100,confusion=cm.tolist(),classes=C)
    df=pd.DataFrame(merged)
    key=['candidate','seed','shape','target']
    for col in ['correct','n',*['to'+k for k in C]]:
        assert ordinary.set_index(key)[col].sort_index().equals(df[df.candidate.isin(ALL)].set_index(key)[col].sort_index()),col
    crosscheck(df)
    outer=csv('嵌套/外折');nested=csv('嵌套/逐格')
    for r in outer.itertuples():
        q=df[(df.seed==42)&(df['shape']==r.g)&(df.candidate==r.candidate)].copy()
        q['candidate']=r.menu
        merged.extend(q.to_dict('records'))
    df=pd.DataFrame(merged)
    assert nested.set_index(key).correct.sort_index().equals(df[df.candidate.isin(set(nested.candidate))].set_index(key).correct.sort_index())
    return df,prism_data(),summaries,diag,trans
def compute():
    tests()
    df,pr,sums,diag,trans=collect()
    main=[];units=[];pairs=[]
    for z,u in [(df,steel),(pr,prism)]:
        a,d,c=summarize(z,u)
        main.extend(a);units.extend(d);pairs.extend(c)
    mech=mechanisms()
    holm(pairs+mech)
    return dict(钢板计数=df,棱柱计数=pr,主结果=main,逐单位=units,配对=pairs,机制=mech,训练诊断=diag,逐片转移=trans),sums
def stats():
    locked()
    from plan7_checks import isolation,response
    write(OUT/"统计/隔离检查.json",isolation())
    tab("统计/单音复核",response())
    tables,sums=compute()
    for name,z in tables.items():tab('统计/'+name,z)
    tab('统计/混淆',[dict(model=m,target=c,**{k:100*v for k,v in zip(C,line)}) for m,j in sums.items() for c,line in zip(C,j['confusion'])])
    tab('统计/增广诊断',[dict(seed=d['seed'],shape=d['shape'],q=q,snr=sn,tilt=ti,actual_snr=ac)
        for d in tables['训练诊断'] if d['draws'] for q,(sn,ti,ac) in zip([0,.25,.5,.75,1],d['draws'])])
    tab('统计/频带覆盖',[dict(seed=d['seed'],shape=d['shape'],channel=i+1,centre=hz,bandwidth=w,
        low_hz=hz-w/2,high_hz=hz+w/2) for d in tables['训练诊断'] if d['model']=='leaf44'
        for i,(hz,w) in enumerate(zip(d['centre_hz'],d['bw_hz']))])
    for m,j in sums.items():write(dest(m,*FOLDS[0]).parents[2]/'summary.json',j)
    t=pd.DataFrame(tables['逐片转移'])
    r=t.groupby(['model','shape'])[['rescued','broken']].sum()
    v=pd.DataFrame(tables['逐单位'])
    scores=v[v.scope.str.startswith('steel')].pivot(index='name',columns='model',values='score')
    r['L8_minus_new']=[scores.loc[h,L8]-scores.loc[h,m] for m,h in r.index]
    tab('统计/逐板形转移',r.reset_index())
    print('verified',len(tables['配对']),len(tables['机制']))

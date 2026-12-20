"""Independent read-only checks on completed predictions and exported statistics."""
from plan8_stats import *
from math import comb
def inner_check():
    combos=set()
    for m,h in product(A,G):
        j=valid(m,None,h)
        inner=j['inner']
        assert len(inner)==288
        scores=[]
        for n in range(9):
            cells=[r for r in inner if r['candidate']==n]
            assert len(cells)==len(set((r['inner'],r['target']) for r in cells))==32
            for r in cells:
                g=r['inner']
                assert g!=h and r['status'] in ('ok','retry')
                combos.add((m,h,g))
                tr=[i for i in T if PANEL[i]['shape'] not in {g,h}]
                val=[i for i in PANEL if PANEL[i]['shape']==g and i in allowed]
                assert not set(map(rec,tr))&set(map(rec,val+ids(h)))
                assert r['train']==f.hash_ids(tr) and r['validation']==f.hash_ids(val)
                assert 0<=r['correct']<=r['n']==sum(label(i)==r['target'] for i in val)
            scores.append(sum(Q(r['correct'],r['n']) for r in cells)/32)
        best=scores.index(max(scores))
        assert best==j['winner'] and all(r['selected']==(r['candidate']==best) and Q(r['exact'])==scores[r['candidate']] for r in inner)
        assert tuple(j['classifier']['config'])==candidates(24 if m==A[0] else 14)[best]
    assert len(combos)==144
allowed=set(T)
def readout_check():
    n=0
    for m in FR:
        for s,h in product(seeds(m+'__tree'),G):
            d=O/'读数'/m/str(s or 0)/h
            z=pd.read_csv(d/'clean.csv.gz',dtype={'target':str})
            tr=train_ids([h]);te=ids(h)
            assert list(z.id)==tr+te and list(z.target)==list(map(label,tr+te)) and list(z.source)==list(map(rec,tr+te))
            assert z.train.tolist()==[True]*len(tr)+[False]*len(te)
            v=z.iloc[:,:8].values
            info=read(d/'audit.json')
            for seed in ([s] if s else SEEDS):
                j=archive(m,seed,h)
                assert info['physical']==j['frontend_learned']
                if m!='band_stats':np.testing.assert_allclose(v[len(tr):],[r['readings'] for r in j['predictions']],atol=1e-5,rtol=1e-5)
            for k in HEADS:
                j=valid(m+'__'+k,s,h)
                a=j['classifier']
                np.testing.assert_allclose(v[:len(tr)].mean(0),a['mean'],atol=1e-10)
                scale=v[:len(tr)].std(0);scale[scale==0]=1
                np.testing.assert_allclose(scale,a['scale'])
                u=(v[len(tr):]-a['mean'])/scale
                if k=='centroid':scores=-np.linalg.norm(u[:,None]-a['centres'],axis=2)
                elif k=='logit':scores=u@np.array(a['weights']).T+a['bias']
                elif k=='tree':
                    scores=[]
                    for x in v[len(tr):]:
                        node=a['rules'][0]
                        while node['feature']>=0:node=a['rules'][node['left'] if x[node['feature']]<=node['threshold'] else node['right']]
                        probs=np.array(node['value'][0]);scores.append(probs/probs.sum())
                else:continue
                np.testing.assert_allclose(scores,[r['logits'] for r in j['predictions']],atol=1e-9)
            n+=1
    assert n==72
def verify_networks(a,folds):
    formula=pd.read_csv(O/'分类头/线性公式.csv',dtype={'target':str})
    maxerr=0
    for s,h in folds:
        paired(s,h)
        tr=ix(a,train_ids([h]))
        generator=torch.Generator().manual_seed(s)
        order=np.array([tr[torch.randperm(len(tr),generator=generator).numpy()] for _ in range(40)])
        expected=sha256(order.tobytes()).hexdigest()
        for m in NN:
            j=valid(m,s,h)
            assert j['order_sha']==expected and len(j['rates'])==j['steps']
            assert j['optimizer']==[dict(wd=.001,params=j['parameters']['head'])]+([dict(wd=0,params=80 if m==W else 16)] if m in (J,W) else [])
            assert all('test_accuracy' not in v for v in j['history'])
            net=build8(a,m,s,h)
            assert hashed(state(net.head))==j['head_initial'] and run.snapshot(net)==j['frontend_init']
            assert not any(k.startswith('frontend') for k in j['first_grad']) if m not in (W,J) else all(x>0 for k,x in j['first_grad'].items() if k.startswith('frontend'))
            if m==M:
                old=archive('L8',s,h)['state']
                assert state(net.head)['mlp.0.weight']!=old['head.mlp.0.weight']
            net.load_state_dict({k:torch.tensor(j['state'][k],dtype=t.dtype) for k,t in net.state_dict().items()})
            assert run.snapshot(net)==j['frontend_learned']
            net.eval()
            data=a.wave if m==W else a.data['x']
            te=ix(a,ids(h))
            with torch.no_grad():
                z=torch.cat([net(data[u].float(),a.data['fit_mask'][u].float()) for u in np.array_split(te,12)]).cpu().numpy()
            pred=j['predictions']
            np.testing.assert_allclose(z,[r['logits'] for r in pred],rtol=1e-5,atol=1e-5)
            assert [C[k] for k in z.argmax(1)]==[r['prediction'] for r in pred]
            if m in (L,J,FIX):
                g=formula[(formula.model==m)&(formula.seed==s)&(formula['shape']==h)]
                assert list(g.target)==list(C)
                x=np.array([r['readings'] for r in pred])
                scores=x@g.loc[:,'D1':'E4'].values.T+g.bias.values
                np.testing.assert_allclose(scores,z,rtol=1e-5,atol=1e-5)
                assert np.array_equal(scores.argmax(1),z.argmax(1))
                maxerr=max(maxerr,float(abs(scores-z).max()))
    return maxerr
def independent_stats():
    z=df('逐格').set_index(['model','shape','seed','target'])
    assert z.index.is_unique
    main=df('主结果').set_index('model')
    score={}
    for m in allmodels():
        score[m]=[]
        seen=set()
        for h in G:
            values=[]
            for s in seeds(m):
                j=get(m,s,h)
                if m not in OLD:assert j['train_hash']==f.hash_ids([i for i in T if PANEL[i]['shape']!=h])
                for r in j['predictions']:seen.add((s,r['id']))
                for c in C:
                    p=[r['prediction'] for r in j['predictions'] if label(r['id'])==c]
                    r=z.loc[(m,h,s or 0,c)]
                    assert len(p)==r.n and p.count(c)==r.correct and all(p.count(k)==r['to'+k] for k in C)
                    values.append(Q(100*p.count(c),len(p)))
            score[m].append(sum(values)/len(values))
        assert len(seen)==2072*len(seeds(m))
        assert abs(float(sum(score[m])/9)-main.loc[m,'score'])<1e-10
        if m not in OLD:
            summary=read(R/m/'summary.json')
            assert summary['n']==len(seen) and summary['n_correct']==z.xs(m).correct.sum()
            assert all(digest(ROOT/v['source'])==v['sha256'] for v in summary['folds'])
    pairs=df('配对')
    assert list(zip(pairs.family,pairs.left,pairs.right))==[(fam,a,b) for fam,p in FAM.items() for a,b in p]
    trans=df('转移')
    for r in pairs.itertuples():
        x=[u-v for u,v in zip(score[r.left],score[r.right])]
        p=sum(abs(sum(a*b for a,b in zip(sg,x)))>=abs(sum(x)) for sg in product((1,-1),repeat=9))/512
        assert abs(p-r.p)<1e-12 and abs(float(sum(x)/9)-r.estimate)<1e-10
        boot=np.random.default_rng(42).choice(np.array(x,float),size=(20000,9)).mean(1)
        np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),[r.low,r.high],atol=1e-10)
        g=trans[(trans.left==r.left)&(trans.right==r.right)]
        assert len(g)==108 and ((g.both+g.neither+g.left_only+g.right_only)==g.n).all()
        np.testing.assert_allclose((100*(g.left_only-g.right_only)/g.n).groupby(g['shape']).mean().loc[G],np.array(x,float),atol=1e-10)
    for k in [*FAM,None]:
        g=pairs[pairs.family==k] if k else pairs
        mx=0
        for i,r in enumerate(g.sort_values('p').itertuples()):
            mx=min(1,max(mx,(len(g)-i)*r.p))
            assert abs(mx-(r.holm if k else r.holm7))<1e-12
    return len(z)
def audit():
    lock=checked()
    assert upstream()==lock['sources']
    inner_check();readout_check()
    a=data7()
    raw=pd.read_csv(O/'审计/身份.csv',dtype={'target':str})
    assert list(raw.id)==list(PANEL) and list(raw.raw)==[ex.file_hash(a.rows[i]['path']) for i in PANEL]
    for h in G:
        tr=train_ids([h]);te=ids(h)
        check_train(tr,te)
        assert not set(raw[raw.id.isin(tr)].raw)&set(raw[raw.id.isin(te)].raw)
    err=verify_networks(a,ORDER)
    cells=independent_stats()
    assert upstream()==lock['sources']
    return dict(cells=cells,neural=135,inner=1296,outer=18,readouts=72,heads=288,formula_error=err,upstream='unchanged',key=digest(LOCK))

"""Audit ordinary folds and score with equal weighting over seed × shape × class."""
from steel4_base import *
import steel4_fit as fit

def fold_record(m,s,h,key):
    if m in NEW:
        j=read(path(m,s,h))
        assert j['complete'] and j['key']==key and j['candidate']==m and j['config']==cfg(m)
        assert j['test_hash']==f.hash_ids(ids(h)) and j['train_hash']==f.hash_ids(train_ids([h]))
        assert j['steps']==40*((j['n_train']+31)//32) and j['n_train']==len(train_ids([h]))
        assert len(j['loss'])==40 and np.isfinite(j['loss']).all()
        assert j['frontend_lr']==lr(m) and j['seed']==s and j['fold']==h
    else:
        j=b.paired('F8' if frozen(m) else 'L8',s,h)
    rows=j['predictions']
    assert len(rows)==j['n']==len(ids(h))
    assert [(q['id'],q['target']) for q in rows]==[(i,PANEL[i]['thickness']) for i in ids(h)]
    assert all(q['prediction']==C[np.argmax(q['logits'])] and len(q['readings'])==8 for q in rows)
    assert sum(q['prediction']==q['target'] for q in rows)==j['n_correct']
    return j

def predictions(j):
    return {q['id']:q['prediction'] for q in j['predictions']}
def score(data,seeds,name):
    assert set(data)==set(seeds) and all(set(t)==set(PANEL) for t in data.values())
    cells=[];classes={};wrong=Counter();rec=Counter()
    for s,t in data.items():
        for h in G:
            cm={c:Counter() for c in C}
            for i in ids(h):
                r=PANEL[i]
                cm[r['thickness']][t[i]]+=1
                rec[r['recording']]+=int(t[i]==r['thickness'])
            for c in C:
                n=sum(cm[c].values())
                assert n==denom(h)[c] and set(cm[c])<=set(C)
                classes[s,h,c]=[fraction(cm[c][k],n) for k in C]
                other=[k for k in C if k!=c]
                cells.append(dict(candidate=name,seed=s,shape=h,target=c,n=n,correct=cm[c][c],
                    recall=100*cm[c][c]/n,main_error=(max(other,key=lambda k:cm[c][k]) if cm[c][c]<n else ''),
                    **{'to'+k:cm[c][k] for k in C}))
    by_seed={s:average(classes[s,h,c][C.index(c)] for h,c in product(G,C)) for s in seeds}
    by_cell={(h,c):average(classes[s,h,c][C.index(c)] for s in seeds) for h,c in product(G,C)}
    confusion=[[average(classes[s,h,c][i] for s,h in product(seeds,G)) for i in range(4)] for c in C]
    sc=average(by_seed.values())
    assert len(cells)==len(seeds)*36 and all(sum(row)==1 for row in confusion)
    assert sc==average(by_cell.values())==average(confusion[i][i] for i in range(4))
    bad=sorted(by_cell,key=by_cell.get)[:3]
    return dict(exact=str(sc),score=100*float(sc),min_cell='/'.join(bad[0]),minimum=float(by_cell[bad[0]])*100,
        last3=100*float(average(by_cell[k] for k in bad)),worst=';'.join('/'.join(k) for k in bad),
        lt30=sum(v<Fraction(3,10) for v in by_cell.values()),all_wrong=';'.join(k for k,v in rec.items() if not v),
        **{f'seed{s}':100*float(v) for s,v in by_seed.items()}),cells,[[100*float(v) for v in row] for row in confusion]

def traits(m):
    q=P['routes'][index(m)]
    return dict(candidate=m,band=q['band'],compression=q['compression'],state=m.split('/')[1],lr=lr(m),n_params=front_n(m))
def diff(t,u,s,h,c):
    ls=[i for i in ids(h) if PANEL[i]['thickness']==c]
    a=[t[s][i] for i in ls];b0=[u[s][i] for i in ls]
    up=sum(x==c and y!=c for x,y in zip(a,b0))
    down=sum(x!=c and y==c for x,y in zip(a,b0))
    return dict(seed=s,shape=h,target=c,n=len(ls),rescued=up,broken=down,
        rerouted=sum(x!=y and c not in (x,y) for x,y in zip(a,b0)),delta_pp=100*(up-down)/len(ls))
def ordinary(save=True):
    key=verify_lock()
    stats=[];rows=[];cms=[];allpred={};pairs=[];bound=[]
    for m in ALL:
        data={s:{} for s in SEEDS};folds=[]
        for s,h in FOLDS:
            j=fold_record(m,s,h,key)
            data[s].update(predictions(j))
            if m in NEW:
                bound.append(dict(candidate=m,seed=s,shape=h,**j['edges'],edge_n=sum(j['edges'].values()),
                    alpha=j['frontend_learned'].get('alpha',[None])[0],params=front_n(m)))
            else:
                edges={}
                for var,field in [('centre','centre_hz'),('width','width_oct'),('start','start_s'),('length','length_s')]:
                    lo,hi=j['config'][var+'_bounds']
                    v=np.asarray(j['frontend_learned'][field])
                    edges[('band.' if var in ('centre','width') else 'fit.')+var]=int((np.minimum(abs(v/lo-1),abs(v/hi-1))<1e-5).sum())
                bound.append(dict(candidate=m,seed=s,shape=h,**edges,edge_n=sum(edges.values()),alpha=None,params=front_n(m)))
            folds.append(dict(seed=s,fold=h,n=j['n'],n_correct=j['n_correct'],file=rel(path(m,s,h)),sha256=digest(path(m,s,h)),
                reused=m not in NEW,seconds=j['seconds'] if m in NEW else 0))
        allpred[m]=data
        result,cells,cm=score(data,SEEDS,m)
        stats.append(dict(**traits(m),**result))
        rows.extend(cells)
        cms.extend(dict(candidate=m,target=c,**dict(zip(C,v))) for c,v in zip(C,cm))
        summary=dict(model=model(m),candidate=m,n=sum(r['n'] for r in folds),n_correct=sum(r['n_correct'] for r in folds),
                     exact=result['exact'],score=result['score'],complete=True,folds=folds)
        dest=folder(m)/'summary.json'
        if save:write(dest,summary)
        else:assert read(dest)==summary
    stats.sort(key=lambda r:(-Fraction(r['exact']),-r['minimum'],-r['last3'],r['n_params'],index(r['candidate'])))
    ts={q['candidate']:Fraction(q['exact']) for q in stats}
    for q in stats:
        m=q['candidate']
        q.update(rank=1+sum(z>ts[m] for z in ts.values()),
            core_rank=1+sum(z>ts[m] and index(k)!=4 for k,z in ts.items()) if index(m)!=4 else None,
            delta_L8=100*float(ts[m]-ts[L8]),learning_gain=100*float(ts[ALL[2*index(m)]]-ts[ALL[2*index(m)+1]]))
    for i in range(10):
        m,n=ALL[2*i:2*i+2]
        for s,h in FOLDS:
            for c in C:pairs.append(dict(route=i,**diff(allpred[m],allpred[n],s,h,c)))
    leaders=[q['candidate'] for q in stats if q['rank']==1 or q['core_rank']==1]
    comparisons=[dict(candidate=m,**diff(allpred[m],allpred[L8],s,h,c)) for m in leaders for s,h in FOLDS for c in C]
    if save:
        for name,part in [('总表',stats),('逐格',rows),('混淆',cms),('配对',pairs),('领先者对照',comparisons),('参数边界',bound)]:
            table('普通/'+name,part)
        controls=[]
        for x,y in combinations(stats,2):
            m,n=x['candidate'],y['candidate']
            if frozen(m)!=frozen(n):continue
            if frozen(m) and 'power' in [x['compression'],y['compression']]:continue
            if 4 in (index(m),index(n)):
                if 0 not in (index(m),index(n)):continue
                if index(m)==0:m,n=n,m
                factor='identity_vs_log'
            elif x['compression']==y['compression']:factor='band'
            elif x['band']==y['band']:factor='compression'
            else:continue
            if factor!='identity_vs_log' and index(m)>index(n):m,n=n,m
            controls.append(dict(factor=factor,a=m,b=n,a_minus_b=100*float(ts[m]-ts[n])))
        table('普通/固定因子比较',controls)
        pair=pd.DataFrame(pairs)
        table('普通/逐板形收益',pair.groupby(['route','shape']).delta_pp.mean().reset_index())
        table('普通/逐种子收益',pair.groupby(['route','seed']).delta_pp.mean().reset_index())
    return stats,rows,cms,leaders




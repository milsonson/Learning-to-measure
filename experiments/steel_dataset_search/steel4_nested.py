"""Run the double-exclusion jobs, then separately join locked choices to outer predictions."""
import sys,subprocess
from pathlib import Path
if __name__=='__main__' and sys.argv[1]=='select':
    subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).with_name('steel4_choice.py'))],check=True)
    sys.exit()
from steel4_base import *
from steel4_scores import fold_record,score,predictions,traits
import steel4_choice as choice
import steel4_inner as inner

def outer(save=True):
    results=choice.validate()
    lock_sha=digest(choice.LOCK)
    inner.check_matrix()
    assert read(AUD/'内层验收.json')['counts_sha']==digest(inner.COUNTS)
    key=verify_lock()
    main=csv('普通/总表')
    refs=list(dict.fromkeys([L8,F8,*main[main.core_rank==1].candidate]))
    fs={};pool=[];ranks=[];rows=[];stats=[];cells=[];conf=[];freq=[]
    for g in G:
        result=results[g]
        assert sum(denom(h)[c] for h in G if h!=g for c in C)==2072-len(ids(g))
        for m in dict.fromkeys(MENU+refs):
            j=fold_record(m,42,g,key)
            p=path(m,42,g)
            assert digest(p)==next(k['sha256'] for k in read(folder(m)/'summary.json')['folds'] if k['seed']==42 and k['fold']==g)
            fs[g,m]=predictions(j)
            pool.append(dict(g=g,candidate=m,menu=m in MENU,ref=rel(p),sha256=digest(p),n=j['n'],test_hash=f.hash_ids(ids(g)),train_hash=f.hash_ids(train_ids([g]))))
            if m in MENU:
                v=Fraction(result['scores'][m])
                ranks.append(dict(g=g,**traits(m),exact=str(v),inner=100*float(v),
                     rank=1+sum(Fraction(z)>v for z in result['scores'].values()),
                     position=result['choices']['joint']['order'].index(m)+1))
    def per(g,m):
        return [fraction(sum(fs[g,m][i]==c==PANEL[i]['thickness'] for i in ids(g)),denom(g)[c]) for c in C]
    for name in [*menus(P),*refs]:
        pred={};count=Counter();close=ties=0
        for g in G:
            r=results[g]
            if name in refs:m=name
            else:
                sel=r['choices'][name]
                m=sel['first']
                count[m]+=1
                gap=Fraction(sel['gap'])
                close+=int(gap<Fraction(1,200))
                ties+=int(len(sel['ties'])>1)
                u=per(g,m)
                n107=len(set(ids(g))-set(T))
                assert n107==(107 if g=='110x70' else 0)
                rows.append(dict(menu=name,g=g,**traits(m),second=sel['second'],first_score=100*float(Fraction(r['scores'][m])),
                    second_score=100*float(Fraction(r['scores'][sel['second']])),gap_pp=100*float(gap),ties=','.join(sel['ties']),
                    outer=100*float(average(u)),minimum=100*float(min(u)),**{c:100*float(z) for c,z in zip(C,u)},
                    **{'delta_'+ref:100*float(average(u)-average(per(g,ref))) for ref in refs},
                    n_inner=2072-len(ids(g)),inner_extra=107-n107,outer_extra=n107,ref=rel(path(m,42,g))))
            assert not set(pred).intersection(fs[g,m])
            pred.update(fs[g,m])
        assert len(pred)==2072
        st,cr,cm=score({42:pred},[42],name)
        stats.append(dict(menu=name,**st,close=close,ties=ties,selected=json.dumps(count),n=len(pred)))
        if name in refs:
            assert abs(float(main.loc[main.candidate==name,'seed42'].iloc[0])-st['score'])<1e-8
        else:
            freq.extend(dict(menu=name,candidate=m,n=count[m]) for m in menus(P)[name])
            cells.extend(cr)
            conf.extend(dict(candidate=name,target=c,**dict(zip(C,v))) for c,v in zip(C,cm))
    pairs=[]
    for g in G:
        v={r['menu']:r['outer'] for r in rows if r['g']==g}
        pairs.append(dict(g=g,same6_minus_frozen=v['same6']-v['frozen'],nine_minus_six=v['learned']-v['same6'],
            nine_minus_frozen=v['learned']-v['frozen'],joint_minus_L8=v['joint']-100*float(average(per(g,L8)))))
    assert len(rows)==36 and len(ranks)==135 and len(cells)==144
    parts={'内层排序':ranks,'外折':rows,'总表':stats,'逐格':cells,'混淆':conf,'频次':freq,'配对':pairs,'候选引用':pool}
    for nm,values in parts.items():
        if save:table('嵌套/'+nm,values)
        else:
            raw=pd.DataFrame(values).to_csv(index=False,float_format='%.12g').splitlines()
            assert raw==(inner.N/(nm+'.csv')).read_text(encoding='utf-8-sig').splitlines(),nm
    if save:write(AUD/'外折验收.json',dict(when=now(),choice=lock_sha,source=digest(Path(__file__)),unique=2072,menus=4))
    else:assert read(AUD/'外折验收.json')['choice']==lock_sha
    return stats
if __name__=='__main__':
    op=sys.argv[1]
    if op=='pilot':inner.pilot()
    elif op=='inner':
        from steel4_routes import parallel
        parallel(True,False)
        inner.gather()
    elif op=='outer':print([(r['menu'],r['score']) for r in outer()])
    else:raise ValueError(op)

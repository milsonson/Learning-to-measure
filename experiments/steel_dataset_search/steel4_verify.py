"""Read-only acceptance. Recompute the four-class statistics from the lowest retained level."""
from steel4_base import *
from steel4_scores import ordinary
import steel4_inner as inner
import steel4_nested as nested
import steel4_choice as choice
import steel4_mechanism as mech
INDEX=O/'文件哈希.json'
REPORT=D/'第六批报告.md'
def inventory():
    paths=[REPORT,*D.glob('steel4_*.py'),*(p for p in O.rglob('*') if p.is_file() and p!=INDEX)]
    assert all(p.suffix!='.tmp' for p in paths)
    return {rel(p):digest(p) for p in sorted(paths)}
def independent(name,expected,raw):
    t=csv(name+'/逐格')
    assert len(t)==expected and (t.n>0).all()
    assert not t.duplicated(['candidate','shape','seed','target']).any()
    cm=csv(name+'/混淆')
    for m,block in t.groupby('candidate'):
        ls=[]
        for c,v in block.groupby('target'):
            a=cm[(cm.target==c)&(cm.candidate==m)][list(C)].to_numpy(float)
            assert a.shape==(1,4)
            assert (v[['to'+k for k in C]].sum(axis=1)==v.n).all()
            assert (v.correct==v['to'+c]).all()
            np.testing.assert_allclose(a[0],[(v['to'+k]/v.n).mean()*100 for k in C],rtol=0,atol=1e-8)
            ls.append(a[0,C.index(c)])
        val=sum((Fraction(int(x),int(n)) for x,n in zip(block.correct,block.n)),Fraction())/len(block)
        assert abs(np.mean(ls)-100*float(val))<1e-8 and val==Fraction(raw[m])
def audit_results():
    key=verify_lock(True)
    assert read(AUD/'预检.json')['key']==key
    assert len(csv('审计/划分'))==81 and len(csv('审计/复用'))==54
    assert len(list(FOLDER.rglob('result.json')))==486
    stats,rows,cms,leaders=ordinary(False)
    for nm,items in [('总表',stats),('逐格',rows),('混淆',cms)]:
        assert pd.DataFrame(items).to_csv(index=False,float_format='%.12g').splitlines()==(O/'普通'/(nm+'.csv')).read_text(encoding='utf-8-sig').splitlines(),nm
    independent('普通',2160,{r['candidate']:r['exact'] for r in stats})
    assert len(csv('普通/配对'))==1080 and len(csv('审计/冻结配对'))==81
    assert len(csv('普通/固定因子比较'))==29
    print('ordinary 540 / 540',flush=True)
    counts=inner.gather(False)
    results=choice.validate()
    assert len(counts)==4320
    for g,r in results.items():
        for m in MENU:
            u=[Fraction(d['correct'],d['n']) for d in counts if d['g']==g and d['candidate']==m]
            assert len(u)==32 and sum(u)/32==Fraction(r['scores'][m])
        for k,menu in menus(P).items():
            assert max(menu,key=lambda m:Fraction(r['scores'][m]))==r['choices'][k]['first']
    print('inner 1080 / 1080',flush=True)
    st=nested.outer(False)
    independent('嵌套',144,{r['menu']:r['exact'] for r in st})
    assert read(AUD/'外折验收.json')['source']==digest(D/'steel4_nested.py')
    for r in st:
        if r['menu'] in menus(P):
            subset=csv('嵌套/外折')
            subset=subset[subset.menu==r['menu']]
            assert len(subset)==9 and abs(subset.outer.mean()-r['score'])<1e-8
            assert subset.inner_extra.sum()==856 and subset.outer_extra.sum()==107
    print('outer 4 x 2072',flush=True)
    mp=read(AUD/'机制验收.json')
    assert mp['code']==digest(D/'steel4_mechanism.py') and mp['targets']==mech.targets()
    assert mp['new']>=108
    geom=csv('机制/布局')
    assert len(geom)==mp['folds']*4
    kernel=pd.read_csv(O/'机制/归一权重.csv.gz',index_col=0)
    assert len(kernel)==513 and set(kernel.columns)==set(geom.weights)
    np.testing.assert_allclose(kernel.sum(),1,atol=1e-6)
    for code,w in kernel.items():assert sha256(w.to_numpy(np.float32).tobytes()).hexdigest()==code
    v=csv('机制/干预逐格')
    assert len(v)==mp['folds']*20 and (v.after-v.before==v.rescued-v.broken).all()
    assert (v[['net'+c for c in C]].sum(axis=1)==0).all()
    for c in C:
        x=v[v.target==c]
        assert (x['net'+c]==x.rescued-x.broken).all()
    summary,subs=mech.summarize(v.to_dict('records'))
    for nm,lst in [('复核',summary),('方向',subs)]:
        assert pd.DataFrame(lst).to_csv(index=False,float_format='%.12g').splitlines()==(O/'机制'/(nm+'.csv')).read_text(encoding='utf-8-sig').splitlines()
    print('mechanisms',mp['folds'],flush=True)
    return dict(key=key,ordinary=540,new=486,reused=54,frozen_pairs=81,inner=1080,cells=4320,
        fits=read(AUD/'内层验收.json')['unique_fits'],choice_sha=digest(choice.LOCK),outer=[2072]*4,
        interventions=mp,leaders=leaders,protocol=digest(PROTOCOL),independent_data_opened=False)
def verify():
    j=read(INDEX)
    assert inventory()==j['files'],'inventory changed'
    assert read(O/'验收.json')['checks']==audit_results()
    assert inventory()==j['files']
    print('PASS',len(j['files']),digest(INDEX))
if __name__=='__main__':verify()

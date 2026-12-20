"""Cross-checks using existing per-cell predictions and recording summaries."""
from plan5_base import *
def historical():
    import plan4_attribution as attr
    ref=panel('L8')
    rc=macro(ref)
    groups=ref.groupby(['shape','target']).size()
    groups.index=['/'.join(x) for x in groups.index]
    q=pd.read_csv(f.OUT/'组合评分.csv').set_index('bits').loc[range(256),groups.index]
    value=q.div(groups,axis=1).mean(1)*100
    assert abs(value[255]-rc)<1e-10
    phi=value.to_numpy()@attr.W
    assert abs(phi.sum()-value[255]+value[0])<1e-9
    table('评测/历史组合贡献',[dict(slot=k,shapley_pp=v,empty=value[0],full=rc) for k,v in zip(f.SLOTS,phi)])
    result=[]
    for m in f.MODELS:
        pred=pd.concat([frame(read(f.path(m,*key))) for key in FOLDS],ignore_index=True)
        assert pred[['id','seed','target']].equals(ref[['id','seed','target']])
        score=macro(pred)
        result.append(dict(model=m,lr=.001,mode='learned',score=score,delta_pp=score-rc,
            masked_loss_pp=rc-value[run.PANEL4[m]] if m in attr.ABL else np.nan))
    table('评测/历史消融',result)
    print(pd.DataFrame(result).nlargest(3,'score'))
def devices():
    t=csv('声学/频谱')
    t=t[(t['axis']=='absolute')&(t.subset=='all')]
    sub=t[(t.x>=15500)&(t.x<=18500)].copy()
    sub['side']=np.where(sub.x<17000,'low','high')
    idx=['shape','thickness','device','recording']
    z=sub.groupby(idx+['side'])[['early','late','decay']].mean()
    z=(z.xs('high',level=-1)-z.xs('low',level=-1)).reset_index()
    table('声学/17k逐段',z)
    v=z.groupby(idx[:3])[['early','late','decay']].mean().reset_index()
    paired=v.groupby(['shape','thickness']).device.transform('nunique')==2
    print(v[paired].groupby('device')[['early','late','decay']].mean())
    table('声学/17k双设备',v[paired])
    cs=csv('声学/录音两侧')
    cs=cs[(cs.subset=='all')&(cs['control']=='true')&(cs.measure=='decay')&(cs.smooth==0)]
    table('声学/来源复核',cs.groupby(['shape','thickness','device','cohort']).agg(n=('recording','size'),diff=('diff','mean'),detrended=('detrended','mean')).reset_index())
    print(cs.groupby(['device','thickness'])['diff'].mean())
def directions():
    by=csv('判别/板形读数')
    t=by.set_index(['shape','target'])
    cols=['originalD','originalE','commonD','commonE']
    out=[]
    for name in cols:
        for h,g in t.groupby(level='shape'):
            d=g[name].droplevel('shape')
            out.append(dict(shape=h,measure=name,thin=d['1.0']-d['0.8'],thick=d['1.0']-d['1.5'],
                below=d['1.0']<min(d['0.8'],d['1.5'])))
    table('判别/厚度对比',out)
    loss=csv('判别/逐板形方向')
    u=loss[(loss['type']=='physical')&(loss['lambda']==.5)&(loss.kind=='DE')].set_index(['pair','mode'])[SHAPES]
    v=u.loc[(3,'contrast')]
    table('判别/特异性',pd.DataFrame({'shape':SHAPES,'primary':v,'minus12':v-u.loc[(1,'contrast')],
        'minus23':v-u.loc[(2,'contrast')],'minus_level':v-u.loc[(3,'level')]}))
    rec=csv('判别/录音读数')
    q=rec.groupby(['recording','shape','target'])[cols].mean().groupby('target').quantile([.25,.5,.75]).reset_index()
    table('判别/录音分布',q)
if __name__=='__main__':historical();devices();directions()

"""Strict paired 36-cell scoring. Counts are for mechanical checks only."""
from plan5_base import *
from plan5_fit import train_verify
from fractions import Fraction
def finish(a,m):
    fits=[]
    for s,h in FOLDS:
        j=train_verify(a,m,s,h)
        f.indices(a,h)
        assert j['steps']==40*((j['n_train']+31)//32)
        fits.append(dict(seed=s,fold=h,n=j['n'],n_correct=j['n_correct'],steps=j['steps'],seconds=j['seconds'],
            sha256=digest(path(m,s,h)),head_peak=j['actual_peak_head_front'][0],front_peak=j['actual_peak_head_front'][1]))
    d=panel(m)
    result=dict(model=m,complete=True,n=len(d),n_correct=int(d.ok.sum()),folds=fits,macro36=macro(d),
                seconds=sum(v['seconds'] for v in fits),frontend_lr=settings(m)[0],frontend_mode='learned')
    dest=folder(m)/'summary.json'
    if dest.exists():assert result==read(dest)
    else:write(dest,result)
    print(m,'27/27',round(result['seconds'],2),'s',result['macro36'],flush=True)

def metrics(models):
    ref=panel('L8')
    rows=[];details=[];cm=[];bad=[];init=[]
    for m in models:
        df=panel(m)
        assert ref[['id','seed','target']].equals(df[['id','seed','target']])
        df['rescued']=df.ok&~ref.ok
        df['broken']=ref.ok&~df.ok
        df['L8']=ref.ok
        lr,phase=settings(m)
        meta=dict(model=m,lr=lr,mode='learned' if lr else 'frozen',phase=phase)
        df['cell']=df['shape']+'/'+df.target
        score=macro(df)
        cells=df.groupby('cell').ok.agg(['sum','size','mean'])
        assert abs(cells['mean'].mean()*100-score)<1e-10
        rates=[Fraction(v['sum'],v['size']) for v in cells[['sum','size']].to_dict('records')]
        exact=sum(rates)/36
        assert abs(float(exact)*100-score)<1e-10
        wrong=df.groupby('recording').ok.sum()
        wrong=wrong[wrong==0].index
        for rec in wrong:bad.append(dict(**meta,recording=rec))
        rows.append(dict(**meta,score=score,delta_pp=score-macro(ref),exact=str(exact),lowest=cells['mean'].idxmin(),
            minimum=100*cells['mean'].min(),last3=100*cells['mean'].nsmallest(3).mean(),lt30=(cells['mean']<.3).sum(),
            all_wrong=len(wrong),rescued=df.rescued.sum(),broken=df.broken.sum()))
        for group in [['seed','shape','target'],['shape','target'],['seed'],['shape'],['target']]:
            for key,t in df.groupby(group):
                d=t.groupby(['seed','shape','target'])[['ok','L8']].mean().mean()*100
                details.append(dict(**meta,level='+'.join(group),**dict(zip(group,key if isinstance(key,tuple) else [key])),
                    n=len(t),correct=t.ok.sum(),rescued=t.rescued.sum(),broken=t.broken.sum(),score=d.ok,delta_pp=d.ok-d.L8))
        count=df.groupby(['seed','shape','target','prediction']).size().unstack(fill_value=0).reindex(columns=C,fill_value=0)
        norm=count.div(count.sum(1),axis=0).groupby(level='target').mean().loc[list(C)]*100
        assert abs(np.diag(norm).mean()-score)<1e-10
        for k,v in norm.iterrows():cm.append(dict(**meta,target=k,**v.to_dict()))
        if m in INIT:
            if m=='L8':
                sub=csv('判别/逐格')
                z=sub[(sub['type']=='physical')&(sub['mode']=='contrast')&(sub.kind=='DE')&(sub['lambda']==.5)&(sub.pair==3)]
                for h,g in z.groupby('shape'):
                    for _,v in g.iterrows():
                        init.append(dict(model=m,shape=h,target=v.target,n=v.n,margin_loss=v.margin_loss,delta_pp=v.delta_pp))
            else:
                base=np.array(df.logits.tolist())
                new=np.array(df.half34.tolist())
                df['loss']=((base[:,2]-base[:,1])-(new[:,2]-new[:,1]))*np.where(df.target=='1.0',1,np.where(df.target=='0.8',-1,np.nan))
                df['post']=np.array(C)[new.argmax(1)]==df.target
                for (h,k),t in df.groupby(['shape','target']):
                    init.append(dict(model=m,shape=h,target=k,n=len(t),margin_loss=t.loss.sum(min_count=1),delta_pp=100*(t.post.mean()-t.ok.mean())))
    rows.sort(key=lambda q:(Fraction(q['exact']),q['minimum'],q['last3'],q['model']=='L8'),reverse=True)
    table('评测/总表',rows)
    table('评测/分层',details)
    table('评测/混淆',cm)
    table('评测/全错录音',bad)
    table('评测/初值干预',init)
    return pd.DataFrame(rows)
def build_protocol():
    routes=[]
    for i in range(10):
        cfg=run.routes.route_config(i)
        routes.append(dict(id=i,band=cfg.get('band','gaussian'),compression=cfg.get('compression','log'),
            sha256=digest(D.parent/'route_comparison/configs'/f'route_{i}.yaml')))
    assert [(q['band'],q['compression']) for q in routes]==[
        ('gaussian','log'),('cosine','log'),('rectangle','sqrt'),('gaussian','power'),('gaussian','identity'),
        ('rectangle','power'),('gaussian','sqrt'),('cosine','sqrt'),('cosine','power'),('rectangle','log')]
    base=read(OUT/'预检.json')
    return dict(version=1,main='C',competition='B',reference='route_0',dataset='mix_c',training_fingerprint=base['pool'],
        fixed_panel=base['data'],train_ids=rel(f.OUT/'训练池.json'),panel=rel(D/'评测清单.json'),
        train_before_holdout=1965,test_union=2072,seeds=SEEDS,classes=C,shapes=SHAPES,split='leave_one_shape_out',
        routes=routes,core=[0,1,2,3,5,6,7,8,9],uncompressed=4,states={'learned':.001,'frozen':0},
        grid='4n',phase=.5,window_ms=150,epochs=40,selection='last_epoch',head_peak=.003,batch=32,
        sampling='uniform',optimizer='AdamW',schedule='OneCycleLR',loss='cross_entropy',
        keep_singleton_tail=True,track_test_history=False,overrides=ex.OVERRIDES,
        metric='mean_seed(mean_36_shape_thickness_cell_recall)*100',missing_cell='error',ranking='exact_fraction_ties_share_rank',
        display_tiebreak=['highest_min_cell','highest_worst_three_mean','fewest_trainable','lowest_route_id'],
        nested=dict(seed=42,frozen=[0,1,2,6,7,9],learned=[0,1,2,3,5,6,7,8,9],inner_cells=32,outer_cells=36,
            order=['frozen','learned'],tie='first_in_order',check_frozen_pairs=[[3,6],[8,7],[5,2]]),
        scan_in_competition=False,stage24_started=False,freeze_hash_at_stage24=True)
if __name__=='__main__':
    a=s4.session()
    for m in NEW:
        if all(path(m,*k).exists() for k in FOLDS):finish(a,m)

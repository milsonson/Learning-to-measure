"""Run after readout_replay.py L8, F8 and P8. No fits here."""
from readout_replay import HERE, MODELS, C, FOLDS, csv, pd, np
from plan5_plots import plt, COL
from itertools import product
import sys

def save(df,name):
    df.to_csv(HERE/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8f')

def analyse(models):
    data={m:pd.read_csv(HERE/(m+'.csv.gz')) for m in models}
    ref=data['L8']
    for m,d in data.items():
        assert len(d)==6216 and not d.duplicated(['id','seed']).any()
        assert d[['id','seed','shape_id','truth']].equals(ref[['id','seed','shape_id','truth']])
        assert set(zip(d.seed,d.shape_id))==set(FOLDS)
        print(m,d.max_error.max())
    y=ref.truth.values
    common=np.logical_and.reduce([d.base.values==y for d in data.values()])
    g=pd.factorize(ref.shape_id)[0]*4+y
    n=np.bincount(g)
    nc=np.bincount(g[common],minlength=36)
    print('common',common.sum(),nc.min())
    def count(mask):
        return np.bincount(g[mask],minlength=36)
    rows=[]
    for m,d in data.items():
        b=d.base.values
        for col in d.columns:
            if '_' not in col or col in ('shape_id','max_error'):continue
            kind,k,pct=col.split('_')
            z=d[col].values
            a=pd.DataFrame(dict(model=m,kind=kind,pair=int(k),removed=int(pct),
                shape=np.repeat(pd.unique(d.shape_id),4),target=C*9,n=n,common_n=nc,
                base_ok=count(y==b),ok=count(y==z),broken=count((b==y)&(z!=y)),
                rescued=count((b!=y)&(z==y)),rerouted=count((b!=y)&(z!=y)&(b!=z)),
                common_broken=count(common&(y!=z))))
            assert (a.ok-a.base_ok==a.rescued-a.broken).all()
            for i,c in enumerate(C):
                a['to'+c]=count(z==i)
                a['delta'+c]=100*(count(z==i)-count(b==i))/n
                a['broken_to'+c]=100*count((b==y)&(z==i)&(z!=y))/n
                a['rescued_from'+c]=100*count((b==i)&(z==y)&(b!=y))/n
            rows.append(a)
    r=pd.concat(rows,ignore_index=True)
    old=csv('判别/逐格')
    old=old[(old.type=='physical')&(old['mode']=='contrast')].copy()
    old['removed']=((1-old['lambda'])*100).astype(int)
    keys=['kind','pair','removed','target']
    rr=r[r.model=='L8'].merge(old,on=keys+['shape'],validate='1:1')
    assert len(rr)==len(old)==1296
    for col in ['n','ok','base_ok','broken','rescued',*['to'+c for c in C]]:
        np.testing.assert_array_equal(rr[col+'_x'],rr[col+'_y'])
    for col in ['base_ok','ok','broken','rescued','rerouted']:
        r[col+'_pct']=r[col]*100/r.n
    r['delta']=r.ok_pct-r.base_ok_pct
    r['common_loss']=100*r.common_broken/r.common_n
    r['down']=r.ok<r.base_ok
    key=['model']+keys
    vals=[c for c in r if c.endswith('_pct') or c.startswith(('delta','broken_to','rescued_from'))]+['common_loss']
    t=r.groupby(key)[vals].mean().join(r.groupby(key).down.sum()).reset_index()
    assert np.allclose(t[['delta'+c for c in C]].sum(axis=1),0)
    if len(models)>1:
        save(t,'类别汇总')
        save(r,'逐格复核')
        p=r.pivot(index=keys+['shape'],columns='model',values=['delta','common_loss'])
        comp=[]
        for other in models[1:]:
            x=pd.DataFrame(dict(extra_loss=p.delta[other]-p.delta.L8,
                extra_common_loss=p.common_loss.L8-p.common_loss[other])).reset_index()
            x['more']=x.extra_loss>1e-8
            x['common_more']=x.extra_common_loss>1e-8
            comp.append(x.groupby(keys).agg({'extra_loss':'mean','more':'sum','extra_common_loss':'mean','common_more':'sum'}).reset_index().assign(control=other))
        save(pd.concat(comp),'学习与冻结差值')
    print(t.groupby('model').base_ok_pct.mean())
    print(t[t.removed==50].pivot(index=['model','target'],columns=['kind','pair'],values='delta').round(2).to_string())
    return t

def matrix(ax,v,cols,title,scale):
    ax.imshow(v,cmap='RdBu',vmin=-scale,vmax=scale,aspect='auto')
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(4),yticklabels=C)
    ax.set_title(title,pad=8)
    for i,j in np.ndindex(v.shape):
        x=v[i,j]
        ax.text(j,i,f'{x:+.2f}' if abs(x)>=.005 else '0',ha='center',va='center',
                color='white' if abs(x)>scale*.53 else '#142635',fontsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0)
def export(fig,name):
    fig.savefig(HERE/(name+'.png'),dpi=165,bbox_inches='tight')
    plt.close(fig)
def figures(t,models):
    l=t[t.model=='L8']
    half=l[l.removed==50]
    kinds=['D','E','DE']
    names=['D 衰减','E 相对能量','D 与 E 联合']
    pairs=['1–2','2–3','3–4']
    note='L8 学习前端 lr 1e-3  ·  各厚度按 9 个板形等权  ·  三种子'
    fig,axes=plt.subplots(3,3,figsize=(12,8.6))
    fig.suptitle('削弱一半反差后，预测流向何处？  |  纵轴为真实厚度，横轴为预测厚度（mm）\n'+note+'  ·  干预后减原始（百分点）',fontsize=13)
    for i,k in product(range(3),range(3)):
        a=half[(half.kind==kinds[i])&(half.pair==k+1)].set_index('target').loc[list(C)]
        matrix(axes[i,k],a[['delta'+c for c in C]].values,C,names[i]+'  ·  '+pairs[k],22)
    export(fig,'03_混淆变化')
    fig,axes=plt.subplots(3,3,figsize=(12,8.4),sharex=True,sharey=True)
    fig.suptitle('削弱相邻频带反差对各厚度召回率的影响\n'+note,fontsize=13)
    for i,k in product(range(3),range(3)):
        ax=axes[i,k]
        ax.axhline(0,color='#929ea6',lw=.9)
        ax.grid(axis='y',alpha=.2)
        ax.set_title(names[i]+'  ·  '+pairs[k])
        for c,color in zip(C,COL):
            a=l[(l.kind==kinds[i])&(l.pair==k+1)&(l.target==c)].sort_values('removed')
            ax.plot([0,*a.removed],[0,*a.delta],'-o',ms=4,color=color,label=c+' mm')
        ax.set_xticks([0,25,50,75,100])
        if not k:ax.set_ylabel('召回率变化（百分点）')
        if i==2:ax.set_xlabel('个体反差削弱比例（%）')
    axes[0,0].legend(ncol=2,fontsize=8,loc='lower left')
    export(fig,'02_强度曲线')
    if len(models)==1:return
    fig,axes=plt.subplots(3,1,figsize=(11,8))
    fig.suptitle('各厚度对相邻频带反差的依赖  |  反差削弱一半后的召回率变化（百分点）\n行是真实厚度（mm）  ·  红色表示下降，蓝色表示上升  ·  9 个板形等权，三种子',fontsize=13)
    cols=[kind+' '+pair for kind in ['D','E','DE'] for pair in pairs]
    for ax,m,title in zip(axes,models,['L8   学习前端 lr 1e-3','F8   初始布局冻结 lr 0','P8   理论布局冻结 lr 0']):
        a=t[(t.model==m)&(t.removed==50)].pivot(index='target',columns=['kind','pair'],values='delta')
        matrix(ax,a.loc[list(C),list(product(kinds,[1,2,3]))].values,cols,title,22)
        for v in [2.5,5.5]:ax.axvline(v,color='white',lw=3)
    export(fig,'01_读数与类别')

if __name__=='__main__':
    ms=MODELS[:1] if '--preview' in sys.argv else MODELS
    figures(analyse(ms),ms)

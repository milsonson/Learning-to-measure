"""Stage 21B. Spectra only, no predictions or fitted band locations."""
from plan5_base import *
import gzip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
M=['early','middle','late','ratio','decay','residual']
H=C[1:]
ORDER=['true','fixed','cycle+','cycle-','shift-','shift+']
def centres(h):
    if h=='0.5':return {'fixed':FC['1.0']}
    return dict(zip(ORDER,[FC[h],FC['1.0'],FC[H[(H.index(h)+1)%3]],FC[H[(H.index(h)-1)%3]],FC[h]*2**-.15,FC[h]*2**.15]))
def smooth(y,centres):
    assert max(centres)*2**(1/48)<FREQ[-1]
    w=(abs(np.log2(FREQ.clip(1)[None]/centres[:,None]))<=1/48).astype(float)
    assert (w.sum(1)>0).all()
    return y@(w/w.sum(1,keepdims=True)).T
def slope(x,y):
    z=x-x.mean()
    return (y@z)/(z@z)
def stats(y,freq,c,broad):
    x=np.log2(freq.clip(1)/c)
    sides=[(x>=-.25000001)&(x<=-.05),(x>=.05)&(x<=.25000001)]
    assert min(v.sum() for v in sides)>=3
    left,right=sides
    diff=y[:,right].mean(1)-y[:,left].mean(1)
    return np.stack([diff,slope(x[left],y[:,left]),slope(x[right],y[:,right]),diff-broad*(x[right].mean()-x[left].mean())],1)
def pieces(a):
    dx=f.p.dx
    t=(np.arange(68)-16)*128/44100
    masks=[(1000*t>=i)&(1000*t<j) for i,j in read(PARAM)['acoustic_ms']]
    valid=(1000*t>=10)&(1000*t<145)
    tt=t[valid]
    q=tt-tt.mean()
    records={};coverage=[]
    full=OUT/'声学/逐片原分辨率.csv.gz'
    full.parent.mkdir(exist_ok=True)
    with gzip.open(full.with_suffix('.tmp'),'wt',encoding='utf8') as fp:
        fp.write('id,measure,'+','.join(map(str,FREQ))+'\n')
        for start in range(0,len(PANEL),48):
            sl=slice(start,start+48)
            x=a.data['x'][sl].float().cpu().numpy().astype(float)
            v=a.data['mask'][sl].cpu().numpy()
            assert v[:,valid].all() and min(m.sum() for m in masks)>=3
            e,m,l=[np.log(x[:,k].mean(1)+1e-10) for k in masks]
            log=np.log(x[:,valid]+1e-10)
            rate=np.einsum('btf,t->bf',log,q)/(q@q)
            residual=np.sqrt(np.mean((log-log.mean(1,keepdims=True)-q[None,:,None]*rate[:,None])**2,1))
            for i,k in enumerate(a.data['ids'][sl]):
                r=PANEL[k]
                sig,sr=dx.sf.read(str(a.rows[k]['path']),always_2d=True)
                assert sr==44100
                quiet=x[i,:9][v[i,:9]]
                bg=np.log(quiet.mean(0)+1e-10) if len(quiet)>=3 else np.full(513,np.nan)
                coverage.append(dict(**r,background_frames=len(quiet),reliable=len(quiet)>=3,
                    reason='' if len(quiet)>=3 else '有效前帧不足3',full_scale=int((abs(sig)>=.99996).sum()),
                    samples=sig.size,peak=float(abs(sig).max()),bg_log_total=np.log(quiet.sum(1).mean()+1e-10) if len(quiet)>=3 else np.nan,
                    **{f'frames{n}':int((v[i]&mask).sum()) for n,mask in enumerate(masks)}))
                data=np.stack([e[i],m[i],l[i],l[i]-e[i],rate[i],residual[i]])
                for name,row in zip(M+['background'],[*data,bg]):
                    fp.write(k+','+name+','+','.join(np.char.mod('%.8g',row))+'\n')
                for subset in ['all']+(['background'] if len(quiet)>=3 else []):
                    records.setdefault((subset,r['recording']),[]).append(data)
    full.with_suffix('.tmp').replace(full)
    table('声学/逐片覆盖',coverage)
    cover=pd.DataFrame(coverage).groupby(['shape','thickness','device','cohort','recording']).agg(n=('sample_id','size'),reliable=('reliable','sum'),full_scale=('full_scale','sum'),samples=('samples','sum'),frames_min=('background_frames','min'),bg_log_total=('bg_log_total','mean')).reset_index()
    assert len(cover)==113
    table('声学/录音覆盖',cover)
    return records,cover

def compute(records,cover):
    rows=[];curves=[];spectrum=[];miss=[]
    absgrid=4000*2**(np.arange(59)/24)
    xi=2**(np.arange(-12,10)/24)
    assert (xi.min()>=.7 and xi.max()<=1.30)
    common=xi[xi*max(centres('0.8').values())*2**(1/48)<FREQ[-1]]
    for (subset,rec),ys in records.items():
        info=cover[cover.recording==rec].iloc[0]
        meta={k:info[k] for k in ['shape','thickness','device','cohort','recording']}
        meta.update(subset=subset,n=len(ys))
        y=np.mean(ys,axis=0)
        h=info.thickness
        for axis,grid in [('absolute',absgrid),('relative',xi*FC[h])]:
            if axis=='relative' and h=='0.5':continue
            z=smooth(y,grid)
            for i,fr in enumerate(grid):
                spectrum.append(dict(**meta,axis=axis,x=fr if axis=='absolute' else xi[i],**dict(zip(M,z[:,i]))))
        for name,c in centres(h).items():
            if c*2**.25>FREQ[-1]:
                miss.append(dict(**meta,control=name,reason='右窗超过奈奎斯特'));continue
            # Fit the same background trend before moving the two side windows.
            pivot=FC[h] if name.startswith('shift') else c
            for sm in [False,True]:
                fr=FREQ if not sm else pivot*2**(np.arange(-10,11)/24)
                yy=y if not sm else smooth(y,fr)
                x=np.log2(fr.clip(1)/pivot)
                broad=abs(x)<=.4000001
                coeff=slope(x[broad],yy[:,broad])
                z=stats(yy,fr,c,coeff)
                for k,(diff,left,right,resid) in zip(M,z):
                    rows.append(dict(**meta,control=name,smooth=int(sm),measure=k,diff=diff,left=left,right=right,detrended=resid))
                if h!='0.5':
                    grid=c*common
                    vals=smooth(y,grid) if sm else np.stack([np.interp(grid,FREQ,v) for v in y])
                    for k,v in zip(M,vals):
                        curves.append(dict(**meta,control=name,smooth=int(sm),measure=k,**{str(i):t for i,t in enumerate(v)}))
    assert not miss,miss
    table('声学/频谱',spectrum)
    table('声学/录音两侧',rows)
    raw=pd.DataFrame(rows)
    groups=['subset','smooth','control','measure','shape','thickness']
    fields=['diff','left','right','detrended']
    by=raw.groupby(groups)[fields].mean().reset_index()
    table('声学/板形两侧',by)
    for key in ['device','cohort']:
        t=raw.groupby([*groups,key])[fields].mean().reset_index()
        table('声学/'+key,t)
    ci=pd.DataFrame(curves)
    cols=[str(i) for i in range(len(common))]
    wide=ci.groupby(groups)[cols].mean().reset_index()
    table('声学/对齐曲线',wide)
    result=[];loo=[]
    for key,g in wide.groupby(groups[:4]):
        meta=dict(zip(groups,key))
        shapes=[k for k,v in g.groupby('shape') if len(v)==3]
        if not shapes:continue
        for drop in ['none',*shapes]:
            u=g[g['shape'].isin(shapes)&(g['shape']!=drop)]
            if not len(u):continue
            spread=u.groupby('thickness')[cols].mean().std(axis=0,ddof=0).mean()
            subset=by[by['shape'].isin(shapes)&(by['shape']!=drop)&by.thickness.isin(H)]
            for k,v in meta.items():subset=subset[subset[k]==v]
            diffs=subset.groupby('thickness')[['diff','detrended']].mean()
            loo.append(dict(**meta,drop=drop,n_shapes=u['shape'].nunique(),spread=spread,diff=diffs['diff'].mean(),detrended=diffs.detrended.mean(),
                            **{h:diffs.loc[h,'diff'] for h in H}))
            if drop=='none':
                for h,d in subset.groupby('thickness'):
                    result.append(dict(**meta,thickness=h,spread=spread,n_shapes=len(d),positive=(d['diff']>0).sum(),**d[fields].mean().to_dict()))
    table('声学/对照',result)
    table('声学/留一板形',loo)
    return pd.DataFrame(spectrum),dict(common=common.tolist(),xi=xi.tolist(),resolution_hz=44100/1024,
        support_loss='0.5 mm 理论点超出奈奎斯特，仅用绝对和固定轴；偏移对照统一去除超支持右端。',missing=miss)
def plot(spec):
    fig,axes=plt.subplots(4,2,figsize=(11,11),layout='constrained')
    for j,axis in enumerate(['absolute','relative']):
        sub=spec[spec['axis']==axis]
        z=sub[sub.subset=='all'].groupby(['shape','thickness','x'])[M].mean().groupby(['thickness','x']).mean()
        for i,(k,title) in enumerate(zip(['decay','ratio','early','late'],['衰减斜率 / (1/s)','晚早对数比','早期对数功率','晚期对数功率'])):
            ax=axes[i,j]
            for h,color in zip(C,['#7b8391','#007f78','#c74a29','#325fa2']):
                if h=='0.5' and j:continue
                curve=z.loc[h,k]
                ax.plot(curve.index/(1 if j else 1000),curve,label=h+' mm',color=color,lw=1.7)
                if not j and h!='0.5':ax.axvline(FC[h]/1000,color=color,ls=':',lw=.8)
            if j:
                ax.axvline(1,color='gray',ls=':')
                for a,b in [(-.25,-.05),(.05,.25)]:ax.axvspan(2**a,2**b,color='gray',alpha=.09)
            else:ax.axvline(17,color='k',alpha=.5,ls='--')
            ax.set_ylabel(title)
            ax.grid(alpha=.15)
            if i==0:ax.legend(ncol=2,fontsize=8)
    axes[-1,0].set_xlabel('绝对频率 / kHz');axes[-1,1].set_xlabel('相对频率 f / fc')
    fig.suptitle('113 段录音 · 格内录音等权，板形等权 · 1/24 oct')
    fig.savefig(OUT/'声学/双轴.png',dpi=160)
    plt.close(fig)
def main():
    a=s4.session()
    t=perf_counter()
    spec,meta=compute(*pieces(a))
    plot(spec)
    write(OUT/'声学/验收.json',dict(**meta,seconds=perf_counter()-t,complete=True,code=digest(Path(__file__))))
if __name__=='__main__':main()


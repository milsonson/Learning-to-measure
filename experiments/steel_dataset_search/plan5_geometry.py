"""Equal-Hz discrete front-end geometry. Smooth step and derivative checks."""
from plan5_base import *
from scipy.special import expit
from functools import lru_cache
BETA=[0,.1,.25,.5]
X=np.log2(FREQ.clip(1))
GRID=np.linspace(np.log2(2500),np.log2(FREQ[-1]),1401)
HZ=2**GRID
THEORY=np.log2([FC[h] for h in C[1:]])
@lru_cache(None)
def kernels(beta):
    z=np.r_[GRID,THEORY]
    dx=X[:,None]-z
    if beta:
        r=2*np.log(9)/beta
        q=expit(r*dx);q[0]=0
        deriv=r*q*(1-q)
    else:
        q=(dx>0).astype(float)
        deriv=None
    return q,deriv

def weights(p):
    centre=np.array(p['centre_hz'])
    width=np.array(p['width_oct'])
    x=np.log2(FREQ.clip(20))
    w=np.exp(-.5*((x[None]-np.log2(centre[:,None]))/(width[:,None]/2.3548))**2)
    w/=w.sum(1,keepdims=True)
    assert np.all(w>=0) and np.allclose(w.sum(1),1)
    return w
def crossing(w,i,c):
    a,b=sorted(c[i:i+2])
    y=np.log(w[i].clip(1e-300))-np.log(w[i+1].clip(1e-300))
    idx=np.where(np.signbit(y[:-1])!=np.signbit(y[1:]))[0]
    cross=[2**(X[k]-y[k]*(X[k+1]-X[k])/(y[k+1]-y[k])) for k in idx if FREQ[k]>0]
    inner=[z for z in cross if a<z<b]
    return (inner[0] if len(inner)==1 else np.nan),';'.join(f'{x:.4f}' for x in cross),len(inner)
def plateau(v):
    i=np.argmax(v)
    inside=v>=.95*v[i]
    l=r=i
    while l and inside[l-1]:l-=1
    while r+1<len(v) and inside[r+1]:r+=1
    return HZ[i],v[i],HZ[l],HZ[r]
def derivative(w,beta):
    eps=1e-5
    z=np.r_[THEORY,GRID[::70]]
    r=2*np.log(9)/beta
    def q(c):
        a=expit(r*(X[:,None]-c));a[0]=0
        return a
    v=q(z)
    k=w@(r*v*(1-v))
    fd=w@((q(z+eps)-q(z-eps))/(2*eps))
    err=max(abs(fd+k).max(),abs(np.diff(fd+k,axis=0)).max())
    assert err<1e-5,err
    return err
def analyse(p,info):
    c=np.array(p['centre_hz'])
    w=weights(p)
    order=c.argsort()
    geo=[];single=[]
    for beta in BETA:
        q,k=kernels(beta)
        value=w@q
        sens=w@k if beta else np.array([np.interp(HZ,FREQ,row*FREQ*np.log(2)) for row in w])
        err=derivative(w,beta) if beta else np.nan
        for i in range(4):
            peak,top,l,r=plateau(sens[i,:len(GRID)])
            single.append(dict(**info,beta=beta,band=i+1,rank=int(np.where(order==i)[0][0]+1),centre=c[i],width=p['width_oct'][i],
                peak=peak,height=top,left=l,right=r,derivative_error=err,**{'Q'+h:v for h,v in zip(C[1:],value[i,-3:])},
                **{'center_hit'+h:abs(c[i]/FC[h]-1)<=.05 for h in C[1:]}))
        for i in range(3):
            cross,roots,n=crossing(w,i,c)
            contrast=value[i+1]-value[i]
            signed=contrast[:len(GRID)]
            peak,top,l,r=plateau(signed)
            d=sens[i,:len(GRID)]-sens[i+1,:len(GRID)]
            z=np.where(np.signbit(d[1:])!=np.signbit(d[:-1]))[0]
            roots_k=[HZ[j]+(HZ[j+1]-HZ[j])*d[j]/(d[j]-d[j+1]) for j in z if abs(d[j])+abs(d[j+1])>1e-12]
            geo.append(dict(**info,beta=beta,pair=i+1,cross=cross,all_crossings=roots,internal=n,
                weak=np.interp(cross,FREQ,w[i])/w[i].max(),weak_right=np.interp(cross,FREQ,w[i+1])/w[i+1].max(),
                order=''.join(map(str,order+1)),near=abs(np.log2(c[i+1]/c[i]))<1/24,
                maximum=top,peak=peak,left=l,right=r,width_oct=np.log2(r/l),edge_low=signed[0],edge_high=signed[-1],
                stationary=';'.join(f'{v:.4f}' for v in roots_k) if beta else '',
                signs=';'.join('+-' if d[j]>0 else '-+' for j in z if abs(d[j])+abs(d[j+1])>1e-12) if beta else '',
                contrast_gap=contrast[-2]-contrast[-3],**{'Q'+h:v for h,v in zip(C[1:],contrast[-3:])},
                **{'cross_hit'+h:abs(cross/FC[h]-1)<=.05 for h in C[1:]}))
    return geo,single

@torch.no_grad()
def synthetic(a):
    rows=[]
    for s,h in FOLDS:
        j=paired('L8',s,h)
        front=f.restore(a,j).frontend
        tr,te=f.indices(a,h)
        train=torch.cat([front(a.data['x'][i].float(),a.data['fit_mask'][i].float()) for i in np.array_split(tr,20)])
        d,e=train[:,:4].flatten(),train[:,4:].flatten()
        amp=lambda z:float(z.quantile(.75)-z.quantile(.25))
        scaleD,scaleE=amp(d),amp(e)
        rate=-float(d.median())
        level=float(e.median())+rate*.075
        w=weights(j['frontend_learned'])
        np.testing.assert_allclose(w,front.band.weights(front.freqs).cpu(),atol=3e-6)
        specs=[];meta=[]
        for key in C[1:]:
            z=X-np.log2(FC[key])
            step=expit(2*np.log(9)*z/.25);step[0]=0
            for case,aa,bb in [('flat',0,0),('tilt',0,0),('power+',1,0),('power-',-1,0),('rate+',0,1),('rate-',0,-1)]:
                loga=level+aa*scaleE*step+(np.log2(FREQ.clip(20)/10000)*.5 if case=='tilt' else 0)
                r=rate+bb*scaleD*step
                t=front.t.cpu().numpy().clip(0)
                specs.append(np.exp(loga[None]-t[:,None]*r[None]))
                meta.append((key,case,w@step))
        spec=torch.tensor(np.array(specs),device='cuda',dtype=torch.float32)
        mask=a.data['fit_mask'][te[:len(spec)]].float()
        readings=front(spec,mask).cpu().numpy()
        assert np.isfinite(readings).all()
        for i,(key,case,q) in enumerate(meta):
            for b in range(3):
                change=readings[i]-readings[i-i%6]
                rows.append(dict(seed=s,shape=h,thickness=key,case=case,pair=b+1,rate_s=rate,log_power=level,
                    rate_iqr=scaleD,log_power_iqr=scaleE,Q=q[b+1]-q[b],D=readings[i,b+1]-readings[i,b],
                    E=readings[i,b+5]-readings[i,b+4],deltaD=change[b+1]-change[b],deltaE=change[b+5]-change[b+4]))
    table('几何/合成正功率',rows)

def trajectory(j,m):
    rows=[]
    cfg=j['config']
    t=np.arange(52)*128/44100
    for epoch,p in [(0,j['frontend_init'])]+[(q['epoch'],q['frontend']) for q in j['history'] if q['epoch'] in [5,10,15,20,30,40]]:
        c=np.array(p['centre_hz'])
        start=np.array(p['start_s'])
        end=start+np.array(p['length_s'])
        w=weights(p)
        cross=crossing(w,2,c)[0]
        v=expit((t-start[:,None])/cfg['edge_s'])*expit((end[:,None]-t)/cfg['edge_s'])
        for i in range(4):
            hit=[]
            for k,b in zip(['centre_hz','width_oct','start_s','length_s'],['centre','width','start','length']):
                lo,hi=cfg[b+'_bounds']
                val=p[k][i]
                assert lo*.99999<=val<=hi*1.00001
                if min(abs(val/lo-1),abs(val/hi-1))<1e-5:hit.append(b)
            rows.append(dict(model=m,seed=j['seed'],shape=j['fold'],epoch=epoch,band=i+1,centre=c[i],width=p['width_oct'][i],
                move_oct=np.log2(c[i]/j['frontend_init']['centre_hz'][i]),start=start[i],end=end[i],
                total_weight=v[i].sum(),effective_frames=v[i].sum()**2/(v[i]@v[i]),edge='+'.join(hit),
                order=''.join(map(str,c.argsort()+1)),cross=cross))
    return rows

def geometry(models):
    geo=[];single=[];traj=[]
    for m in models:
        for s,h in FOLDS:
            j=paired(m,s,h)
            traj.extend(trajectory(j,m))
            for epoch,k in [(0,'frontend_init'),(40,'frontend_learned')]:
                info=dict(model=m,seed=s,shape=h,epoch=epoch)
                g,u=analyse(j[k],info)
                geo.extend(g);single.extend(u)
    g=pd.DataFrame(geo);b=pd.DataFrame(single)
    table('几何/带对',g);table('几何/单带',b);table('几何/参数轨迹',traj)
    stats=[]
    for (m,epoch,beta),v in g[g.pair==3].groupby(['model','epoch','beta']):
        row=dict(model=m,epoch=epoch,beta=beta,hit=v['cross_hit1.0'].sum(),missing=v.cross.isna().sum())
        for k in ['cross','maximum','peak','left','right','Q1.0','Q0.8','contrast_gap','weak','weak_right']:
            for suf,x in zip(['_q1','','_q3'],v[k].quantile([.25,.5,.75])):row[k+suf]=x
        stats.append(row)
    table('几何/三四带汇总',stats)
    v=g[(g.model=='L8')&(g.pair==3)&(g.epoch==40)&(g.beta==0)]
    assert v['cross_hit1.0'].sum()==26
    print(v[['cross','left','right','Q1.0','Q0.8']].median())
    if set(INIT)<=set(models):
        spread=[]
        for name,t in [('cross',g[g.pair==3]),*[(f'centre{i}',b[b.band==i]) for i in range(1,5)]]:
            t=t[(t.beta==.25)&t.model.isin(INIT)]
            field='cross' if name=='cross' else 'centre'
            for (s,h),v in t.groupby(['seed','shape']):
                mat=v.pivot(index='epoch',columns='model',values=field)[INIT].to_numpy()
                a,z=np.ptp(np.log2(mat),axis=1)
                change=np.array(['未中','移入','移出','保留'])[(abs(mat/FC['1.0']-1)<=.05).T@np.array([2,1])]
                spread.append(dict(measure=name,seed=s,shape=h,start=a,end=z,ratio=z/a,shrink=z<a,**dict(zip(INIT,change))))
        table('几何/三起点',spread)
if __name__=='__main__':
    synthetic(s4.session())
    geometry(OLD)

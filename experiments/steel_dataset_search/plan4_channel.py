from pathlib import Path
from plan4_fit import *
from plan4_attribution import frame,save,pd,plt,plot
import steel_cached as dx
TEST=[BASE,'D4only','E4only','G4_E4','G4only',*MODELS[-2:]]
NAMES=SLOTS+['G1','G2','G3','G4']
def scenarios(x,f,t,noise):
    yield 'clean',x
    for db in [6,-6]:
        yield f'gain{db}',x*10**(db/10)
    for slope in [3,-3]:
        yield f'tilt{slope}',x*10**(slope*torch.log2(f.clamp_min(20)/10000)/10)
    for db in [10,20]:
        roll=x*10**(-db*torch.sigmoid((f-17000)/300)/10)
        yield f'roll{db}',roll
    yield 'cut',x*(f<17000)
    floor=x[:,16].sum(1)[:,None,None]*noise
    for db in [40,25]:
        yield f'noise{db}',x+floor*10**(-db/10)
    yield 'joint',roll+floor*1e-4
    yield 'time',x*10**(.6*(t/t[-1]).clamp(0,1)[:,None])

def readings(front,x,v,m):
    de=front.window_readings(*front.band_energy(x),m)
    w=front.band.weights(front.freqs)
    if front.reliable:
        w=run.ops.reliable_weights(x,v,w,front.template,front.ratio)
    g=front.fit(run.ops.log_power_trace(x,w),front.t,m)[0]
    return torch.cat([de,g],1),w

def destination(m,s,h):
    return OUT/'channel'/m/f'seed_{s}'/(h+'.json')

@torch.no_grad()
def measure(a,j,net,tr,te):
    model_id,s,h=j['model'],j['seed'],j['fold']
    if model_id not in TEST:
        return
    out=destination(model_id,s,h)
    key=[digest(path(model_id,s,h)),digest(Path(__file__))]
    if out.exists() and read(out)['key']==key:
        return
    front=net.eval().frontend
    data=a.data
    noise=dx._noise_shape(data['x'],data['mask'],tr).cuda()
    assert torch.isfinite(noise).all()
    def inputs(ii):
        return data['x'][ii].float(),data['mask'][ii].float(),data['fit_mask'][ii].float()
    sd=torch.cat([readings(front,*inputs(ii))[0] for ii in np.array_split(tr,20)]).std(0)
    cases={}
    for start in range(0,len(te),32):
        x,v,m=inputs(te[start:start+32])
        for name,u in scenarios(x,front.freqs,front.t,noise):
            r,w=readings(front,u,v,m)
            logits=net.head(torch.cat([r[:,8:],r[:,4:8]],1) if front.geometric else r[:,:8])
            low=(u[:,16:]<=1e-10).float().mean(1)
            mass=(low[:,None]*w).sum(-1)
            eff=(1/w.square().sum(-1)).expand(len(x),4)
            z=torch.cat([r,logits,low.mean(1,keepdim=True),mass,eff],1)
            cases.setdefault(name,[]).extend(z.tolist())
    assert len(cases)==12
    np.testing.assert_allclose(np.array(cases['clean'])[:,12:16],[r['logits'] for r in j['predictions']],rtol=1e-5,atol=1e-5)
    write(out,dict(key=key,ids=[q['id'] for q in j['predictions']],sd=sd.tolist(),
        columns=NAMES+list(C)+['low']+['mass'+str(i+1) for i in range(4)]+['eff'+str(i+1) for i in range(4)],
        fallback=int((data['mask'][te,:9].sum(1)<3).sum()),cases=cases))

def summarize(models):
    records=[]; by_model=[]; physical=[]; paired=[]; detailed=[]; fallback=0
    for model_id in models:
        parts=[]
        for s,h in FOLDS:
            data=read(destination(model_id,s,h))
            j=read(path(model_id,s,h))
            assert data['key']==[digest(path(model_id,s,h)),digest(Path(__file__))]
            df=frame(j).drop(columns=['readings','standardised','probability','logits'])
            assert data['ids']==df.id.tolist()
            if model_id==BASE:
                fallback+=data['fallback']
            sd=np.array(data['sd'])
            y=np.array([C.index(i) for i in df.target])
            ii=np.arange(len(df))
            for name,x in data['cases'].items():
                a=np.array(x)
                scores=a[:,12:16].copy()
                pred=np.array(C)[scores.argmax(1)]
                true=scores[ii,y]
                scores[ii,y]=-np.inf
                margin=true-scores.max(1)
                if name=='clean':
                    assert (pred==df.prediction).all()
                    before=margin
                delta=abs(a[:,:12]-np.array(data['cases']['clean'])[:,:12])
                t=df.assign(case=name,after=pred,correct=pred==df.target,flip=pred!=df.prediction,
                        broken=(pred!=df.target)&df.ok,rescued=(pred==df.target)&~df.ok,
                        margin=margin,shift=margin-before,low=a[:,16],mass4=a[:,20],
                        thin=(df.target=='0.8')&(pred=='1.0'),thick=(df.target=='1.0')&(pred=='0.8'))
                t[NAMES]=delta
                t['small_sd']=','.join(np.array(NAMES)[sd<1e-6])
                t[['z'+k for k in NAMES]]=delta/np.where(sd>=1e-6,sd,np.nan)
                parts.append(t)
        allrows=pd.concat(parts,ignore_index=True)
        for case,t in allrows.groupby('case'):
            assert len(t)==6216
            rec=t.groupby('recording')[NAMES+['z'+k for k in NAMES]+['low','mass4']].median()
            records.append(rec.reset_index().assign(model=model_id,case=case))
            for k in rec:
                physical.append(dict(model=model_id,case=case,reading=k,median=rec[k].median(),
                    p90=rec[k].quantile(.9),n=rec[k].count(),small_sd=','.join(set(t.small_sd)-{''})))
            by_model.append(dict(model=model_id,case=case,n=len(t),clean=t.ok.sum(),correct=t.correct.sum(),
                loss=t.ok.sum()-t.correct.sum(),flip=t.flip.sum(),flip_pct=t.flip.mean()*100,
                broken=t.broken.sum(),rescued=t.rescued.sum(),margin=t.margin.median(),shift=t['shift'].median(),
                thin=t.thin.sum(),thick=t.thick.sum()))
            g=t.groupby(['cell','device','recording'])
            b=g[['ok','correct','flip','broken','rescued','thin','thick']].sum()
            b['n']=g.size()
            b[['margin','shift','mass4','low']]=g[['margin','shift','mass4','low']].median()
            detailed.append(b.reset_index().assign(case=case,model=model_id))
            if case=='clean':
                for cell,u in t.groupby('cell'):
                    if u.device.nunique()!=2:
                        continue
                    row=dict(model=model_id,cell=cell)
                    for device,v in u.groupby('device'):
                        row[device]=v.ok.sum()
                        row[device+'_n']=len(v)
                        row[device+'_mean']=v.groupby('recording').ok.mean().mean()
                    row['A_minus_B']=row['A_mean']-row['B_mean']
                    paired.append(row)
    scores=pd.DataFrame(by_model)
    phys=pd.DataFrame(physical)
    devices=pd.DataFrame(paired)
    save('通道分数',scores)
    save('通道变化',phys)
    save('通道逐段',pd.concat(detailed))
    save('读数逐段',pd.concat(records))
    save('双设备',devices)
    subset=phys[(phys.model==BASE)&(phys.case=='roll20')].set_index('reading')['median']
    loss=scores[scores.case=='noise25'].set_index('model').loss
    gap=int(loss.G4only-loss.D4only)
    gate=dict(D4=subset.D4,G4=subset.G4,extra_loss=gap,fallback=fallback,n=6216,
              devices=devices.cell.nunique(),trigger=bool(subset.G4<subset.D4 and gap>=32 and fallback<6216))
    write(OUT/'追加判据.json',gate)
    print(gate,flush=True)
    return gate['trigger']


"""Independent PyTorch implementation following Zeghidour et al. arXiv:2101.08596.
Reference google-research/leaf-audio master leaf_audio/frontend.py (Apache-2.0)
SHA256 808d950231c6d632707a9b91950e881566db347ca72ddc97537273e793245830.
Custom mel spacing/width, sample rate, alignment, normalized kernels, FFT,
no preemphasis, constrained PCEN, short clip head. No upstream code copied.
"""
from steel4_base import *
from torch import nn
import torch.nn.functional as F
import soundfile as sf
import steel_cached as dx
from unittest.mock import patch
from torch.optim.optimizer import register_optimizer_step_pre_hook
OUT=D/'plan7'
MODELS=['band_stats','leaf44']
def dest(m,s,h):return OUT/'results_mix_c/common_window'/m/f'seed_{s}'/h/'result.json'
def data7():
    start=perf_counter()
    waves=[]
    def rebuild(device,name,records):
        specs=[]; masks=[]
        win=torch.hann_window(1024,device=device)
        for r in records:
            v,sr=sf.read(str(r['path']),always_2d=True)
            assert sr==44100
            x=torch.tensor(v.mean(1),dtype=torch.float32,device=device)
            x=x/(r.get('norm_peak') or x.abs().max())
            p=torch.stft(x,1024,128,window=win,return_complex=True).abs().square().T
            i=int(r['onset_frame']) if 'onset_frame' in r else int(p.sum(1).argmax())
            assert i+52<=len(p)
            extended=F.pad(x[None],(512,512),'reflect')[0]
            waves.append(extended[i*128:i*128+7552])
            assert torch.equal(waves[-1].unfold(0,1024,128),extended.unfold(0,1024,128)[i:i+52])
            k=max(16-i,0)
            specs.append(F.pad(p[max(0,i-16):i+52],(0,0,k,0)).half())
            masks.append(torch.arange(68)>=k)
        return dict(sample_ids=list(PANEL),fingerprint=f.p.dx.steel_fingerprint(records),spec=torch.stack(specs),mask=torch.stack(masks))
    with patch.object(f.p.dx,'load_spectrograms',rebuild),patch.object(f.p,'write'):
        a=f.p.Session()
    a.wave=torch.stack(waves)
    assert a.wave.shape==(2072,7552) and a.data['ids']==list(PANEL)
    assert a.fps['mix_c']==P['training_fingerprint'] and a.data['fit_mask'][:,16:].all() and not a.data['fit_mask'][:,:16].any()
    recon=torch.stft(a.wave,1024,128,window=torch.hann_window(1024,device='cuda'),center=False,return_complex=True).abs().square().transpose(1,2)
    ref=a.data['x'][:,16:].float()
    torch.testing.assert_close(recon,ref,rtol=.001,atol=1e-5)
    a.audit=dict(seconds=perf_counter()-start,max_abs=float((recon-ref).abs().max()),half_diff=int((recon.half()!=ref).sum()))
    print('rebuild',a.audit,flush=True)
    return a
def pool(y,v):
    u=v/v.sum(-1,keepdim=True)
    mu=(u*y).sum(-1)
    return torch.cat([((u*(y-mu[...,None]).square()).sum(-1)+1e-8).sqrt(),mu],1)
class Stats(run.SteelFrontEnd):
    def window_readings(self,y,ref,mask):
        return pool(y,self.fit.window(self.t)[None]*mask[:,None])
class Audio(nn.Module):
    def __init__(self):
        super().__init__()
        hz=700*(torch.linspace(np.log1p(60/700),np.log1p(21000/700),40).exp()-1)
        self.center=nn.Parameter(hz/44100)
        self.log_bw=nn.Parameter(torch.gradient(hz)[0].log())
        for k,v in dict(lp=150.,alpha=.96,smooth=.04,delta=2.,root=.5).items():
            self.register_parameter(k,nn.Parameter(torch.full((40,),v)))
        self.register_buffer('t',torch.arange(-551,552).float())
        self.register_buffer('lag',torch.arange(15)[:,None]-torch.arange(15))
    def physical(self):
        return dict(centre_hz=(self.center*44100).clamp(60,21000),bw_hz=self.log_bw.exp().clamp(30,6000),
            lowpass=self.lp.clamp(20,550),alpha=self.alpha.clamp(0,1),smooth=self.smooth.clamp(.001,1),
            delta=self.delta.clamp(.01,10),root=self.root.clamp(.05,1))
    def kernel(self,p):
        phase=p['centre_hz'][:,None]*(2*np.pi/44100)*self.t
        sd=44100*np.sqrt(np.log(2))/np.pi/p['bw_hz'][:,None]
        env=torch.softmax(-.5*(self.t/sd)**2,1)
        return torch.stack([env*phase.cos(),env*phase.sin()],1)
    def forward(self,x,mask=None,direct=False,energy=False):
        p=self.physical();k=self.kernel(p)
        if direct:
            y=F.conv1d(x[:,None],k.reshape(80,1,-1),padding=551).view(len(x),40,2,-1)
        else:
            H=torch.fft.rfft(k.flip(-1),8820)
            y=torch.fft.irfft(torch.fft.rfft(x,8820)[:,None,None]*H,8820)[...,551:8103]
        z=y.square().sum(2)
        lp=torch.softmax(-.5*(self.t/p['lowpass'][:,None])**2,1)
        e=(F.pad(z,(39,0)).unfold(-1,1103,441)[:,:,:15]*lp[:,None,:]).sum(-1)
        if energy:return e
        s=p['smooth'][:,None,None]
        W=(1-s)**self.lag.clamp_min(0)*(self.lag>=0)*torch.where(self.lag==self.lag[:,:1],1.,s)
        avg=e.transpose(0,1).bmm(W.transpose(1,2)).transpose(0,1)
        d,r=p['delta'][:,None],p['root'][:,None]
        return (e/(avg+1e-12)**p['alpha'][:,None]+d)**r-d**r
class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.Sequential(*[mod for n in (40,64) for mod in (nn.Conv1d(n,64,3,padding=1),nn.BatchNorm1d(64),nn.GELU())])
        self.fc=nn.Sequential(nn.Dropout(.2),nn.Linear(128,4))
    def forward(self,x):
        x=self.blocks(x)
        return self.fc(torch.cat([x.mean(-1),x.std(-1,unbiased=False)],1))
original=run.build
def make(m,data):
    if m=='band_stats':
        net=original('steel','route_0',data,ex.OVERRIDES)
        net.frontend.__class__=Stats
    else:
        assert m=='leaf44'
        net=run.SteelDPF.__new__(run.SteelDPF)
        nn.Module.__init__(net)
        net.frontend=Audio();net.head=Temporal()
    return net.cuda()
def augment(a,tr,seed):
    dev=a.wave.device
    gen=torch.Generator(device=dev).manual_seed(seed)
    shape=dx._noise_shape(a.data['x'],a.data['mask'],tr).to(dev)
    amp=F.interpolate(shape[None,None],size=3777,mode='linear',align_corners=True).flatten().sqrt()
    octaves=(torch.fft.rfftfreq(7552,1/44100,device=dev).clamp_min(20)/1e4).log2()
    win=torch.hann_window(1024,device=dev)
    samples=[]
    def apply(x,chosen):
        snr=torch.empty(len(x),device=dev).uniform_(25,70,generator=gen)
        tilt=torch.empty_like(snr).uniform_(-3,3,generator=gen)
        noise=torch.fft.rfft(torch.randn(x.shape,device=dev,generator=gen))*amp
        pn=torch.fft.rfft(torch.fft.irfft(noise)[:,:1024]*win).abs().square().sum(1)
        power=a.data['x'][chosen,16].float().sum(1)
        scale=(power*10**(-snr/10)/pn).sqrt()
        samples.append(torch.stack([snr,tilt,10*torch.log10(power/(pn*scale.square()))]))
        return torch.fft.irfft((torch.fft.rfft(x)+noise*scale[:,None])*10**(tilt[:,None]*octaves/20))
    return apply,samples

def checks(a):
    x=a.data['x'][:32].float();mask=a.data['fit_mask'][:32].float()
    run.seed_everything(42); base=original('steel','route_0',a.data,ex.OVERRIDES).cuda().eval()
    run.seed_everything(42); net=make('band_stats',a.data).eval()
    torch.testing.assert_close(base.state_dict(),net.state_dict(),rtol=0,atol=0)
    q=net.frontend
    y,ref=q.band_energy(x);v=q.fit.window(q.t)[None]*mask[:,None]
    torch.testing.assert_close((y,ref),base.frontend.band_energy(x))
    torch.testing.assert_close(v,base.frontend.fit.window(q.t)[None]*mask[:,None])
    assert not torch.allclose(q(x,mask),base.frontend(x,mask))
    z=pool(y,v)
    torch.testing.assert_close(pool(y+2,v),z+z.new_tensor([0]*4+[2]*4))
    torch.testing.assert_close(pool(y.flip(2),v.flip(2)),z)
    torch.testing.assert_close(pool(y.masked_fill(v==0,100),v),z)
    torch.testing.assert_close(pool(torch.ones_like(y),v),z.new_tensor([.0001]*4+[1]*4).expand_as(z))
    leaf=make('leaf44',a.data).eval().frontend
    t=torch.arange(7552,device='cuda')/44100
    freq=t.new_tensor([100,1000,5000,12000,16000,20000])
    tone=(2*np.pi*freq[:,None]*t).sin()
    pulse=torch.zeros_like(tone[:3]);pulse[1,512]=1;pulse[2,6686]=1
    with torch.no_grad():
        e=leaf(torch.cat([tone,pulse]),energy=True)
        hz=leaf.physical()['centre_hz'][e[:6,:,7].argmax(1)]
        assert ((hz-freq).abs()<.12*freq+70).all() and e.shape==(9,40,15)
        assert e[-2].sum(0).argmax()==0 and e[-1].sum(0).argmax()==14
        assert leaf(pulse)[0].abs().max()==0 and torch.isfinite(leaf(pulse)).all()
        torch.testing.assert_close(*leaf(tone[:1].repeat(2,1)).unbind())
    small=a.wave[:2].clone().requires_grad_()
    test=[small,*leaf.parameters()]
    v1=leaf(small)
    with torch.backends.cudnn.flags(allow_tf32=False):v2=leaf(small,direct=True)
    torch.testing.assert_close(v1,v2,atol=2e-4,rtol=2e-4)
    grads=[torch.autograd.grad(out.square().mean(),test) for out in [v1,v2]]
    err=[float((u-w).norm()/(w.norm()+1e-9)) for u,w in zip(*grads)]
    assert max(err)<.005,err
    aug,_=augment(a,ix(a,train_ids(['110x70'])),42)
    aug2,_=augment(a,ix(a,train_ids(['110x70'])),42)
    torch.testing.assert_close(aug(a.wave[:2],[0,1]),aug2(a.wave[:2],[0,1]))
    return dict(tone=freq.tolist(),peak=hz.tolist(),power=e[:6,:,7].amax(1).tolist(),gradient_relative=err,
        max_error=float((v1-v2).detach().abs().max()),stats='passed',replay=True)
def validate(j,m,s,h,key):
    assert (j['model'],j['seed'],j['fold'],j['key'])==(m,s,h,key)
    assert j['epochs']==len(j['history'])==40 and j['steps']==40*((len(train_ids([h]))+31)//32)
    assert j['train_hash']==b.paired('L8',s,h)['fold_training_ids_sha256']==f.hash_ids(train_ids([h]))
    assert j['test_hash']==f.hash_ids(ids(h)) and j['n']==len(ids(h))
    np.testing.assert_allclose(j['peaks'],[.003,.001],rtol=1e-5)
    assert j['parameters']['frontend']==(16 if m==MODELS[0] else 280)
    assert all(t>0 for t in j['changes'].values())
    pred=j['predictions']
    assert [(r['id'],r['target']) for r in pred]==[(i,PANEL[i]['thickness']) for i in ids(h)]
    assert all(len(r['logits'])==4 and np.isfinite(r['logits']).all() and C[np.argmax(r['logits'])]==r['prediction'] for r in pred)
    assert sum(r['prediction']==r['target'] for r in pred)==j['n_correct']
    json.dumps(j,allow_nan=False)
def fit7(a,m,s,h,key):
    file=dest(m,s,h)
    if file.exists():
        try:validate(read(file),m,s,h,key);return
        except (AssertionError,ValueError,KeyError,TypeError):print('invalid',file,flush=True)
    print('start',m,s,h,now(),flush=True)
    start=perf_counter();tr=ix(a,train_ids([h]));te=ix(a,ids(h))
    run.seed_everything(s);init=make(m,a.data)
    wave=m=='leaf44'
    data=dict(a.data,x=a.wave) if wave else a.data
    aug,draws=augment(a,tr,s)
    seq=[];rates=[];nets=[]
    def build(*args):
        nets.append(make(m,data))
        return nets[0]
    old=dx._nuisance
    def disturb(x,*args):
        chosen=sys._getframe(1).f_locals['chosen']
        seq.append(chosen.numpy())
        return aug(x,chosen) if wave else old(x,*args)
    def hook(opt,args,kw):
        groups=opt.param_groups
        if not rates:
            for g,part,wd in zip(groups,[nets[0].head,nets[0].frontend],[.001,0],strict=True):
                assert set(g['params'])==set(part.parameters()) and g['weight_decay']==wd
                assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in g['params'])
        rates.append([g['lr'] for g in groups])
    with patch.object(run,'build',build),patch.object(dx,'_nuisance',disturb),patch.object(dx,'_noise_shape',return_value=torch.zeros(1)) if wave else patch.object(dx,'_noise_shape',dx._noise_shape),register_optimizer_step_pre_hook(hook):
        j,net=run.train_fold('steel','route_0',data,tr,te,seed=s,epochs=40,frontend_lr=.001,device=f.p.DEVICE,overrides=ex.OVERRIDES,track_test_history=False,keep_singleton_tail=True)
    assert run.build is original and dx._nuisance is old and j['frontend_init']==run.snapshot(init)
    assert len(seq)==len(rates) and all(2<=len(x)<=32 for x in seq)
    order=np.concatenate(seq).reshape(40,-1)
    assert (np.sort(order)==np.sort(tr)).all()
    changes={k:float((v-dict(init.named_parameters())[k]).detach().abs().max()) for k,v in net.named_parameters()}
    with torch.no_grad():
        net.eval()
        def replay():return torch.cat([net(data['x'][q].float(),data['fit_mask'][q].float()) for q in np.array_split(te,12)])
        logits=replay();torch.testing.assert_close(logits,replay())
        for r,z in zip(j['predictions'],logits.tolist(),strict=True):r['logits']=z
    if wave:
        vals=torch.cat(draws,1).cpu().numpy()
        assert vals.shape==(3,40*len(tr)) and abs(vals[0]-vals[2]).max()<.001
        j['snr_tilt_actual_quantiles']=np.quantile(vals,[0,.25,.5,.75,1],axis=1).tolist()
    j.update(model=m,fold=h,key=key,train_hash=f.hash_ids(train_ids([h])),test_hash=f.hash_ids(ids(h)),n_train=len(tr),
        head_lr=.003,steps=len(seq),peaks=np.max(rates,0).tolist(),changes=changes,order_sha=sha256(order.tobytes()).hexdigest(),
        seconds=perf_counter()-start,ended=now(),fixed_panel=P['fixed_panel'],training_fingerprint=P['training_fingerprint'])
    validate(j,m,s,h,key)
    write(file,j);print('done',m,s,h,j['seconds'],now(),flush=True)

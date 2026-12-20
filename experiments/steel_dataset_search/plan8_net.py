from plan8_cpu import *
class Sinc(nn.Module):
    def __init__(self):
        super().__init__()
        edge=700*torch.linspace(np.log1p(60/700),np.log1p(21000/700),41,dtype=torch.double).expm1()
        self.a=nn.Parameter(torch.logit((edge[:-1]-20)/21850).float())
        self.b=nn.Parameter(torch.logit((edge.diff()-30)/(21870-edge[:-1])).float())
        self.register_buffer('n',torch.arange(-551,552).float())
        self.register_buffer('win',torch.hamming_window(1103,periodic=False,dtype=torch.double).float())
    def physical(self):
        l=20+self.a.sigmoid()*21850
        return dict(low=l,high=l+30+self.b.sigmoid()*(21870-l))
    def kernel(self):
        l,u=[2*v[:,None]/44100 for v in self.physical().values()]
        return (u*torch.sinc(u*self.n)-l*torch.sinc(l*self.n))*self.win/(u-l)
    def raw(self,x,direct=False):
        k=self.kernel()
        if direct:return F.conv1d(x[:,None],k[:,None],padding=551)
        return torch.fft.irfft(torch.fft.rfft(x,8820)[:,None]*torch.fft.rfft(k.flip(-1),8820),8820)[...,551:8103]
    def forward(self,x,mask=None):
        return self.raw(x)[...,292:6907].abs().reshape(len(x),40,15,441).amax(-1)
def sinc_tests():
    run.seed_everything(42)
    q=Sinc().cuda()
    l,u=q.physical().values()
    edge=700*np.expm1(np.linspace(np.log1p(60/700),np.log1p(21000/700),41))
    for v,r in [(l,edge[:-1]),(u,edge[1:])]:np.testing.assert_allclose(v.tolist(),r,rtol=2e-6)
    k=q.kernel()
    torch.testing.assert_close(k,k.flip(1))
    torch.testing.assert_close(k[:,551],torch.ones_like(l))
    freq=torch.tensor([100,1000,5000,12000,16000,20000,44100*25/1024],device='cuda')
    x=torch.sin(2*np.pi*freq[:,None]*torch.arange(7552,device='cuda')/44100)
    z=q(x);assert z.shape==(7,40,15)
    torch.testing.assert_close(q(x*2),z*2)
    torch.testing.assert_close(*q(x[:1].repeat(2,1)).unbind())
    assert q(x*0).abs().max()==0
    pulse=torch.zeros(15,7552,device='cuda')
    pulse[range(15),512+441*torch.arange(15)]=1
    assert q(pulse).sum(1).argmax(1).tolist()==list(range(15))
    peak=z[:,:,7].argmax(1)
    assert ((l[peak]-100<freq)&(freq<u[peak]+100)).all()
    out=dict(frequency=freq.tolist(),peak=peak.tolist(),magnitude=z[:,:,7].tolist())
    for dt in [torch.float32,torch.float64]:
        q=q.to(dt)
        v=torch.randn(1,7552,device='cuda',dtype=dt)
        with torch.backends.cudnn.flags(allow_tf32=False):
            r=[q.raw(v,d) for d in (False,True)]
            grad=[torch.autograd.grad(t[...,292:6907].reshape(1,40,15,441).abs().amax(-1).square().mean(),(q.a,q.b)) for t in r]
        err=[float(((i-j).norm()/j.norm()).detach()) for i,j in [(r[0],r[1]),*zip(*grad)]]
        out[str(dt)]=err
        if dt==torch.float64:assert max(err)<1e-6,err
        else:assert err[0]<1e-4
    return out
def state(net):return {k:v.tolist() for k,v in net.state_dict().items()}
def sha(t):return sha256(t.detach().cpu().numpy().tobytes()).hexdigest()
def build8(a,m,s,h):
    net=original('steel','route_0',a.data,ex.OVERRIDES)
    if m in (L,M):net.frontend=restore(a,'L8',s,h)[0].frontend
    if m==W:net.frontend=Sinc()
    net.frontend.requires_grad_(m in (W,J))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(s)
        net.head=Temporal() if m==W else run.ops.Head(8,4) if m==M else nn.Sequential(nn.BatchNorm1d(8,affine=False),nn.Linear(8,4))
    return net.cuda().train()
def neural(a,m,s,h):
    if skip(m,s,h):return
    print('start',m,s,h,now(),flush=True)
    start=perf_counter()
    run.seed_everything(s)
    tr=ix(a,train_ids([h]));te=ix(a,ids(h))
    wave=m==W
    data=dict(a.data,x=a.wave) if wave else a.data
    net=build8(a,m,s,h)
    init={k:v.detach().clone() for k,v in net.named_parameters()}
    ini=state(net.head)
    pre=clean(a,net.frontend,ids(h)) if not wave else None
    seq=[];rates=[];finite=[];grads={};outputs=[];groups=[]
    def capture(q,args,z):
        if q.training:outputs.append(z.detach())
    handle=net.frontend.register_forward_hook(capture)
    old=dx._nuisance
    gen=torch.Generator(device='cuda').manual_seed(s)
    draws=[]
    if wave:aug,draws=augment(a,tr,s)
    def draw(n,device):
        u=torch.empty(n,device=device).uniform_(*dx.NOISE_FLOOR_DB,generator=gen)
        v=torch.empty_like(u).uniform_(-3,3,generator=gen)
        draws.append(torch.stack([u,v]))
        return u,v
    def disturb(x,*args):
        chosen=sys._getframe(1).f_locals['chosen']
        seq.append(chosen.numpy())
        return aug(x,chosen) if wave else old(x,*args)
    def hook(opt,args,kw):
        if not rates:
            for g,part,wd in zip(opt.param_groups,[net.head,net.frontend][:len(opt.param_groups)],[.001,0]):
                assert set(g['params'])==set(part.parameters()) and g['weight_decay']==wd
                groups.append(dict(wd=wd,params=sum(p.numel() for p in g['params'])))
            for k,v in net.named_parameters():
                if v.requires_grad:
                    grads[k]=float(v.grad.norm())
                    if k.startswith('frontend'):assert grads[k]>0
        rates.append([g['lr'] for g in opt.param_groups])
        finite.append(torch.isfinite(torch.cat([p.grad.flatten() for g in opt.param_groups for p in g['params']])).all())
    with patch.object(run,'build',return_value=net),patch.object(dx,'draw_nuisance',draw),patch.object(dx,'_nuisance',disturb),patch.object(dx,'_noise_shape',return_value=torch.zeros(1)) if wave else patch.object(dx,'_noise_shape',dx._noise_shape),register_optimizer_step_pre_hook(hook):
        j,net=run.train_fold('steel','route_0',data,tr,te,seed=s,epochs=40,frontend_lr=.001 if m in (W,J) else 0,device=f.p.DEVICE,overrides=ex.OVERRIDES,track_test_history=False,keep_singleton_tail=True)
    handle.remove()
    assert run.build is original and dx._nuisance is old
    assert len(seq)==len(outputs)==len(rates)==len(draws) and all(2<=len(x)<=32 for x in seq)
    order=np.concatenate(seq).reshape(40,-1)
    assert (np.sort(order)==np.sort(tr)).all()
    vals=torch.cat(draws,1)
    if wave:
        assert float((vals[0]-vals[2]).abs().max())<.001
        j['leaf_quantiles']=archive('leaf44',s,h)['snr_tilt_actual_quantiles']
    j.update(steps=len(seq),order_sha=sha256(order.tobytes()).hexdigest(),draw_sha=sha(vals),grad_finite=bool(torch.stack(finite).all()),
        first_grad=grads,optimizer=groups,rates=rates,peaks=np.max(rates,0),head_initial=hashed(ini),head_lr=.003,score_type='logits',
        state=state(net),quantiles=np.quantile(vals.cpu().numpy(),[0,.25,.5,.75,1],axis=1),
        changes={k:float((v.detach()-init[k]).abs().max()) for k,v in net.named_parameters()})
    assert j['order_sha']==archive('leaf44',s,h)['order_sha']
    assert j['parameters']['head']==(20868 if wave else 4996 if m==M else 36)
    assert all((j['changes'][k]>0)==v.requires_grad for k,v in net.named_parameters())
    with torch.no_grad():
        net.eval()
        if not wave:
            z=clean(a,net.frontend,ids(h))
            j['clean_change']=float((z-pre).abs().max())
            if m!=J:assert not j['clean_change']
            bn=net.head.norm if m==M else net.head[0]
            j.update(bn=state(bn),eps=bn.eps,front_hash=[sha(t) for t in torch.cat(outputs).chunk(40)],edges=[sha(outputs[i]) for i in [0,-1]])
            assert int(bn.num_batches_tracked)==len(seq)
            for r,v in zip(j['predictions'],z.tolist()):r['readings']=v
        else:
            q=net.frontend
            l,u=q.physical().values()
            assert (l>0).all() and (u-l>=30).all() and (u<22050).all()
            j['response']=torch.fft.rfft(q.kernel(),8820).abs().tolist()
        def replay():return torch.cat([net(data['x'][idx].float(),data['fit_mask'][idx].float()) for idx in np.array_split(te,12)])
        logits=replay()
        torch.testing.assert_close(logits,replay())
        for r,v in zip(j['predictions'],logits.tolist()):r['logits']=v
    finish(j,m,s,h,start)
def paired(s,h):
    x,y,z,t,w=[valid(m,s,h) for m in NN]
    for k in ['order_sha','draw_sha']:assert x[k]==y[k]==z[k]==t[k]
    assert y['head_initial']==z['head_initial']==t['head_initial']
    assert z['frontend_init']==t['frontend_init']==archive('L8',s,h)['frontend_init']
    assert x['frontend_init']==y['frontend_init']==archive('L8',s,h)['frontend_learned']
    for k in ['bn','front_hash','edges']:assert x[k]==y[k],k
    return [v['seconds'] for v in [x,y,z,t,w]]

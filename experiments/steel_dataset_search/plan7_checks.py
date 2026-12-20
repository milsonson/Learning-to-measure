"""Post-fit diagnostics. Read only model JSON, never refit."""
from plan7_audio import *
@torch.no_grad()
def response():
    run.seed_everything(42)
    x=torch.arange(7552)/44100
    probes=torch.tensor([100,1000,5000,12000,16000,20000])
    x=(2*np.pi*x*probes[:,None]).sin()
    front=Audio().eval()
    rows=[]
    for s,h in FOLDS:
        j=read(dest('leaf44',s,h));v=j['frontend_learned']
        front.center.copy_(torch.tensor(v['centre_hz'])/44100)
        front.log_bw.copy_(torch.tensor(v['bw_hz']).log())
        front.lp.copy_(torch.tensor(v['lowpass']))
        for name in ['alpha','smooth','delta','root']:getattr(front,name).copy_(torch.tensor(v[name]))
        p=front.physical()
        e=front(x,energy=True)
        y=front(x)
        a=p['smooth']
        M=e[:,:,0];seq=[]
        for i in range(15):
            if i:M=(1-a)*M+a*e[:,:,i]
            seq.append((e[:,:,i]/(M+1e-12)**p['alpha']+p['delta'])**p['root']-p['delta']**p['root'])
        check=torch.stack(seq,2)
        torch.testing.assert_close(y,check,rtol=1e-5,atol=1e-5)
        for i,hz in enumerate(probes.tolist()):
            best=int(e[i,:,7].argmax())
            rows.append(dict(seed=s,shape=h,probe=hz,peak_channel=best+1,centre=v['centre_hz'][best],
                peak_power=float(e[i,best,7]),pcen_error=float(abs(check[i]-y[i]).max()),
                low_edge=v['centre_hz'].count(60),high_edge=v['centre_hz'].count(21000),source=rel(dest('leaf44',s,h))))
    return rows
@torch.no_grad()
def isolation():
    data=dict(classes=C,geometry=dict(n_fft=1024,sr=44100,hop=128,n_frames=68,pre_frames=16))
    run.seed_everything(42)
    plain=original('steel','route_0',data,ex.OVERRIDES).cuda().eval()
    x=torch.rand(4,68,513,device='cuda')
    mask=(torch.arange(68,device='cuda')>=16).float().expand(4,-1)
    base=plain(x,mask)
    oldpath=path(L8,*FOLDS[0])
    for m in MODELS:
        run.seed_everything(42)
        with patch.object(run,'build',lambda *args:make(m,data)):
            net=run.build('steel','route_0',data,ex.OVERRIDES).eval()
            assert not set(net.parameters())&set(plain.parameters())
        assert run.build is original
        run.seed_everything(42)
        new=run.build('steel','route_0',data,ex.OVERRIDES).cuda().eval()
        torch.testing.assert_close(new.state_dict(),plain.state_dict(),rtol=0,atol=0)
        torch.testing.assert_close(base,new(x,mask),rtol=0,atol=0)
        assert oldpath==path(L8,*FOLDS[0]) and not oldpath.is_relative_to(OUT)
    return dict(route_0_unchanged=True,original=rel(oldpath),models=MODELS)


"""Synthetic and engineering tests before full training."""
from plan3_fit import DIAG, run, dx, ex, torch, BASE, CNN, DEVICE, write


def test():
    n = dx.PRE_FRAMES + 52
    data=dict(classes=ex.CLASSES,geometry=dict(n_fft=dx.N_FFT,sr=dx.SR,hop=dx.HOP,n_frames=n,pre_frames=dx.PRE_FRAMES))
    def make(model):
        return run.build("steel", model, data, ex.OVERRIDES).to(DEVICE)
    base=make(BASE).frontend
    grid=base.freqs.clamp_min(20).log2()
    mask=torch.ones((4,n),device=DEVICE)
    mask[:,:dx.PRE_FRAMES]=0
    x=torch.ones((4,n,len(grid)),device=DEVICE)
    z=torch.rand_like(x)
    log={}
    for model in (*run.PANEL_READOUTS, "P8_frozen", CNN):
        net=make(model)
        logits=net(z,mask)
        logits.square().sum().backward()
        assert torch.isfinite(logits).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        if model not in run.PANEL_READOUTS:
            continue
        front=net.frontend
        normal=front(z,mask)
        err=(normal[:,:8]-base(z,mask)).abs().max().item()
        assert err<=1e-5 and torch.isfinite(front(x*0,mask)).all()
        changed=z.clone()
        changed[:,:dx.PRE_FRAMES]=125.
        torch.testing.assert_close(front(changed,mask),normal)
        torch.testing.assert_close(front(z*2,mask),normal,atol=2e-5,rtol=2e-5)
        flat=front(x,mask)[0,8:].tolist()
        if model not in ("Z12","Dup12"):
            assert max(map(abs,flat))<1e-4,flat
        if model in ("R12","Z12","D12"):
            u=grid-front.band.centre()[1].log2()
            lo,hi=[(-.5*((u-a)/.03)**2).exp() for a in (-.1,.1)]
            assert front(x*(hi+.01),mask)[0,9]>front(x*(lo+.01),mask)[0,9] if model!="D12" else True
            if model=="D12":
                assert abs(front(x*(hi+lo+.01),mask)[0,9])<1e-4
                assert front(x*(hi*torch.exp(-20*front.t[:,None])+lo+.01),mask)[0,9]<0
        if model.startswith("K"):
            u=grid-front.shape_op.centres()[1].log2()
            peak=(-.5*(u/.025)**2).exp()
            assert front(x*(1+peak),mask)[0,9]>0 and front(x*(1-.9*peak),mask)[0,9]<0
        log[model]=dict(flat=flat,original_max_error=err)
    write(DIAG/"合成测试.json",log)
    print("Synthetic checks passed",log,flush=True)


if __name__=="__main__":
    test()

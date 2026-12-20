from plan4_fit import run,torch,ex,OUT,write,read,digest
ops=run.ops

def test():
    torch.manual_seed(4100)
    result=dict(seed=4100)
    for dtype in [torch.float64,torch.float32]:
        fit=ops.SoftWindowFit(4,(.001,.03),(.03,.25),.005,.1,.005).to(dtype)
        with torch.no_grad():
            fit.start.log.add_(torch.arange(4)*.25)
            fit.length.log.sub_(torch.arange(4)*.2)
        t=torch.arange(52,dtype=dtype)*128/44100
        valid=(torch.rand(3,52)>.15).to(dtype)
        p=(torch.rand(3,52,13,dtype=dtype)+.2).requires_grad_()
        w=torch.rand(4,13,dtype=dtype).softmax(1).requires_grad_()
        def g(x,w=w,eps=1e-10):
            return fit(ops.log_power_trace(x,w,eps),t,valid)[0]
        def d(x,w=w):
            return fit(torch.einsum('btf,kf->bkt',x,w).log(),t,valid)[0]
        ref=sum(fit((p[:,:,i]+1e-10).log()[:,None],t,valid)[0]*w[:,i] for i in range(13))
        fast=g(p)
        params=[p,w,*fit.parameters()]
        errors=[]
        for i,(a,b) in enumerate(zip([ref,*torch.autograd.grad(ref.sum(),params)],
                                      [fast,*torch.autograd.grad(fast.sum(),params)])):
            torch.testing.assert_close(a,b,atol=1e-8 if dtype==torch.float64 else 1e-4,
                rtol=1e-7 if dtype==torch.float64 else (1e-4 if i else 1e-5))
            errors.append(float((a-b).abs().max().detach()))
        result[str(dtype)]=errors
        with torch.no_grad():
            for rate in (0,25):
                x=p[:,:1]*torch.exp(-rate*t[:,None])
                for name,y in [('G',g(x)),('D',d(x))]:
                    err=float((y+rate).abs().max())
                    result[f'{dtype}_{name}_expected_{-rate}']=err
                    assert err<1e-4
            if dtype==torch.float64:
                gain=torch.rand(13,dtype=dtype)+.05
                pair=torch.exp(-t[:,None]*torch.tensor([10,70]))
                eq=torch.full((4,2),.5,dtype=dtype)
                vals=[]
                for h in ([10,1],[1,10]):
                    x=(pair*torch.tensor(h))[None].expand(3,-1,-1)
                    assert (g(x,eq,0)+40).abs().max()<1e-8
                    vals.append([float(d(x,eq)[0,0]),float(g(x,eq,0)[0,0])])
                result['two_bins_D_G']=vals
                assert abs(vals[0][0]-vals[1][0])>1
                for k,v in dict(nonflat_G=g(p*gain,w,0)-g(p,w,0),flat_D=d(p*3)-d(p),flat_G=g(p*3,w,0)-g(p,w,0)).items():
                    result[k]=float(v.abs().max())
                    assert result[k]<=1e-8
        for k,x in dict(silence=p*0,cut=p*(torch.arange(13)<7),noise=p+10,
                        agc=p*torch.exp(8*t[:,None])).items():
            y=g(x)
            grad=torch.autograd.grad(y.sum(),[x,w,*fit.parameters()])
            assert all(torch.isfinite(z).all() for z in [y,*grad])
            result[str(dtype)+k]=float((y-g(p)).abs().max().detach())
    geom=dict(n_frames=68,n_fft=1024,pre_frames=16,sr=44100,hop=128)
    x=torch.rand(5,68,513)
    v=torch.ones(5,68)
    v[:,:16]=0
    base=run.SteelDPF(run.config('steel','route_0',ex.OVERRIDES),4,**geom)
    for m in run.PANEL4:
        net=run.SteelDPF(run.config('steel',m),4,**geom).eval()
        if net.frontend.reliable:
            net.frontend.template=torch.ones(513)/513
            net.frontend.ratio=.001
        z=net.frontend(x,v)
        err=float((base.frontend(x,v)[:,4:]-z[:,4:]).abs().max().detach())
        assert err<=1e-5
        z.retain_grad()
        net.head(z).sum().backward()
        off=net.head.keep==0
        assert not z.grad[:,off].any()
        assert not net.head.mlp[0].weight.grad[:,off].any()
        for param in net.frontend.parameters():
            assert torch.isfinite(param.grad).all() and not param.grad[off[:4]&off[4:]].any()
        assert torch.equal(net.head(z),net.head(z+off*1000))
        result[m]=dict(E_error=err,mask_gradient_zero=True)
    assert digest(OUT/'训练前.md')==read(OUT/'推导版本.json')['sha256']
    write(OUT/'算子测试.json',result)
    print(result)
if __name__=='__main__':
    test()

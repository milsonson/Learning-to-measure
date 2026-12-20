"""Replay archived L8 or reproduce frozen heads, then intervene without refitting."""
from plan5_base import *
from plan5_mechanism import contrasts
import sys
HERE=D/'readout_comparison'
MODELS=['L8','F8','P8']

def replay(a,m,s,h):
    j=paired(m,s,h)
    tr,te=f.indices(a,h)
    rows=j['predictions']
    if m=='L8':
        net=f.restore(a,j)
    else:
        new,net=run.train_fold('steel',j['model'],a.data,tr,te,seed=s,epochs=40,
            frontend_lr=0.,device=f.p.DEVICE,overrides=ex.OVERRIDES,
            track_test_history=False,keep_singleton_tail=True)
        assert [(r['id'],r['prediction']) for r in new['predictions']]==[(r['id'],r['prediction']) for r in rows]
    net.eval()
    with torch.no_grad():
        def features(ii):
            return net.frontend(a.data['x'][ii].float(),a.data['fit_mask'][ii].float())
        train=torch.cat([features(q) for q in np.array_split(tr,20)]).cpu().numpy().astype(float)
        x=np.array([r['readings'] for r in rows])
        base=np.array([r['logits'] for r in rows])
        batch={'base':x}
        for kind,idx in [('D',[0]),('E',[4]),('DE',[0,4])]:
            for k in range(3):
                for pct in [25,50,75,100]:
                    batch[f'{kind}_{k+1}_{pct}']=contrasts(x,train.mean(0),[i+k for i in idx],'contrast',1-pct/100)
        inputs=torch.tensor(np.concatenate(list(batch.values())),dtype=torch.float32,device='cuda')
        logits=torch.cat([net.head(u) for u in inputs.split(2048)]).cpu().numpy().reshape(len(batch),len(x),4)
        assert np.isfinite(logits).all()
        np.testing.assert_allclose(logits[0],base,rtol=1e-5,atol=1e-5)
        assert [C[i] for i in logits[0].argmax(1)]==[r['prediction'] for r in rows]
        df=pd.DataFrame(logits.argmax(2).T,columns=batch.keys())
        df.insert(0,'truth',[C.index(r['target']) for r in rows])
        df.insert(0,'id',[r['id'] for r in rows])
        return df,abs(logits[0]-base).max()

if __name__=='__main__':
    m=sys.argv[1]
    assert m in MODELS
    HERE.mkdir(exist_ok=True)
    a=s4.session()
    frames=[]
    for s,h in FOLDS:
        start=perf_counter()
        df,err=replay(a,m,s,h)
        print(m,s,h,err,round(perf_counter()-start,2),flush=True)
        frames.append(df.assign(seed=s,shape_id=h,max_error=err))
    pd.concat(frames).to_csv(HERE/(m+'.csv.gz'),index=False)

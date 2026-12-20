from plan8_net import *
from threadpoolctl import threadpool_limits
def main(op):
    if op in ('stats','report','verify'):
        import plan8_stats as st
        getattr(st,op)()
        return
    if op!='preflight':checked()
    a=data7()
    if op=='preflight':
        preflight(a,dict(cpu=cpu_tests(a),sinc=sinc_tests()))
        return
    if op in ('first','classical'):classical(a,[H] if op=='first' else G)
    if op in ('first','heads'):heads(a,ORDER[:1] if op=='first' else ORDER)
    if op in ('first','neural'):
        if op=='neural':paired(42,H)
        timings=[]
        for s,h in ORDER[:1] if op=='first' else ORDER:
            for m in NN:neural(a,m,s,h)
            timings.append(paired(s,h))
            if len(timings) in (1,3,27):
                save(O/'审计'/f'{len(timings)}折.json',dict(time=now(),models=NN,timings=timings,remaining=np.median(timings[:3],0).sum()*(27-len(timings))))
if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):main(sys.argv[1])

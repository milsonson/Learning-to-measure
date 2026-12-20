"""Batch six command entry point. From experiments/steel_dataset_search."""
from steel4_base import *
import argparse,subprocess,time

def parallel(inner,first,workers=3):
    verify_lock(True)
    if inner:
        import steel4_inner as inn
        sh=read(AUD/'内层首折.json')['shared']
        files=[inn.compact(m,g,h,sh) for m,g,h in inn.jobs(sh)]
    else:
        files=[path(m,s,h) for m in NEW for s,h in (FOLDS[:1] if first else FOLDS[1:])]
    def done():return sum(p.exists() for p in files)
    base=done()
    start=perf_counter()
    script='steel4_inner.py' if inner else 'steel4_fit.py'
    tasks=[subprocess.Popen([sys.executable,'-X','utf8','-u',str(D/script),str(i),str(workers),*(['pilot'] if first else [])],cwd=D) for i in range(workers)]
    while True:
        codes=[p.poll() for p in tasks]
        n=done()
        eta=(len(files)-n)*(perf_counter()-start)/(n-base)/60 if n>base else None
        print(now(),'total',len(files),'reused',base,'new',n-base,'failed workers',sum(c not in (0,None) for c in codes),'ETA min',round(eta,1) if eta is not None else '-',flush=True)
        if None not in codes:break
        time.sleep(20)
    assert all(c==0 for c in codes) and n==len(files),codes

def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['preflight','matrix','audit','mechanisms','report','verify'])
    opt=a.add_mutually_exclusive_group()
    opt.add_argument('--first',action='store_true')
    opt.add_argument('--resume',action='store_true')
    args=a.parse_args()
    op=args.action
    if op=='preflight':preflight()
    elif op=='matrix':
        assert args.first or args.resume
        parallel(False,args.first)
    elif op=='audit':
        from steel4_audit import audit
        audit()
    elif op=='mechanisms':
        from steel4_mechanism import mechanisms
        mechanisms()
    elif op=='report':
        from steel4_report import report
        report()
    else:
        from steel4_verify import verify
        verify()
if __name__=='__main__':main()

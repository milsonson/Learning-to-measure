"""Isolated selector. No model or panel imports."""
import csv,json,hashlib
from datetime import datetime
from pathlib import Path
from steel4_select import pick,tests
D=Path(__file__).resolve().parent
N=D/'plan6/嵌套'
LOCK=N/'选择锁.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def calculate():
    src=D/'plan5/protocol.json'
    assert sha(src)=='8623d3a66e9743f1a09db7f1670e8e64842c00aca50a52fb9c022fc8b918fc97'
    p=json.loads(src.read_text(encoding='utf-8-sig'))
    data=N/'内层计数.csv'
    groups={g:[] for g in p['shapes']}
    with data.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f)
        assert next(reader)==['g','h','candidate','truth','correct','n']
        for g,h,m,c,x,n in reader:
            groups[g].append((g,h,m,c,int(x),int(n)))
    assert all(len(v)==480 for v in groups.values())
    results={g:pick(g,p,v) for g,v in groups.items()}
    return dict(protocol=sha(src),counts=sha(data),code=sha(Path(__file__)),scoring=sha(D/'steel4_select.py'),
        tests=tests(p),results=results,sha=hashlib.sha256(json.dumps(results,sort_keys=True).encode()).hexdigest())
def validate():
    j=json.loads(LOCK.read_text(encoding='utf8'))
    assert j.pop('time') and j==calculate()
    return j['results']
if __name__=='__main__':
    if not LOCK.exists():
        q=calculate()
        tmp=LOCK.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(time=datetime.now().astimezone().isoformat(),**q),indent=2),encoding='utf8')
        tmp.rename(LOCK)
    assert len(validate())==9
    print('9 selections locked',sha(LOCK))

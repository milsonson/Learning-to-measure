from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
OUT=D/'diagnostics/plan4'
SNAP=OUT/'original'
PARENT=D/'diagnostics/plan3/封存清单.json'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,j):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(j,ensure_ascii=False,allow_nan=False),encoding='utf8')
    t.replace(p)
def verify():
    a=read(OUT/'scopes/归档核对.json')
    assert digest(PARENT)==a['parent_sha256']=='057b6ccb55279e157d3ff4e97ca8948357aa7f564f51c2206fce81a64c239093'
    files=read(PARENT)['sha256']
    assert len(files)==1177
    for f,h in files.items():
        p=ROOT/f
        if f.endswith('.py'):
            q=SNAP/f
            if not q.exists():
                assert digest(p)==h,f
                q.parent.mkdir(parents=True,exist_ok=True)
                q.write_bytes(p.read_bytes())
            p=q
        assert digest(p)==h,f
    assert digest(D/'plan4_scopes.py')==a['source_sha256']
    for k,v in a['files'].items():
        assert digest(OUT/'scopes'/(k+'.csv'))==v['sha256']
    print('verified 1177 + scopes')
if __name__=='__main__':
    verify()

"""Pure exact scoring. No access to any fitted models or outer data."""
from fractions import Fraction
from itertools import product
def average(v):
    v=list(v)
    if not v: raise ValueError('empty')
    return sum(v,Fraction())/len(v)

def fraction(x,n):
    if type(x)!=int or type(n)!=int or not 0<=x<=n or not n:raise ValueError((x,n))
    return Fraction(x,n)

def menus(protocol):
    ns=protocol['nested']
    frozen=[f'route_{i}/frozen' for i in ns['frozen']]
    learned=[f'route_{i}/learned' for i in ns['learned']]
    return dict(joint=frozen+learned,frozen=frozen,learned=learned,
                same6=[f'route_{i}/learned' for i in ns['frozen']])
def pick(g,protocol,rows):
    """rows is the single outer shape's partition, with six columns only."""
    sets=menus(protocol)
    shapes=[k for k in protocol['shapes'] if k!=g]
    classes=protocol['classes']
    counts={};sizes={}
    for outer,h,m,c,x,n in rows:
        if outer!=g or (h,m,c) in counts:raise ValueError('wrong partition or duplicate')
        if sizes.setdefault((h,c),n)!=n:raise ValueError('denominator mismatch')
        counts[h,m,c]=fraction(x,n)
    if set(counts)!=set(product(shapes,sets['joint'],classes)):raise ValueError('incomplete grid')
    score={m:average(counts[h,m,c] for h,c in product(shapes,classes)) for m in sets['joint']}
    result={}
    for name,menu in sets.items():
        order=sorted(menu,key=score.get,reverse=True)
        a,b=order[:2]
        result[name]=dict(first=a,second=b,order=order,gap=str(score[a]-score[b]),
             ties=[m for m in order if score[m]==score[a]])
    return dict(scores={m:str(v) for m,v in score.items()},choices=result)
def tests(p):
    gs=p['shapes']
    g=gs[0]
    a,b,*rest=menus(p)['joint']
    def simulated(g,case):
        out=[]
        for m in [a,b,*rest]:
            for i,(h,c) in enumerate(product([v for v in gs if v!=g],p['classes'])):
                n=[100,10][i%2]
                x=0
                if case=='reverse':
                    if m==a and i%2==0:x=80
                    if m==b and i%2:x=9
                if case=='near':
                    n=100000
                    x=1 if m==b and i==0 else 0
                out.append((g,h,m,c,x,n))
        return out
    rows=simulated(g,'reverse')
    assert sum(r[-2] for r in rows if r[2]==a)>sum(r[-2] for r in rows if r[2]==b)
    result=pick(g,p,rows)
    assert result['choices']['joint']['first']==b
    assert pick(g,p,simulated(g,'tie'))['choices']['joint']['first']==a
    near=pick(g,p,simulated(g,'near'))
    assert near['choices']['joint']['first']==b and round(float(Fraction(near['scores'][b]))*100,2)==0
    try:pick(g,p,rows[:-1])
    except ValueError:pass
    else:raise AssertionError('accepted missing cell')
    partitions={g:rows,gs[1]:simulated(gs[1],'near')}
    for external in [None,{a:0,b:1},{a:1,b:0}]:
        partitions[gs[1]].reverse()
        assert pick(g,p,partitions[g])==result
    return ['reverse','exact_tie','display_tie','missing_rejected','outer_blind','partition_isolation']

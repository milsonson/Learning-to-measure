"""Stage 20: immutable pairing and measurement definitions."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import supplement4_fit as s4
from supplement4_fit import f,ex,run,D,ROOT,PANEL,C,SHAPES,FOLDS,np,torch,read,write,rel,digest,Path,json,perf_counter
import pandas as pd
from collections import Counter
OUT=D/'plan5'
PLAN=ROOT/'钢板四分类_第五批_物理机制与路线验证_执行计划.md'
SUP=D/'supplement4/新增文件哈希.json'
PARAM=OUT/'预设.json'
P8={(int(r['seed']),r['shape']):ROOT/r['file'] for r in s4.csvrows(s4.INDEX) if r['config']=='mix_c/P8'}
OLD=['F8','P8','learn_bands','learn_windows','L8']
NEW={'lr0001':(.0001,.5),'lr0003':(.0003,.5),'lr003':(.003,.5),'lr01':(.01,.5),'p025':(.001,.25),'p075':(.001,.75)}
LR=['F8','lr0001','lr0003','L8','lr003','lr01']
INIT=['p025','L8','p075']
SEEDS=list(ex.SEEDS)
FC={h:run.coincidence_hz(float(h)*.001) for h in C}
FREQ=np.fft.rfftfreq(1024,1/44100)
def pin():
    assert digest(SUP)=='393599f10b0648626d73d535114560bb5a727404d602dc95f72e870464347d63'
    s4.check_lock()
    for p,h in read(SUP)['sha256'].items():
        assert digest(ROOT/p)==h,p
def frozen():
    pin()
    s4.frozen()
    s4.check_pair()
def table(name,df):
    path=OUT/(name+'.csv')
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    pd.DataFrame(df).to_csv(temp,index=False,encoding='utf-8-sig')
    temp.replace(path)
def csv(name):
    return pd.read_csv(OUT/(name+'.csv'),dtype={'thickness':str,'target':str,'prediction':str})
def settings(m):
    return NEW.get(m,(0 if m in ['F8','P8'] else .001,.5))
def folder(m):
    return OUT/'results_mix_c/common_window/4n'/('p%03d'%round(settings(m)[1]*100))/m
def path(m,s,h):
    if m=='P8':return P8[s,h]
    if m in OLD:return s4.target(m,s,h)
    return folder(m)/f'seed_{s}'/h/'result.json'
def paired(m,s,h):
    j=read(path(m,s,h))
    assert j['seed']==s and j['fold']==h and j['epochs']==40 and j['frontend_lr']==settings(m)[0]
    assert j['fold_training_ids_sha256']==f.hash_ids(f.ids(h))
    assert j['fixed_panel']==f.p.MAN['fingerprint'] and j['training_fingerprint']==read(s4.LOCK)['pool']
    ids=[i for i in PANEL if PANEL[i]['shape']==h]
    assert [(v['id'],v['target']) for v in j['predictions']]==[(i,PANEL[i]['thickness']) for i in ids]
    assert j['n']==len(ids) and j['n_correct']==sum(v['prediction']==v['target'] for v in j['predictions'])
    return j
def frame(j):
    df=pd.DataFrame(j['predictions'])
    for k in ('shape','recording','device','cohort'):
        df[k]=[PANEL[i][k] for i in df.id]
    df['seed']=j['seed']
    df['ok']=df.prediction==df.target
    return df
def panel(m):
    df=pd.concat([frame(paired(m,*k)) for k in FOLDS],ignore_index=True)
    assert len(df)==6216 and not df.duplicated(['seed','id']).any()
    return df
def macro(df):
    g=df.groupby(['seed','shape','target']).ok.agg(['mean','size'])
    assert len(g)==108 and g['size'].groupby(level=[1,2]).nunique().max()==1
    val=g['mean'].groupby(level=0).mean().mean()*100
    assert abs(val-df.groupby(['shape','target']).ok.mean().mean()*100)<1e-10
    return val
def prereg():
    frozen()
    plan=dict(version=1,plan=digest(PLAN),parents={rel(k):digest(k) for k in [s4.OLD,SUP,s4.LOCK]},
      known='开发已观察 L8 三四带交点 12.384 kHz、±5% 内 26/27。薄弱格 110x70/0.8、150x100/1.0。1.0 同时低于两邻厚度 D 差 2/9、E 差 6/9。',
      prior='薄板吻合频率随厚度倒数缩放，合理的中心、宽度和时间界，带能量与对数衰减，三种带形和压缩候选。标签训练、留板形等权评价。物理常数限定范围，常规训练不逐带监督理论位置。P8 单列。已有经验参与候选设计，无使用者实验。',
      models=NEW,seeds=SEEDS,classes=C,beta=[.25,.1,.5,0],plateau=.95,hit=.05,near_oct=1/24,
      acoustic_ms=[[10,40],[40,90],[90,145]],background='前9有效帧至少3，背景可靠仅指时间覆盖；饱和按原切片满刻度样点诊断',
      smoothing='等Hz原分辨率与1/24 oct网格，±1/48 oct均值，无外推。左右局部斜率按log2频率，宽带去趋势用±0.4 oct内直线。',
      scale='0.70–1.30；左右±[.05,.25]oct；三厚度循环错置两向，共用1.0尺度，偏移±.15 oct。对比取完整共同支持，0.5仅绝对频率或固定尺度。曲线离散为逐位置三厚度标准差均值。',
      common_window='共用初始10ms起点、200ms长度和150ms有效帧',
      synthetic='衰减率和能量基准取训练读数中位数，过渡幅度取四分位差，正反过渡、无过渡、纯倾斜',
      interventions='原单位BN前；相邻12/23/34，各D/E/DE，差与均值向训练均值收缩、完全相同、交换。等范数对照以每片34带同操作同类读数的BN扰动范数为基准，沿各自方向缩放。训练标准化欧氏近邻，排除同录音后95分位；5段训练供体，固定42按未动读数与共同水平匹配，不足标缺。',
      lambdas=[.75,.5,.25,0],primary=.5,primary_metric='1.0、0.8有符号成对logit间隔原减新，分别平均再等权',
      aggregation='每种子内切片→源录音均值→格内录音等权→三种子→九板形；分类唯一总分每种子36格等权再平均；未知会话不补，缺测不删分类片。区间按板形配对重抽10000次种子42。')
    if PARAM.exists():assert read(PARAM)==json.loads(json.dumps(plan))
    else:write(PARAM,plan)
def preflight():
    prereg()
    a=s4.session()
    assert f.p.MAN['fingerprint']=='f84305ec5c3a838d02388341ba5e2c9859f64c2a482870d38edde053f8195180'
    assert a.fps['mix_c']=='2463ca7920ffeedc5c5dfde2e05e4603b917683b32147764701434ab65e5d42e'
    assert list(PANEL)==a.data['ids'] and len(P8)==27
    orig=s4.csvrows(f.OUT/'scopes/样本归属.csv')
    assert all(all(q[k]==v for k,v in r.items()) for q,r in zip(orig,PANEL.values(),strict=True))
    pool=Counter((PANEL[i]['shape'],PANEL[i]['thickness'],PANEL[i]['cohort']) for i in f.POOL)
    assert sum(v for k,v in pool.items() if k[-1]=='shared')==1742
    assert pool['110x70','0.8','old_only']==53 and pool['110x70','1.0','new_only']==67
    assert sum(v for k,v in pool.items() if k[:2]==('150x100','1.0'))==103
    hashes={i:r.get('sha256') or ex.file_hash(r['path']) for i,r in a.rows.items()}
    for h in SHAPES:
        f.indices(a,h)
        assert not {hashes[i] for i in f.ids(h)}&{hashes[i] for i in PANEL if PANEL[i]['shape']==h}
    audit=[]
    for s,h in FOLDS:
        t=perf_counter()
        j=paired('L8',s,h)
        assert j['feature_order']==f.SLOTS
        net=f.restore(a,j)
        rows=f.trace(net,a.data,f.indices(a,h)[1])
        diff={}
        for k in ['readings','standardised','logits']:
            x,y=[np.array([q[k] for q in z]) for z in (rows,j['predictions'])]
            np.testing.assert_allclose(x,y,atol=1e-5,rtol=1e-5)
            diff[k]=float(abs(x-y).max())
        assert all(all(x[k]==y[k] for k in ['id','prediction','target']) for x,y in zip(rows,j['predictions'],strict=True))
        audit.append(dict(seed=s,shape=h,seconds=perf_counter()-t,**diff))
        if len(audit)==1:print(audit[0],flush=True)
    scores={m:macro(panel(m)) for m in OLD}
    assert [round(x,2) for x in scores.values()]==[84.04,84.12,88.45,84.26,88.97]
    print(scores)
    write(OUT/'预检.json',dict(complete=True,env=a.identity,environment=a.env,score=scores,audit=audit,
        data=f.p.MAN['fingerprint'],pool=a.fps['mix_c'],settings=digest(PARAM)))
if __name__=='__main__':preflight()

"""Explicit, single-batch scoring. All manifest paths are relative to paths.steel_dir()."""
from supplement4_fit import *
from collections import Counter,defaultdict
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from functools import lru_cache
from device_data import file_hash

V=OUT/'independent'
dx=f.p.dx
CELLS=[h+'/'+c for h in SHAPES for c in C]
def require(ok,why):
    if not ok:
        raise ValueError(why)
def cell(q):
    return q['shape']+'/'+q['thickness']
def locate(name):
    base=dx.paths.steel_dir().resolve()
    path=(base/name).resolve()
    require(not Path(name).is_absolute() and path.is_relative_to(base) and path.is_file(),name)
    return path
def historical():
    base=dx.paths.steel_dir()
    rec=csvrows(INVENTORY)
    old={q['recording'] for q in rec}|set(PANEL)
    for row in csvrows(D.parent/'recordings_by_device.csv'):
        raw=base/row['source_dir']/Path(row['source_path']).name
        old.add(file_hash(raw))
        if row['sibling_transcode'] and raw.with_suffix('.wav').exists():
            old.add(file_hash(raw.with_suffix('.wav')))
    roots={p for folders in dx.paths.steel_datasets().values() for p in folders}
    for root in [*roots,base/'test_recordings',base/'pretest_out']:
        require(root.is_dir(),str(root))
        for p in root.rglob('*.wav'):
            old.update([file_hash(p),p.stem])
    return old

def inspect(rows,old):
    require(rows,'无成员，不能评分')
    seen=set()
    relations={}
    sessions=defaultdict(set)
    for r in rows:
        require(all(r.get(k,'').strip() for k in FIELDS if k not in ['transcode_of','onset_frame','norm_peak']),'缺少必填字段')
        require(r['purpose']=='independent','跨用途或未声明用途')
        require(not r['transcode_of'],'转码副本须在锁定前去重')
        require(r['shape'] in SHAPES,'未知板形')
        require(r['thickness'] in C and r['device'] in ('A','B'),'厚度或设备无效')
        require(not old.intersection(r[k] for k in ['recording','sample_id','event','source_sha256','clip_sha256','session']),'历史重叠')
        if r['onset_frame'] or r['norm_peak']:
            require(int(r['onset_frame'])>=0 and 0<float(r['norm_peak'])<float('inf'),'无效对齐参数')
        for key in [('sample',r['sample_id']),('clip',r['clip_sha256']),('flash',r['event'],r['device'])]:
            require(key not in seen,'重复切片、转码或同设备重复闪光')
            seen.add(key)
        for key,fields in dict(recording=['source_sha256','session','device','plate'],
                               source_sha256=['recording'],plate=['shape','thickness'],
                               event=['session','plate','purpose'],batch=['provenance_sha256']).items():
            val=tuple(r[k] for k in fields)
            require(relations.setdefault((key,r[key]),val)==val,'来源或真值冲突')
        sessions[cell(r)].add(r['session'])
    counts=Counter(cell(r) for r in rows)
    return {k:dict(n=counts[k],sessions=sorted(sessions[k])) for k in CELLS}

def mock():
    r={k:'example' for k in FIELDS}
    r.update(transcode_of='',onset_frame='',norm_peak='',shape=SHAPES[0],thickness=C[0],device='A',
             event='event1',purpose='independent',sample_id='i1',recording='r1')
    coverage=inspect([r],set())
    assert sum(not x['n'] for x in coverage.values())==35
    result={'missing':35}
    for name,edit in [('duplicate',{}),('cross_use',dict(device='B',purpose='training')),
                      ('unknown',dict(shape='unregistered')),('transcode',dict(transcode_of='r1'))]:
        try:
            inspect([r,dict(r,**edit)],set())
        except ValueError as exc:
            result[name]=str(exc)
        else:
            raise AssertionError(name)
    try:
        inspect([r],{'event1'})
    except ValueError as exc:
        result['overlap']=str(exc)
    assert 'overlap' in result
    return result

def replay():
    frozen()
    check_pair()
    a=session()
    counts=[]
    for s,h in FOLDS:
        j=read(target('L8',s,h))
        net=f.restore(a,j)
        _,te=f.indices(a,h)
        pred=f.trace(net,a.data,te)
        assert all(all(x[k]==y[k] for k in ('id','target','prediction')) for x,y in zip(pred,j['predictions'],strict=True))
        np.testing.assert_allclose([r['logits'] for r in pred],[r['logits'] for r in j['predictions']],atol=1e-5,rtol=1e-5)
        counts.append(sum(v['target']==v['prediction'] for v in pred))
    assert sum(counts)==5402
    inventory=csvrows(INVENTORY)
    outside=[q for q in inventory if int(q['n_panel'])==0]
    assert len(inventory)==124 and len(outside)==11
    report=dict(protocol=digest(LOCK),validation_code=digest(Path(__file__)),folds=len(counts),
        technical_replay_only=True,correct=sum(counts),n=3*len(PANEL),mock=mock(),
        inventory=len(inventory),outside=Counter(q['status'] for q in outside),
        evidence='recordings_inventory.md §§1、3.4；第三批协议 §8.3；第三、四批封存清单。没有独立会话、板号、事件与全程未参与开发的整批用途证明。',
        status='独立验证待数据，尚未评分')
    write(OUT/'开发回放.json',report)
    print(report,flush=True)

def validate(manifest):
    frozen()
    check_lock()
    rows=csvrows(manifest)
    require(rows and set(rows[0])==set(FIELDS),'请使用完整清单模板，空表不评分')
    coverage=inspect(rows,historical())
    checked={}
    for r in rows:
        for k in ['source','clip','provenance']:
            path=locate(r[k])
            if path not in checked:
                checked[path]=file_hash(path)
            require(checked[path]==r[k+'_sha256'],f'{k} 散列不符')
    for batch in {q['batch'] for q in rows}:
        part=[r for r in rows if r['batch']==batch]
        evidence=read(locate(part[0]['provenance']))
        require(evidence['batch']==batch and evidence['registered_at'] and evidence['reviewer'] and
                evidence['source_record'] and evidence['independent_session'] is True and
                evidence['no_prior_use'] is True and evidence['no_event_overlap'] is True and
                evidence['originals_only'] is True and sorted(evidence['sample_ids'])==sorted(r['sample_id'] for r in part),
                '缺少独立性、转码关系或全批用途证明')
    return rows,dict(manifest_sha256=digest(manifest),protocol=digest(LOCK),code=digest(Path(__file__)),
                     coverage=coverage,n=len(rows),expected=len(rows)*3)

def prepare(rows):
    rec=[]
    for r in rows:
        q=dict(path=locate(r['clip']),sample_id=r['sample_id'],shape=r['shape'],label=r['thickness'],sha256=r['clip_sha256'])
        if r['onset_frame']:
            q.update(onset_frame=int(r['onset_frame']),norm_peak=float(r['norm_peak']))
        rec.append(q)
    with TemporaryDirectory() as tmp,patch.object(dx.paths,'spec_cache',return_value=Path(tmp)/'spec.pt'):
        raw=dx.load_spectrograms(f.p.DEVICE,'sealed_supplement4',rec)
    assert raw['sample_ids']==[r['sample_id'] for r in rows]
    data=run.steel_common_window(dict(x=raw['spec'],mask=raw['mask'],ids=raw['sample_ids'],classes=C,
        group=[r['shape'] for r in rows],y=torch.tensor([C.index(r['thickness']) for r in rows]),
        geometry=dict(sr=dx.SR,n_fft=dx.N_FFT,hop=dx.HOP,n_frames=dx.N_FRAMES,pre_frames=dx.PRE_FRAMES)))
    for k in ('x','mask','fit_mask'):
        data[k]=data[k].cuda()
    require(torch.isfinite(data['x']).all() and data['x'].shape[1:]==(68,513),'谱图无效')
    return SimpleNamespace(data=data)

def metrics(rows,preds):
    by_id={r['sample_id']:r for r in rows}
    expected={(s,i) for s in ex.SEEDS for i in by_id}
    assert len(preds)==len(expected) and {(q['seed'],q['id']) for q in preds}==expected
    def tally(group):
        result={}
        for q in preds:
            r=by_id[q['id']]
            assert q['target']==r['thickness'] and q['prediction'] in C
            v=result.setdefault(group(q,r),dict(correct=0,n=0))
            v['correct']+=int(q['target']==q['prediction'])
            v['n']+=1
        return result
    cells=tally(lambda q,r:cell(r))
    rec=tally(lambda q,r:r['recording'])
    return dict(**tally(lambda q,r:'all')['all'],by_seed=tally(lambda q,r:str(q['seed'])),
        cells=cells,worst=sorted(cells,key=lambda k:cells[k]['correct']/cells[k]['n'])[:3],
        missing=sorted(set(CELLS)-set(cells)),sessions=tally(lambda q,r:r['session']),
        devices=tally(lambda q,r:r['device']),all_wrong=[k for k,v in rec.items() if not v['correct']],
        confusion={c:{d:sum(q['target']==c and q['prediction']==d for q in preds) for d in C} for c in C},
        note='同片三种子判定相关，同板新录音只支持跨场次，缺格不外推，独立成绩不参加开发排序。')

def independent(action,manifest):
    rows,info=validate(manifest)
    print('coverage',info)
    if action=='check':
        return
    test=read(OUT/'开发回放.json')
    require(test['protocol']==digest(LOCK) and test['validation_code']==digest(Path(__file__)) and
            test['correct']==5402 and test['folds']==27 and test['mock']['missing']==35,'先完成技术回放')
    batch=V/'lock.json'
    if action=='lock' and not batch.exists():
        prepare(rows)
        V.mkdir(exist_ok=True)
        with batch.open('x',encoding='utf8') as fp:
            json.dump(dict(info=info,rows=rows),fp,ensure_ascii=False)
    require(read(batch)==dict(info=info,rows=rows),'已锁定其他成员或配置')
    if action=='lock':
        return
    output=V/'predictions.json'
    summary=V/'summary.json'
    if summary.exists():
        prior=read(summary)
        assert prior['sha256']==digest(output) and prior['metrics']==metrics(rows,read(output))
        print('verified saved independent run')
        return
    try:
        if not output.exists():
            a=prepare(rows)
            preds=[]
            for s,h in FOLDS:
                idx=np.flatnonzero(np.array(a.data['group'])==h)
                if not len(idx):
                    continue
                part=V/'pending'/f'{s}_{h}.json'
                if not part.exists():
                    net=f.restore(a,read(target('L8',s,h)))
                    write(part,[dict(seed=s,**r) for r in f.trace(net,a.data,idx)])
                preds.extend(read(part))
            write(output,preds)
        write(summary,dict(sha256=digest(output),metrics=metrics(rows,read(output))))
        print(read(summary))
    except Exception as exc:
        write(V/'error.json',dict(type=type(exc).__name__,reason=str(exc)))
        raise
    for part in (V/'pending').glob('*.json'):
        part.unlink()


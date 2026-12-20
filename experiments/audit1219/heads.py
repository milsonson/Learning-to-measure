from pathlib import Path
import json,gzip,os,shutil,pandas as pd
O=Path(__file__).resolve().parent
os.chdir(O.parents[1])
B=Path('experiments/steel_dataset_search')
I=O/'input'
src=pd.read_csv('output/钢板1965复核/来源.csv')
src=src[src.model.isin(['L8_refit_mlp','L8_refit_lin','route_1','route_9'])]
assert len(src)==108
src.to_csv(I/'sources.csv',index=False)
with gzip.open(I/'heads.gz','wt') as f:
 for l in src.itertuples():
    j=json.loads(Path(l.file).read_text('utf8'))
    if 'head' in j:head=j['head'];mu=j['mean']
    else:
        head={k[5:]:v for k,v in j['state'].items() if k.startswith('head.')}
        mu=json.loads((B/f'plan8/读数/L8/{l.seed}/{l.shape}/audit.json').read_text('utf8'))['mean']
    print(json.dumps([l.model,l.seed,l.shape,head,mu,[[r['id'],r['readings'],r['logits']] for r in j['predictions']]]),file=f)
for m in ['L8','F8']:
 pd.read_csv(B/f'readout_comparison/{m}.csv.gz')[['id','seed','base','D_3_50','DE_2_50']].to_csv(I/f'{m}.csv',index=False)
for p in ['plan7/log/钢板拟合.csv','plan7/log/增益检查.csv','plan7/log/反例.csv','plan6/机制/干预逐格.csv','plan8/分类头/干预.csv']:
 shutil.copy(B/p,I)

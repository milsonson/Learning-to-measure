"""只读既有预测和数值表。无模型导入、训练或推理。"""
from pathlib import Path
import pandas as pd,numpy as np,json,itertools
O=Path(__file__).resolve().parent
R=O.parents[1]
b=R/'experiments/steel_dataset_search'
def write(x,n):
 x.to_csv(O/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
p=pd.read_csv(R/'data/manifests/panel.csv',dtype=str).set_index('id')
t=set(read(b/'diagnostics/plan4/训练池.json')['ids']['mix_c'])
assert p.index.is_unique and len(p)==2072 and t==set(p.index[p.training=='1']) and len(t)==1965
g=['100sq','110x70','150sq','150x100','180x120','200x80','210sq','210x140','280x130'];c=['0.5','0.8','1.0','1.5']
mask=p.index.isin(t)
assert set(p.loc[~mask,'shape'])=={'110x70'}
write(p.loc[~mask].reset_index().groupby(['shape','target','source']).size().reset_index(name='切片数'),'排除录音')
truth=np.array([c.index(i) for i in p.target])
groups=np.array([g.index(i) for i in p['shape']])*4+truth
keep=[np.ones(len(p),bool),mask]
W=[np.array([(groups==k)&m for k in range(36)],float) for m in keep]
W=[a/a.sum(1)[:,None]*100 for a in W]
data={};meta={};files=[]
for d in ['plan3','plan4','supplement4','plan5','plan6','plan7','plan8','plan8_extra','']:
 for folder in (b/d).glob('results_*'):
  if d and d!='plan3' and folder.name!='results_mix_c':continue
  for f in folder.glob('**/result.json'):
   name=f.parts[-4]; seed=int(f.parts[-3][5:]);h=f.parts[-2]
   if not d and folder.name in ['results_band_fixed','results_window_fixed']:continue
   if h not in g: continue
   m={'route_0_frozen':'F8','P8_frozen':'P8','panel_cnn':'CNN'}.get(name,name)
   if not d or folder.name!='results_mix_c':m=(d or 'history')+'/'+folder.name[8:]+'/'+name
   j=read(f);r=j['predictions']
   assert len(r)==len(set(x['id'] for x in r)) and set(x['id'] for x in r)==set(p.index[p['shape']==h]),f
   v=data.setdefault(m,{}).setdefault(seed,np.full(len(p),-1,dtype=np.int8))
   for x in r:
    i=p.index.get_loc(x['id']);assert v[i]==-1 and c[truth[i]]==x['target']
    v[i]=c.index(x['prediction'])
   assert sum(x['target']==x['prediction'] for x in r)==j['n_correct']
   lr=j.get('frontend_lr',0);src=j.get('source_lr',0)
   mode='学习 '+str(lr) if lr else ('学习 '+str(src)+' 后冻结 0' if src else '冻结/固定 0')
   if name=='panel_cnn':mode='无物理前端'
   if m in ('learn_bands','learn_windows'):mode=('仅频带' if m=='learn_bands' else '仅时间窗')+'学习 0.001'
   meta[m]=(d or 'history',mode)
   files.append([m,seed,h,str(f.relative_to(R))])
write(pd.DataFrame(files,columns=['model','seed','shape','file']),'来源')
print(len(files),len(data),flush=True)
pred={m:np.array([a[s] for s in sorted(a)]) for m,a in data.items()}
assert all(x.min()>=0 for x in pred.values())
assert np.array_equal(pred['L8'],pred['history/mix_c/route_0'])
ok={m:a==truth for m,a in pred.items()}
ok['D_or_E']=ok['D4only']|ok['E4only']
meta['D_or_E']=('plan4','学习 0.001，事后真值择优')
sc={};summary=[];cells=[];seeds=[];cm=[]
for m,a in ok.items():
 ss=np.array([a.astype(float)@w.T for w in W])
 sc[m]=ss.mean(1).reshape(2,9,4)
 x,y=sc[m].mean((1,2))
 row=[m,*meta[m],len(a),x,y,y-x]
 for k,v in enumerate(sc[m]):
  i,j=np.unravel_index(v.argmin(),v.shape)
  row+=[100*a[:,keep[k]].mean(),v.min(),g[i]+'/'+c[j],*v.mean(0)]
  for s,z in zip(sorted(data.get(m,data['L8'])),ss[k]):
   seeds.append([m,[2072,1965][k],s,z.mean()])
  if m in ('L8','F8','P8','band_stats','CNN','L8__svm','band_stats__svm'):
   for j in range(4):
    z=(W[k]@(pred[m]==j).mean(0)).reshape(9,4).mean(0)
    for q in range(4):cm.append([m,[2072,1965][k],c[q],c[j],z[q]])
 summary.append(row)
 for i,h in enumerate(g):
  for j,u in enumerate(c):
   z=sc[m][:,i,j]
   cells.append([m,h,u,*[int(((groups==4*i+j)&mask0).sum()) for mask0 in keep],*z,z[1]-z[0]])
cols=['model','来源','前端及峰值lr','种子数','原2072','新1965','变化pp']+[k+n for k in ['原','新'] for n in ['按片','最低','最低格',*c]]
df=pd.DataFrame(summary,columns=cols)
write(df,'总表');write(pd.DataFrame(cells,columns=['model','shape','target','原n','新n','原召回','新召回','变化pp']),'逐格')
write(pd.DataFrame(seeds,columns=['model','范围','seed','宏召回']),'逐种子')
write(pd.DataFrame(cm,columns=['model','范围','真实','预测','百分比']),'混淆')

def key(m):
 if '/' not in m:return m
 n,k=m.split('/')
 n+=('_frozen' if k=='frozen' else '')
 return {'route_0':'L8','route_0_frozen':'F8'}.get(n,n)
for rel in ['plan5/评测/总表','plan6/普通/总表','plan8/统计/主结果','plan8_extra/统计/主分']:
 for r in pd.read_csv(b/(rel+'.csv')).to_dict('records'):
  m=key(r.get('model',r.get('candidate')))
  assert abs(sc[m][0].mean()-r['score'])<1e-7,m
idx=np.random.default_rng(42).integers(9,size=(20000,9))
sign=np.array(list(itertools.product([-1,1],repeat=9)))
pairs=[]
for d in ['plan7','plan8','plan8_extra']:
 for r in pd.read_csv(b/d/'统计/配对.csv').to_dict('records'):
  if d=='plan7' and (r['scope']!='steel mix_c P' or r['family']=='S4'):continue
  l,h=key(r['left']),key(r['right'])
  v=(sc[l]-sc[h]).mean(2)
  assert abs(v[0].mean()-r.get('estimate',r.get('delta')))<1e-6,(l,h)
  x=v[1];lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
  prob=lambda z:(np.abs(sign@z)>=abs(z.sum())-1e-9).mean()
  if pd.notna(r.get('p')):assert abs(prob(v[0])-r['p'])<1e-7
  pairs.append(dict(family=r.get('family','extra'),left=l,right=h,old=v[0].mean(),new=x.mean(),lo=lo,hi=hi,wins=sum(x>1e-9),ties=sum(abs(x)<1e-9),losses=sum(x<-1e-9),p=prob(x),old_holm=r.get('holm'),**dict(zip(g,x))))
pa=pd.DataFrame(pairs)
for fam,q in pa.groupby('family'):
 if fam in ('description','extra'):continue
 z=q.sort_values('p');pa.loc[z.index,'holm']=np.minimum(1,np.maximum.accumulate(z.p.to_numpy()*np.arange(len(z),0,-1)))
write(pa,'板形配对')
trans=[]
for l,h in [('L8','D_or_E'),('L8','band_stats'),('L8','F8'),('L8__svm','band_stats__svm')]:
 for k,w in enumerate(keep):
  a=ok[l][:,w];f=ok[h][:,w]
  trans.append([l,h,w.sum(),(a&~f).sum(),(~a&f).sum(),(a&f).sum(),(~a&~f).sum(),(pred[l][:,w]==pred[h][:,w]).mean()*100 if h in pred else None])
write(pd.DataFrame(trans,columns=['左','右','范围','仅左对','仅右对','都对','都错','预测一致率']),'互补')
dec=pd.concat([pd.read_csv(f) for f in (b/'plan8_extra/衰减').glob('*/[0-9]*/*.csv.gz') if '-curve' not in f.name])
assert dec.model.notna().all()
assert len(dec)==2072*3*2*4
assert np.allclose(dec.Vy,dec.Vr+dec.D**2*dec.Vt)
dec['R2']=1-dec.Vr/dec.Vy;dec['negative']=100*(dec.D<0);dec['absD']=dec.D.abs();dec['err']=abs(np.sqrt(dec.Vy/dec.Vt)-dec.absD)
res=[]
for n,x in [(2072,dec),(1965,dec[dec.id.isin(t)])]:
 a=x.groupby(['model','shape','seed','target','source','id'])[['R2','negative','absD','err']].mean()
 for col in ['id','source','seed']:a=a.groupby([k for k in a.index.names if k!=col]).mean()
 a=a.groupby('model').mean()
 gr=['model','shape','seed','band']
 z=x.groupby(gr+['target','source'])[['S','absD','mu','E']].mean().reset_index()
 rho=[]
 for k,v in z.groupby(gr):
  mat=v[['S','absD','mu','E']].rank().corr()
  rho.append([k[0],mat.loc['S','absD'],mat.loc['mu','E']])
 a=a.join(pd.DataFrame(rho,columns=['model','S_D','mu_E']).groupby('model').median())
 a['范围']=n;res.append(a.reset_index())
assert abs(res[0].set_index('model').loc['band_stats','R2']-.85878588784)<1e-8
write(pd.concat(res),'衰减分解')
# H1/H2 的存档预测及有界影响
it=pd.read_csv(b/'plan6/机制/干预逐格.csv',dtype={'target':str})
rows=[]
for m,z in it.groupby('candidate'):
 model=key(m)
 for test,target,metric in [('D_3_50','0.8','to1.0'),('DE_2_50','1.0','delta')]:
  a=z[(z.test==test)&(z.target==target)]
  assert len(a)==27
  low=[];high=[]
  for _,r in a.iterrows():
   if r['shape']!='110x70':low.append(r[metric]);high.append(r[metric]);continue
   w=(p['shape']=='110x70').values&(p.target==target).values
   old=pred[model][sorted(data[model]).index(r.seed)]==2
   base=(old&w&mask).sum();extra=(old&w&~mask).sum();ns=(w&mask).sum();ne=w.sum()-ns
   net=round(r[metric]*r.n/100)
   # 删除行中转入目标标签数不超过原来非该标签数，转出数不超过原有该标签数
   low.append(max(-base,net-(ne-extra))*100/ns)
   high.append(min(ns-base,net+extra)*100/ns)
  exact=np.nan
  if model in ['L8','F8']:
   x=pd.read_csv(b/('readout_comparison/'+model+'.csv.gz'))
   x=x[x.truth==c.index(target)].copy()
   x['change']=100*((x[test]==2).astype(int)-(x.base==2).astype(int))
   def eff(y):return y.groupby(['shape_id','seed']).change.mean().mean()
   assert abs(eff(x)-a[metric].mean())<1e-6
   exact=eff(x[x.id.isin(t)])
   assert np.mean(low)-1e-6<=exact<=np.mean(high)+1e-6
  rows.append([m,test,target,metric,a[metric].mean(),exact,np.mean(low),np.mean(high)])
write(pd.DataFrame(rows,columns=['路线','干预','厚度','指标','原pp','新精确pp','新保守下界','新保守上界']),'读数干预')

# 内层计数仅给出两格的总正确数。由剩余容量计算所有可行的最优候选。
root=b/'plan6/嵌套'
rank=pd.read_csv(root/'内层排序.csv')
locks=pd.read_csv(root/'外折.csv')
menus={'joint':list(rank.candidate.unique())}
menus['frozen']=[m for m in menus['joint'] if m.endswith('/frozen')]
menus['learned']=[m for m in menus['joint'] if m.endswith('/learned')]
menus['same6']=[m.replace('frozen','learned') for m in menus['frozen']]
nest=[]
for h in g:
 ranges={}
 for r in rank[rank.g==h].itertuples():
  l=u=r.inner
  if h!='110x70':
   folder=root/'拟合'/r.candidate.replace('/learned','').replace('/frozen','_frozen')
   fs=[f for f in folder.glob('*.json') if set(f.stem.split('__'))=={h,'110x70'}]
   assert len(fs)==1
   counts=read(fs[0])['scores']['110x70']['cells']
   for cat,n in [('0.8',53),('1.0',67)]:
    a,N=counts[cat]
    l+=100/32*(max(0,a-(N-n))/n-a/N)
    u+=100/32*(min(n,a)/n-a/N)
  ranges[r.candidate]=(l,u)
 for menu,ms in menus.items():
  cut=max(ranges[m][0] for m in ms)
  poss=[m for m in ms if ranges[m][1]>=cut-1e-8]
  orig=locks[(locks.g==h)&(locks.menu==menu)].iloc[0]
  def outer(m):
   return float((W[1]@dataok(m))[4*g.index(h):4*g.index(h)+4].mean())
  def dataok(m):return (data[key(m)][42]==truth).astype(float)
  scores=[outer(m) for m in poss]
  nest.append([menu,h,orig.candidate,orig.outer,outer(orig.candidate),len(poss),' '.join(poss),min(scores),max(scores)])
nx=pd.DataFrame(nest,columns=['menu','shape','旧选择','旧外测','沿用旧选择仅换外测','可能数','未排除候选','新下界','新上界'])
write(nx,'嵌套界限')
print(nx.groupby('menu').mean(numeric_only=True))
# R² 只存到逐格。每格给各源录音等权，利用 R²∈[0,1] 约束剩余均值。
z=pd.read_csv(b/'plan7/log/钢板拟合.csv',dtype={'target':str})
res=[]
for (name,expr),a in z.groupby(['layout','expr']):
 l=u=a.R2.mean()
 for _,r in a[(a['shape']=='110x70')&a.target.isin(['0.8','1.0'])].iterrows():
  n=p.loc[mask&(p['shape']=='110x70')&(p.target==r.target),'source'].nunique()
  N=r.recordings
  assert N==p.loc[(p['shape']=='110x70')&(p.target==r.target),'source'].nunique()
  l+=(max(0,(N*r.R2-(N-n))/n)-r.R2)/108
  u+=(min(1,N*r.R2/n)-r.R2)/108
 res.append([name,expr,a.R2.mean(),l,u])
write(pd.DataFrame(res,columns=['布局','表达','原R2','新下界','新上界']),'功率拟合界限')
print(res)

# 只汇总已存逐片衰减谱与设备字段，不读 WAV。
ac=b/'plan5/声学'
info=pd.read_csv(ac/'逐片覆盖.csv',dtype={'thickness':str}).set_index('sample_id').loc[p.index]
assert info.recording.nunique()==113
devices=[]
for m in ['L8','F8','band_stats','CNN','third_DE','L8__svm','band_stats__svm']:
 for w in keep:
  for dev in ['A','B']:
   z=w&(info.device==dev).values
   devices.append([m,w.sum(),dev,z.sum(),ok[m][:,z].mean()*100])
write(pd.DataFrame(devices,columns=['模型','范围','设备','片数','按片正确率']),'设备分层')
freq=pd.read_csv(ac/'逐片原分辨率.csv.gz')
freq=freq[freq.measure=='decay'].set_index('id').drop(columns='measure').loc[p.index]
fr=np.array(freq.columns,float)
assert np.allclose(fr,np.fft.rfftfreq(1024,1/44100))
fc=343**2/(2*np.pi*np.sqrt(1.93e11/(12*8000*(1-.29**2)))*.001)
xx=2**(np.arange(-12,10)/24)
xx=xx[xx*fc/.8*2**(.15+1/48)<fr[-1]]
ref=pd.read_csv(ac/'对照.csv')
scores=[]
for w in keep:
 for sm in (0,1):
  for ctrl,factor in [('true',1),('shift-',2**-.15),('shift+',2**.15)]:
   a=[]
   for h in c[1:]:
    z=w&(info.thickness==h).values
    lines=freq[z].groupby([info['shape'],info.recording]).mean().groupby(level=0).mean().mean().values
    grid=xx*fc*factor/float(h)
    if sm: y=np.array([lines[abs(np.log2(fr.clip(1)/u))<=1/48].mean() for u in grid])
    else:y=np.interp(grid,fr,lines)
    a.append(y)
   spread=np.std(a,axis=0).mean()
   if w.sum()==2072:
    old=ref[(ref.subset=='all')&(ref.measure=='decay')&(ref.smooth==sm)&(ref.control==ctrl)].spread.iloc[0]
    assert abs(spread-old)<1e-4,(spread,old)
   scores.append([w.sum(),sm,ctrl,spread])
write(pd.DataFrame(scores,columns=['范围','平滑','理论位置','跨厚度离散度']),'声学对齐')
print(scores,devices[:4])


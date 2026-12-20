from plan5_base import *
from plan5_geometry import weights
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#283c49','text.color':'#1e3340',
    'axes.titleweight':'bold','font.size':10,'figure.constrained_layout.use':True})
COL=['#38598c','#008677','#c7512d','#885197']
NOTE='并集 36 格等权 · 种子 42 / 7 / 123 · 前端学习峰值 lr 1e-3'
def save(name):
    out=OUT/(name+'.png')
    out.parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(out.with_suffix('.tmp'),format='png',dpi=165,bbox_inches='tight')
    out.with_suffix('.tmp').replace(out)
    plt.close()
def geometry():
    w=np.stack([weights(paired('L8',s,h)['frontend_learned']) for s,h in FOLDS])
    fig,axs=plt.subplots(2,1,figsize=(10,7))
    ax=axs[0]
    for i in range(4):
        q1,med,q3=np.quantile(w[:,i],[.25,.5,.75],axis=0)
        ax.plot(FREQ/1000,med,label=f'带 {i+1}',color=COL[i])
        ax.fill_between(FREQ/1000,q1,q3,alpha=.15,color=COL[i])
    for h in C[1:]:
        c=FC[h]/1000
        ax.axvline(c,color='#536877',lw=1,ls=':')
        ax.text(c,.96,h+' mm',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
    ax.set(xlim=(3.5,21),xlabel='频率 / kHz',ylabel='归一化离散权重',ylim=(0,w.max()*1.15))
    ax.legend(loc='upper right',frameon=False)
    ax=axs[1]
    g=csv('几何/带对')
    for i,m in enumerate(['F8','P8','learn_bands','L8']):
        u=g[(g.epoch==40)&(g.pair==3)&(g.model==m)]
        t=u.groupby('beta').contrast_gap.quantile([.25,.5,.75]).unstack()
        ax.plot(t.index,t[.5],marker='o',color=COL[i],label=m)
        ax.fill_between(t.index,t[.25],t[.75],color=COL[i],alpha=.12)
    ax.set(xticks=[0,.1,.25,.5],xticklabels=['阶跃','.10','.25','.50'],xlabel='过渡宽度 / oct',ylabel='三四带反差之差（1.0 减 0.8）')
    ax.legend(ncol=2,frameon=False);ax.grid(axis='y',alpha=.15)
    fig.suptitle('L8 实际权重与过渡模型  |  27 折中位数及四分位区间\nF8、P8 冻结 lr 0，学习前端峰值 lr 1e-3')
    save('几何/权重与平滑')
def intervention():
    u=csv('判别/总表')
    u=u[(u.type=='physical')&(u.kind=='DE')]
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,(field,label) in zip(axes,[('primary','有符号间隔损失'),('delta_pp','等权分变化 / 百分点'),('outlier_pct','异常输入 / %')]):
        for i in range(3):
            for mode in ['contrast','level']:
                t=u[(u.pair==i+1)&(u['mode']==mode)].sort_values('lambda',ascending=False)
                start=0 if field!='outlier_pct' else u[u.type=='original'][field].iloc[0] if (u.type=='original').any() else csv('判别/总表').query("type=='original'")[field].iloc[0]
                ax.plot([0,*list(1-t['lambda'])],[start,*t[field]],color=COL[i],marker='o' if mode=='contrast' else None,
                        ls='-' if mode=='contrast' else '--',label=f'{i+1}–{i+2} '+('反差' if mode=='contrast' else '水平'))
        ax.set(xlabel='削弱比例',ylabel=label,xticks=[0,.25,.5,.75,1])
        ax.axvline(.5,ls=':',color='#89989a')
        ax.grid(axis='y',alpha=.15)
    axes[0].legend(ncol=2,fontsize=8,frameon=False)
    fig.suptitle('L8 固定头 · D 与 E 联合干预  |  '+NOTE)
    save('判别/反差与水平')
    data=csv('判别/板形读数')
    fig,axes=plt.subplots(1,2,figsize=(10,4.7))
    for ax,key,label in zip(axes,['D','E'],['D4 − D3 / (1/s)','E4 − E3']):
        for i,prefix in enumerate(['original','common']):
            t=data.pivot(index='shape',columns='target',values=prefix+key).loc[:,list(C)]
            x=np.arange(4)+.12*(i-.5)
            for row in t.to_numpy():ax.plot(x,row,color=COL[i],alpha=.16,lw=1)
            ax.plot(x,t.mean(0),color=COL[i],marker='o',lw=2,label=['原窗','同窗'][i])
        ax.set(xticks=np.arange(4),xticklabels=C,xlabel='厚度 / mm',ylabel=label)
        ax.legend(frameon=False);ax.grid(axis='y',alpha=.15)
    fig.suptitle('L8 录音等权 · 细线为板形，粗线为九板形均值 · 前端学习峰值 lr 1e-3')
    save('判别/同窗')

def controls():
    d=csv('声学/板形两侧')
    d=d[(d.subset=='all')&(d.measure=='decay')&(d.smooth==0)&(d.control=='true')]
    g=csv('声学/留一板形')
    g=g[(g.subset=='all')&(g.measure=='decay')&(g.smooth==0)]
    fig,axes=plt.subplots(1,2,figsize=(11,4.9))
    for i,h in enumerate(C[1:]):
        v=d[d.thickness==h].set_index('shape').loc[SHAPES]
        axes[0].scatter(v['diff'],np.arange(9)+(i-1)*.19,s=30,c=COL[i],label=h+' mm')
    axes[0].axvline(0,ls=':',c='#647386')
    axes[0].set(yticks=range(9),yticklabels=SHAPES,xlabel='右减左 / (1/s)',title='理论尺度两侧的衰减斜率差')
    axes[0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.14),fontsize=8,frameon=False)
    axes[0].invert_yaxis()
    names=['true','fixed','cycle+','cycle-','shift-','shift+']
    for i,k in enumerate(names):
        sub=g[g.control==k]
        vals=sub[sub['drop']!='none'].spread
        axes[1].scatter(vals,np.full(len(vals),i),color='#b8c9d1',s=25)
        axes[1].scatter(sub[sub['drop']=='none'].spread,i,marker='D',s=55,c=COL[2] if i==0 else COL[0])
    axes[1].set(yticks=range(6),yticklabels=['理论尺度','固定 12.638 kHz','循环错置 +','循环错置 −','偏移 −0.15 oct','偏移 +0.15 oct'],
                xlabel='三厚度曲线离散度 / (1/s)  ·  越小越集中',title='菱形为全量，浅色点为逐一去掉板形')
    axes[1].invert_yaxis()
    for ax in axes:ax.grid(axis='x',alpha=.17)
    fig.suptitle('原分辨率衰减斜率 · 录音等权，板形等权')
    save('声学/板形对照')
def heat(m):
    mat=csv('评测/分层')
    mat=mat[(mat.model==m)&(mat.level=='shape+target')].pivot(index='shape',columns='target',values='score').loc[SHAPES,list(C)]
    cm=csv('评测/混淆')
    cm=cm[cm.model==m].set_index('target').loc[list(C),list(C)]
    fig,axes=plt.subplots(1,2,figsize=(9,5.4))
    for ax,t,title in zip(axes,[mat,cm],['逐格召回率 / %','真实厚度分行，预测厚度分列 / %']):
        ax.imshow(t,aspect='auto',cmap='Blues',vmin=0,vmax=100)
        ax.set(xticks=range(4),xticklabels=C,yticks=range(len(t)),yticklabels=t.index,title=title)
        for (i,j),v in np.ndenumerate(t.to_numpy()):
            ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>=60 else '#253947')
    fig.suptitle(f'{m} · 并集 36 格等权 · 种子 42 / 7 / 123 · '+('学习峰值 lr '+str(settings(m)[0]) if settings(m)[0] else '冻结 lr 0'))
    save('评测/'+m)
def scan():
    mat=csv('评测/分层')
    rates=mat[mat.level=='seed'].pivot(index='model',columns='seed',values='score').loc[LR]
    b=csv('几何/单带');g=csv('几何/带对')
    t=b[(b.beta==.25)&(b.epoch==40)]
    u=g[(g.beta==.25)&(g.pair==3)&(g.epoch==40)]
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    x=np.arange(len(LR))
    for i,s in enumerate(SEEDS):
        axes[0].plot(x,rates[s],color=COL[i],alpha=.75,lw=1,marker='o',label=f'种子 {s}')
    axes[0].plot(x,rates.mean(1),color='#172b38',lw=2,label='三种子均值',marker='D')
    axes[0].legend(ncol=4,frameon=False,fontsize=9);axes[0].set_ylabel('36 格等权分 / %');axes[0].margins(y=.3)
    for i,(v,k,label) in enumerate([(t[t.band==3],'centre','带 3'),(u,'cross','交点'),(t[t.band==4],'centre','带 4')]):
        z=v.groupby('model')[k].quantile([.25,.5,.75]).unstack().loc[LR]/1000
        axes[1].plot(x,z[.5],color=COL[i],marker='o',label=label)
        axes[1].fill_between(x,z[.25],z[.75],color=COL[i],alpha=.12)
        for j,s in enumerate(SEEDS):
            axes[1].scatter(x+(j-1)*.06,v[v.seed==s].groupby('model')[k].median().loc[LR]/1000,color=COL[i],s=10,alpha=.7)
    axes[1].axhline(FC['1.0']/1000,color='gray',ls=':',label='1.0 mm 理论值')
    axes[1].legend(ncol=4,frameon=False,fontsize=9)
    axes[1].set(ylabel='频率 / kHz',xticks=x,xticklabels=['冻结 0','1e-4','3e-4','1e-3','3e-3','1e-2'],xlabel='前端峰值学习率（分类头 3e-3）')
    for ax in axes:
        ax.axvline(.5,ls='--',lw=.7,color='gray');ax.grid(axis='y',alpha=.16)
    fig.suptitle('route_0 · 并集 36 格等权 · p050  |  末轮频率中位数及四分位区间')
    save('评测/学习率')
    fig,axes=plt.subplots(1,3,figsize=(11,4.5),sharey=True)
    for ax,m in zip(axes,INIT):
        q=g[(g.beta==.25)&(g.pair==3)&(g.model==m)].pivot(index=['seed','shape'],columns='epoch',values='cross')/1000
        for row in q.to_numpy():ax.plot([0,40],row,color='#568ea5',lw=1,alpha=.33)
        ax.plot([0,40],q.median(),color='#233d51',lw=2.5)
        ax.axhspan(FC['1.0']*.00095,FC['1.0']*.00105,color='#d88751',alpha=.13)
        ax.axhline(FC['1.0']/1000,color='#ae4427',ls=':')
        ax.set(xticks=[0,40],xticklabels=['初始','末轮'],title=m)
    axes[0].set_ylabel('第三与第四带交点 / kHz')
    fig.suptitle('三种起点 · 前端学习峰值 lr 1e-3 · 细线为 27 折，阴影为理论值 ±5%')
    save('几何/起点')
if __name__=='__main__':geometry();intervention()

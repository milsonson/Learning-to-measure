from plan8_stats import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#9baab2','text.color':'#183746','axes.labelcolor':'#183746','axes.titleweight':'bold','font.size':10})
navy,red,green,gold,gray='#22567a','#bf4b38','#007b70','#a87513','#637584'
def finishfig(fig,name,note):
    path=O/'图'/(name+'.png')
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.text(.02,.02,note,fontsize=9,color=gray)
    fig.tight_layout(rect=(0,.075,1,.99))
    fig.savefig(path,dpi=165,bbox_inches='tight')
    plt.close(fig)
def figures():
    t=df('主结果').set_index('model')
    v=df('逐板形').pivot(index='shape',columns='model',values='recall').loc[G]
    fig,ax=plt.subplots(figsize=(10,5.5))
    for i,(m,col) in enumerate(zip([*A,'leaf44',W],[gold,green,gray,navy])):
        ax.bar(np.arange(9)+(i-1.5)*.2,v.L8-v[m],width=.19,color=col,label=m)
    ax.axhline(0,color=gray,lw=.8)
    ax.set_xticks(range(9),G)
    ax.set_title('同一板形上，L8 相对外部方法的召回率差值',loc='left',pad=14)
    ax.set_ylabel('L8 减对照（百分点）')
    ax.legend(ncol=4,frameon=False)
    finishfig(fig,'外部','L8 和 leaf44 为归档，sinc44 为新增，均学习 lr 1e-3、三种子。peak8 和 third_DE 为新增固定特征 lr 0，各一份。')
    fig,ax=plt.subplots(figsize=(9,4.8))
    z=np.array([[t.loc[m,'score'],*[t.loc[m+'__'+k,'score'] for k in HEADS]] for m in FR])
    ax.imshow(z,cmap='YlGnBu',aspect='auto',vmin=25,vmax=95)
    for (i,j),x in np.ndenumerate(z):ax.text(j,i,f'{x:.2f}',ha='center',va='center',color='white' if x>66 else '#163848',fontsize=12)
    ax.set_xticks(range(5),['原 MLP','最近类中心','逻辑回归','浅决策树','RBF-SVM'])
    ax.set_yticks(range(4),FR)
    ax.axvline(.5,color='white',lw=3)
    ax.set_title('同折清洁读数换头后的宏召回率（%）',loc='left',pad=12)
    finishfig(fig,'换头','左列为三种子归档。L8、band_stats 学习 lr 1e-3 后冻结 lr 0（三种子），F8、P8 冻结 lr 0（新头单份）。')
    g=df('配对').iloc[2:]
    fig,ax=plt.subplots(figsize=(10,5))
    for i,r in enumerate(g.itertuples()):
        col=green if i<3 else navy
        ax.plot([r.low,r.high],[i,i],lw=3,color=col)
        ax.scatter(r.estimate,i,color=col,s=50)
        ax.text(max(r.high+.3,3.5) if i==2 else r.high+.3,i,f'{r.estimate:+.4f}' if i==2 else f'{r.estimate:+.2f}',va='center')
    for x in range(4):ax.axvline(x,color=red if x==2 else gray,lw=1,ls='--' if x else '-',alpha=.7 if x in (0,2) else .35)
    ax.set_yticks(range(5),['C   原 L8 − 重训线性','C   重训 MLP − 重训线性','C   原 L8 − 重训 MLP','D   原 L8 − 联合线性','D   联合线性 − 固定线性'])
    ax.invert_yaxis();ax.margins(x=.17,y=.15)
    ax.set_title('九板形配对差与 95% 重抽区间',loc='left')
    ax.set_xlabel('左减右（百分点）    虚线为 1、2、3 pp 简化参考线，仅用于第 1、4 行')
    finishfig(fig,'简化','均为三种子。归档 L8 和新增联合线性学习 lr 1e-3，重训沿用已学 L8、固定线性沿用初始网格，均冻结 lr 0。')
    terms=pd.read_csv(O/'分类头/贡献.csv',dtype={'target':str})
    names=list(terms.loc[:,'D1':'E4'])
    z=terms.groupby(['target','shape','seed'])[names].mean().groupby('target').mean()
    g=df('干预摘要')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,5))
    for c,offset,col in [('0.8',-.2,navy),('1.0',.2,gold)]:
        ax.bar(np.arange(8)+offset,z.loc[c],.4,color=col,label=c+' mm')
    ax.set_xticks(range(8),names);ax.legend(frameon=False)
    ax.set_title('重训线性头的平均贡献');ax.set_ylabel('0.8 减 1.0 的 logit 差，按训练均值中心化')
    for i,(m,col) in enumerate(zip(['L8',M,L],[gray,green,navy])):
        sub=g[g.model==m].set_index(['task','metric'])
        bx.bar(np.arange(3)+.24*(i-1),[sub.loc[key,'estimate'] for key in [('H1','delta'),('H1','swap'),('H2','delta')]],.23,label=['原 L8','重训 MLP','重训线性'][i],color=col)
    bx.set_xticks(range(3),['H1  0.8 召回','H1  0.8 → 1.0','H2  1.0 召回'])
    bx.legend(frameon=False,ncol=3,fontsize=9);bx.margins(y=.22)
    bx.set_title('将带间差值向训练均值收缩一半');bx.set_ylabel('干预后减干预前（百分点）')
    for a in (ax,bx):a.axhline(0,lw=.7,color=gray)
    finishfig(fig,'干预','三种子。原 L8 归档学习 lr 1e-3，两种新增重训头共用同折已学前端并冻结 lr 0。各折频带位置可变。')
    g=df('训练')
    fig,ax=plt.subplots(figsize=(9,5))
    for m,col in zip(NN,[green,navy,red,gold,gray]):
        vals=g[g.model==m].loc[:,'loss_1':'loss_40'].values
        ax.plot(range(1,41),np.median(vals,0),label=m,color=col,lw=2)
        ax.fill_between(range(1,41),*np.percentile(vals,[25,75],axis=0),color=col,alpha=.08)
    ax.set_title('训练交叉熵的中位数与四分位范围',loc='left');ax.legend(frameon=False)
    ax.set_xlabel('轮次');ax.set_ylabel('交叉熵')
    finishfig(fig,'训练','新增配置各 27 折。joint_lin、sinc44 学习 lr 1e-3，其余冻结 lr 0。refit 两项冻结的是 L8 学习 lr 1e-3 的末轮前端。')
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
    init=Sinc().kernel().detach().numpy()
    responses=np.stack([valid(W,s,h)['response'] for s,h in ORDER])
    for ax,y,title in zip(axes,[abs(np.fft.rfft(init,8820)),np.median(responses,0)],['Mel 边界初始化','27 折末轮幅频响应中位数']):
        db=20*np.log10(np.maximum(y/y.max(1,keepdims=True),1e-4))
        im=ax.imshow(db,origin='lower',aspect='auto',extent=(0,22.05,.5,40.5),cmap='magma',vmin=-55,vmax=0)
        ax.set_title(title);ax.set_xlabel('频率（kHz）')
        fig.colorbar(im,ax=ax,label='相对峰值（dB）')
    axes[0].set_ylabel('原通道编号')
    finishfig(fig,'频响','新增 sinc44，前端学习 lr 1e-3，三种子。用 1,103 点核直接计算，频率间隔 5 Hz，保留原通道顺序。')

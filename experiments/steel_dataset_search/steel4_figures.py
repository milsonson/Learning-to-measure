"""Batch six figures, percentages refer to panel macro recalls."""
from steel4_base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import findfont
findfont('Microsoft YaHei',fallback_to_default=False)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,
    'text.color':'#183249','axes.labelcolor':'#183249','xtick.color':'#365166','ytick.color':'#365166',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False})
INK='#183249';TEAL='#08796e';BLUE='#41659a';RUST='#b84823';LIGHT='#e3eaee'
palette=LinearSegmentedColormap.from_list('sea',['#f4f7fa','#bfdfde','#62b3aa','#127874','#12314d'])
bands={'gaussian':'高斯','cosine':'升余弦','rectangle':'矩形'}
ops={'log':'log','sqrt':'sqrt','power':'幂','identity':'无压缩'}
names=dict(joint='联合选择',learned='九学习',frozen='六冻结',same6='六学习')
COND='学习前端峰值 lr 1e-3   /   冻结前端 lr 0   ·   并集 2,072 片   ·   9 板形 × 4 厚度等权'
def short(m):
    if m in names:return names[m]
    return f"R{index(m)}"+(' 冻' if frozen(m) else ' 学')
def desc(m):
    q=P['routes'][index(m)]
    return short(m)+'   '+bands[q['band']]+' / '+ops[q['compression']]
def frame(title,note,size):
    fig=plt.figure(figsize=size,facecolor='white')
    fig.text(.036,.95,title,fontsize=19,fontweight='bold',va='center')
    fig.text(.036,.898,note,fontsize=10.5,color='#486175',va='center')
    return fig
def save(fig,name):
    out=O/'图'/(name+'.png')
    out.parent.mkdir(exist_ok=True)
    tmp=out.with_suffix('.tmp')
    fig.savefig(tmp,format='png',dpi=160,facecolor='white')
    plt.close(fig)
    tmp.replace(out)
def board(t):
    fig=frame('十路线表现与同路线学习收益',COND+'   ·   种子 42 / 7 / 123 等权',(14,10))
    ax=fig.add_axes([.235,.078,.32,.73])
    y=np.arange(20)
    ax.set_yticks(y,[str(int(q['rank'])).rjust(2)+'    '+desc(q['candidate']) for q in t.to_dict('records')])
    ax.tick_params(length=0,pad=7)
    lo=max(0,t.score.min()-3)
    ax.set(xlim=(lo,t.score.max()+5),ylim=(19.6,-.7),xlabel='36 格等权召回率（%）')
    ax.set_title('普通矩阵   /   精确同分共享名次',loc='left',pad=16)
    for i,m,val in zip(y,t.candidate,t.score):
        color=BLUE if frozen(m) else TEAL
        ax.hlines(i,lo,val,color=LIGHT,lw=3)
        ax.scatter(val,i,s=46,color=color)
        ax.text(val+1.25,i,f'{val:.2f}',va='center',color=color)
    ax.grid(axis='x',alpha=.17)
    ax=fig.add_axes([.68,.078,.275,.73])
    x=t[t.state=='learned'].sort_values('learning_gain',ascending=False)
    ax.set_yticks(range(10),[f'R{index(m)}' for m in x.candidate])
    ax.set_title('同一路线   /   学习减冻结',loc='left',pad=16)
    ax.axvline(0,lw=1,c=INK)
    limit=max(abs(x.learning_gain).max(),1)*1.36
    ax.set(xlim=(-limit if x.learning_gain.min()<0 else -.6,limit),ylim=(9.6,-.7),xlabel='等权召回率差（百分点）')
    ax.tick_params(length=0)
    for i,v in enumerate(x.learning_gain):
        color=RUST if v<0 else TEAL
        ax.barh(i,v,height=.42,color=color)
        ax.text(v+np.sign(v)*limit*.035,i,f'{v:+.2f}',ha='right' if v<0 else 'left',va='center',color=color)
    save(fig,'十路线')
def heat(m):
    ns='嵌套' if m=='joint' else '普通'
    v=csv(ns+'/逐格');u=csv(ns+'/混淆')
    z=v[v.candidate==m].pivot_table(index='shape',columns='target',values='recall').loc[G,list(C)]
    cm=u[u.candidate==m].set_index('target').loc[list(C),list(C)]
    fig=frame(('联合嵌套' if m=='joint' else desc(m))+f'    {np.mean(z.to_numpy()):.2f}%',COND+('   ·   种子 42' if m=='joint' else '   ·   种子 42 / 7 / 123 等权'),(12,7))
    for k,(grid,box,title) in enumerate([(z,[.13,.105,.32,.665],'板形 × 真实厚度   /   召回率 %'),(cm,[.56,.235,.34,.45],'真实厚度 × 预测厚度   /   行占比 %')]):
        ax=fig.add_axes(box)
        im=ax.imshow(grid,vmin=0,vmax=100,cmap=palette,aspect='auto')
        ax.set_yticks(range(len(grid)),grid.index)
        ax.set_xticks(range(4),C)
        ax.tick_params(length=0,pad=7)
        ax.set_title(title,pad=14)
        ax.set_xlabel('预测厚度（mm）' if k else '真实厚度（mm）')
        for (i,j),x in np.ndenumerate(grid.to_numpy()):
            ax.text(j,i,f'{x:.1f}',ha='center',va='center',color='white' if x>60 else INK,fontsize=11)
    fig.colorbar(im,cax=fig.add_axes([.93,.235,.012,.45]))
    save(fig,'联合' if m=='joint' else model(m))
def nested():
    v=csv('嵌套/外折');st=csv('嵌套/总表')
    fig=frame('每次留出一种板形，内层重新选型',COND+'   ·   种子 42   ·   内层按 32 格选择',(14,8))
    ax=fig.add_axes([.11,.135,.41,.64])
    ax.set(xlim=(-.5,3.5),ylim=(8.5,-.5))
    ax.set_xticks(range(4),[names[k] for k in menus(P)])
    ax.set_yticks(range(9),G)
    ax.xaxis.tick_top();ax.tick_params(length=0,pad=10)
    for i,g in enumerate(G):
        for j,k in enumerate(menus(P)):
            m=v[(v.g==g)&(v.menu==k)].candidate.iloc[0]
            color=BLUE if frozen(m) else TEAL
            ax.add_patch(plt.Rectangle((j-.48,i-.47),.96,.94,fc=color,alpha=.13))
            ax.text(j,i,short(m),ha='center',va='center',color=color)
    fig.text(.11,.065,'每格为入选路线    学 = 学习    冻 = 冻结    R0 学 = L8',fontsize=10)
    ax=fig.add_axes([.655,.135,.295,.64])
    ax.set_title('外层结果与同种子固定参照（%）',pad=18)
    ax.set_yticks(range(len(st)),[short(m) for m in st.menu])
    ax.set_xlim(st.score.min()-1,st.score.max()+2)
    ax.invert_yaxis();ax.tick_params(length=0)
    for i,z in enumerate(st.score):
        color=TEAL if i==0 else BLUE if i<4 else INK
        ax.hlines(i,st.score.min()-1,z,lw=2,color=LIGHT)
        ax.scatter(z,i,s=65,c=color)
        ax.text(z+.24,i,f'{z:.2f}',va='center',color=color)
    ax.axhline(3.5,color=LIGHT)
    fig.text(.655,.064,'横线以下为固定配置，普通核心第一经事后选出。',fontsize=10)
    save(fig,'嵌套')
def mechanism():
    t=csv('机制/复核')
    fig=frame('削弱带间反差后，分类结果如何变化',COND.replace('   /   冻结前端 lr 0','')+'   ·   学习态   ·   三种子 42 / 7 / 123 等权',(13,6.5))
    for i,(title,hyp) in enumerate([('H1   第 3–4 带 D，真实 0.8 mm','H1'),('H2   第 2–3 带 D 与 E，真实 1.0 mm','H2')]):
        ax=fig.add_axes([.145+i*.48,.23,.315,.49])
        ax.set_title(title,pad=20)
        ax.set_ylim(2.52,-.55);ax.axvline(0,color=INK,lw=.9)
        ax.set_yticks(range(3),['R0 高斯\n已有参照','R1 升余弦','R9 矩形'])
        ax.tick_params(length=0,pad=9)
        rows=[t[(t.hypothesis==hyp)&(t.candidate==ALL[j])].iloc[0] for j in [0,2,18]]
        mx=max([abs(r.delta) for r in rows]+[abs(r['to1.0']) for r in rows]+[1])
        ax.set_xlim(-1.6*mx,1.45*mx if not i else .55*mx)
        for k,r in enumerate(rows):
            for pos,val,col in ([(k-.15,r.delta,RUST),(k+.15,r['to1.0'],TEAL)] if not i else [(k,r.delta,RUST)]):
                ax.barh(pos,val,color=col,height=.22)
                ax.text(val+(.04 if val>=0 else -.04)*mx,pos,f'{val:+.2f}',color=col,ha='left' if val>=0 else 'right',va='center')
            ax.text(.99,k-.35,f'下降 {r.neg}/9',transform=ax.get_yaxis_transform(),ha='right',fontsize=9)
        ax.set_xlabel('干预后减干预前（百分点）')
    fig.text(.145,.074,'橙色为真实类召回变化',color=RUST)
    fig.text(.41,.074,'绿色为 0.8 → 1.0 错向变化',color=TEAL)
    fig.text(.69,.074,'下降数按每种板形三种子平均计算',fontsize=10)
    save(fig,'干预')
def figures():
    t=csv('普通/总表')
    board(t)
    for m in dict.fromkeys([L8,*t[(t['rank']==1)|(t.core_rank==1)].candidate,'joint']):heat(m)
    nested();mechanism()


"""Third-panel figures derived from paired predictions and measured spectra."""
from collections import Counter
import csv
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
from plan3_fit import (DIAG, D, PANEL, SHAPES, ex, run, dx, write, read, MAN, BASE, M, SPECTRAL, path_of)
from plan3_score import GROUPS, KEYS

INK="#122e3a"
MUTED="#486271"
HEAT=LinearSegmentedColormap.from_list("recall",["#fff1cc","#e4f0e9","#83c8c2","#358c96","#10394c"])
DELTA=LinearSegmentedColormap.from_list("change",["#a43226","#f5b589","#f8f9f8","#82c9c5","#0a5962"])
SHAPE_ORDER=sorted(SHAPES,key=lambda s:("sq" not in s,int(s.split("x")[0].replace("sq",""))))
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"pdf.fonttype":42,"axes.edgecolor":"#b6c2c9",
                     "text.color":INK,"xtick.color":INK,"ytick.color":INK,"axes.labelcolor":INK})


def save(fig, name):
    for ext,dpi in [("png",185),("pdf",144)]:
        fig.savefig(DIAG/f"{name}.{ext}",dpi=dpi,facecolor="white")
    plt.close(fig)


def label(shape):
    return shape.replace("x","×") if "x" in shape else "×".join([shape[:-2]]*2)


def heatmaps(a,b,prefix=""):
    for groups,name in [(("A","B","合并"),"热图"),(("A",),"A"),(("B",),"B"),(("合并",),"合并"),(("变化",),"净变化")]:
        delta=name=="净变化"
        wide=len(groups)>1
        fig=plt.figure(figsize=(14.6 if wide else 6.7,8.2))
        grid=fig.add_gridspec(1,len(groups)+1,width_ratios=[1]*len(groups)+[.05],
                              left=.084 if wide else .18,right=.95 if wide else .89,
                              bottom=.17,top=.79,wspace=.13)
        title=a.name+("  相对  "+b.name if delta else "  ·  厚度召回率")
        fig.text(.5,.945,title,ha="center",fontsize=18 if wide else 14,weight="bold")
        fig.text(.5,.896,"固定开发面板   /   九折留一板形   /   "+("净增正确次数" if delta else "判对数与预测数"),ha="center",color=MUTED)
        for z,g in enumerate(groups):
            ax=fig.add_subplot(grid[z])
            ns=np.zeros((9,4),int)
            nums=ns.copy()
            for row,s in enumerate(SHAPE_ORDER):
                for col,c in enumerate(ex.CLASSES):
                    idx=GROUPS["sub"].get((s,c,g),set()) if g in ("A","B") else GROUPS["cell"][s,c]
                    ns[row,col]=len(idx)
                    nums[row,col]=len(idx&a.ok)-(len(idx&b.ok) if delta else 0)
            vals=nums if delta else np.divide(100.*nums,ns,out=np.zeros_like(ns,float),where=ns>0)
            cmap=(DELTA if delta else HEAT).with_extremes(bad="#e6eaed")
            lim=max(1,abs(nums).max()) if delta else 100
            img=ax.imshow(np.ma.masked_where(ns==0,vals),aspect="auto",cmap=cmap,vmin=-lim if delta else 0,vmax=lim)
            ax.set_yticks(range(9),[label(s) for s in SHAPE_ORDER] if not z else [""]*9)
            ax.set_xticks(range(4),ex.CLASSES)
            ax.set_xticks(np.arange(5)-.5,minor=True)
            ax.set_yticks(np.arange(10)-.5,minor=True)
            ax.tick_params(which="both",length=0,pad=7)
            ax.grid(which="minor",color="white",linewidth=1.3)
            ax.spines[:].set_visible(False)
            for row,col in np.ndindex(ns.shape):
                n,v=ns[row,col],nums[row,col]
                if not n:
                    ax.text(col,row,"—",ha="center",va="center",color=MUTED)
                    continue
                color="white" if (abs(vals[row,col])/lim > (.62 if delta else .73)) else INK
                ax.text(col,row-.12,f"{v:+d}" if delta else f"{100*v/n:.1f}%",ha="center",va="center",fontsize=11,weight="bold",color=color)
                ax.text(col,row+.20,f"{100*v/n:+.1f} pp" if delta else f"{v}/{n}",ha="center",va="center",fontsize=8,color=color)
            txt=f"全板净增 {nums.sum():+d} 次" if delta else f"{g}     {nums.sum()}/{ns.sum()}   {100*nums.sum()/ns.sum():.2f}%"
            ax.set_title(txt,pad=13,fontsize=12,weight="bold")
        bar=fig.colorbar(img,cax=fig.add_subplot(grid[-1]))
        bar.outline.set_visible(False)
        bar.ax.set_title("次" if delta else "%",fontsize=10)
        fig.text(.5,.095,"列表示真实厚度 (mm)      /      行表示板形 (mm)"+("" if delta else "      /      灰格无样本"),ha="center",fontsize=10)
        fig.text(.5,.05,f"{a.protocol}    ·    150 ms    ·    40 轮    ·    种子 42 / 7 / 123",ha="center",fontsize=9,color=MUTED)
        save(fig,prefix+name)


def focus_ids():
    return [i for i,r in PANEL.items() if r["shape"]=="110x70" and r["thickness"] in ("0.8","1.0","1.5")]


@torch.no_grad()
def fixed_focus():
    """Use the identical fixed grid and windows on all recordings, without fitting a classifier."""
    ids=focus_ids()
    rows={r["sample_id"]:r for ds in (ex.OLD,ex.NEW) for r in dx.scan_steel(ds)}
    assert dx.steel_fingerprint(list(rows.values()))==MAN["fingerprint"]
    cache=dx.load_spectrograms(torch.device("cpu"),"expanded_1211_fixed_panel",list(rows.values()))
    index={i:k for k,i in enumerate(cache["sample_ids"])}
    chosen=[index[i] for i in ids]
    data=run.steel_common_window(dict(x=cache["spec"][chosen],mask=cache["mask"][chosen],
               geometry=dict(sr=dx.SR,n_fft=dx.N_FFT,hop=dx.HOP,n_frames=dx.N_FRAMES,pre_frames=dx.PRE_FRAMES),
               classes=ex.CLASSES))
    x=data["x"].float()
    out={}
    for m in SPECTRAL:
        net=run.build("steel",m,data,ex.OVERRIDES).eval()
        out[m]=net.frontend(x,data["fit_mask"].float())[:,8:].numpy()
    f=net.frontend.freqs.numpy()/1000
    keep=(f>=7)&(f<=19)
    power=x[:,dx.PRE_FRAMES:].mean(1).numpy()[:,keep]
    db=10*np.log10(power/(power.sum(axis=1,keepdims=True)+1e-10)+1e-10)
    db=np.stack([np.convolve(np.pad(a,3,mode="edge"),np.ones(7)/7,mode="valid") for a in db])
    table={i:dict(spectrum=p.tolist(),**{m:out[m][j].tolist() for m in out}) for j,(i,p) in enumerate(zip(ids,db))}
    write(DIAG/"固定前端读数.json",dict(f=f[keep].tolist(),clips=table,panel=MAN["fingerprint"]))


def focus(a,b):
    fixed=read(DIAG/"固定前端读数.json")
    assert fixed["panel"]==MAN["fingerprint"]
    clips=fixed["clips"]
    ids=focus_ids()
    recs=sorted(set(PANEL[i]["recording"] for i in ids),key=lambda r:(r.split("_")[2],r))
    trained={}
    for m in SPECTRAL:
        for seed in ex.SEEDS:
            for p in read(path_of(M,m,seed,"110x70"))["predictions"]:
                if p["id"] in clips:
                    trained[m,seed,p["id"]]=p["readings"][8:]
    colors={"A":"#c76132","B":"#067b81"}
    fig=plt.figure(figsize=(16,10.5))
    grid=fig.add_gridspec(2,1,left=.12,right=.97,top=.88,bottom=.11,height_ratios=(1,2.1),hspace=.28)
    top=grid[0].subgridspec(1,3,wspace=.09)
    lims=[]
    axs=[]
    for z,h in enumerate(("0.8","1.0","1.5")):
        ax=fig.add_subplot(top[z])
        axs.append(ax)
        for rec in recs:
            rr=[i for i in ids if PANEL[i]["recording"]==rec]
            if PANEL[rr[0]]["thickness"]!=h:
                continue
            dev=PANEL[rr[0]]["device"]
            med=np.median([clips[i]["spectrum"] for i in rr],axis=0)
            lims+=list(med)
            special=rec=="1211_110x70_0.8_7"
            ax.plot(fixed["f"],med,lw=2.3 if special else 1.15,color="#532777" if special else colors[dev],alpha=.92)
        for h0 in (.8,1,1.5):
            ax.axvline(run.coincidence_hz(h0/1000)/1000,ls="--",color="#495258",lw=.9)
        ax.axvline(17,ls=":",color="#912926",lw=1.5)
        ax.set(xlim=(7,19),xticks=range(7,20,2))
        ax.set_title(f"{h} mm",weight="bold")
        if z:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("相对功率 (dB)")
        ax.spines[["top","right"]].set_visible(False)
    for ax in axs:
        ax.set_ylim(min(lims)-1,max(lims)+1)
    bottom=grid[1].subgridspec(1,6,wspace=.13,width_ratios=[1]*4+[1.15,1.15])
    metrics=[("R12",3,"R · 高低频比"),("D12",3,"D · 斜率差 / s"),("Z12",3,"Z · 重心 / oct"),("Kphys12",3,"K · 15.80 kHz")]
    detail=[]
    for fixed_view in (True,False):
        for m in SPECTRAL:
            for rec in recs:
                rr=[i for i in ids if PANEL[i]["recording"]==rec]
                data=[clips[i][m] for i in rr] if fixed_view else [trained[m,s,i] for s in ex.SEEDS for i in rr]
                for band,qs in enumerate(np.percentile(data,[25,50,75],axis=0).T,1):
                    detail.append(dict(view="fixed" if fixed_view else "learned",model=m,band=band,recording=rec,
                                n=len(data),q25=qs[0],median=qs[1],q75=qs[2]))
    with (DIAG/"录音谱形.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)
    for z in range(6):
        ax=fig.add_subplot(bottom[z])
        ax.set_ylim(len(recs)-.5,-.5)
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(len(recs)),[r.replace("_110x70_","  /  ")+"  "+PANEL[KEYS[next(iter(GROUPS["recording"][r]))][1]]["device"] for r in recs] if z==0 else [""]*len(recs))
        ax.tick_params(axis="y",length=0)
        if z<4:
            m,band,title=metrics[z]
            ax.set_title(title,fontsize=11,weight="bold")
            ax.axvline(0,color="#c0c9cc",ls="--",lw=1)
        else:
            obj=b if z==4 else a
            ax.set_xlim(0,1)
            ax.set_xticks([])
            ax.set_title(("基准" if z==4 else "对照")+"    预测次数",fontsize=11,weight="bold")
        for j,r in enumerate(recs):
            if j%2==0:
                ax.axhspan(j-.48,j+.48,color="#eff4f5",zorder=-1)
            if j and r.split("_")[2]!=recs[j-1].split("_")[2]:
                ax.axhline(j-.5,color="#98a6ac")
            if z<4:
                for kind,dy,color in [("fixed",-.12,"#112f42"),("learned",.12,"#ba5624")]:
                    q=next(row for row in detail if (row["view"],row["model"],row["band"],row["recording"])==(kind,m,band+1,r))
                    ax.hlines(j+dy,q["q25"],q["q75"],color=color,lw=1.4)
                    ax.plot(q["median"],j+dy,"o",color=color,ms=3.6)
            else:
                counter=Counter(obj.pred[k] for k in GROUPS["recording"][r])
                for col,c in enumerate(ex.CLASSES):
                    ax.text((col+.5)/4,j,str(counter[c]),ha="center",va="center",fontsize=9,
                        color="#007269" if c==r.split("_")[2] else MUTED,weight="bold" if c==r.split("_")[2] else "normal")
        if z>=4:
            ax.set_xticks((np.arange(4)+.5)/4,ex.CLASSES)
        ax.tick_params(axis="x",labelsize=9)
    fig.text(.5,.956,"110×70 mm   /   全错录音与同板形对照",ha="center",fontsize=19,weight="bold")
    fig.text(.5,.918,"每条线为一段录音的中位谱     橙色 A     青色 B     紫色 1211 第 7 段（0.8 mm）     虚线为理论吻合频率，点线为 17 kHz",ha="center")
    fig.text(.5,.605,"频率 (kHz)     ·     7–19 kHz 归一化，同一时间窗，7 个频点滑动平均",ha="center",color=MUTED,fontsize=9)
    fig.text(.5,.053,"下排为第 4 带或第 4 探针的中位数与四分位距。深色为统一初值，橙色为各新读数模型学习后。右侧依次为四类预测次数，绿色为真值列。",ha="center",fontsize=10)
    fig.text(.5,.023,f"基准 {b.name}（{b.protocol}）    /    对照 {a.name}（{a.protocol}）    ·    40 轮    ·    42 / 7 / 123",ha="center",color=MUTED,fontsize=10)
    save(fig,"重点录音")


if __name__=="__main__":
    fixed_focus()

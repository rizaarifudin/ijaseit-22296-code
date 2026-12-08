"""Reproduce Figs. 1-6 of IJASEIT-22296.
Usage: python make_figures.py data/student_lifestyle_dataset.csv results figures
"""
import sys, os, json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8,
    "axes.edgecolor":"#888","axes.linewidth":0.6,"xtick.color":"#444","ytick.color":"#444",
    "axes.labelcolor":"#222","savefig.dpi":300})
C=["#2a78d6","#eb6834","#1baf7a"]; M=["o","s","^"]; LAB=["Low","Moderate","High"]
DATA, RES, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FIG, exist_ok=True)
d=pd.read_csv(DATA); y=d.Stress_Level.map({"Low":0,"Moderate":1,"High":2})
# Fig 2: label audit
fig,ax=plt.subplots(figsize=(3.4,2.6))
for k in range(3):
    s=d[y==k]; ax.scatter(s.Study_Hours_Per_Day,s.Sleep_Hours_Per_Day,s=7,c=C[k],marker=M[k],
        alpha=.75,linewidths=0,label=f"{LAB[k]} (n={len(s)})")
for x in (5.95,8.05): ax.axvline(x,color="#333",lw=.8,ls="--")
ax.plot([4.8,8.05],[5.95,5.95],color="#333",lw=.8,ls="--")
ax.text(5.45,9.9,"Low",ha="center",va="top",fontsize=7,color="#222",bbox=dict(fc="white",ec="none",alpha=.9,pad=1.2))
ax.text(7.0,9.9,"Moderate",ha="center",va="top",fontsize=7,color="#222",bbox=dict(fc="white",ec="none",alpha=.9,pad=1.2))
ax.text(9.05,9.9,"High",ha="center",va="top",fontsize=7,color="#222",bbox=dict(fc="white",ec="none",alpha=.9,pad=1.2))
ax.text(7.0,5.25,"High (sleep < 6 h)",ha="center",fontsize=7,color="#222",bbox=dict(fc="white",ec="none",alpha=.9,pad=1.2))
ax.set_xlabel("Study hours per day"); ax.set_ylabel("Sleep hours per day")
ax.set_xlim(4.8,10.2); ax.set_ylim(4.8,10.2)
ax.legend(fontsize=6.5,loc="upper center",bbox_to_anchor=(.5,-.2),ncol=3,frameon=False,markerscale=1.6)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"fig2_label_audit.png")); plt.close(fig)

# Fig 1: flowchart
steps=[("Dataset (Kaggle, n = 2,000)","6 predictors, 3 stress labels"),
 ("Label audit","rule check: Study/Sleep thresholds"),
 ("Stratified 80:20 split (seed 42)","test set held out, never resampled"),
 ("Leakage-free training pipeline","Scaler → ADASYN → RUS inside each fold"),
 ("Models","RF  |  XGBoost  |  RF→XGBoost stacking"),
 ("Two feature settings","Full (6)  |  Reduced (no Study/Sleep)"),
 ("Evaluation","hold-out, 10 repeated splits, McNemar"),
 ("Robustness analysis","Gaussian noise σ = 0.1–0.5 on test inputs"),
 ("Interpretation","MDI, gain, permutation importance")]
fig,ax=plt.subplots(figsize=(2.6,4.6)); ax.axis("off")
n=len(steps); h=1/n
for i,(a,b) in enumerate(steps):
    yc=1-(i+.5)*h
    ax.add_patch(FancyBboxPatch((.04,yc-h*.36),.92,h*.72,boxstyle="round,pad=0.006,rounding_size=0.02",
        fc="#eef4fc",ec="#2a78d6",lw=.7,transform=ax.transAxes))
    ax.text(.5,yc+h*.1,a,ha="center",va="center",fontsize=7,weight="bold",transform=ax.transAxes)
    ax.text(.5,yc-h*.17,b,ha="center",va="center",fontsize=6.2,color="#333",transform=ax.transAxes)
    if i<n-1: ax.annotate("",xy=(.5,yc-h*.64),xytext=(.5,yc-h*.37),xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>",lw=.7,color="#444",mutation_scale=7))
fig.savefig(os.path.join(FIG,"fig1_flowchart.png"),bbox_inches="tight",pad_inches=0.02); plt.close(fig)

plt.rcdefaults()
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":7.5,
    "axes.edgecolor":"#888","axes.linewidth":0.6,"xtick.color":"#444","ytick.color":"#444","savefig.dpi":300})
C={"RF":"#2a78d6","XGB":"#eb6834","Stack":"#1baf7a"}; MK={"RF":"o","XGB":"s","Stack":"^"}
NAME={"RF":"Random Forest","XGB":"XGBoost","Stack":"Stacking (RF→XGB)"}
m=json.load(open(os.path.join(RES,"main.json"))); rb=json.load(open(os.path.join(RES,"robust.json")))
LAB=["Low","Mod.","High"]
# Fig 3 confusion matrices (reduced)
fig,axs=plt.subplots(1,3,figsize=(3.45,1.45))
for ax,k in zip(axs,["RF","XGB","Stack"]):
    cm=np.array(m["reduced"][k]["cm"]); rn=cm/cm.sum(1,keepdims=True)
    ax.imshow(rn,cmap="Blues",vmin=0,vmax=1)
    for i in range(3):
        for j in range(3): ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=6.5,color="white" if rn[i,j]>.55 else "#222")
    ax.set_xticks(range(3),LAB,fontsize=5.5); ax.set_yticks(range(3),LAB if k=="RF" else [""]*3,fontsize=5.5)
    ax.set_title({"RF":"RF","XGB":"XGBoost","Stack":"Stacking"}[k]+f"\nacc = {m['reduced'][k]['acc']*100:.2f}%",fontsize=6.5)
    ax.tick_params(length=0)
axs[0].set_ylabel("True",fontsize=6.5); axs[1].set_xlabel("Predicted",fontsize=6.5)
fig.tight_layout(pad=.3,w_pad=.4); fig.savefig(os.path.join(FIG,"fig3_cm_reduced.png"),bbox_inches="tight",pad_inches=0.03); plt.close(fig)
# Fig 4 ROC reduced: per class panels
fig,axs=plt.subplots(1,3,figsize=(3.45,1.5),sharey=True)
for c,ax in enumerate(axs):
    for k in ["RF","XGB","Stack"]:
        f,t=m["reduced"][k]["roc"][str(c)]
        ax.plot(f,t,color=C[k],lw=1.1,label=f"{NAME[k]}")
        ax.text(.97,.04+.11*["RF","XGB","Stack"].index(k),f"{m['reduced'][k]['auc_class'][c]:.3f}",color="#222",fontsize=5.5,ha="right")
        ax.plot([.62],[.075+.11*["RF","XGB","Stack"].index(k)],marker="s",ms=3,color=C[k])
    ax.plot([0,1],[0,1],ls=":",color="#999",lw=.7)
    ax.set_title(["Low","Moderate","High"][c],fontsize=6.5); ax.set_xlabel("FPR",fontsize=6.5)
    ax.tick_params(labelsize=5.5); ax.spines[["top","right"]].set_visible(False)
axs[0].set_ylabel("TPR",fontsize=6.5)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=3,fontsize=5.8,frameon=False,bbox_to_anchor=(.5,-.02))
fig.tight_layout(rect=(0,.1,1,1),pad=.3,w_pad=.3); fig.savefig(os.path.join(FIG,"fig4_roc_reduced.png"),bbox_inches="tight",pad_inches=0.03); plt.close(fig)
# Fig 5 robustness
fig,axs=plt.subplots(1,2,figsize=(3.45,1.7),sharey=True)
for ax,st in zip(axs,[0.0,0.5]):
    for k in ["RF","XGB","Stack"]:
        rows=[r for r in rb["rows"] if r["sigma_train"]==st and r["model"]==k]
        x=[r["sigma_test"] for r in rows]; y=[100*r["acc_mean"] for r in rows]; e=[100*r["acc_sd"] for r in rows]
        ax.errorbar(x,y,yerr=e,color=C[k],marker=MK[k],ms=3.2,lw=1.1,capsize=1.5,label=NAME[k],
                    markeredgecolor="white",markeredgewidth=.4)
    ax.set_title("trained on original inputs" if st==0 else "trained with noise (σ = 0.5)",fontsize=6.5)
    ax.set_xlabel("Test-input noise σ (hours)",fontsize=6.5); ax.set_xticks([0,.1,.2,.3,.5])
    ax.grid(axis="y",color="#e5e5e5",lw=.5); ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelsize=5.8)
axs[0].set_ylabel("Accuracy (%)",fontsize=6.5); axs[0].set_ylim(80,101)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=3,fontsize=5.8,frameon=False,bbox_to_anchor=(.5,-.02))
fig.tight_layout(rect=(0,.1,1,1),pad=.3); fig.savefig(os.path.join(FIG,"fig5_robustness.png")); plt.close(fig)
# Fig 6 feature importance (MDI and gain) full vs reduced
imp=json.load(open(os.path.join(RES,"importance.json")))
SH={"Study_Hours_Per_Day":"Study","Extracurricular_Hours_Per_Day":"Extracurricular","Sleep_Hours_Per_Day":"Sleep",
    "Social_Hours_Per_Day":"Social","Physical_Activity_Hours_Per_Day":"Physical activity","GPA":"GPA"}
fig,axs=plt.subplots(1,2,figsize=(3.45,1.75),gridspec_kw={"width_ratios":[6,4]})
for ax,s,t in zip(axs,["full","reduced"],["(a) Full setting","(b) Reduced setting"]):
    f=imp[s]["features"]; mdi=np.array(imp[s]["rf_mdi"]); gain=np.array(imp[s]["xgb_gain"])
    o=np.argsort(mdi); y=np.arange(len(f))
    ax.barh(y+.2,mdi[o],height=.36,color="#2a78d6",label="RF MDI")
    ax.barh(y-.2,gain[o],height=.36,color="#eb6834",label="XGBoost gain")
    ax.set_yticks(y,[SH[f[i]] for i in o],fontsize=5.8); ax.set_title(t,fontsize=6.5)
    ax.set_xlabel("Importance (%)",fontsize=6.2); ax.tick_params(labelsize=5.6,length=2)
    ax.spines[["top","right"]].set_visible(False); ax.grid(axis="x",color="#e5e5e5",lw=.5); ax.set_axisbelow(True)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=2,fontsize=5.8,frameon=False,bbox_to_anchor=(.5,-.02))
fig.tight_layout(rect=(0,.1,1,1),pad=.3,w_pad=.6); fig.savefig(os.path.join(FIG,"fig6_importance.png"),bbox_inches="tight",pad_inches=0.03); plt.close(fig)

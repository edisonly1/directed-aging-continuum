import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import out_of_sample as o
seeds=list(range(1,7)); lam=0.0025; Bg,Gg=0.184,0.0905
cal=json.load(open("out_of_sample_results.json"))["calib"]; kB,kG,c=cal["kB"],cal["kG"],cal["c"]
plt.rcParams.update({"font.size":13,"axes.labelsize":14,"legend.fontsize":10,"lines.linewidth":2})
fig,ax=plt.subplots(1,2,figsize=(12,4.8))
for axi,(mode,e,title) in zip(ax,[("reduced",0.04,"(a) Reduced-load (unseen)"),("mixed",0.035,"(b) Mixed compression-shear (unseen)")]):
    disc=o.avg_disc(seeds,mode,e,lam)
    cont=o.continuum_traj(mode,e,list(disc["step"]),200,Bg,Gg,kB,kG,c)
    s=np.array(disc["step"])
    for X,col in [("B","C3"),("G","C0")]:
        m=np.array(disc[X]); sd=np.array(disc[X+"_sd"])
        axi.fill_between(s,m-sd,m+sd,color=col,alpha=0.2)
        axi.plot(s,m,"o",color=col,ms=4,label=f"discrete {X}")
        axi.plot(s,np.array(cont[X]),"-",color=col,label=f"continuum {X}")
    axi.set_xlabel("aging step"); axi.set_title(title); axi.legend(fontsize=8)
ax[0].set_ylabel("modulus")
fig.tight_layout(); fig.savefig("outofsample_figure.png",dpi=140); print("regenerated with seed bands")

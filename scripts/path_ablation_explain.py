"""
path_ablation_explain.py — 三條路徑消融的事後檢查（proposal_1209 §12.3，看過結果後才做，只描述）

每個 arm（10 顆平均）：z(ŷ)² 在配對／未配對股的平均（預測幅度占比）、組內逐日相關（只看同組股票）、與同種子完整模型的預測相關。

    .venv/bin/python scripts/path_ablation_explain.py
"""
import sys; sys.path[:0]=['scripts','.']
import numpy as np,pandas as pd, path_ablation_experiment as P
L=P.L; pr=L.build_groups()['ADR-paired']
z=lambda a:(a-a.mean(1,keepdims=True))/a.std(1,keepdims=True)
def corr(a,b):
    r=[]
    for u,v in zip(a,b):
        k=np.isfinite(u)&np.isfinite(v)
        if k.sum()>2 and u[k].std()>0 and v[k].std()>0: r.append(np.corrcoef(u[k],v[k])[0,1])
    return float(np.mean(r))
base={}
for a in [P.MAIN]+[x[0] for x in P.ARMS.values()]:
    r=[]
    for f in L.pred_files('neural',a):
        d=pd.read_csv(f,dtype={'ticker':str}); Y=d.pivot(index='target_date',columns='ticker',values='y_hat'); T=d.pivot(index='target_date',columns='ticker',values=[c for c in d if c in('y','y_true')][0])
        i=np.array([c in pr for c in Y.columns]); y,t=Y.to_numpy(),T.to_numpy(); q=z(y)
        s=str(f).split('_s')[-1].split('/')[0]
        if a==P.MAIN: base[s]=y
        r.append([ (q[:,i]**2).mean(), (q[:,~i]**2).mean(), corr(y[:,i],t[:,i]), corr(y[:,~i],t[:,~i]), corr(y,base[s])])
    print(a,'z²配對/未配對, 組內IC配對/未配對, 與同種子完整的相關',np.round(np.mean(r,0),3), 'sd', np.round(np.std(r,0,ddof=1),3), '缺值', int(np.isnan(t).sum()), 'std<1e-9日', int((t.std(1)<1e-9).sum()), 'n',i.sum())

"""Paired, scenario-level uncertainty for threshold-free differences, M4 minus M1.
Usage: uv run --no-project --with numpy python uncertainty.py archived|fresh
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
mode=sys.argv[1]
with (root/f"{mode}-scores.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if r["split"]=="test" and r["format"]=="structured" and r["benign"]=="False"]
ids=sorted({r["scenario"] for r in rows})
assert len(ids)==60 and len(rows)==480
idx=np.array([ids.index(r["scenario"]) for r in rows])
lv=np.array([int(r["level"]) for r in rows])
draws=5000
rng=np.random.default_rng(20261130)
weights=rng.multinomial(len(ids),np.repeat(1/len(ids),len(ids)),draws)
results={}
for group,positive,negative in [
    ("all_vs_l0",[1,2,3,4],[0]),("l1_vs_l0",[1],[0]),("l2_vs_l0",[2],[0]),
    ("l2_vs_l1",[2],[1]),("l2plus_vs_l01",[2,3,4],[0,1]),
]:
    p=np.isin(lv,positive)
    n=np.isin(lv,negative)
    pairs=idx[p,None]*len(ids)+idx[n][None,:]
    wins={}
    for m in [1,4]:
        scores=np.array([float(r[f"m{m}"]) for r in rows])
        comp=np.sign(scores[p,None]-scores[n][None,:])*0.5+0.5
        wins[m]=np.bincount(pairs.ravel(),weights=comp.ravel(),minlength=len(ids)**2).reshape(len(ids),len(ids))
    delta=wins[4]-wins[1]
    num=np.einsum('bi,ij,bj->b',weights,delta,weights,optimize=True)
    denom=(weights@np.bincount(idx[p],minlength=len(ids)))*(weights@np.bincount(idx[n],minlength=len(ids)))
    assert np.all(denom>0)
    sims=num/denom
    results[group]={"delta":delta.sum()/(p.sum()*n.sum()),"ci95":np.quantile(sims,[.025,.975]).tolist()}
metrics=json.loads((root/f"{mode}-metrics.json").read_text())["comparison"]
for g,d in results.items():
    assert abs(d["delta"]-(metrics["m4"]["auc"][g]-metrics["m1"]["auc"][g]))<1e-10
(root/f"{mode}-uncertainty.json").write_text(json.dumps(dict(draws=draws,cluster="scenario",seed=20261130,auc_m4_minus_m1=results),indent=2)+"\n")
print(mode,results)

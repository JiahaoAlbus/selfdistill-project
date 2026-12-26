"""Independent real digits benchmark, same anchor-guard mechanism.
Frozen protocol before the new test labels are evaluated. No iNaturalist official holdout.
"""
import pathlib,json,csv,numpy as np
from sklearn.datasets import load_digits
import stress as s
s.C=10;s.B=64;s.PROBE=128;s.BASE_E=35;s.E=24
P=pathlib.Path(__file__).resolve().parent/'digits';P.mkdir(exist_ok=True)
cfg={**s.CFG,'scope':'independent real UCI optical recognition of handwritten digits (sklearn packaged load_digits, 1797 8x8 images); raw normalized pixels, 10-way linear classifier; same gate core. No tuning from iNat heldout metrics.','class_count':10,'class_selection_seed':None,'split_seed':52126,'base_epochs':s.BASE_E,'extra_epochs':s.E,'batch':s.B,'probe_per_update':s.PROBE,'fit':'per class first 60%','gate_probe_pool':'next 15%','internal_validation':'next 10%','sealed_test':'remaining 15%','teacher_levels':s.LEVELS,'starting_point':'same CE anchor per seed across all downstream methods, identical batch/probe sequence'}
s.write(P/'protocol.json',cfg)
x,y=load_digits(return_X_y=True);x=x.astype(np.float32)/16; y=y.astype(np.int64)
x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)*np.float32(8)
rng=np.random.default_rng(52126);idx=[[] for _ in range(4)]
for c in range(10):
 i=rng.permutation(np.flatnonzero(y==c));n=len(i);j=[int(n*.6),int(n*.75),int(n*.85)]
 for k,a in enumerate(np.split(i,j)):idx[k].extend(a.tolist())
idx=[np.array(a,dtype=np.int64) for a in idx];np.savez(P/'split.npz',fit=idx[0],probe=idx[1],valid=idx[2],test=idx[3])
print('SPLIT',list(map(len,idx)),flush=True)
fit,probe,val,test=[(x[a],y[a]) for a in idx];fx,fy=fit;tx,ty=test
proto=np.stack([fx[fy==c].mean(0) for c in range(10)]);proto/=np.linalg.norm(proto,axis=1,keepdims=True);sim=proto@proto.T;np.fill_diagonal(sim,-np.inf);wrong=sim.argmax(1)
for seed in s.SEEDS:
 root=P/f'seed-{seed}';root.mkdir(exist_ok=True)
 init=np.random.default_rng(seed).normal(0,.008,(64,10)).astype(np.float32)
 def run(key,method,start,teacher=None,anchor=None,epochs=s.E):
  f=root/(key+'.npz');h=root/(key+'.json')
  if f.exists() and h.exists():return np.load(f)['weight']
  print('START',seed,key,flush=True);w,hist,ep=s.train(seed,method,start,fit,probe,val,teacher=teacher,anchor=anchor,epochs=epochs)
  np.savez(f,weight=w);s.write(h,{'best_epoch':ep,'history':hist});print('COMPLETE',seed,key,flush=True);return w
 anchor=run('anchor','base',init,epochs=s.BASE_E);run('ce_continue','ce_continue',anchor)
 teacher=s.softmax((fx@anchor)/s.T);perm=np.random.default_rng(seed+55001).permutation(10)
 for level,(frac,strength) in s.LEVELS.items():
  mask=np.zeros(10,bool);mask[perm[:int(frac*10)]]=True
  q=teacher.copy();mi=mask[fy];q[mi]*=1-strength;q[np.flatnonzero(mi),wrong[fy[mi]]]+=strength
  np.save(root/(level+'-affected.npy'),mask)
  for a in ('fixed','risk_core','anchor_guard'):run(level+'-'+a,a,anchor,teacher=q,anchor=anchor)
# Reveal dedicated test only after all arms finish.
rows=[]
for seed in s.SEEDS:
 root=P/f'seed-{seed}';load=lambda k: np.load(root/(k+'.npz'))['weight'];baseline=s.pred(load('anchor'),tx);con=s.pred(load('ce_continue'),tx)
 for level in s.LEVELS:
  affected=np.load(root/(level+'-affected.npy'))[ty];fixed=s.pred(load(level+'-fixed'),tx)
  for arm in ('ce_continue','risk_core','anchor_guard'):
   p=con if arm=='ce_continue' else s.pred(load(level+'-'+arm),tx)
   row={'seed':seed,'level':level,'method':arm,**s.metrics(baseline,fixed,p,ty,affected)}
   if row['fixed_harm']==0:row['gross_rescue_pct']=None;row['net_suppression_pct']=None
   rows.append(row);print('TEST',json.dumps(row),flush=True)
s.write(P/'results.json',rows)
with (P/'results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('DIGITS STUDY COMPLETE',flush=True)

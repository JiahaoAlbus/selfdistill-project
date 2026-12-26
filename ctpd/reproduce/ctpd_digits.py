"""Secondary independent-dataset application of fixed GPU CTPD design to Digits.
Prior digits CE/KD/risk results were known; no test-adaptive parameter tuning; same split,
same CE anchor, same corruption, corrected-target and matched-random controls.
"""
import pathlib,json,csv,numpy as np
from sklearn.datasets import load_digits
import stress_ctpd as s
s.C=10;s.B=64;s.PROBE=128;s.BASE_E=35;s.E=24
P=pathlib.Path(__file__).resolve().parent;ROOT=P/'digits';O=P/'ctpd-digits';O.mkdir(exist_ok=True)
s.write(O/'protocol.json',{'scope':'secondary post-hoc external dataset check; fixed CTPD algorithm from 2048-class CUDA run, not tuned on digits test. Same original Digits CE anchor, same splits and teacher corruption','algorithm':'teacher label repair + trusted additive KL, adaptive approximate AdamW metric projection against correct/wrong anchor probe gradients, candidate evaluation vs CE, CE fallback. No inference parameter increase.','comparator':'same closed-loop teacher corruption and exact randomized per-epoch alpha schedule','seeds':s.SEEDS,'levels':s.LEVELS,'epochs':s.E,'alpha':[.5,1,2],'split':'same Digits split, original results already known'})
x,y=load_digits(return_X_y=True);x=x.astype(np.float32)/16;y=y.astype(np.int64);x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)*np.float32(8)
ids=np.load(ROOT/'split.npz');fit,probe,val,test=[(x[ids[a]],y[ids[a]]) for a in ['fit','probe','valid','test']];fx,fy=fit;tx,ty=test
proto=np.stack([fx[fy==c].mean(0) for c in range(10)]);proto/=np.linalg.norm(proto,axis=1,keepdims=True);sim=proto@proto.T;np.fill_diagonal(sim,-np.inf);wrong=sim.argmax(1)
for seed in s.SEEDS:
 old=ROOT/f'seed-{seed}';new=O/f'seed-{seed}';new.mkdir(exist_ok=True);anchor=np.load(old/'anchor.npz')['weight'];teacher=s.softmax((fx@anchor)/s.T)
 def run(key,method,q,plan=None):
  f=new/(key+'.npz');h=new/(key+'.json')
  if f.exists() and h.exists():return json.loads(h.read_text())['history']
  w,hist,ep=s.train(seed,method,anchor,fit,probe,val,teacher=q,anchor=anchor,epochs=s.E,random_plan=plan);np.savez(f,weight=w);s.write(h,{'best_epoch':ep,'history':hist});return hist
 for li,(level,(frac,strength)) in enumerate(s.LEVELS.items()):
  mask=np.load(old/(level+'-affected.npy'));mi=mask[fy];q=teacher.copy();q[mi]*=1-strength;q[np.flatnonzero(mi),wrong[fy[mi]]]+=strength
  run(level+'-trust_fixed','trust_fixed',q);hist=run(level+'-projected','projected',q);rng=np.random.default_rng(99171+seed+50000*li);plan=[rng.permutation(e['choices']).tolist() for e in hist];run(level+'-projected-random','projected_random',q,plan)
rows=[];sample={}
for seed in s.SEEDS:
 old=ROOT/f'seed-{seed}';new=O/f'seed-{seed}';p=lambda d,k:s.pred(np.load(d/(k+'.npz'))['weight'],tx);a=p(old,'anchor');sample[f'{seed}-anchor']=a
 for level in s.LEVELS:
  mask=np.load(old/(level+'-affected.npy'))[ty];f=p(old,level+'-fixed');q=p(new,level+'-projected');t=p(new,level+'-trust_fixed');rr=p(new,level+'-projected-random');sample[f'{seed}-{level}-fixed']=f;sample[f'{seed}-{level}-projected']=q;sample[f'{seed}-{level}-trust_fixed']=t;sample[f'{seed}-{level}-projected-random']=rr;sample[f'{seed}-{level}-continue']=p(old,'ce_continue')
  for method,comp,r in [('projected','fixed',q),('trust_fixed','fixed',t),('projected','matched_random',q),('ce_continue','fixed',p(old,'ce_continue'))]:
   d={'seed':seed,'level':level,'method':method,'comparison':comp,**s.metrics(a,f if comp=='fixed' else rr,r,ty,mask)}
   if d['fixed_harm']==0:d['net_suppression_pct']=None;d['gross_rescue_pct']=None
   rows.append(d);print('TEST',json.dumps(d),flush=True)
s.write(O/'results.json',rows);np.savez_compressed(O/'sample_predictions.npz',labels=ty,**sample)
with (O/'results.csv').open('w') as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print('CTPD DIGITS COMPLETE',flush=True)

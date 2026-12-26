"""Additional matched-strength random-gate control. Protocol defined before iNat
stress test reveal; for Digits it is a post-hoc ablation, not a model tuning pass.
Shuffle each gate's exact per-epoch multiset of alpha choices (including no-op)
independently of batch/probe position. Compare on same test, no tuning.
"""
import argparse,pathlib,numpy as np,json,csv
import stress as s
P=pathlib.Path(__file__).resolve().parent
def setup(kind):
 if kind=='inat':
  root=P/'stress'; fit,probe,val,test=s.split()
 else:
  from sklearn.datasets import load_digits
  root=P/'digits';s.C=10;s.B=64;s.PROBE=128;s.BASE_E=35;s.E=24
  x,y=load_digits(return_X_y=True);x=x.astype(np.float32)/16;y=y.astype(np.int64)
  x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)*np.float32(8)
  ids=np.load(root/'split.npz');fit,probe,val,test=[(x[ids[a]],y[ids[a]]) for a in ['fit','probe','valid','test']]
 return root,fit,probe,val,test
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['digits','inat'],required=True);args=p.parse_args()
 root,fit,probe,val,test=setup(args.dataset);out=P/('random-'+args.dataset);out.mkdir(exist_ok=True)
 cfg={'dataset':args.dataset,'seed':s.SEEDS,'fixed_per_epoch_schedule':'exact multiset of every gate alpha (-1 noop,0,.5,1,2) randomly permuted per epoch with seed 99171 + model_seed + 50000*level_ix + 70000*gate_ix. Identical optimizer, initialization, data, probe and model selection; model selection can lead to different selected epoch.','scope':'additional descriptive ablation, not selection/tuning on heldout; for Digits primary results were already observed; iNat protocol before controlled test reveal.','gate_controls':['risk_core','anchor_guard']}
 s.write(out/'protocol.json',cfg)
 x,y=fit;tx,ty=test;proto=np.stack([x[y==c].mean(0) for c in range(s.C)]);proto/=np.linalg.norm(proto,axis=1,keepdims=True);sim=proto@proto.T;np.fill_diagonal(sim,-np.inf);wrong=sim.argmax(1)
 rows=[]
 for sd in s.SEEDS:
  d=root/f'seed-{sd}';o=out/f'seed-{sd}';o.mkdir(exist_ok=True);load=lambda k:np.load(d/(k+'.npz'))['weight'];anchor=load('anchor');teacher=s.softmax(x@anchor/s.T)
  for li,(level,(frac,strength)) in enumerate(s.LEVELS.items()):
   mask=np.load(d/(level+'-affected.npy'));qt=teacher.copy();mi=mask[y];qt[mi]*=1-strength;qt[np.flatnonzero(mi),wrong[y[mi]]]+=strength
   for gi,gate in enumerate(('risk_core','anchor_guard')):
    key=level+'-'+gate;hist=json.loads((d/(key+'.json')).read_text())['history']
    if 'choices' not in hist[0]:
     replayhist=o/(key+'-replay-choices.json')
     if replayhist.exists():hist=json.loads(replayhist.read_text())
     else:
      print('REPLAY',args.dataset,sd,key,flush=True);w,hist,ep=s.train(sd,gate,anchor,fit,probe,val,teacher=qt,anchor=anchor,epochs=s.E)
      assert np.allclose(w,load(key),atol=1e-6,rtol=1e-5),'original gated checkpoint mismatch';s.write(replayhist,hist)
    rng=np.random.default_rng(99171+sd+50000*li+70000*gi);plan=[rng.permutation(e['choices']).tolist() for e in hist]
    assert all(sorted(a)==sorted(e['choices']) for a,e in zip(plan,hist))
    wf=o/(key+'-random.npz');hf=o/(key+'-random.json')
    if wf.exists() and hf.exists():continue
    print('MATCHED RANDOM',args.dataset,sd,key,flush=True);w,rh,ep=s.train(sd,'random_matched',anchor,fit,probe,val,teacher=qt,anchor=anchor,epochs=s.E,random_plan=plan)
    assert all(sorted(e['choices'])==sorted(q) for e,q in zip(rh,plan));np.savez(wf,weight=w);s.write(hf,{'best_epoch':ep,'history':rh})
 # New random models trained before using test predictions.
 for sd in s.SEEDS:
  d=root/f'seed-{sd}';o=out/f'seed-{sd}';load=lambda k:np.load(d/(k+'.npz'))['weight'];anchor=s.pred(load('anchor'),tx)
  for level in s.LEVELS:
   mask=np.load(d/(level+'-affected.npy'))[ty]
   for gate in ('risk_core','anchor_guard'):
    key=level+'-'+gate;g=s.pred(load(key),tx);r=s.pred(np.load(o/(key+'-random.npz'))['weight'],tx)
    row={'seed':sd,'level':level,'method':gate,'comparator':'random_same_alpha_noop_multiset',**s.metrics(anchor,r,g,ty,mask)}
    if row['fixed_harm']==0:row['net_suppression_pct']=None;row['gross_rescue_pct']=None
    rows.append(row);print('GATE VS RANDOM',json.dumps(row),flush=True)
 s.write(out/'results.json',rows)
 with (out/'results.csv').open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 print('MATCHED RANDOM COMPLETE',args.dataset,flush=True)
if __name__=='__main__':main()

"""Summarize actual predictions with paired species-level conditional bootstrap.
No training or selection. Huang Jiahao; AI-assisted analysis MONSTER.
"""
import pathlib,json,csv,numpy as np,statistics as st
P=pathlib.Path(__file__).resolve().parent
R=P/'gpu-delivery/evidence/gpu-results'
out=P/'gpu-delivery/analysis';out.mkdir(exist_ok=True)
z=np.load(R/'sample_predictions.npz');y=z['labels'];C=2048;assert y.shape==(20480,) and np.all(np.bincount(y,minlength=C)==10)
rows=json.loads((R/'results.json').read_text());seeds=[42,123,2026];levels=['clean','moderate','severe']
def get(seed,level,method):
 if method=='anchor':return z[f'{seed}-anchor']==y
 return z[f'{seed}-{level}-{method}']==y
def ci_count(c):
 rng=np.random.default_rng(77551);boot=[]
 for _ in range(40):
  i=rng.integers(0,len(c),(100,len(c)));a=c[i].sum(1)
  n,b,co,me,h0,h1,rr,nn,ben0,ben1=a.T
  boot.append(np.column_stack([100*(me-co)/n,100*(me-b)/n,100*(h0-h1)/np.maximum(h0,1),100*(h1-h0)/np.maximum(b,1)]))
 return np.percentile(np.concatenate(boot),[2.5,97.5],axis=0).T.tolist()
def evaluate(l,method,comp):
 cs=[];cube=np.zeros((2,2,2),dtype=np.int64)
 for seed in seeds:
  b=get(seed,l,'anchor');f=get(seed,l,comp);r=get(seed,l,method)
  for bv in [0,1]:
   for fv in [0,1]:
    for rv in [0,1]:cube[bv,fv,rv]+=((b==bv)&(f==fv)&(r==rv)).sum()
  arr=[np.ones(len(y),bool),b,f,r,b&~f,b&~r,b&~f&r,b&f&~r,~b&f,~b&r]
  cs.append(np.stack([np.bincount(y,weights=a.astype(float),minlength=C) for a in arr],axis=1))
 c=np.sum(cs,axis=0);n,b,f,r,h0,h1,res,new,ben0,ben1=c.sum(0);a=ci_count(c)
 return {'condition':l,'method':method,'comparator':comp,'n_seed_image':int(n),'base_accuracy_pct':float(100*b/n),'comparator_accuracy_pct':float(100*f/n),'method_accuracy_pct':float(100*r/n),'accuracy_delta_pp':float(100*(r-f)/n),'accuracy_delta_vs_anchor_pp':float(100*(r-b)/n),'baseline_correct':int(b),'comparator_harm':int(h0),'method_harm':int(h1),'comparator_harm_rate_pct':float(100*h0/b),'method_harm_rate_pct':float(100*h1/b),'rescued':int(res),'new_harm':int(new),'net_suppression_pct':float(100*(h0-h1)/h0) if h0 else None,'gross_rescue_pct':float(100*res/h0) if h0 else None,'comparator_benefit':int(ben0),'method_benefit':int(ben1),'comparator_benefit_retained':int(cube[0,1,1]),'comparator_benefit_lost':int(cube[0,1,0]),'new_benefit':int(cube[0,0,1]),'accuracy_delta_ci95_pp':a[0],'accuracy_vs_anchor_ci95_pp':a[1],'net_suppression_ci95_pct':a[2] if h0 else None,'harm_rate_delta_ci95_pp':a[3],'cube_ce_comparator_method':cube.tolist()}
summary=[]
for l in levels:
 for m in ['ce_continue','risk_core','anchor_guard','trust_fixed','projected']:
  summary.append(evaluate(l,m,'fixed'))
 for m in ['risk_core','anchor_guard','projected']:
  summary.append(evaluate(l,m,m+'-random'))
 for comp in ['ce_continue','trust_fixed']:
  summary.append(evaluate(l,'projected',comp))
# Assert reproduced exact counts of actual official artifact for fixed and matched-random comparisons.
for a in summary:
 if a['comparator']=='fixed' or a['comparator'].endswith('-random'):
  c='fixed' if a['comparator']=='fixed' else 'matched_random'
  q=[r for r in rows if r['level']==a['condition'] and r['method']==a['method'] and r['comparison']==c]
  assert sum(r['fixed_harm'] for r in q)==a['comparator_harm'] and sum(r['method_harm'] for r in q)==a['method_harm']
  assert abs(100*st.mean(r['method_acc'] for r in q)-a['method_accuracy_pct'])<0.00001
meta={'scope':'2048-class controlled corruption, conditional species cluster bootstrap 4000 draws, unit species across all three seeds, not uncertainty over future retraining. No old official holdout; no new test tuning.','summary':summary}
(out/'paired_summary.json').write_text(json.dumps(meta,indent=2))
with (out/'paired_summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for a in summary:
 if a['method']=='projected':
  print(a['condition'],a['comparator'],'acc',a['method_accuracy_pct'],'delta',a['accuracy_delta_pp'],'CI',a['accuracy_delta_ci95_pp'],'harm',a['comparator_harm'],a['method_harm'],'net',a['net_suppression_pct'],'CI',a['net_suppression_ci95_pct'],flush=True)
print('GPU PAIRED AUDIT COMPLETE',flush=True)

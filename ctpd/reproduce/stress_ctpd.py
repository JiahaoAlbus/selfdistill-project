"""Predeclared controlled teacher corruption experiment, distinct from original RACSD.
Huang Jiahao (research lead); MONSTER (AI-assisted implementation and experimental execution).
No use of original official holdout or its outcomes. All settings frozen before new test reveal.
"""
import os, time, pathlib, json, csv, math, hashlib
import numpy as np
from scipy.special import logsumexp
P=pathlib.Path(__file__).resolve().parent;OUT=P/'stress';OUT.mkdir(exist_ok=True)
D=pathlib.Path(os.environ.get('RACSD_ORIGINAL_ROOT','backup')).resolve()
XFILE=D/'features/train_mini.npy';YFILE=D/'features/train_mini_y.npy'
C=512;E=16;BASE_E=20;B=256;PROBE=384;T=2.;SEEDS=[42,123,2026];LEVELS={'clean':(0.,0.),'moderate':(.25,.65),'severe':(.5,.90)};ARMS=['ce_continue','fixed','risk_core','anchor_guard']
CFG={'research_lead':'Huang Jiahao','ai_assistance':'MONSTER','scope':'new controlled corruption study; 512 classes from original iNaturalist training archive, fixed DINO embeddings, reduced linear classifier, not original 10k-class MLP. No old official holdout use; fresh split for these new models, post-hoc research direction but protocol locked before new test.','class_selection_seed':20261225,'split_seed':52125,'class_count':C,'fit':30*C,'gate_probe_pool':5*C,'internal_validation':5*C,'sealed_test':10*C,'seed':SEEDS,'base_epochs':BASE_E,'extra_epochs':E,'batch':B,'probe_per_update':PROBE,'teacher_levels':LEVELS,'candidate_alpha':[0,.5,1,2],'temperature':T,'aux_weight':.3,'lr':.0015,'weight_decay':.01,'label_smoothing':.05,'feature_dropout':.08,'probe_dropout':.20,'lower_bound_factor':2.8,'hard_shift_tolerance':.002,'comparators':ARMS,'starting_point':'all extra-stage methods initialize identically from CE anchor best internal validation epoch; CE continuation isolates extra training; fixed, risk_core and anchor_guard share same full-KL auxiliary gradient; risk_core is original counterfactual gate principle, not original compound auxiliary; anchor_guard is newly proposed anchor-preserving/no-op variant.','risk_core':'candidate clean loss improvement lower bound vs virtual CE (>0), hard/feature-drop lower bound >= -0.002; fallback CE','anchor_guard':'compare all candidate updates to current model; choose maximum positive clean paired LCB subject to no increase in anchor-correct -> wrong count on dedicated training-only probe, no deterioration mean NLL of anchor-correct probe beyond 0.002 and hard/shift LCB >= -0.002; if no qualified candidate, no-op; constraint local, not population certificate.','corruption':'fixed class subset per seed (25% or 50%; nested deterministic) whose teacher softmax distribution is mixed with one-hot wrong nearest-prototype class, using training labels only. Teacher otherwise frozen CE anchor. No corruption of ground truth, no test-condition tuning.','primary':'net harmful-flip suppression vs fixed KD, conditional on anchor correct, gross rescue/new harm, overall accuracy, affected-class accuracy; separate from calibration or fraction of rejected steps. No statistical significance claims from 3 seeds.'}
def write(path,obj):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2));os.replace(temp,path)
if (OUT/'protocol.json').exists():
 assert json.loads((OUT/'protocol.json').read_text())==json.loads(json.dumps(CFG)),'protocol changed'
else:write(OUT/'protocol.json',CFG)
def split():
 xx=np.load(XFILE,mmap_mode='r'); yy=np.load(YFILE);assert xx.shape==(500000,768) and yy.shape==(500000,) and np.bincount(yy).min()==50
 ids=np.sort(np.random.default_rng(20261225).choice(10000,C,replace=False));rng=np.random.default_rng(52125)
 idx=np.array([rng.permutation(np.flatnonzero(yy==i)) for i in ids]);assert idx.shape==(C,50)
 all_ids=idx.ravel();assert len(set(all_ids))==len(all_ids)
 np.savez(OUT/'split.npz',species=ids,fit=idx[:,:30],probe=idx[:,30:35],valid=idx[:,35:40],test=idx[:,40:50])
 def get(a):
  v=xx[a.ravel()].astype(np.float32);v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)*np.float32(np.sqrt(768));labels=np.broadcast_to(np.arange(C)[:,None],a.shape).ravel().copy();return v,labels
 return [get(idx[:,:30]),get(idx[:,30:35]),get(idx[:,35:40]),get(idx[:,40:50])]
def softmax(z):
 v=z-z.max(1,keepdims=True);q=np.exp(v);return q/q.sum(1,keepdims=True)
def loss(w,x,y):z=x@w;return logsumexp(z,axis=1)-z[np.arange(len(y)),y]
def pred(w,x):return (x@w).argmax(1)
def accuracy(w,x,y):return float((pred(w,x)==y).mean())
def paired(delta):
 if len(delta)<2:return -1e9
 return float(delta.mean()-2.8*delta.std(ddof=1)/np.sqrt(len(delta)))
def adam_sim(w,g,m,v,step,lr):
 gn=np.linalg.norm(g);g=g*min(1.,5/(gn+1e-6));m=.9*m+.1*g;v=.999*v+.001*g*g
 return w*(1-lr*.01)-lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8),m,v
def train(seed,name,start,fit,probe,valid,teacher=None,affected=None,anchor=None,epochs=E,random_plan=None):
 x,y=fit;px,py=probe;vx,vy=valid;w=start.copy();m=np.zeros_like(w);v=np.zeros_like(w);step=0;best=-1;bestw=w.copy();hist=[];bestep=0;rng=np.random.default_rng(seed*7223+15)
 # Same order, fit augmentation and probe draws for each arm, regardless of branch.
 if teacher is not None:assert teacher.shape==(len(x),C)
 for ep in range(epochs):
  tic=time.time();order=rng.permutation(len(x));lr=.0015*(.15+.85*(1+math.cos(math.pi*ep/epochs))/2);counts={'aux':0,'noop':0,'steps':0};gain=0;step_choices=[]
  for a in range(0,len(order),B):
   ix=order[a:a+B];bx=x[ix]*(rng.random((len(ix),x.shape[1]))>.08).astype(np.float32)/np.float32(.92);by=y[ix]
   pi=rng.choice(len(px),PROBE,replace=False);u=px[pi];uy=py[pi];shift=u*(rng.random(u.shape)>.2).astype(np.float32)/np.float32(.8)
   z=bx@w;ce=softmax(z);ce-=.05/C;ce[np.arange(len(by)),by]-=.95;g0=bx.T@ce/len(ix)
   gd=np.zeros_like(g0)
   if teacher is not None:
    kd=softmax(z/T)-teacher[ix];gk=bx.T@kd*np.float32(T/len(ix));gd=np.float32(.3)*(gk-g0)
   if name in ('trust_fixed','projected','projected_random'):
    qt=teacher[ix].copy();true=qt[np.arange(len(by)),by];mx=qt.max(1);trust=np.clip(true/(mx+1e-12),0,1);lam=np.clip((mx-true)/(1+mx-true),0,1);qt*=1-lam[:,None];qt[np.arange(len(by)),by]+=lam
    gd=np.float32(.3)*(bx.T@((softmax(z/T)-qt)*trust[:,None]))*np.float32(T/len(ix))
    if name=='trust_fixed':
     chosen=1.;candidate=adam_sim(w,g0+gd,m,v,step+1,lr)
    else:
     pg=softmax(u@w);pg[np.arange(PROBE),uy]-=1;ac=pred(anchor,u)==uy;aw=~ac;pre=np.sqrt(v/(1-.999**max(step,1)))+.002
     hs=[(u[group].T@pg[group]/int(group.sum()))/pre for group in (ac,aw) if group.any()]
     for _ in range(3):
      for h in hs:gd=gd-min(float((gd*h).sum()),0.)*h/(float((h*h).sum())+1e-12)
     if name=='projected_random':
      chosen=float(random_plan[ep][a//B]);candidate=adam_sim(w,g0+chosen*gd,m,v,step+1,lr)
     else:
      cc=adam_sim(w,g0,m,v,step+1,lr);refw=cc[0];ref=loss(refw,u,uy);refs=loss(refw,shift,uy);hard=ref>=np.median(ref);baseline_harm=int((ac&(pred(refw,u)!=uy)).sum());chosen=0.;candidate=cc;bestscore=0.
      for al in (.5,1,2):
       q=adam_sim(w,g0+al*gd,m,v,step+1,lr);k=q[0];delta=ref-loss(k,u,uy);score=float(delta.mean())+.3*(float(delta[aw].mean()) if aw.any() else 0.)
       if score<=bestscore or paired(delta)<-.0005 or paired(delta[hard])<-.002:continue
       if int((ac&(pred(k,u)!=uy)).sum())>baseline_harm or (ac.any() and float(delta[ac].mean())<-.002):continue
       if paired(refs-loss(k,shift,uy))<-.002:continue
       chosen=al;candidate=q;bestscore=score
      gain+=bestscore
   elif name=='random_matched':
    chosen=float(random_plan[ep][a//B]);candidate=None if chosen<0 else adam_sim(w,g0+chosen*gd,m,v,step+1,lr)
   elif name=='fixed':
    chosen=1.;candidate=adam_sim(w,g0+gd,m,v,step+1,lr)
   elif name in ('base','ce_continue'):
    chosen=0.;candidate=adam_sim(w,g0,m,v,step+1,lr)
   else:
    # Evaluate virtual candidates on same disjoint probe.
    ce_cand=adam_sim(w,g0,m,v,step+1,lr)
    if name=='risk_core':
     refw=ce_cand[0];ref=loss(refw,u,uy);refs=loss(refw,shift,uy);hard=ref>=np.median(ref);chosen=0.;candidate=ce_cand;bestscore=0.;opts=[.5,1,2]
    else:
     refw=w;ref=loss(w,u,uy);refs=loss(w,shift,uy);hard=ref>=np.median(ref);ac=pred(anchor,u)==uy;curhurt=int((ac&(pred(w,u)!=uy)).sum());chosen=-1.;candidate=None;bestscore=0.;opts=[0,.5,1,2]
    for al in opts:
     cand=ce_cand if al==0 else adam_sim(w,g0+al*gd,m,v,step+1,lr)
     c=cand[0];delta=ref-loss(c,u,uy);lower=paired(delta)
     if lower<=bestscore or paired(delta[hard])<-.002:continue
     if name=='anchor_guard' and (int((ac&(pred(c,u)!=uy)).sum())>curhurt or (ac.any() and float(delta[ac].mean())<-.002)):continue
     if paired(refs-loss(c,shift,uy))<-.002:continue
     bestscore=lower;chosen=al;candidate=cand
    gain+=bestscore
   if candidate is None:counts['noop']+=1
   else:
    w,m,v=candidate;step+=1
   counts['aux']+=int(chosen>0);counts['steps']+=1;step_choices.append(float(chosen))
  acc=accuracy(w,vx,vy);row={'epoch':ep+1,'val_accuracy':acc,'accepted':counts['aux']/counts['steps'],'noop':counts['noop']/counts['steps'],'probe_gain_lcb':gain/counts['steps'],'seconds':time.time()-tic,'choices':step_choices};hist.append(row)
  if acc>best:best=acc;bestw=w.copy();bestep=ep+1
  if ep==0 or ep==epochs-1 or (ep+1)%4==0:print('EPOCH',seed,name,ep+1,round(acc,5),round(row['accepted'],4),round(row['noop'],4),round(row['seconds'],2),flush=True)
 return bestw,hist,bestep
def metrics(anchor,fixed,risk,y,affected):
 b=anchor==y;f=fixed==y;r=risk==y;harm=b&~f;other=b&~r;res=harm&r;new=b&f&~r
 return {'n':len(y),'base_acc':float(b.mean()),'fixed_acc':float(f.mean()),'method_acc':float(r.mean()),'base_correct':int(b.sum()),'fixed_harm':int(harm.sum()),'method_harm':int(other.sum()),'rescued':int(res.sum()),'new_harm':int(new.sum()),'gross_rescue_pct':float(100*res.sum()/max(1,harm.sum())),'net_suppression_pct':float(100*(harm.sum()-other.sum())/max(1,harm.sum())),'fixed_harm_rate_pct':float(100*harm.sum()/max(1,b.sum())),'method_harm_rate_pct':float(100*other.sum()/max(1,b.sum())),'fixed_affected_acc':float(f[affected].mean()) if affected.any() else None,'method_affected_acc':float(r[affected].mean()) if affected.any() else None}
def main():
 fit,probe,val,test=split()
 x,y=fit;tx,ty=test
 proto=np.stack([x[y==i].mean(0) for i in range(C)]);proto/=np.linalg.norm(proto,axis=1,keepdims=True);s=proto@proto.T;np.fill_diagonal(s,-np.inf);wrong=s.argmax(1)
 # No test labels or predictions used in any training phase. Save every checkpoint before new test evaluation.
 for seed in SEEDS:
  root=OUT/f'seed-{seed}';root.mkdir(exist_ok=True)
  rng=np.random.default_rng(seed);init=rng.normal(0,.008,(768,C)).astype(np.float32)
  def run(key,method,start,teacher=None,anchor=None,epochs=E):
   f=root/(key+'.npz');h=root/(key+'.json')
   if f.exists() and h.exists():return np.load(f)['weight']
   print('START',seed,key,flush=True);w,history,ep=train(seed,method,start,fit,probe,val,teacher=teacher,anchor=anchor,epochs=epochs);np.savez(f,weight=w);write(h,{'best_epoch':ep,'history':history});print('COMPLETE',seed,key,flush=True);return w
  anchor=run('anchor','base',init,epochs=BASE_E)
  run('ce_continue','ce_continue',anchor)
  teacher=softmax((x@anchor)/T);permutation=np.random.default_rng(seed+55001).permutation(C)
  for level,(frac,strength) in LEVELS.items():
   mask=np.zeros(C,bool);mask[permutation[:int(frac*C)]]=True
   qt=teacher.copy();mi=mask[y];qt[mi]*=(1-strength);qt[np.flatnonzero(mi),wrong[y[mi]]]+=strength
   np.save(root/(level+'-affected.npy'),mask)
   for a in ('fixed','risk_core','anchor_guard'):
    run(level+'-'+a,a,anchor,teacher=qt,anchor=anchor)
 # Test revealed only after every planned arm exists.
 rows=[]
 for seed in SEEDS:
  root=OUT/f'seed-{seed}';load=lambda k:np.load(root/(k+'.npz'))['weight'];baseline=pred(load('anchor'),tx);con=pred(load('ce_continue'),tx)
  for level in LEVELS:
   affected=np.load(root/(level+'-affected.npy'))[ty];fixed=pred(load(level+'-fixed'),tx)
   for arm in ('ce_continue','risk_core','anchor_guard'):
    p=con if arm=='ce_continue' else pred(load(level+'-'+arm),tx)
    d={'seed':seed,'level':level,'method':arm,**metrics(baseline,fixed,p,ty,affected)};rows.append(d);print('TEST',json.dumps(d),flush=True)
 write(OUT/'results.json',rows)
 with (OUT/'results.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('CONTROLLED NEGATIVE TRANSFER STUDY COMPLETE',flush=True)
if __name__=='__main__':main()

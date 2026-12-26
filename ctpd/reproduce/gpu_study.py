"""Independent 2048-class GPU replication of teacher corruption and anchor-protected risk gate.
Research lead Huang Jiahao; AI-assisted implementation and operation MONSTER.
No prior original test or 512-class stress species used. Pre-specified settings, no test tuning.
"""
import pathlib,json,os,time,math,csv,argparse,numpy as np,torch
import torch.nn.functional as F
P=pathlib.Path(__file__).resolve().parent;O=P/'gpu-results';O.mkdir(exist_ok=True)
C=2048;B=1024;PROBE=384;E=16;BASE=20;SEEDS=[42,123,2026];LEVELS={'clean':(0,0),'moderate':(.25,.65),'severe':(.5,.90)};T=2.;DEVICE='cuda'
torch.set_float32_matmul_precision('high')
def write(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,p)
def save(p,x):
 t=p.with_suffix(p.suffix+'.tmp');torch.save(x,t);os.replace(t,p)
CFG={'research_lead':'Huang Jiahao','ai_assistance':'MONSTER','scope':'independent species replication, 2048 classes disjoint from prior CPU 512 classes (same source train-mini archive); all head models start new from scratch on extracted frozen DINOv2 features; original official validation not touched.','classes':2048,'samples':102400,'fit':61440,'probe':10240,'internal_val':10240,'sealed_test':20480,'split_seed':52127,'class_selection_seed':82512026,'seeds':SEEDS,'base_epochs':BASE,'extra_epochs':E,'batch':B,'probe_each':PROBE,'teacher_corruption':LEVELS,'teacher_T':T,'fixed_aux_weight':.3,'candidate_alpha':[0,.5,1,2],'risk_constraints':'risk_core paired clean LCB > 0 vs virtual CE, hard/shift LCB >= -.002, CE fallback. Anchor_guard compares to unchanged model, clean LCB > 0, anchor-correct harms cannot increase on probe, anchor-correct loss mean degradation <= .002, hard/shift >= -.002; choose no-op if no action admissible. Training-only heuristic, not population certificate.','new_corrective_method':'Corrected-Trust Projected Distillation (CTPD). Repair teacher probabilities using minimal convex mixture with ground truth so the true class is at least as probable as any distractor. Trust=q_true/q_max before repair. Add corrected trusted KD gradient to CE; project auxiliary in AdamW approximate update metric against separate anchor-correct and anchor-wrong true-label probe gradients; compare exact virtual candidates with CE. Protect anchor-correct flips and NLL relative to CE-only, favor clean and anchor-wrong loss improvement; fallback CE continues learning. trust_fixed and project_random are matched repaired-target and matched schedule controls. Not a theorem or prior-art novelty claim.', 'matched_random':'exact per-epoch multiset of each gate alpha/noop permuted, same data and optimizer; random plan derived solely from trained gate log, before any test evaluation','train':'linear 768x2048, AdamW lr .0015 cosine schedule with floor .15, wd .01, norm clipping 5; label smoothing .05; fit drop .08, probe drop .20','metrics':'harm conditional on CE anchor correct; net suppression vs fixed, rescue and newly introduced errors, accuracy and affected-class accuracy; matched random control; aggregate three paired seeds. Train/probe/val/test stratified; no test used for fitting or choosing checkpoints','compute':'CUDA torch matmul precision high; exact training numerical results may differ from CPU due hardware; reported separately.'}
if (O/'protocol.json').exists():assert json.loads((O/'protocol.json').read_text())==json.loads(json.dumps(CFG))
else:write(O/'protocol.json',CFG)
def split():
 z=np.load(P/'inat-independent-2048.npz');x=z['features'];ids=z['original_species'];oi=z['original_index'];assert x.shape==(C,50,768) and len(np.unique(ids))==C
 rng=np.random.default_rng(52127);ix=np.stack([rng.permutation(50) for _ in range(C)]);np.savez(O/'split.npz',species=ids,fit=oi[np.arange(C)[:,None],ix[:,:30]],probe=oi[np.arange(C)[:,None],ix[:,30:35]],valid=oi[np.arange(C)[:,None],ix[:,35:40]],test=oi[np.arange(C)[:,None],ix[:,40:50]])
 def get(a):
  v=torch.from_numpy(x[np.arange(C)[:,None],a].reshape(-1,768).astype(np.float32)).cuda();v=F.normalize(v,dim=1)*math.sqrt(768)
  y=torch.arange(C,device=DEVICE)[:,None].expand(-1,a.shape[1]).reshape(-1);return v,y
 return [get(ix[:,:30]),get(ix[:,30:35]),get(ix[:,35:40]),get(ix[:,40:50])]
def soft(z):return z.softmax(1)
def loss(w,x,y):return F.cross_entropy(x@w,y,reduction='none')
def pred(w,x):return torch.cat([(a@w).argmax(1) for a in x.split(B)])
def acc(w,x,y):return float((pred(w,x)==y).float().mean())
def lb(d): return float(d.mean()-2.8*d.std(unbiased=True)/math.sqrt(d.numel())) if d.numel()>1 else -1e9
def sim(w,g,m,v,step,lr):
 g=g*(5/(g.norm()+1e-6)).clamp(max=1)
 m=.9*m+.1*g;v=.999*v+.001*g.square()
 return w*(1-lr*.01)-lr*(m/(1-.9**step))/((v/(1-.999**step)).sqrt()+1e-8),m,v
@torch.no_grad()
def train(seed,key,method,root,start,fit,probe,valid,teacher=None,anchor=None,epochs=E,plan=None):
 x,y=fit;px,py=probe;vx,vy=valid;w=start.clone();m=torch.zeros_like(w);v=m.clone();step=0;best=-1;bw=w.clone();bestep=0;history=[]
 resume=root/(key+'-resume.pt')
 if resume.exists():
  q=torch.load(resume,map_location=DEVICE,weights_only=False);w=q['w'];m=q['m'];v=q['v'];step=q['step'];best=q['best'];bw=q['bw'];history=q['history'];bestep=q['bestep']
 for ep in range(len(history),epochs):
  t0=time.time();rng=np.random.default_rng(seed*7223+ep+15);g=torch.Generator(device=DEVICE).manual_seed(seed*13501+ep)
  order=rng.permutation(len(x));lr=.0015*(.15+.85*(1+math.cos(math.pi*ep/epochs))/2);choices=[];gain=0.
  for a in range(0,len(order),B):
   idx=torch.as_tensor(order[a:a+B],device=DEVICE);bx=x[idx]*(torch.rand((len(idx),x.shape[1]),device=DEVICE,generator=g)>.08)/.92;by=y[idx]
   pi=torch.as_tensor(rng.choice(len(px),PROBE,replace=False),device=DEVICE);u=px[pi];uy=py[pi];shift=u*(torch.rand(u.shape,device=DEVICE,generator=g)>.20)/.80
   z=bx@w;ce=soft(z)-.05/C;ce[torch.arange(len(by),device=DEVICE),by]-=.95;g0=bx.T@ce/len(idx)
   gd=torch.zeros_like(g0)
   if teacher is not None:
    kd=soft(z/T)-teacher[idx];gd=.3*(bx.T@kd*(T/len(idx))-g0)
   if method in ('trust_fixed','projected','projected_random'):
    qt=teacher[idx].clone();ar=torch.arange(len(by),device=DEVICE);true=qt[ar,by];mx=qt.max(1).values;trust=(true/(mx+1e-12)).clamp(0,1)
    lam=((mx-true)/(1+mx-true)).clamp(0,1);qt*=1-lam[:,None];qt[ar,by]+=lam
    gd=.3*(bx.T@((soft(z/T)-qt)*trust[:,None]))*(T/len(idx))
    if method=='trust_fixed':
     chosen=1.;cand=sim(w,g0+gd,m,v,step+1,lr)
    else:
     za=u@w;pg=soft(za);pg[torch.arange(PROBE,device=DEVICE),uy]-=1;ac=(u@anchor).argmax(1)==uy;aw=~ac
     pre=(v/(1-.999**max(step,1))).sqrt()+.002
     hs=[(u[mask].T@pg[mask]/int(mask.sum()))/pre for mask in (ac,aw) if bool(mask.any())]
     for __ in range(3):
      for h in hs:
       gd=gd-torch.minimum((gd*h).sum(),torch.zeros((),device=DEVICE))*h/(h.square().sum()+1e-12)
     if method=='projected_random':
      chosen=float(plan[ep][a//B]);cand=sim(w,g0+chosen*gd,m,v,step+1,lr)
     else:
      cc=sim(w,g0,m,v,step+1,lr);refw=cc[0];ref=loss(refw,u,uy);refs=loss(refw,shift,uy);hard=ref>=ref.median();baseharm=int((ac&((u@refw).argmax(1)!=uy)).sum());chosen=0.;cand=cc;bestscore=0.
      for al in (.5,1,2):
       q=sim(w,g0+al*gd,m,v,step+1,lr);k=q[0];delta=ref-loss(k,u,uy);score=float(delta.mean())+.3*(float(delta[aw].mean()) if bool(aw.any()) else 0.)
       if score<=bestscore or lb(delta)<-.0005 or lb(delta[hard])<-.002:continue
       if int((ac&((u@k).argmax(1)!=uy)).sum())>baseharm or (bool(ac.any()) and float(delta[ac].mean())<-.002):continue
       if lb(refs-loss(k,shift,uy))<-.002:continue
       chosen=al;cand=q;bestscore=score
      gain+=bestscore
   elif method=='random_matched':
    chosen=float(plan[ep][a//B]);cand=None if chosen<0 else sim(w,g0+chosen*gd,m,v,step+1,lr)
   elif method=='fixed':
    chosen=1.;cand=sim(w,g0+gd,m,v,step+1,lr)
   elif method in ('base','ce_continue'):
    chosen=0.;cand=sim(w,g0,m,v,step+1,lr)
   else:
    cc=sim(w,g0,m,v,step+1,lr)
    if method=='risk_core':
     refw=cc[0];ref=loss(refw,u,uy);refs=loss(refw,shift,uy);hard=ref>=ref.median();chosen=0.;cand=cc;bestscore=0.;opts=(.5,1,2)
    else:
     ref=loss(w,u,uy);refs=loss(w,shift,uy);hard=ref>=ref.median();ac=(u@anchor).argmax(1)==uy;curharm=int((ac&((u@w).argmax(1)!=uy)).sum());chosen=-1.;cand=None;bestscore=0.;opts=(0,.5,1,2)
    for al in opts:
     q=cc if al==0 else sim(w,g0+al*gd,m,v,step+1,lr);k=q[0];delta=ref-loss(k,u,uy);score=lb(delta)
     if score<=bestscore or lb(delta[hard])<-.002:continue
     if method=='anchor_guard' and (int((ac&((u@k).argmax(1)!=uy)).sum())>curharm or (bool(ac.any()) and float(delta[ac].mean())<-.002)):continue
     if lb(refs-loss(k,shift,uy))<-.002:continue
     chosen=al;cand=q;bestscore=score
    gain+=bestscore
   if cand is not None:w,m,v=cand;step+=1
   choices.append(float(chosen))
  va=acc(w,vx,vy);row={'epoch':ep+1,'val_accuracy':va,'accepted':float(np.mean(np.array(choices)>0)),'noop':float(np.mean(np.array(choices)<0)),'seconds':time.time()-t0,'choices':choices,'mean_lcb':gain/len(choices)}
  history.append(row)
  if va>best:best=va;bw=w.clone();bestep=ep+1
  save(resume,{'w':w,'m':m,'v':v,'step':step,'best':best,'bw':bw,'history':history,'bestep':bestep})
  print('EPOCH',seed,key,ep+1,round(va,5),round(row['accepted'],4),round(row['noop'],4),round(row['seconds'],2),flush=True)
 save(root/(key+'.pt'),{'weight':bw,'best_epoch':bestep})
 write(root/(key+'.json'),{'best_epoch':bestep,'history':history})
 return bw,history
def metrics(anchor,comp,method,y,affected):
 b=anchor==y;f=comp==y;r=method==y;h=b&~f;rh=b&~r;resc=h&r;new=b&f&~r
 def count(a):return int(a.sum())
 def rate(a):return float(a.float().mean())
 bh=count(b);fh=count(h);mh=count(rh)
 return {'n':len(y),'base_acc':rate(b),'fixed_acc':rate(f),'method_acc':rate(r),'base_correct':bh,'fixed_harm':fh,'method_harm':mh,'rescued':count(resc),'new_harm':count(new),'fixed_help':count(~b&f),'method_help':count(~b&r),'retained_fixed_help':count(~b&f&r),'lost_fixed_help':count(~b&f&~r),'new_help':count(~b&~f&r),'net_suppression_pct':100*(fh-mh)/fh if fh else None,'gross_rescue_pct':100*count(resc)/fh if fh else None,'fixed_harm_rate_pct':100*fh/bh,'method_harm_rate_pct':100*mh/bh,'fixed_affected_acc':rate(f[affected]) if bool(affected.any()) else None,'method_affected_acc':rate(r[affected]) if bool(affected.any()) else None}
def main():
 print('GPU',torch.cuda.get_device_name(0),torch.__version__,flush=True);fit,probe,val,test=split();x,y=fit;tx,ty=test
 proto=F.normalize(x.reshape(C,30,768).mean(1),dim=1);sm=proto@proto.T;sm.fill_diagonal_(-float('inf'));wrong=sm.argmax(1)
 for seed in SEEDS:
  root=O/f'seed-{seed}';root.mkdir(exist_ok=True);init=torch.from_numpy(np.random.default_rng(seed).normal(0,.008,(768,C)).astype(np.float32)).cuda()
  def run(key,method,start,teacher=None,anchor=None,epochs=E,plan=None):
   f=root/(key+'.pt');h=root/(key+'.json')
   if f.exists() and h.exists():return torch.load(f,map_location=DEVICE,weights_only=True)['weight'],json.loads(h.read_text())['history']
   print('START',seed,key,flush=True);return train(seed,key,method,root,start,fit,probe,val,teacher,anchor,epochs,plan)
  anchor,_=run('anchor','base',init,epochs=BASE);run('ce_continue','ce_continue',anchor)
  raw=soft((x@anchor)/T);permutation=np.random.default_rng(seed+55001).permutation(C)
  for li,(level,(frac,strength)) in enumerate(LEVELS.items()):
   mask=torch.zeros(C,device=DEVICE,dtype=torch.bool);mask[torch.as_tensor(permutation[:int(frac*C)],device=DEVICE)]=True;mi=mask[y]
   q=raw.clone();q[mi]*=1-strength;q[torch.where(mi)[0],wrong[y[mi]]]+=strength
   np.save(root/(level+'-affected.npy'),mask.cpu().numpy())
   run(level+'-fixed','fixed',anchor,q,anchor)
   run(level+'-trust_fixed','trust_fixed',anchor,q,anchor)
   for gi,gate in enumerate(('projected','risk_core','anchor_guard')):
    _,hist=run(level+'-'+gate,gate,anchor,q,anchor)
    rng=np.random.default_rng(99171+seed+50000*li+70000*gi);plan=[rng.permutation(ep['choices']).tolist() for ep in hist];assert all(sorted(p)==sorted(e['choices']) for p,e in zip(plan,hist))
    run(level+'-'+gate+'-random','projected_random' if gate=='projected' else 'random_matched',anchor,q,anchor,plan=plan)
  print('SEED COMPLETE',seed,flush=True)
 # Heldout predictions after ALL training and matching-control choices are fixed.
 rows=[];sample={}
 for seed in SEEDS:
  root=O/f'seed-{seed}';load=lambda k: torch.load(root/(k+'.pt'),map_location=DEVICE,weights_only=True)['weight'];a=pred(load('anchor'),tx);cc=pred(load('ce_continue'),tx)
  sample[f'{seed}-anchor']=a.cpu().numpy()
  for level in LEVELS:
   affected=torch.from_numpy(np.load(root/(level+'-affected.npy'))).cuda()[ty];fx=pred(load(level+'-fixed'),tx);sample[f'{seed}-{level}-fixed']=fx.cpu().numpy()
   for arm in ['ce_continue','risk_core','anchor_guard','trust_fixed','projected']:
    p=cc if arm=='ce_continue' else pred(load(level+'-'+arm),tx);sample[f'{seed}-{level}-{arm}']=p.cpu().numpy()
    rows.append({'seed':seed,'level':level,'method':arm,'comparison':'fixed',**metrics(a,fx,p,ty,affected)})
    if arm not in ('ce_continue','trust_fixed'):
     rr=pred(load(level+'-'+arm+'-random'),tx);sample[f'{seed}-{level}-{arm}-random']=rr.cpu().numpy();rows.append({'seed':seed,'level':level,'method':arm,'comparison':'matched_random',**metrics(a,rr,p,ty,affected)})
 write(O/'results.json',rows);np.savez_compressed(O/'sample_predictions.npz',labels=ty.cpu().numpy(),**sample)
 with (O/'results.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for r in rows:print('TEST',json.dumps(r),flush=True)
 print('GPU STUDY COMPLETE',flush=True)
if __name__=='__main__':main()

"""Post-hoc frozen-checkpoint audit. No fitting or tuning on the official holdout.
Huang Jiahao, research lead; MONSTER, AI-assisted implementation and analysis.
CPU NumPy float32 reproduces the network math, distinct from original GPU BF16.
"""
import pathlib, zipfile, pickle, io, collections, hashlib, os, json, csv, time
import numpy as np
from scipy.special import erf
P=pathlib.Path(__file__).resolve().parent
D=pathlib.Path(os.environ.get('RACSD_ORIGINAL_ROOT','backup')).resolve()
files={f'{m}-{s}':f'checkpoints/{m}-{s}/best.pt' for m in ('base','fixed','risk') for s in (42,123,2026)}
old=zipfile.ZipFile(P/'RACSD-original-evidence.zip'); (P/'results').mkdir(exist_ok=True)
sha={v.split()[1]:v.split()[0] for v in old.read('research/results/evidence.sha256').decode().splitlines() if len(v.split())>=2}
formal={(r['mode'],r['seed']):r for r in json.loads(old.read('official_heldout_results.json'))}
class SafeTensorReader(pickle.Unpickler):
 def __init__(self,data,z):
  super().__init__(io.BytesIO(data));self.z=z
 def find_class(self,m,n):
  if (m,n)==('collections','OrderedDict'):return collections.OrderedDict
  if (m,n)==('torch','FloatStorage'):return np.float32
  if (m,n)==('torch._utils','_rebuild_tensor_v2'):return self.tensor
  raise ValueError('Unexpected pickle global '+m+'.'+n)
 def persistent_load(self,p):
  kind,dtype,key,loc,n=p
  assert kind=='storage' and dtype is np.float32 and key.isdigit()
  a=np.frombuffer(self.z.read('best/data/'+key),dtype='<f4')
  assert len(a)==n
  return a
 @staticmethod
 def tensor(storage,offset,size,stride,requires_grad,hooks):
  assert offset==0 and np.prod(size)==len(storage)
  a=storage.reshape(size)
  assert tuple(s//4 for s in a.strides)==stride
  return a
def load(name):
 f=D/files[name]; digest=hashlib.sha256(f.read_bytes()).hexdigest()
 assert digest==sha['checkpoints/'+name+'/best.pt'],name
 with zipfile.ZipFile(f) as z: ck=SafeTensorReader(z.read('best/data.pkl'),z).load()
 assert ck['mode']+'-'+str(ck['seed'])==name
 return ck['model'],digest
def norm(a,w,b):return (a-a.mean(1,keepdims=True))/np.sqrt(a.var(1,keepdims=True)+1e-5)*w+b
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
def lin(a,w,b):return a@w.T+b
def bf(a):
 a=np.ascontiguousarray(a,dtype=np.float32);u=a.view(np.uint32);u=(u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000);return u.view(np.float32)
def predict(w,x,precision):
 B=bf if precision=='bf16_sim' else lambda a:a
 W=B(unit(w['w']));out=[]
 for start in range(0,len(x),1024):
  a=x[start:start+1024].astype(np.float32)
  a=norm(a,w['norm.weight'],w['norm.bias'])
  q=B(lin(B(a),B(w['proj.weight']),B(w['proj.bias'])))
  z=norm(q,w['res.0.weight'],w['res.0.bias'])
  z=B(lin(B(z),B(w['res.1.weight']),B(w['res.1.bias'])))
  z=B(z*.5*(1+erf(z/np.sqrt(np.float32(2)))))
  z=B(lin(B(z),B(w['res.4.weight']),B(w['res.4.bias'])))
  z=B(q+B(np.float32(.35)*z))
  a=B(unit(z));s=B(a@W.T)
  out.append(s.argmax(1).astype(np.int16))
 return np.concatenate(out)
def audit(b,f,r,y,seed):
 b,f,r=b==y,f==y,r==y
 fixed_harm=b&~f
 risk_harm=b&~r
 rescued=fixed_harm&r
 introduced=b&f&~r
 fixed_help=~b&f; risk_help=~b&r
 retained_help=fixed_help&r; new_help=~b&~f&r
 def n(a):return int(a.sum())
 d=dict(seed=seed,n=len(b),baseline_correct=n(b),fixed_correct=n(f),risk_correct=n(r),
        fixed_harm=n(fixed_harm),risk_harm=n(risk_harm),rescued=n(rescued),new_harm=n(introduced),
        unchanged_harm=n(fixed_harm&~r),fixed_help=n(fixed_help),risk_help=n(risk_help),retained_fixed_help=n(retained_help),lost_fixed_help=n(fixed_help&~r),new_help=n(new_help))
 d.update(fixed_harm_rate_pct=100*d['fixed_harm']/d['baseline_correct'],risk_harm_rate_pct=100*d['risk_harm']/d['baseline_correct'],gross_rescue_pct=100*d['rescued']/d['fixed_harm'],net_suppression_pct=100*(d['fixed_harm']-d['risk_harm'])/d['fixed_harm'],new_harm_pct_baseline_correct=100*d['new_harm']/d['baseline_correct'])
 assert d['risk_harm']==d['fixed_harm']-d['rescued']+d['new_harm']
 by=np.bincount(y,minlength=10000); cb=np.bincount(y,weights=b,minlength=10000);cf=np.bincount(y,weights=f,minlength=10000);cr=np.bincount(y,weights=r,minlength=10000)
 d.update(fixed_classes_harmed=int((cf<cb).sum()),risk_classes_harmed=int((cr<cb).sum()),fixed_harmed_classes_restored=int(((cf<cb)&(cr>=cb)).sum()),new_harmed_classes=int(((cf>=cb)&(cr<cb)).sum()),class_net_suppression_pct=float(100*((cf<cb).sum()-(cr<cb).sum())/(cf<cb).sum()))
 return d, np.column_stack([np.bincount(y,weights=a,minlength=10000) for a in [b,f,r,fixed_harm,risk_harm,rescued,introduced,fixed_help,risk_help]])
def main():
 x=np.load(D/'features/val.npy',mmap_mode='r');y=np.load(D/'features/val_y.npy')
 assert x.shape==(100000,768) and y.shape==(100000,) and len(np.unique(y))==10000
 print('FEATURES VERIFIED',x.shape,x.dtype,y.shape,np.bincount(y).min(),np.bincount(y).max(),flush=True)
 preds={};checks={}
 for sd in [42,123,2026]:
  for mode in ['base','fixed','risk']:
   name=f'{mode}-{sd}';w,h=load(name);t=time.time()
   pred=predict(w,x,'float32');acc=float((pred==y).mean());prev=formal[(mode,sd)]['top1'];checks[name]={'sha256':h,'cpu_fp32_accuracy':acc,'original_gpu_bf16_accuracy':prev,'delta_pp':100*(acc-prev)}
   preds[name]=pred;np.save(P/'results'/f'{name}-predictions.npy',pred)
   print(name, 'CPU_FP32',acc,'GPU_BF16',prev,'seconds',round(time.time()-t,1),flush=True)
  d,c=audit(*[preds[f'{m}-{sd}'] for m in ['base','fixed','risk']],y,sd)
  print('AUDIT',json.dumps(d),flush=True);np.save(P/'results'/f'class_counts-{sd}.npy',c)
 out=[];cs=[]
 for sd in [42,123,2026]:
  d,c=audit(*[preds[f'{m}-{sd}'] for m in ['base','fixed','risk']],y,sd);out.append(d);cs.append(c)
 C=np.sum(cs,axis=0);rng=np.random.default_rng(73030)
 def stat(a):
  b,f,r,fh,rh,re,ne,fp,rp=a.sum(axis=0)
  return np.array([100*(fh-rh)/fh,100*re/fh,100*(rh-fh)/b,100*(r-f)/300000])
 bs=[]
 for i in range(4000):bs.append(stat(C[rng.integers(0,len(C),len(C))]))
 total={k:sum(d[k] for d in out) for k in ['n','baseline_correct','fixed_correct','risk_correct','fixed_harm','risk_harm','rescued','new_harm','unchanged_harm','fixed_help','risk_help','retained_fixed_help','lost_fixed_help','new_help','fixed_classes_harmed','risk_classes_harmed','fixed_harmed_classes_restored','new_harmed_classes']}
 summary={'pooled_counts':total,'fixed_harm_rate_pct':100*total['fixed_harm']/total['baseline_correct'],'risk_harm_rate_pct':100*total['risk_harm']/total['baseline_correct'],'gross_rescue_pct':100*total['rescued']/total['fixed_harm'],'net_suppression_pct':100*(total['fixed_harm']-total['risk_harm'])/total['fixed_harm'],'new_harm_pct_baseline_correct':100*total['new_harm']/total['baseline_correct'],'class_net_suppression_pct':100*(total['fixed_classes_harmed']-total['risk_classes_harmed'])/total['fixed_classes_harmed'],'conditional_bootstrap_95_pct':dict(zip(['net_suppression_pct','gross_rescue_pct','harm_rate_delta_pp','accuracy_delta_pp'],np.percentile(bs,[2.5,97.5],axis=0).T.tolist()))}
 result={'scope':'Post-hoc sample-level negative-transfer audit on previously revealed iNat official holdout. NumPy CPU FP32 predictions, not exact GPU BF16; all nine checkpoint SHA256 matched prior evidence. Three repeated seed-image outcomes not independent; species cluster bootstrap conditional on fitted heads, no retraining uncertainty. Negative transfer defined operationally as baseline-correct then wrong after distillation; not causal knowledge-transfer attribution.','checks':checks,'seed_results':out,'summary':summary}
 (P/'results'/'negative_transfer_audit.json').write_text(json.dumps(result,indent=2))
 with (P/'results'/'negative_transfer_audit.csv').open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
 print('RESULT',json.dumps(summary),flush=True)
if __name__=='__main__': main()

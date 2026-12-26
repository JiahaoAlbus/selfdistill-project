"""CTPD research inference demo. Huang Jiahao; AI-assisted engineering MONSTER.
Local-only application: feature inputs or user-owned images, no external image transfer.
"""
import argparse,json,pathlib,io,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
P=pathlib.Path(__file__).resolve().parent
HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CTPD — Knowledge Transfer Lab</title><style>:root{--blue:#002fa7;--ink:#101828}*{box-sizing:border-box}body{margin:0;background:#f6f7fb;color:var(--ink);font:16px system-ui,sans-serif}header{padding:48px max(5vw,24px);background:var(--blue);color:white}header small{letter-spacing:.14em}header h1{font-size:clamp(40px,8vw,94px);line-height:.95;letter-spacing:-.06em;margin:18px 0}header p{max-width:720px;line-height:1.5}main{max-width:1150px;padding:28px;margin:auto}section{border:1px solid #d2d8e5;background:white;padding:24px;margin:16px 0}h2,h3{letter-spacing:-.03em}button,select{font:inherit;padding:10px 14px;border:1px solid var(--blue)}button{color:white;background:var(--blue);font-weight:bold}#results{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}.card{background:white;border-top:5px solid var(--blue);padding:18px;overflow-wrap:anywhere}.bar{height:6px;background:var(--blue);margin:5px 0 14px}small{color:#566174}img{max-width:100%;max-height:200px}label{display:block;margin:12px 0}</style><header><small style="color:white">HUANG JIAHAO · CTPD RESEARCH / AI-ASSISTED</small><h1>Learn more.<br>Lose less.</h1><p>Corrected-Trust Projected Distillation · 2,048 species · same inference architecture · actual trained seed-42 weights.</p></header><main><section><h2>Run actual local inference</h2><p>Choose a user-owned photo (requires the pinned local DINOv2 model) or a 768-dimensional feature in .npy format. Select the teacher corruption condition to compare real checkpoints.</p><label>Condition <select id="level"><option>clean</option><option>moderate</option><option selected>severe</option></select></label><input id="f" type="file" accept="image/*,.npy"><button id="go">Compare models</button><p id="msg" role="status"></p><img id="preview" alt=""></section><div id="results"></div><section><h2>What do the comparisons mean?</h2><p>The classifier has the same parameters for each method. Sample predictions are not accuracy guarantees. Controlled corruption severity applies during training, not to your photo. See the research report for paired counts, uncertainty, matched random baselines, and limitations.</p></section></main><script>let f=document.querySelector('#f'),msg=document.querySelector('#msg'),go=document.querySelector('#go'),results=document.querySelector('#results');f.onchange=()=>{if(f.files[0]?.type.startsWith('image/'))document.querySelector('#preview').src=URL.createObjectURL(f.files[0]);};go.onclick=async()=>{if(!f.files[0])return;go.disabled=true;msg.textContent='Running local inference…';results.replaceChildren();try{let level=document.querySelector('#level').value;let q=await fetch('/predict?level='+encodeURIComponent(level)+'&kind='+(f.files[0].name.endsWith('.npy')?'feature':'image'),{method:'POST',body:f.files[0]});let d=await q.json();if(!q.ok)throw Error(d.error);for(let [k,v] of Object.entries(d.models)){let a=document.createElement('article');a.className='card';let h=document.createElement('h2');h.textContent=k;a.append(h);for(let r of v.top5){let p=document.createElement('div');p.textContent=r.species+' '+(r.probability*100).toFixed(2)+'%';a.append(p);let bar=document.createElement('div');bar.className='bar';bar.style.width=(100*r.probability)+'%';a.append(bar)}results.append(a)}msg.textContent='Completed · '+d.kind+' · seed 42'}catch(e){msg.textContent=e.message}finally{go.disabled=false}}</script></html>'''
class Demo:
 def __init__(self,backbone=None,device='cpu'):
  self.z=np.load(P/'heads.npz');self.names=json.loads((P/'labels.json').read_text());self.meta=json.loads((P/'metadata.json').read_text());self.device=device;self.path=backbone;self.backbone=None;self.lock=threading.Lock()
 def feature(self,ft,level):
  if level not in ('clean','moderate','severe'):raise ValueError('Unknown condition')
  x=np.asarray(ft,dtype=np.float32).reshape(-1)
  if x.shape!=(768,) or not np.isfinite(x).all() or np.linalg.norm(x)<1e-9:raise ValueError('Expected a finite nonzero 768-dimensional feature')
  x=x/np.linalg.norm(x)*np.float32(np.sqrt(768));out={}
  for n,k in [('CE anchor','anchor'),('Fixed KD',level+'-fixed'),('CTPD',level+'-projected')]:
   t=time.perf_counter();a=x@self.z[k];a-=a.max();a=np.exp(a);a/=a.sum();ids=np.argsort(a)[-5:][::-1]
   out[n]={'epoch':self.meta['epochs'][k],'head_ms':(time.perf_counter()-t)*1000,'top5':[{'class':int(i),'species':self.names[int(i)],'probability':float(a[i])} for i in ids]}
  return {'seed':42,'condition':level,'kind':'feature','models':out}
 def image(self,raw,level):
  if not self.path:raise ValueError('For image inference supply --backbone pointing to the pinned DINOv2 model; or use --features')
  import torch
  import torch.nn.functional as F
  from PIL import Image
  from torchvision import transforms
  from transformers import AutoModel
  Image.MAX_IMAGE_PIXELS=25000000
  with Image.open(io.BytesIO(raw)) as im:
   tr=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
   x=tr(im.convert('RGB')).unsqueeze(0).to(self.device)
  with self.lock,torch.inference_mode():
   if self.backbone is None:self.backbone=AutoModel.from_pretrained(self.path,local_files_only=True,trust_remote_code=False).eval().to(self.device)
   z=self.backbone(pixel_values=x).last_hidden_state.float();ft=torch.cat([F.normalize(z[:,0],dim=1),F.normalize(z[:,1:].mean(1),dim=1)],1)[0].cpu().numpy().astype(np.float16)
  d=self.feature(ft,level);d['kind']='image';return d
def main():
 p=argparse.ArgumentParser();p.add_argument('--features',type=pathlib.Path);p.add_argument('--image',type=pathlib.Path);p.add_argument('--backbone',type=pathlib.Path);p.add_argument('--device',default='cpu');p.add_argument('--condition',choices=['clean','moderate','severe'],default='severe');p.add_argument('--serve',action='store_true');p.add_argument('--port',type=int,default=7860);a=p.parse_args()
 d=Demo(a.backbone,a.device)
 if a.features:print(json.dumps(d.feature(np.load(a.features,allow_pickle=False),a.condition),indent=2));return
 if a.image:print(json.dumps(d.image(a.image.read_bytes(),a.condition),indent=2));return
 if not a.serve:p.error('choose --features, --image or --serve')
 from urllib.parse import urlparse,parse_qs
 class H(BaseHTTPRequestHandler):
  def send(self,obj,status=200,mime='application/json'):
   b=obj.encode() if isinstance(obj,str) else json.dumps(obj).encode();self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
  def do_GET(self):
   if self.path=='/':self.send(HTML,mime='text/html; charset=utf-8')
   else:self.send({'error':'Not found'},404)
  def do_POST(self):
   try:
    u=urlparse(self.path);q=parse_qs(u.query);assert u.path=='/predict';n=int(self.headers.get('Content-Length','0'));assert 0<n<=20*1024*1024,'Invalid payload size';raw=self.rfile.read(n);level=q.get('level',['severe'])[0]
    ans=d.feature(np.load(io.BytesIO(raw),allow_pickle=False),level) if q.get('kind',['image'])[0]=='feature' else d.image(raw,level);self.send(ans)
   except Exception as exc:self.send({'error':str(exc)},400)
 print('http://127.0.0.1:'+str(a.port),flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),H).serve_forever()
if __name__=='__main__':main()

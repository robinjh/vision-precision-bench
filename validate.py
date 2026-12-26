"""Independent persisted-result checks. Does not run training or GPUs."""
import json,hashlib,statistics,math,sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;r=json.loads((p/'results.json').read_text());assert len(r['loss'])==8;assert r['quantization']['weight_dtype']=='torch.qint8' and r['quantization']['engine']=='onednn';assert ('--no-checkpoint' in sys.argv and not (p/'fp32_state.pt').exists()) or hashlib.sha256((p/'fp32_state.pt').read_bytes()).hexdigest()==r['protocol']['checkpoint_sha256'];assert set(r['results'])=={'cpu_fp32','cuda_fp32','cuda_fp16','cpu_int8'}
base=r['results']['cpu_fp32']['predictions'];checks=0
for model,o in r['results'].items():
 for name,labels in [('normal',r['labels']),('stress',r['labels_stress'])]:
  y=np.array(labels);pred=np.array(o['predictions'][name]);assert y.shape==pred.shape==(800,);assert (pred>=0).all() and (pred<4).all();conf=np.zeros((4,4),int);np.add.at(conf,(y,pred),1);m=o['metrics'][name];assert m['confusion']==conf.tolist() and m['correct']==int((y==pred).sum()) and m['accuracy']==float((y==pred).mean()); f1=np.mean([2*conf[i,i]/max(1,conf[i].sum()+conf[:,i].sum()) for i in range(4)]);assert abs(f1-m['macro_f1'])<1e-12
  if model!='cpu_fp32':assert m['agreement_vs_cpu_fp32']==float((pred==np.array(base[name])).mean())
  checks+=1
 for t in o['timing']:
  raw=sum(t['raw_ms'],[]);assert len(raw)==300 and min(raw)>0;assert statistics.median(raw)==t['median_ms'] and sorted(raw)[math.ceil(.95*len(raw))-1]==t['p95_ms'];assert abs(t['items_s']-1000*t['batch']/statistics.mean(raw))<1e-9;checks+=1
print('PASS',checks,'metrics/timing groups, 6400 predictions, 2400 timings')


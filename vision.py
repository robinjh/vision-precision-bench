"""Matched precision study on an original synthetic wafer-map defect classifier.
CPU INT8 is a real static quantized oneDNN backend, not a claimed CUDA INT8 path.
"""
import argparse, copy, hashlib, importlib.util, json, os, platform, statistics, subprocess, time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.ao import quantization as tq
HERE=Path(__file__).resolve().parent
SRC=HERE/'fixture_source.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generated_module():
 s=importlib.util.spec_from_file_location('fixture',SRC);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class CNN(nn.Module):
 def __init__(self):
  super().__init__();self.quant=tq.QuantStub();self.conv1=nn.Conv2d(1,16,3,padding=1);self.relu1=nn.ReLU();self.pool1=nn.MaxPool2d(2);self.conv2=nn.Conv2d(16,32,3,padding=1);self.relu2=nn.ReLU();self.pool2=nn.MaxPool2d(2);self.conv3=nn.Conv2d(32,48,3,padding=1);self.relu3=nn.ReLU();self.pool3=nn.AvgPool2d(3,3);self.fc=nn.Linear(48*16,4);self.dequant=tq.DeQuantStub()
 def forward(self,x):
  x=self.quant(x);x=self.pool1(self.relu1(self.conv1(x)));x=self.pool2(self.relu2(self.conv2(x)));x=self.pool3(self.relu3(self.conv3(x)));return self.dequant(self.fc(x.flatten(1)))
def gpu_guard(idle=False):
 s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines(); used,util,temp=map(float,s[0].split(','));
 if used>14500 or temp>82 or (idle and (used>1600 or util>5)):raise RuntimeError(f'GPU guard failed {used}/{util}/{temp}')
 return [used,util,temp]
def center(x,m):return (x-x[:,0,m.MASK.astype(bool)].mean(1)[:,None,None,None]*m.MASK[None,None,:,:]).astype(np.float32)
def make_dataset(m,n,seed,kind):
 a,y=m.shapes(n,seed)
 if kind=='train':a=m.stress(a,seed+100,(.65,1.35),(0.,.12))
 if kind=='stress':a=m.stress(a,seed+100,(.45,.75),(.12,.20))
 x=center(m.view(a,y,'random',seed+200),m);return x,y
def hashes(a):return set(hashlib.sha256(x.tobytes()).hexdigest() for x in a)
def sync(dev):
 if dev.type=='cuda':torch.cuda.synchronize(dev)
def infer(m,x,dev,dtype,batch=64):
 y=[]
 with torch.inference_mode():
  for i in range(0,len(x),batch):y.append(m(torch.from_numpy(x[i:i+batch]).to(device=dev,dtype=dtype)).float().cpu())
 return torch.cat(y).numpy()
def timing(model,x,dev,dtype,batch):
 # Resident tensors only: excludes H2D, dataloading and model load. Both CPU and GPU synchronized.
 data=torch.from_numpy(x[:batch]).to(device=dev,dtype=dtype);times=[]
 with torch.inference_mode():
  for _ in range(15):model(data)
  sync(dev)
  for repeat in range(3):
   block=[]
   for _ in range(100):
    sync(dev);t=time.perf_counter_ns();model(data);sync(dev);block.append((time.perf_counter_ns()-t)/1e6)
   times.append(block)
 flat=sum(times,[]);p95=sorted(flat)[mathceil(.95*len(flat))-1]
 return {'batch':batch,'rounds':3,'iterations_per_round':100,'median_ms':statistics.median(flat),'p95_ms':p95,'mean_ms':statistics.mean(flat),'items_s':1000*batch/statistics.mean(flat),'raw_ms':times}
def mathceil(x):return int(np.ceil(x))
def weight_hash(model):
 h=hashlib.sha256()
 for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def eval_model(model,sets,dev,dtype,baseline=None):
 if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev); gpu_guard()
 pred={};stats={}
 for name,(x,y) in sets.items():
  logits=infer(model,x,dev,dtype);assert np.isfinite(logits).all();p=logits.argmax(1);pred[name]=p.tolist();tr={'accuracy':float((p==y).mean()),'correct':int((p==y).sum()),'n':len(y),'confusion':np.zeros((4,4),int).tolist()};conf=np.zeros((4,4),int);np.add.at(conf,(y,p),1);tr['confusion']=conf.tolist();tr['macro_f1']=float(np.mean([2*conf[i,i]/max(1,conf[i,:].sum()+conf[:,i].sum()) for i in range(4)]));stats[name]=tr
  if baseline is not None:tr['agreement_vs_cpu_fp32']=float((p==np.array(baseline[name])).mean())
 latency=[timing(model,sets['normal'][0],dev,dtype,b) for b in (1,32)]
 return {'metrics':stats,'predictions':pred,'timing':latency,'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None,'gpu_guard_after':gpu_guard() if dev.type=='cuda' else None}
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--out',type=Path,default=HERE/'results.json');p.add_argument('--epochs',type=int,default=8);a=p.parse_args();assert 1<=a.epochs<=20
 m=generated_module();torch.set_num_threads(4);torch.manual_seed(20261226);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 dev=torch.device(a.device)
 if dev.type=='cuda':gpu_guard(idle=True);torch.cuda.manual_seed_all(20261226)
 tr,ty=make_dataset(m,1600,7101,'train');cal,cy=make_dataset(m,400,7102,'normal');te,z=make_dataset(m,800,7103,'normal');stress,z2=make_dataset(m,800,7103,'stress');assert np.array_equal(z,z2);assert not hashes(tr)&hashes(cal) and not hashes(tr)&hashes(te) and not hashes(cal)&hashes(te)
 model=CNN().to(dev);opt=torch.optim.Adam(model.parameters(),lr=.001);lossf=nn.CrossEntropyLoss();rng=np.random.default_rng(7104);tx=torch.from_numpy(tr).to(dev);targ=torch.from_numpy(ty).to(dev);losses=[]
 for epoch in range(a.epochs):
  model.train();acc=0.
  for ix in np.array_split(rng.permutation(len(ty)),13):
   idx=torch.from_numpy(ix).to(dev);opt.zero_grad(set_to_none=True);l=lossf(model(tx[idx]),targ[idx]);l.backward();opt.step();acc+=float(l.detach())*len(ix)
  sync(dev);losses.append(acc/len(ty));print('epoch',epoch+1,losses[-1],flush=True)
  if dev.type=='cuda':gpu_guard()
 model.eval();cpu=copy.deepcopy(model).cpu();wh=weight_hash(cpu);torch.save(cpu.state_dict(),a.out.parent/'fp32_state.pt');sets={'normal':(te,z),'stress':(stress,z2)}
 out={'protocol':{'source_sha256':sha(SRC),'seed':20261226,'train/cal/test_seeds':[7101,7102,7103],'train_n':1600,'calibration_n':400,'test_n':800,'stress_same_test_patterns':True,'epochs':a.epochs,'training_device':str(dev),'torch':torch.__version__,'python':platform.python_version(),'cuda_gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else None,'timing':'resident input, synchronized end-to-end forward; 15 warmups, 3 x100; no transfers/model load; actual CPU/GPU backends separate','weights_sha256':wh,'checkpoint_sha256':sha(a.out.parent/'fp32_state.pt'),'dataset_hashes':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in [('train',tr),('cal',cal),('test',te),('stress',stress)]},'calibration_labels_not_used':True,'synthetic_only':True},'loss':losses,'results':{}}
 out['results']['cpu_fp32']=eval_model(cpu,sets,torch.device('cpu'),torch.float32);base=out['results']['cpu_fp32']['predictions']
 if dev.type=='cuda':
  # exact same FP32 source state, no training difference
  out['results']['cuda_fp32']=eval_model(copy.deepcopy(cpu).to(dev),sets,dev,torch.float32,base)
  out['results']['cuda_fp16']=eval_model(copy.deepcopy(cpu).to(dev).half(),sets,dev,torch.float16,base)
 else:out['cuda_not_run']='no idle CUDA requested'
 torch.backends.quantized.engine='onednn';quant=copy.deepcopy(cpu).eval();tq.fuse_modules(quant,[['conv1','relu1'],['conv2','relu2'],['conv3','relu3']],inplace=True);quant.qconfig=tq.get_default_qconfig('onednn');tq.prepare(quant,inplace=True)
 with torch.inference_mode():
  for i in range(0,len(cal),32):quant(torch.from_numpy(cal[i:i+32]))
 tq.convert(quant,inplace=True);assert quant.conv1.weight().dtype==torch.qint8 and quant.fc.weight().dtype==torch.qint8;assert 'quantized' in type(quant.conv1).__module__;assert weight_hash(cpu)==wh
 out['quantization']={'engine':torch.backends.quantized.engine,'conv_type':str(type(quant.conv1)),'linear_type':str(type(quant.fc)),'weight_dtype':str(quant.conv1.weight().dtype),'same_fp32_source_hash':wh,'gpu_int8':'NOT RUN, no confirmed GPU INT8 kernel path'};out['results']['cpu_int8']=eval_model(quant,sets,torch.device('cpu'),torch.float32,base);out['labels']=z.tolist();out['labels_stress']=z2.tolist();a.out.write_text(json.dumps(out,indent=2),encoding='utf-8');print({k:{'normal':v['metrics']['normal']['accuracy'],'stress':v['metrics']['stress']['accuracy'],'batch1ms':v['timing'][0]['median_ms'],'batch32ms':v['timing'][1]['median_ms']} for k,v in out['results'].items()},flush=True)
if __name__=='__main__':main()


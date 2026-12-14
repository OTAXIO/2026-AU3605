"""Atomic, epoch-boundary recovery. Only restore within the same training run."""
import json
from pathlib import Path
import sys
import torch

def run_id():
    return json.loads(Path('results/training_status.json').read_text())['start']

def save(folder,history,model,opt,scheduler,scaler,*,ema=None,rng=None,best=None):
    path=folder/'training_state.pt'
    data=dict(run=run_id(),history=history,model=model.state_dict(),opt=opt.state_dict(),
              scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),cpu=torch.get_rng_state())
    if torch.cuda.is_available():data['cuda']=torch.cuda.get_rng_state_all()
    if ema is not None:data['ema']=ema.state_dict()
    if rng is not None:data['rng']=rng.bit_generator.state
    if best is not None:data['best']=best
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)

def restore(folder,model,opt,scheduler,scaler,*,ema=None,rng=None):
    path=folder/'training_state.pt'
    if '--resume' not in sys.argv or not path.is_file():return [],None
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['run']!=run_id():return [],None
    for key,obj in [('model',model),('opt',opt),('scheduler',scheduler),('scaler',scaler),('ema',ema)]:
        if obj is not None:obj.load_state_dict(data[key])
    torch.set_rng_state(data['cpu'])
    if 'cuda' in data:torch.cuda.set_rng_state_all(data['cuda'])
    if rng is not None:rng.bit_generator.state=data['rng']
    print('Recovered',folder,len(data['history']),'epochs',flush=True)
    return data['history'],data.get('best')

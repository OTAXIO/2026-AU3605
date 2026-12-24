"""Training-only by default. Evaluation is a separate, explicit invocation.

--weights rebuilds every downstream product from the released weights without training.
"""
from pathlib import Path
from datetime import datetime
import os, subprocess, sys, json, csv, time
import psutil
from filelock import FileLock
import current_run
root=Path(__file__).resolve().parent
os.chdir(root)
results=root/'results'
stages=[f'train_a.py {i}' for i in range(1,6)]+['train_c.py','align.py','segment.py','repair.py','pca.py']
from_weights=[f'train_a.py {i} --weights' for i in range(1,6)]+['align.py','segment.py','repair.py','pca.py']
evaluation=['align.py --evaluate','segment.py --evaluate','repair.py --evaluate','pca.py --evaluate']
def start():
    evaluate='--evaluate' in sys.argv
    weights='--weights' in sys.argv
    if evaluate and weights:raise SystemExit('Run --weights first, then --evaluate.')
    state_path=results/('evaluation_status.json' if evaluate else 'training_status.json')
    resume='--resume' in sys.argv
    for name in ['training','evaluation']:
        prior=current_run.status(name)
        if prior.get('status')!='running':continue
        log=results/(name+'.log')
        recent=log.exists() and time.time()-log.stat().st_mtime<180
        if psutil.pid_exists(prior['pid']) or psutil.pid_exists(prior.get('child',prior['pid'])) or recent:
            raise SystemExit(f"{name} is already running; refusing to start another copy.")
    if evaluate:current_run.require_current()
    state=dict(pid=os.getpid(),start=datetime.now().isoformat(),stages=evaluation if evaluate else from_weights if weights else stages,done=[],split=current_run.split_hash())
    if resume:
        previous=json.loads(state_path.read_text())
        if previous['status']=='completed':raise SystemExit('Already complete.')
        if previous['stages']!=state['stages']:raise SystemExit('Stage layout changed.')
        if current_run.split_changed(previous):
            raise SystemExit('Data split changed; refusing to restore incompatible checkpoints.')
        if evaluate and previous['start']<current_run.status('training')['updated']:
            raise SystemExit('Training changed; start a new evaluation.')
        state.update(start=previous['start'],done=previous['done'],resumed=datetime.now().isoformat())
    if not evaluate:(results/'training.pid').write_text(str(os.getpid()),encoding='ascii')
    def status(label,stage):
        state.update(status=label,stage=stage,updated=datetime.now().isoformat())
        tmp=state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2),encoding='utf8')
        tmp.replace(state_path)
        print(state['updated'],label,stage,flush=True)
    for step in state['stages'][len(state['done']):]:
        try:
            args=[sys.executable,'-X','utf8','-u',*step.split()]
            if resume and step.startswith(('train_a.py','train_c.py')):args.append('--resume')
            with subprocess.Popen(args,cwd=root) as child:
                state['child']=child.pid
                status('running',step)
                code=child.wait()
                state.pop('child')
                if code:raise subprocess.CalledProcessError(code,args)
            if step.startswith('train_a.py 5'):
                rows=[]
                for i in range(1,6):
                    with (results/'A'/f'fold{i}'/'metrics.csv').open() as f:rows.extend(csv.DictReader(f))
                assert len(set(r['key'] for r in rows))==413
                with (results/'A'/'oof_metrics.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        except Exception:
            status('failed',step)
            raise
        state['done'].append(step)
    status('completed',None)
if __name__=='__main__':
    with FileLock(str(results/'queue.lock'),timeout=0):
        start()


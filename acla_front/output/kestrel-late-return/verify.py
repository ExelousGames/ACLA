"""Recompute reward, calibration and pedal/steering measurements from the original archive."""
from experiment import *
import pandas as pd
out=subprocess.run(['node',str(HERE/'telemetry.cjs')],stdout=subprocess.PIPE,check=True)
clips=[json.loads(row) for row in out.stdout.splitlines()]
assert len(clips)==714
raw={(c['clipIndex'],r[0]):r for c in clips for r in c['rows'] if len(r)>=18}
src=np.load(CACHE/'prepared.npz')
mask=src['measured'].all(1)
ids=src['clipIndex'][mask]; row=src['targetRow'][mask]; idx=src['row'][mask]
r=src['stepReward'][mask]; cmd=src['values'][mask,:,:2]
obs=np.array([[raw[c,t][2] for t in target] for c,target in zip(ids,row)],dtype=float)
u=np.array([[raw[c,t][14:16] for t in target] for c,target in zip(ids,row)])
assert np.isfinite(obs).all() and np.isfinite(u).all()
assert np.allclose(obs,r,atol=1e-7) and np.allclose(cmd,u,atol=1e-7)
trained=set(src['clipIndex'][src['partition']=='train'])
th1,th2,accel=np.array([(r[14],s[14],(s[10]-r[10])/(s[1]-r[1])/3.6) for c in clips if c['clipIndex'] in trained for r,s in zip(c['rows'],c['rows'][1:]) if s[5] and r[5] and s[10]>40 and s[17]>0 and abs(s[15])<.3]).T
est=[]
for a,b in [(-1,-.7),(0,0),(.85,1)]:
    vals=accel[(th1>=a)&(th1<=b)&(th2>=a)&(th2<=b)]
    est.append(np.median(vals))
assert np.allclose(est,acc)
# Verify the cache's simulation origin selection against the original telemetry.
for name,split in [('prepared',tr),('seq-roll',va)]:
    ds=np.load(CACHE/(name+'.npz'))
    sel=(ds['partition']=='train') if name=='prepared' else ds['scheduled']
    x=ds['x'];elig=sel&(x[:,3]*360>=10)&(x[:,57]>0)&(x[:,1]>0)
    keep=[(c,row) for c,row in zip(ds['clipIndex'][elig],ds['row'][elig]) if raw[c,row][5]]
    assert keep==list(zip(C[split],d['row'][split]))
# Check saturation on complete logged plans.
audit=np.load(CACHE/'audit.npz');adv=audit['q'][mask]-audit['v'][mask]
logit=1.5*(adv[:,0,None]+adv[:,1:])
weights=np.exp(logit.clip(-np.log(100.),np.log(100.)))
assert np.allclose(weights,audit['weights'][mask])
diag={}
for flag in ['train','validation']:
    loc=src['partition'][mask]==flag
    w=weights[loc]
    diag[flag]={'n':int(loc.sum()),'entire_plan_floor':int((w.max(1)<.01001).sum()),'entire_plan_ceiling':int((w.min(1)>99.99).sum()),
                'fraction_control_weights_at_bound':float(((w<.01001)|(w>99.99)).mean())}
result={'sha256':sha,'generation':manifest['generation'],'clips':len(clips),'verified_plan_intervals':int(r.size),
        'largest_reward_error':float(abs(obs-r).max()),'largest_control_error':float(abs(cmd-u).max()),'calibration':est,'weights':diag}
print(result)
(HERE/'verified.json').write_text(json.dumps(result,indent=2))

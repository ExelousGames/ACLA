"""Paired frozen-encoder control-head updates on the supplied logged controls, without checkpoint writes."""
from measure import *
import time
torch.set_num_threads(1)
seeds=[27,41,93]

@torch.no_grad()
def run(d,h,w,improving):
    meta=json.loads((here/'verification.json').read_text())
    assert sha(weights_file)==meta['checkpoint']
    model=json.loads(weights_file.read_bytes())
    start=torch.tensor(model['model']['outputWeights'][:-1]).reshape(51,8,129)[:,:4].reshape(204,129).contiguous()
    sigma=torch.tensor(model['model']['recordedPlanCalibration'][:2])
    learning=model['configuration']['learning']
    tr=d['partition']=='train'
    val=(d['partition']=='validation')&d['measured'].all(1)
    assert tr.sum()==14910 and val.sum()==1051
    masks={'all':np.ones(val.sum(),bool),'improving':improving[val],
           'successful':d['outcome'][val]=='success','with_reverse':(d['values'][val,:,2]>0).any(1)}
    y=torch.from_numpy(d['values'][:,:,:4].copy())
    measured=torch.tensor(d['measured'])
    y[~measured]=0
    assert y.isfinite().all()
    x=torch.tensor(np.column_stack([h,np.ones(len(h),'f')]))
    actual=y[val]
    window_clip=d['clipIndex'][val]
    eyex=np.flatnonzero(np.flatnonzero(val)==choose(d)).item()
    rows=[];per_step=[];individual=[];predictions=[]
    def record(matrix,method,seed,sampler,epoch):
        a=(x[val]@matrix.T).reshape(-1,51,4)
        analog=a[:,:,:2].clamp(-10,10).tanh()
        pred=a[:,:,2:].argmax(-1)
        err=(analog-actual[:,:,:2]).abs()
        scaled=err/sigma
        huber=torch.where(scaled<1,.5*scaled**2,scaled-.5).mean(2)
        cross=-(a[:,:,2:].log_softmax(-1)*actual[:,:,2:]).sum(2)
        target=actual[:,:,2:].argmax(-1)
        loss=huber+cross
        assert torch.isfinite(loss).all()
        metrics={'control_loss':loss.numpy(),'pedal_mae':err[:,:,0].numpy(),'steering_mae':err[:,:,1].numpy(),
                 'direction_accuracy':(pred==target).float().numpy()}
        tag=dict(method=method,seed=seed,sampler=sampler,epoch=epoch)
        for group,flag in masks.items():
            rows.append(dict(**tag,group=group,n=flag.sum(),**{k:v[flag].mean() for k,v in metrics.items()},
                **{'last17_'+k:v[flag,34:].mean() for k,v in metrics.items()},
                reverse_recall=(pred[flag][target[flag]==0]==0).float().mean().item(),
                forward_accuracy=(pred[flag][target[flag]==1]==1).float().mean().item(),
                exact_direction_plan=(pred[flag]==target[flag]).all(1).float().mean().item()))
        if epoch in [0,3] and sampler in ['none','balanced']:
            for t in range(51):
                per_step.append(dict(**tag,step=t+1,**{k:v[:,t].mean() for k,v in metrics.items()}))
                predictions.append(dict(**tag,step=t+1,pedal=analog[eyex,t,0].item(),steering=analog[eyex,t,1].item(),
                     direction=2*pred[eyex,t].item()-1,recorded_pedal=actual[eyex,t,0].item(),recorded_steering=actual[eyex,t,1].item(),
                     recorded_direction=2*target[eyex,t].item()-1))
            for clip in np.unique(window_clip):
                flag=window_clip==clip
                individual.append(dict(**tag,clip=clip,n=flag.sum(),**{k:v[flag].mean() for k,v in metrics.items()}))
    record(start,'checkpoint',0,'none',0)
    t0=time.time()
    for sampler in ['balanced','once']:
        for seed in seeds:
            if sampler=='balanced':
                orders=np.load(cache/f'mh-50-{seed}.npy')[:3]
                assert ((d['outcome'][orders]=='success').sum(1)==7455).all()
            else:
                rng=np.random.default_rng(seed)
                orders=np.array([rng.permutation(np.flatnonzero(tr)) for i in range(3)])
            assert orders.shape==(3,14910) and tr[orders].all()
            batches=[torch.tensor(order,dtype=torch.long).split(32) for order in orders]
            for method,weights in w.items():
                z=torch.tensor(weights,dtype=torch.float32)*measured
                head=start.clone()
                optimizer=torch.optim.Adam([head],lr=learning['actorRate'])
                for ep,epoch in enumerate(batches,1):
                    for ix in epoch:
                        bx=x[ix]
                        out=(bx@head.T).reshape(-1,51,4)
                        target=y[ix]
                        analog=out[:,:,:2].clamp(-10,10).tanh()
                        ab=((analog-target[:,:,:2])/sigma).clamp(-1,1)*(1-analog.square())/(2*sigma)
                        gear=(out[:,:,2]-out[:,:,3]).sigmoid()-target[:,:,2]
                        grad=torch.cat((ab,gear[:,:,None],-gear[:,:,None]),2)
                        grad*=z[ix,:,None]/(51*len(ix))
                        head.grad=grad.flatten(1).T@bx
                        torch.nn.utils.clip_grad_norm_([head],learning['gradientNormLimit'],error_if_nonfinite=True)
                        optimizer.step()
                        head.clamp_(-learning['weightLimit'],learning['weightLimit'])
                    if ep in [1,3]:record(head,method,seed,sampler,ep)
            print(sampler,seed,'seconds',round(time.time()-t0,1),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(here/'training-runs.csv',index=False)
    summary=df.drop(columns='seed').groupby(['sampler','epoch','group','method'],sort=False).mean().reset_index()
    summary.to_csv(here/'training-summary.csv',index=False)
    for name,records in [('validation-steps',per_step),('example-predictions',predictions),('validation-clips',individual)]:
        pd.DataFrame(records).to_csv(here/(name+'.csv'),index=False)
    # Within-recording interval conditional on these windows, pairing all three orders.
    byclip=pd.DataFrame(individual).groupby(['method','clip']).mean(numeric_only=True).reset_index()
    base=byclip[byclip.method=='current']
    boot=np.random.default_rng(7281).integers(0,len(base),size=(5000,len(base)))
    intervals=[]
    for method,temp in byclip.groupby('method'):
        assert np.array_equal(temp['clip'].values,base['clip'].values)
        n=temp.n.values
        for metric in ['control_loss','pedal_mae','steering_mae','direction_accuracy']:
            diff=(temp[metric].values-base[metric].values)*n
            low,high=np.quantile(diff[boot].sum(1)/n[boot].sum(1),[.025,.975])
            intervals.append(dict(method=method,metric=metric,delta=diff.sum()/n.sum(),lo=low,hi=high))
    pd.DataFrame(intervals).to_csv(here/'paired-deltas.csv',index=False)
    print(summary[(summary.group=='all')&(summary.epoch!=1)].round(5).to_string(index=False))
    assert sha(weights_file)==meta['checkpoint']

if __name__=='__main__':
    if '--use-cache' in sys.argv:
        temp=np.load(here.parents[2]/'.tmp/kestrel-actor-weight-probe.npz')
        run(load(),temp['h'],{k:temp[k] for k in temp.files if k not in ['h','improving']},temp['improving'])
    else:
        run(*measure())

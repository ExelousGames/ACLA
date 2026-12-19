"""Repeat training without impact or blockage costs. Test with unchanged scoring."""
from train import train, seeds, methods, starts, HERE, decode, torch, np
from evaluate import evaluate, export, pd


def main():
    x,truth,_ = starts(np.random.default_rng(238423),1024)
    plans,weights = [],{}
    keys = [(seed,name) for seed in seeds for name in ('early','full')]
    for seed,name in keys:
        net = train(seed,name,collision_cost=False)
        weights.update({f'{name}_{seed}/{k}':v.detach().numpy() for k,v in net.state_dict().items()})
        with torch.inference_mode():
            plans.append(decode(net(x)))
    np.savez_compressed(HERE/'ablation-actors.npz',**weights)
    status,r,p,g,speed,advance = evaluate(truth,np.stack(plans),1.)
    rows = []
    for section,mask in [('all',truth[:,0]>0),('close',truth[:,0]<=2.),('other',truth[:,0]>2.)]:
        for j,(seed,name) in enumerate(keys):
            net = r[j,mask]
            rows.append(dict(group=section,method=name,seed=seed,n=int(mask.sum()),
                cleared=(status[j,mask]==1).mean(),contact=(status[j,mask]==-1).mean(),
                incomplete=(status[j,mask]==0).mean(),reversed=(speed[j,mask]<-.01).any(1).mean(),
                first10=net[:,:10].sum(1).mean(),last20=net[:,31:].sum(1).mean(),
                last20_penalty=p[j,mask,31:].sum(1).mean(),last20_positive=g[j,mask,31:].sum(1).mean(),
                raw_total=net.sum(1).mean(),discounted=(net@methods['full']).mean()))
    runs = pd.DataFrame(rows)
    export('ablation-runs.csv',runs)
    summary = runs.drop(columns='seed').groupby(['group','method'],as_index=False,sort=False).mean()
    export('ablation.csv',summary)
    print(summary.round(4).to_string(index=False))


if __name__=='__main__':
    main()

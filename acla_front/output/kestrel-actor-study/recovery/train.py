"""Train a neural, continuous 51-command policy from scalar simulated outcomes."""
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import argparse, json, math, time
import numpy as np
from numba import njit
import torch
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

HERE = Path(__file__).resolve().parent
CHECKPOINT = Path("F:/self driving model training/kestrel-self-driving-model-v0.4.4.0-IQL.json")
config = json.loads(CHECKPOINT.read_bytes())["configuration"]
assert np.allclose(config["actions"]["planTimesSeconds"], np.arange(51) / 10)
discount = config["learning"]["discount"] ** (.1 / config["learning"]["discountIntervalSeconds"])
assert config["reward"]["speedTolerance"] == 20 and config["reward"]["timingWeight"] == 1
steps = np.arange(51)
methods = {"early": .93**steps, "full": discount**steps, "late2x": discount**steps*(1+(steps>=31).astype(float))}
seeds = [151,240,792]


def starts(rng, n):
    """Ground truth is private to the simulator. Measurements have bounded noise."""
    gap = rng.uniform(1.3,5.6,n)
    edge = rng.uniform(.65,1.4,n)*rng.choice([-1,1],n)
    target = rng.uniform(25,40,n)
    observed = np.c_[gap+rng.uniform(-.15,.15,n), edge+rng.uniform(-.08,.08,n), target]
    x = (observed - [3.45,0,32.5]) / [1.3,1,7.5]
    return torch.tensor(x,dtype=torch.float32), np.c_[gap,edge,target], observed


def actor():
    return nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                         nn.Linear(64,153),nn.Unflatten(1,(3,51)))


def decode(logits):
    out = torch.tanh(logits)
    out[...,2,:] = torch.where(logits[...,2,:] >= 0, 1., -1.)
    return out.contiguous().numpy()


@njit
def estimate(truth, plans, weights, scale=1., collision_cost=True):
    """Fast approximate training reward. Test uses TypeScript and checks kinematics separately."""
    n,b = plans.shape[:2]
    values = np.empty((n,b),np.float32)
    outcomes = np.empty((n,b),np.int8)
    for j in range(n):
        gap, edge, target = truth[j]
        for k in range(b):
            speed, heading, along, across, total = 0., 0., 0., 0., 0.
            last_steer, last_pedal = 0., 0.
            status = 0
            for t in range(51):
                weight = weights[t]
                pedal = plans[j,k,0,t]
                steer = plans[j,k,1,t]
                gear = plans[j,k,2,t]
                prev = speed
                if pedal < 0:
                    speed = math.copysign(max(0.,abs(speed)+.625*scale*pedal),speed)
                else:
                    speed = min(10.,max(-3.,speed+.375*scale*pedal*gear))
                distance = (prev+speed)*.05
                turn = distance * math.tan(.55*steer)/2.6
                forward = distance * math.cos(heading+turn/2)
                lateral = distance * math.sin(heading+turn/2)
                if status == 0 and along+forward >= gap:
                    cross = across+(gap-along)/forward*lateral
                    if cross*math.copysign(1.,edge) < abs(edge):
                        # The simulated car remains stuck. Approximate impact and blockage.
                        if collision_cost:
                            total -= weight * max(0.,abs(prev)-.65)*.5
                        for m in range(t,51):
                            stopped = .005*target+.025
                            if collision_cost:
                                stopped += .2*min(1.,(m-t+.5)/4.5)
                            total -= weights[m] * stopped
                        status = -1
                        break
                    status = 1
                along += forward
                across += lateral
                heading += turn
                signed_speed = -abs(speed) if gear<0 else speed
                delta = abs(target - 3.6*signed_speed)
                if forward <= 0:
                    delta = max(target,delta)
                distance_reward = 25*forward/5800*abs(forward)/(abs(forward)+5.8)
                progress = -.025 if signed_speed < 1/3.6 else distance_reward
                track = .1 if forward > 0 and signed_speed > 0 else 0.
                changes = .05*((steer-last_steer)**2 + (pedal-last_pedal)**2)
                total += weight * (track + progress - .005*delta - changes)
                last_pedal, last_steer = pedal, steer
            values[j,k],outcomes[j,k] = total,status
    return values,outcomes


def train(seed, name, updates=850, collision_cost=True):
    """Reward-weighted update for a Gaussian over all 153 logits.

    Zero-mean smooth exploration noise is resampled for each state and update.
    Softmax standardized returns per start. No selection at inference.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = actor()
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    # GP correlation for exploration alone. No preferred direction or timing.
    distance = torch.arange(51.)[:,None]-torch.arange(51.)[None,:]
    L = torch.linalg.cholesky(torch.exp(-.5*(distance / 6.)**2) + .0001*torch.eye(51))
    monitor = starts(np.random.default_rng(seed+1234),512)
    n, b = 24, 96
    start = time.perf_counter()
    for it in range(updates):
        x, truth, _ = starts(rng,n)
        frac = it/updates
        scale = 2.2 - 1.65*frac
        opt.param_groups[0]['lr'] = .004*(1-.9*frac)
        output = net(x)
        with torch.no_grad():
            noise = torch.randn(n,b//2,3,51) @ L.T
            noise = torch.cat((noise,-noise),1)
            plans = decode(output[:,None]+noise*scale)
            values, _ = estimate(truth,plans,methods[name],1.,collision_cost)
            r = torch.as_tensor(values)
            normalized = (r-r.mean(1,keepdim=True))/r.std(1,keepdim=True).clamp_min(.03)
            advantage = torch.softmax(3*normalized,1)*b-1
            update = (noise*advantage[:,:,None,None]).mean(1)
        loss = -(output*update).mean()+.01*output.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it%100==99 or it==updates-1:
            with torch.no_grad():
                controls = decode(net(monitor[0]))
            ret,result = estimate(monitor[1], controls[:,None],methods['full'],1.,collision_cost)
            print(name,seed,it+1,'approx',round(float(ret.mean()),3),'clear',round(float((result==1).mean()),3),
                  'hit',round(float((result==-1).mean()),3),'reverse',round(float((controls[:,2]<0).any(1).mean()),3),
                  'elapsed', round(time.perf_counter()-start,1),flush=True)
    return net.eval()

if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--pilot', action='store_true',help='development diagnostics only')
    opts = args.parse_args()
    if opts.pilot:
        for method in ('full','early'):
            net = train(17,method)
            x, truth, _ = starts(np.random.default_rng(104),256)
            pred = decode(net(x).detach())
            r,s = estimate(truth,pred[:,None],methods['full'])
            for j in range(5):
                print(truth[j].round(2),r[j],s[j],pred[j,:,::4].round(2),flush=True)
    else:
        outputs = {}
        for seed in seeds:
            for name in methods:
                net = train(seed,name)
                outputs[f'{name}_{seed}'] = {k:v.detach().numpy() for k,v in net.state_dict().items()}
        np.savez_compressed(HERE/'actors.npz',**{f'{key}/{p}':w for key,pars in outputs.items() for p,w in pars.items()})

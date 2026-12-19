"""Read-only recorded comparison. Run python recorded.py from any directory."""
import os
for k in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

OUT = Path(__file__).resolve().parent
CACHE = OUT.parents[2] / ".tmp/iql-delay-1217"
ROOT = Path("F:/self driving model training")
MODEL = ROOT / "kestrel-self-driving-model-v0.4.4.0-IQL.json"
SEEDS = [151, 240, 792]
d = np.load(CACHE / "prepared.npz")
audit = np.load(CACHE / "audit.npz")
roads = np.load(CACHE / "choice-profiles.npz")
manifest = json.loads(str(d["manifest"]))
assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == str(d["sha"]) == manifest["sha256"]
assert (ROOT / "prepared-driving-samples/samples.current").read_text().strip() == manifest["generation"]
doc = json.loads(MODEL.read_bytes())
conf = doc["configuration"]
assert doc["algorithm"] == "iql" and conf["actions"]["planTimesSeconds"] == [i/10 for i in range(51)]
assert conf["learning"]["discount"] == .99 and conf["learning"]["discountIntervalSeconds"] == .2
for key in ["telemetry", "source", "clipIndex"]:
    assert not set(d[key][d["partition"] == "train"]) & set(d[key][d["partition"] == "validation"])

good = d["measured"].all(1)
tr = d["partition"][good] == "train"
te = ~tr
clip = d["clipIndex"][good]
row = d["row"][good]
last = d["targetRow"][good, -1]
x = d["x"][good].astype(float)
a = d["values"][good, :, :4]  # candidate controls only
h = d["h"][good]
assert len(set(zip(clip, row))) == len(clip)
assert (a[...,2:].sum(-1) == 1).all()
intervals = d["stepReward"][good]
gamma = d["stepDiscount"][good]
assert np.allclose(intervals, audit["fut"][good, :51])
assert np.allclose(gamma[:,:50], .99 ** (audit["dt"][good,:50] / .2))
discount = np.cumprod(np.column_stack([np.ones(len(a)), gamma[:, :50]]), 1)
earn = intervals * discount
ret = np.cumsum(earn, 1)
assert np.allclose(ret[:, -1], d["reward"][good])
parts = earn.reshape(len(a), 3, 17).sum(-1)
assert np.allclose(parts.sum(-1), ret[:, -1])
print("Full plans", tr.sum(), te.sum(), "validation return range", ret[te,-1].min(), ret[te,-1].max(), flush=True)

# Recompute the saved critic scores independently. Only the whole-plan row is needed.
def saved(w):
    w = np.asarray(w, dtype=float)
    hidden, out = w[:128*333].reshape(128,333), w[128*333:].reshape(52,129)[0]
    vals = np.column_stack([h, a.reshape(len(a),-1)]) @ hidden[:,:-1].T + hidden[:,-1]
    return np.tanh(vals.clip(-10,10)) @ out[:-1] + out[-1]

q = np.minimum(*[saved(w) for w in doc["model"]["iql"]["targetQWeights"]])
q_delta = np.max(abs(q - audit["q"][good,0]))
assert q_delta < 0.001, q_delta

# Current telemetry and speed reference only. Clip numbers select the matching
# static track reference and are never model inputs. No actual future motion.
def state(x):
    v = x[:,3] * 360
    s = v * np.where((x[:,57] < 0) | (x[:,1] < 0), -1., 1.)
    gap = s - x[:,-1] * 360
    start = np.arctan2(x[:,52], x[:,53]) / (2*np.pi) % 1.
    start[roads["is_end"][good]] = 1.
    assert np.max(abs(start - roads["phase"][good])) < 1e-6
    along = (start[:,None] + v[:,None] * np.arange(1,11) * .5 / (3.6*roads["length"][clip,None])) % 1
    pos = np.column_stack([start, along])
    target = np.empty_like(pos)
    profile = roads["profile"][clip]
    for key in np.unique(profile):
        n = roads["knot_count"][key]
        ind = profile == key
        target[ind] = np.interp(pos[ind], roads["knot_phase"][key,:n], roads["knot_target"][key,:n])
    assert np.max(abs(target[:,0] - x[:,-1] * 360)) < .001
    return np.column_stack([x[:,:4], x[:,52:63], x[:,-3:], x[:,36:52].sum(1), s, gap, abs(gap),
                            np.abs(x[:,0]), np.abs(x[:,59]), s[:,None]-target[:,1:]]).astype("f")

def features(x, a):
    cmd = a[:, :, [0,1,3]]
    features = [x, cmd.reshape(len(a), -1)]
    for block in [cmd, *np.split(cmd, 3, axis=1)]:
        features.extend([block.mean(1), block.std(1), abs(block[:,:,:2]).mean(1),
                         np.abs(np.diff(block, axis=1)).sum(1), (block[:,:,0]*(2*block[:,:,2]-1)).mean(1)])
    return np.column_stack(features).astype("f")

def fit(f, target, seed):
    reg = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, max_features=.22, n_jobs=3, random_state=seed)
    return reg.fit(f[tr], target[tr]).predict(f[te])

F = state(x)
A = features(F, a)
first = a.copy()
first[:, 10:] = first[:, 9:10]
short = features(F, first)
if "--cv" in sys.argv:
    from grouped import grouped_test
    grouped_test(OUT, d, audit, good, tr, clip, row, last, ret, q, parts, F, short, A, SEEDS[0])
    raise SystemExit
predictions = {}
for seed in SEEDS:
    p = {"IQL":q[te]}
    for key, data in [("State",F), ("Prefix",short), ("Full",A)]:
        p[key] = fit(data, ret[:,-1], seed)
        print(seed, key, flush=True)
    block = fit(A, parts, seed)
    p["Blocks"] = block.sum(1)
    p["Late2x"] = block.sum(1) + block[:,2]
    predictions[seed] = p
    print(seed, "Blocks", flush=True)

# A pair is two distinct observations in the same clip and inside one
# another's lookahead range. A different origin means no causal comparison.
def pairs():
    for c in np.unique(clip[te]):
        ids = np.flatnonzero(clip[te] == c)
        ids = ids[np.argsort(row[te][ids])]
        i, j = np.triu_indices(len(ids), 1)
        i, j = ids[i], ids[j]
        ok = (row[te][j] > row[te][i]) & (row[te][j] <= last[te][i])
        yield np.array([i[ok],j[ok]])

i, j = np.hstack(list(pairs()))
truth = ret[te][i] - ret[te][j]
gap = truth[:,-1]
eligible = np.abs(gap) > 1e-7
flip = eligible & (gap*truth[:,9] < 0)
neg = (ret[te][i,-1] < 0) & (ret[te][j,-1] < 0)
subsets = dict(all=eligible, reversal=flip, negative_reversal=flip & neg,
               clear_reversal=flip & (abs(gap) >= 1), stable=eligible & ~flip)
clips = clip[te][i]
stats = []
curves = []
for key in p:
    dif = np.stack([predictions[seed][key][i] - predictions[seed][key][j] for seed in SEEDS])
    pick = .5 + .5 * np.where(abs(dif) < 1e-7, 0., np.sign(dif))
    correct = np.where(gap > 0, pick, 1 - pick)
    loss = abs(gap) * (1 - correct)
    selected = ret[te][j] + truth * pick.mean(0)[:, None]
    for subset, mask in subsets.items():
        curves_clip = []
        for c in np.unique(clips[mask]):
            use = (clips == c) & mask
            curves_clip.append(selected[use].mean(0))
            stats.append(dict(method=key, subset=subset, clip=c, pairs=use.sum(),
                              correct=correct[:,use].mean(), regret=loss[:,use].mean(),
                              **{f"correct_{seed}": correct[k,use].mean() for k,seed in enumerate(SEEDS)}))
        for t, val in enumerate(np.mean(curves_clip, axis=0)):
            curves.append(dict(method=key, subset=subset, step=t+1, selected_return=val))
byclip = pd.DataFrame(stats)
byclip.to_csv(OUT/"by-clip.csv", index=False, float_format="%.8f")
pd.DataFrame(curves).to_csv(OUT/"return-curves.csv", index=False, float_format="%.8f")

summary = []
for subset, group in byclip.groupby("subset", sort=False):
    rng = np.random.default_rng(381)
    table = group.pivot(index="clip", columns="method", values=["correct", "regret"])
    samples = rng.integers(0, len(table), size=(20000,len(table)))
    for key in p:
        records = group[group.method==key]
        w, cost = table.correct[key].to_numpy(), table.regret[key].to_numpy()
        detail = dict(subset=subset, method=key, pairs=records.pairs.sum(), clips=len(records),
                      correct=w.mean(), regret=cost.mean(), pair_correct=np.average(records.correct,weights=records.pairs))
        for base in ("IQL", "State", "Full", "Prefix"):
            for kind, diff in [("skill", w-table.correct[base].to_numpy()), ("gain", table.regret[base].to_numpy()-cost)]:
                label = f"{kind}_vs_{base}"
                detail[label] = diff.mean()
                detail[label+"_lo"], detail[label+"_hi"] = np.percentile(diff[samples].mean(1), [2.5,97.5])
                detail[label+"_clip_wins"] = (diff>1e-10).sum()
                detail[label+"_clip_losses"] = (diff< -1e-10).sum()
        summary.append(detail)
summary = pd.DataFrame(summary)
summary.to_csv(OUT/"summary.csv",index=False,float_format="%.8f")
print(summary.iloc[:,:11].round(5).to_string(index=False))
print("Maximum Q difference", q_delta)
print("Observation counts", [(len(set(clip[ix])),len(set(d["source"][good][ix]))) for ix in [tr,te]])

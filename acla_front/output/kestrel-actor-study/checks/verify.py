"""Read-only Kestrel data, return and network checks. Run with python -B verify.py."""
import os
for var in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[var] = '1'
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

here = Path(__file__).resolve().parent
root = here.parents[2]
cache = root / '.tmp/iql-delay-1217'
folder = Path('F:/self driving model training')
sys.path.insert(0, str(root / 'scripts'))
from kestrel_forward import Kestrel


def read_cache(name, fields):
    with np.load(cache / (name + '.npz'), allow_pickle=False) as data:
        return {k: data[k] for k in fields.split()}


def deviation(x, y, tolerance=0.):
    assert x.shape == y.shape
    delta = float(np.max(np.abs(x - y)))
    assert delta <= tolerance, (delta, tolerance)
    return delta


def partition_summary(d, use):
    return dict(origins=len(d['row'][use]), clips=len(np.unique(d['clipIndex'][use])),
                sources=len(np.unique(d['source'][use])), telemetry_sources=len(np.unique(d['telemetry'][use])))


def read_archive(inputs, actor_origins, calibration_clips):
    # One four-frame history per source per cache, plus twelve spaced validation origins.
    selected = {}
    for d in inputs:
        for i in np.unique(d['source'], return_index=True)[1]:
            selected[int(d['clipIndex'][i]), int(d['row'][i])] = d['cam'][i]
    d = inputs[1]
    for i in actor_origins[1][np.linspace(0, len(actor_origins[1]) - 1, 12, dtype=int)]:
        selected[int(d['clipIndex'][i]), int(d['row'][i])] = d['cam'][i]
    request = defaultdict(list)
    for c, row in selected:
        request[c].append(row)
    ticks, meta, samples, acceleration = {}, {}, [], []
    read = subprocess.Popen(['node', str(here / 'archive.cjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    read.stdin.write(json.dumps(request).encode())
    read.stdin.close()
    manifest = json.loads(read.stdout.readline())
    for line in read.stdout:
        item = json.loads(line)
        clip = item['clip']
        meta[clip] = {k: item[k] for k in ('source', 'telemetry', 'partition', 'label', 'outcome')}
        for row in item['ticks']:
            if len(row) == 1:
                continue
            row[-1] = np.frombuffer(base64.b64decode(row[-1]), dtype='<f4')
            assert len(row[-1]) == 366
            key = (clip, row[0])
            assert key not in ticks
            ticks[key] = row
        for row, frames in item['images']:
            x = np.frombuffer(b''.join(map(base64.b64decode, frames)), dtype='<f4')
            samples.append((x.reshape(4, 21, 36, 64), selected[clip, row]))
        if clip in calibration_clips:
            assert item['partition'] == 'train'
            for a, b in zip(item['ticks'], item['ticks'][1:]):
                if len(a) > 1 and len(b) > 1 and a[3] and b[3] and b[7] > 40 and b[-1][57] > 0 and abs(b[5]) < .3:
                    acceleration.append([a[4], b[4], (b[7] - a[7]) * 1000 / (b[1] - a[1]) / 3.6])
    assert read.wait() == 0 and len(samples) == len(selected) and len(meta) == manifest['clips']
    assert manifest['generation'] == (folder / 'prepared-driving-samples/samples.current').read_text().strip()
    a, b, acc = np.asarray(acceleration).T
    medians = [np.median(acc[(a >= lo) & (a <= hi) & (b >= lo) & (b <= hi)])
               for lo, hi in [(-1, -.7), (0, 0), (.85, 1)]]
    manifest['actor_fit_acceleration_medians_m_s2'] = list(map(float, medians))
    manifest['scheduled_observations'] = len(ticks)
    return manifest, meta, ticks, samples


def logged_checks(d, ticks, cfg):
    mask = d['measured']
    n = mask.sum(axis=1)
    assert np.array_equal(mask, np.arange(51)[None] < n[:, None])
    origin = np.array([ticks[c, i][1] for c, i in zip(d['clipIndex'], d['row'])])
    data = np.array([ticks[c, i][1:-1] for c, i in
                     zip(np.broadcast_to(d['clipIndex'][:, None], mask.shape)[mask], d['targetRow'][mask])],
                    dtype=np.float64)
    time, reward, _, pedal, steering, gear, speed, vx, vy, vz = data.T
    assert np.isfinite(data).all() and set(gear) <= {-1, 1}
    labels = np.stack([pedal, steering, gear == -1, gear == 1, speed, vx, vy, vz], 1).astype('f')
    labels_delta = deviation(labels, d['values'][mask])
    rewards_delta = deviation(reward, d['stepReward'][mask], 1e-8)
    ends = np.zeros(mask.shape)
    ends[mask] = time
    dt = np.where(mask, np.diff(np.column_stack([origin, ends]), axis=1) / 1000, 0.)
    assert np.all(dt[mask] > 0)
    gamma = cfg['learning']['discount'] ** (dt / cfg['learning']['discountIntervalSeconds'])
    expected = gamma.copy()
    terminal = d['discount'] == 0
    expected[terminal, n[terminal] - 1] = 0
    step_discount_delta = deviation(expected[mask], d['stepDiscount'][mask], 1e-10)
    discount_delta = deviation(np.where(terminal, 0., gamma.prod(1)), d['discount'], 1e-10)
    rewards = np.zeros(mask.shape)
    rewards[mask] = reward
    factors = np.cumprod(np.column_stack([np.ones(len(n)), gamma[:, :-1]]), axis=1)
    returns = (factors * rewards).sum(axis=1)
    return_delta = deviation(returns, d['reward'], 1e-10)
    return dict(measured_intervals=int(mask.sum()), full_plan_intervals=int((n == 51).sum() * 51),
                max_abs_reward_error=rewards_delta, max_abs_control_and_motion_error=labels_delta,
                max_abs_step_discount_error=step_discount_delta, max_abs_discount_error=discount_delta,
                max_abs_finite_return_error=return_delta), returns, rewards, dt


def critic(bank, h, controls, value=False):
    # Reconstruct the shader's whole-plan and causal prefix readouts in float64.
    bank = np.array(bank)
    W, out = bank[:128*333].reshape(128, 333), bank[128*333:].reshape(52, 129)
    base = h @ W[:, :128].T + W[:, -1]
    action = W[:, 128:-1].reshape(128, 51, 4)
    result = []
    for i in range(0, len(base), 256):
        s = base[i:i + 256, None]
        increments = np.einsum('btk,htk->bth', controls[i:i + 256], action)
        pre = np.concatenate((s, s + increments.cumsum(1)), axis=1)
        # V uses the empty prefix for the plan, Q all controls.
        prefix = (pre[:, :1], pre[:, :-1]) if value else (pre[:, -1:], pre[:, 1:])
        hidden = np.tanh(np.concatenate(prefix, axis=1).clip(-10, 10))
        result.append((hidden * out[:, :-1]).sum(-1) + out[:, -1])
    return np.concatenate(result)


def diagnostic(d, doc, hidden, returns, rewards, dt):
    full = d['measured'].all(1)
    h, a = hidden[full], d['values'][full, :, :4]
    bank = doc['model']['iql']
    q = np.minimum(*[critic(w, h, a) for w in bank['targetQWeights']])
    v = critic(bank['valueWeights'][0], h, a, True)
    old = read_cache('audit', 'q v')
    stats = dict(max_abs_q_error=deviation(q, old['q'][full], .002),
                 max_abs_v_error=deviation(v, old['v'][full], .002))
    advantage = q - v
    logits = 1.5 * (advantage[:, :1] + advantage[:, 1:])
    bound = np.log(100)
    rate = rewards[full].reshape(-1, 3, 17).sum(-1) / dt[full].reshape(-1, 3, 17).sum(-1)
    for part in ['train', 'validation']:
        mask = d['partition'] == part
        sub = mask[full]
        z = logits[sub]
        cap = np.abs(z) >= bound
        r = returns[full & mask]
        first, _, last = rate[sub].T
        improving = (first < last) & (last < 0)
        floor, ceiling = z.max(1) <= -bound, z.min(1) >= bound
        stats[part] = dict(**partition_summary(d, mask & full), total_origins=int(mask.sum()),
            negative=int((r < 0).sum()), zero=int((r == 0).sum()), positive=int((r > 0).sum()),
            range=[float(r.min()), float(r.max())], mean=float(r.mean()),
            fraction_at_weight_bound=float(cap.mean()), bound_fraction_by_third=cap.reshape(-1, 3, 17).mean((0, 2)).tolist(),
            floor_all_51=int(floor.sum()), ceiling_all_51=int(ceiling.sum()),
            negative_rates_improving=int(improving.sum()),
            negative_rates_improving_uniform_bound=int(((floor | ceiling) & improving).sum()),
            rising_positive_rates=int(((first > 0) & (last > first)).sum()),
            negative_to_positive_rate=int(((first < 0) & (last > 0)).sum()))
    return stats


@torch.inference_mode()
def main():
    checkpoint = (folder / 'kestrel-self-driving-model-v0.4.4.0-IQL.json').read_bytes()
    doc = json.loads(checkpoint)
    assert doc['algorithm'] == 'iql'
    torch.set_num_threads(2)
    net = Kestrel(doc).eval()
    shared = 'sha manifest clipIndex row source telemetry partition time label outcome map cam x h'
    d = read_cache('prepared', shared + ' measured targetRow stepReward stepDiscount discount reward values')
    roll = read_cache('seq-roll', shared + ' scheduled')
    assert (roll['partition'] == 'validation').all()
    components = [json.loads(line) for line in (cache / 'components.ndjson').read_text().splitlines()]
    on_track = {(c['clipIndex'], r[0]) for c in components for r in c['rows'] if r[5]}
    parts = ['train', 'validation']
    ids = []
    for ds, selected in [(d, d['partition'] == 'train'), (roll, roll['scheduled'])]:
        x = ds['x']
        on = np.array([k in on_track for k in zip(ds['clipIndex'], ds['row'])])
        ids.append(np.flatnonzero(selected & on & (x[:, 3] * 360 >= 10) & (x[:, 1] > 0) & (x[:, 57] > 0)))
    withheld = np.isin(d['source'][ids[0]], np.unique(d['source'][ids[0]])[:2])
    fit = ids[0][~withheld]
    holdout = ids[0][withheld]
    calibration_clips = set(d['clipIndex'][fit])
    manifest, meta, ticks, frames = read_archive([d, roll], ids, calibration_clips)
    print('Read archive', len(meta), 'clips', len(ticks), 'scheduled observations', flush=True)
    assert manifest['sha256'] == hashlib.sha256(checkpoint).hexdigest()
    assert set(d['clipIndex']) == set(meta)
    for field in ['source', 'telemetry', 'clipIndex']:
        assert not set(d[field][d['partition'] == 'train']) & set(roll[field])
        assert not set(d[field][fit]) & set(d[field][holdout])
    a, b, acc = np.array([(r[14], s[14], (s[10] - r[10]) / (s[1] - r[1]) / 3.6)
        for c in components if c['clipIndex'] in calibration_clips for r, s in zip(c['rows'], c['rows'][1:])
        if r[5] and s[5] and s[10] > 40 and s[17] > 0 and abs(s[15]) < .3]).T
    ref = np.array([np.median(acc[(a >= lo) & (a <= hi) & (b >= lo) & (b <= hi)])
                    for lo, hi in [(-1, -.7), (0, 0), (.85, 1)]])
    manifest['max_abs_calibration_error'] = deviation(ref, np.array(manifest['actor_fit_acceleration_medians_m_s2']), 1e-8)
    image, prior = map(np.stack, zip(*frames))
    error = deviation(net.project(torch.from_numpy(image)).numpy(), prior, .0001)
    checks = dict(archive=manifest, native_camera_origins=len(image), native_camera_frames=4 * len(image),
                  actor_split=dict(fit=partition_summary(d, fit), extra_test=partition_summary(d, holdout),
                                   original_validation=partition_summary(roll, ids[1])),
                  max_abs_camera_projection_error=error, actor_states={}, source_overlap=0, telemetry_overlap=0)
    for part, ds, selected in zip(parts, [d, roll], ids):
        assert str(ds['sha']) == manifest['sha256']
        assert all(manifest[k] == v for k, v in json.loads(str(ds['manifest'])).items())
        use = (ds['partition'] == part) if part == 'train' else ds['scheduled']
        ix = np.flatnonzero(use)
        if part == 'train':
            ix = np.arange(len(ds['row']))  # Check both prepared splits.
        for field in ['partition', 'source', 'telemetry', 'label', 'outcome']:
            assert np.array_equal([meta[c][field] for c in ds['clipIndex'][ix]], ds[field][ix]), field
        keys = list(zip(ds['clipIndex'][ix], ds['row'][ix]))
        assert len(keys) == len(set(keys))
        raw = np.stack([ticks[k][-1] for k in keys])
        feature_error = deviation(raw, ds['x'][ix])
        time_error = deviation(np.array([ticks[k][1] / 1000 for k in keys]), ds['time'][ix], 1e-9)
        encoder = net.encode(torch.from_numpy(raw), torch.from_numpy(ds['cam'][ix]), projected=True).numpy()
        hidden_error = deviation(encoder, ds['h'][ix], .0001)
        if part == 'train':
            all_hidden = encoder
        on_track = np.array([ticks[k][3] for k in keys])
        eligible = ix[use[ix] & on_track & (raw[:, 1] > 0) & (raw[:, 3] * 360 >= 10) & (raw[:, 57] > 0)]
        assert np.array_equal(eligible, selected)
        assert set(ds['map'][selected]) == {'monza'}
        checks['actor_states'][part] = dict(**partition_summary(ds, selected), checked_origins=len(ix),
                    checked_dataset='prepared both splits' if part == 'train' else 'scheduled validation',
                    max_abs_input_error=feature_error, max_abs_time_error_s=time_error, max_abs_hidden_error=hidden_error)
    checks['logged'], returns, rewards, dt = logged_checks(d, ticks, doc['configuration'])
    checks['full_plans'] = diagnostic(d, doc, all_hidden, returns, rewards, dt)
    for field in ['driving-observation', 'driving-prepare-recorded-training', 'driving-iql-shaders']:
        path = root / 'src/views/ai-driving-training' / (field + '.ts')
        checks.setdefault('code_sha256', {})[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    text = json.dumps(checks, indent=2, allow_nan=False)
    print(text)
    (here / 'checks.json').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

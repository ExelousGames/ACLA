import { drivingSequenceTargets, DrivingRolloutInterval } from './driving-rollout';
import { cloneConfig } from './driving-model-config';
import type { PolicyDecision } from './driving-policy';

const sampleInput = (marker: number) => ({ features: [marker],
    vision: { classNames: [], features: new Float32Array(0) }, history: [] });

it.each([0, 0.5, 1])('discounts the later impact by elapsed telemetry time (discount=%s)', (discount) => {
    const learning = { ...cloneConfig().learning, discount, discountIntervalSeconds: 1 };
    const decision = {} as PolicyDecision;
    const samples = [{ decision, credits: [], rewardShare: 1 }];
    const sequence: DrivingRolloutInterval[] = [
        { startedAt: 1000, endedAt: 1500, reward: 1, samples },
        { startedAt: 1500, endedAt: 3000, reward: 2, samples },
        { startedAt: 3000, endedAt: 4000, reward: -5, samples },
    ];
    const targets = drivingSequenceTargets(sequence, learning);
    expect(targets.map(({ elapsedSeconds }) => elapsedSeconds)).toEqual([3, 2.5, 1]);
    expect(targets[2].reward).toBe(-5);
    expect(targets[1].reward).toBeCloseTo(2 - 5 * discount ** 1.5);
    expect(targets[0].reward).toBeCloseTo(1 + 2 * discount ** 0.5 - 5 * discount ** 2);
    expect(drivingSequenceTargets([], learning)).toEqual([]);
});

it('keeps the full multi-step return when identical controls have multiple acknowledgements', () => {
    const decision = {} as PolicyDecision, learning = { ...cloneConfig().learning, discount: 1 };
    const samples = [0.25, 0.75].map((rewardShare) => ({ decision, credits: [], rewardShare }));
    const sequence = [
        { startedAt: 0, endedAt: 1000, reward: 4, samples },
        { startedAt: 1000, endedAt: 2000, reward: -3, samples: samples.slice(0, 1) },
    ];
    const targets = drivingSequenceTargets(sequence, learning);
    const [single] = drivingSequenceTargets([
        { ...sequence[0], samples: [{ ...samples[0], rewardShare: 1 }] }, sequence[1],
    ], learning);
    expect(targets.slice(0, 2).map(({ reward, elapsedSeconds }) => ({ reward, elapsedSeconds })))
        .toEqual(Array(2).fill({ reward: single.reward, elapsedSeconds: single.elapsedSeconds }));
    expect(single.reward).toBe(1);
    expect(single.elapsedSeconds).toBe(2);
    expect(targets[2].reward).toBe(-3);
});

it('includes the terminal reward and retains the original input and executed controls', () => {
    const oldInput = sampleInput(0), input = sampleInput(1);
    const next = sampleInput(2), terminal = sampleInput(3);
    const decision = { input: oldInput, plan: [{ latent: [0, 0, 0] }] } as unknown as PolicyDecision;
    const action = { pedal: 0.4, steering: 0.3, gear: 4 };
    const credits = [{ step: 0, weight: 1, action, gear: 4, gears: { max: 10 } }];
    const sequence: DrivingRolloutInterval[] = [
        { startedAt: 1000, endedAt: 1200, input, next,
            reward: 2, samples: [{ decision, credits, rewardShare: 1, startedAt: 1100 }] },
        { startedAt: 1200, endedAt: 1400, input: next, next: terminal, nextGears: { max: 4 },
            terminal: true, reward: -5, samples: [] },
        { startedAt: 1400, endedAt: 1600, reward: -10, samples: [] },
    ];
    // A later update/inference can change the live policy without changing the stored action.
    decision.plan[0].latent = [0.8, 0.5, -0.4];
    const [target] = drivingSequenceTargets(sequence, { ...cloneConfig().learning, discount: 0.5 });
    expect(target).toMatchObject({ reward: -0.5, elapsedSeconds: 0.4, terminal: true, nextGears: { max: 4 } });
    expect(target.input).toBe(input);
    expect(target.next).toBe(terminal);
    expect(target.credits[0].action).toBe(action);
});

it('stops accumulating at a missing interval and bootstraps from the last contiguous observation', () => {
    const next = sampleInput(1), finalInput = sampleInput(2);
    const samples = [{ decision: {} as PolicyDecision, credits: [], rewardShare: 1 }];
    const targets = drivingSequenceTargets([
        { startedAt: 1000, endedAt: 1200, reward: 1, next, samples },
        { startedAt: 1400, endedAt: 1600, reward: -5, samples },
    ], cloneConfig().learning, finalInput);
    expect(targets[0]).toMatchObject({ reward: 1, elapsedSeconds: 0.2, next, terminal: false });
    expect(targets[1]).toMatchObject({ reward: -5, elapsedSeconds: 0.2, next: finalInput, terminal: false });
});

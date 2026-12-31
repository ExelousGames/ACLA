import { cloneConfig, DEFAULT_DRIVING_CONFIG } from './driving-model-config';
import { drivingPlanCosts, drivingPlanOrigin, drivingPlanScore } from './driving-plan-costs';
import { DRIVING_REWARD } from './driving-reward-settings';

const config = cloneConfig();
config.learning.discount = 1;
const origin = { pedal: 0, steering: 0, gear: 1 };
const step = (timeSeconds: number, steering = 0, pedal = 0, gear = 1) => ({
    timeSeconds, action: { steering, pedal, gear },
});

it('reads steering and brake-priority pedal in the configured feature order', () => {
    const custom = cloneConfig();
    custom.observation.features = ['speed', 'gear', 'controls'];
    const features = [0.5, -0.125, 0.8, 0.3, -0.1];
    expect(drivingPlanOrigin(custom, features)).toEqual({ pedal: -0.3, steering: -0.1, gear: -1 });
    custom.observation.features = ['speed', 'gear'];
    expect(drivingPlanOrigin(custom, [0.5, 0.25])).toEqual({ gear: 2 });
    expect(drivingPlanOrigin(custom, [0.5, 0.25], 1)).toEqual({ gear: 1 });
});

it('subtracts discounted costs exactly once for a reversal at the 51st step', () => {
    const plan = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds.map((time, index) => step(time, index === 49 ? 0.2 : 0));
    expect(drivingPlanCosts(plan.slice(0, -1), DEFAULT_DRIVING_CONFIG, origin).total).toBe(0);
    const { costs, expectedReturn } = drivingPlanScore(plan, DEFAULT_DRIVING_CONFIG, origin, 3);
    const { discount, discountIntervalSeconds } = DEFAULT_DRIVING_CONFIG.learning;
    const discountedMovement = 0.2 ** 2 * discount ** (5 / discountIntervalSeconds);
    // Include the 100 ms interval from the current controls to the first forecast.
    expect(costs.reversalHz).toBeCloseTo(1 / 5.1, 10);
    expect(costs.steeringChange).toBeCloseTo(DRIVING_REWARD.steeringChangeWeight * discountedMovement * (1 + 1 / 51), 10);
    expect(costs.reversals).toBe(1);
    expect(expectedReturn).toBeCloseTo(3 - costs.steeringChange, 10);
    expect(drivingPlanScore(plan, DEFAULT_DRIVING_CONFIG, origin)).toEqual({ costs });
});

it('scales the same steering travel by reversal frequency and leaves a restart at base cost', () => {
    const restart = drivingPlanCosts([step(0, 0.1), step(0.1, 0.1), step(0.2, 0.2)], config, origin);
    expect(restart.steeringChange).toBeCloseTo(DRIVING_REWARD.steeringChangeWeight * 0.1 ** 2, 10);
    expect(restart.reversals).toBe(0);
    const turn = (dt: number) => drivingPlanCosts([step(0), step(dt, 0.2), step(2 * dt)], config);
    expect(turn(0.1).reversalHz).toBe(5);
    expect(turn(0.2).reversalHz).toBe(2.5);
    const base = DRIVING_REWARD.steeringChangeWeight * 0.2 ** 2;
    expect(turn(0.1).total).toBeCloseTo(base * 1.5, 10);
    expect(turn(0.2).total).toBeCloseTo(base * 1.25, 10);
});

it('counts a reversal after a pause once and includes the pause in the elapsed time', () => {
    const costs = drivingPlanCosts([step(0), step(0.1, 0.2), step(0.4, 0.2), step(0.5, 0)], config);
    expect(costs).toMatchObject({ reversals: 1, reversalHz: 2 });
    expect(costs.steeringChange).toBeCloseTo(DRIVING_REWARD.steeringChangeWeight * 0.2 ** 2 * 1.2, 10);
    expect(drivingPlanCosts([step(0)], config)).toMatchObject({ reversalHz: 0, total: 0 });
});

it('charges only a repeated pedal reversal strictly within the 500 ms window', () => {
    const first = [step(0, 0, 0.2), step(0.1, 0, -0.1)];
    expect(drivingPlanCosts(first, config, origin).total).toBe(0);
    const cost = (time: number) => drivingPlanCosts([...first, step(time, 0, 0.2)], config, origin);
    expect(cost(0.599).pedalChange).toBeCloseTo(DRIVING_REWARD.pedalChangeWeight * 0.3 ** 2, 10);
    expect(cost(0.6).total).toBe(0);
});

it('does not penalize fast steering or pedal travel on its own', () => {
    expect(drivingPlanCosts([step(0, 1)], config, origin).total).toBe(0);
    const plan = config.actions.planTimesSeconds.map((time, i) => step(time, i === 50 ? 1 : 0, i === 50 ? 0 : 1));
    expect(drivingPlanScore(plan, config, undefined, 3).expectedReturn).toBe(3);
});

it.each([0, 25, 50, 75, 100])('scales steering with either pedal across all 51 steps at %s%% caution', caution => {
    const settings = { ...DEFAULT_DRIVING_CONFIG, aggression: caution };
    const { discount, discountIntervalSeconds } = settings.learning;
    const times = settings.actions.planTimesSeconds;
    const weight = times.reduce((sum, t) => sum + discount ** (t / discountIntervalSeconds), 0);
    for (const pedal of [-0.8, 0.8]) {
        const plan = times.map(time => step(time, -0.25, pedal));
        const { costs, expectedReturn } = drivingPlanScore(plan, settings, undefined, 3);
        const overlap = caution / 100 * 0.25 * 0.8 * 0.1 * weight;
        expect(costs.steeringPedal).toBeCloseTo(overlap, 10);
        expect(costs.total).toBeCloseTo(overlap, 10);
        expect(expectedReturn).toBeCloseTo(3 - overlap, 10);
    }
});

it('charges overlap on the final step even without observed controls', () => {
    const plan = config.actions.planTimesSeconds.map((time, i) => step(time, 1, i === 50 ? -1 : 0));
    expect(drivingPlanCosts(plan.slice(0, -1), config).total).toBe(0);
    expect(drivingPlanCosts(plan, config).total).toBeCloseTo(0.05, 10);
});

it('leaves direction switches in first gear free even under throttle', () => {
    const plan = config.actions.planTimesSeconds.map((time, i) => step(time, 0, 1, i % 2 ? 1 : -1));
    expect(drivingPlanScore(plan, config, origin, 3).expectedReturn).toBe(3);
});

it('discounts reverse requests through the final step in higher gears without needing analog observations', () => {
    const plan = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds.map((time, index) => step(time, 0, 0, index === 50 ? -1 : 1));
    const { discount, discountIntervalSeconds } = DEFAULT_DRIVING_CONFIG.learning;
    const cost = DRIVING_REWARD.highGearReversePerSecond * 0.1 * discount ** (5 / discountIntervalSeconds);
    const score = drivingPlanScore(plan, DEFAULT_DRIVING_CONFIG, { gear: 2 }, 3);
    expect(score.costs.highGearReverse).toBeCloseTo(cost, 10);
    expect(score.costs.total).toBeCloseTo(cost, 10);
    expect(score.expectedReturn).toBeCloseTo(3 - cost, 10);
    for (const gear of [undefined, -1, 0, 1, 1.5, 11]) {
        expect(drivingPlanCosts(plan, config, { gear }).total).toBe(0);
    }
});

it('uses each recorded interval’s measured gear and duration for the reverse cost', () => {
    const plan = [0, 0.15, 0.2, 0.4, 0.8].map((time, i) => ({
        ...step(time, 0, 0, -1), measuredGear: [4, 2, 1, 0, -1][i],
    }));
    expect(drivingPlanCosts(plan, config, { gear: 3 }).total).toBeCloseTo(0.25);
});

it('applies the full-plan frequency multiplier once to steering and leaves pedal cost unchanged', () => {
    const plan = [step(0, 0.2, 0.3, -1), step(0.1, -0.1, 0), step(0.2, 0.4, 0.5, -1)];
    const { costs, expectedReturn } = drivingPlanScore(plan, config, origin, 1);
    const steering = DRIVING_REWARD.steeringChangeWeight * (0.2 ** 2 + 0.3 ** 2) * (1 + 2 / 3);
    const pedal = DRIVING_REWARD.pedalChangeWeight * 0.3 ** 2;
    const overlap = 0.5 * 0.1 * (0.2 * 0.3 + 0.4 * 0.5);
    expect(costs.steeringChange).toBeCloseTo(steering, 10);
    expect(costs.pedalChange).toBeCloseTo(pedal, 10);
    expect(costs.steeringPedal).toBeCloseTo(overlap, 10);
    expect(costs.total).toBeCloseTo(steering + pedal + overlap, 10);
    expect(expectedReturn).toBeCloseTo(1 - steering - pedal - overlap, 10);
});

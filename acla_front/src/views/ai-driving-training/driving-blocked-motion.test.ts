import { DrivingBlockedMotionMonitor, DrivingForwardBlockMonitor } from './driving-blocked-motion';
import type { DrivingTelemetrySample } from './driving-observation';
import { trainingFixture } from './training-fixtures';

interface MotionOptions {
    lateral?: number;
    up?: number;
    yawRate?: number;
    brake?: number;
    gear?: number;
    gearAvailable?: boolean;
    speed?: number;
    longitudinalForce?: number;
    sampleIndex?: number;
}

function setup(game = 'acc') {
    const monitor = new DrivingBlockedMotionMonitor();
    const recovery = new DrivingForwardBlockMonitor();
    const { observation } = trainingFixture();
    const axes = (lateral: number, longitudinal: number, up: number): [number, number, number] =>
        game === 'iracing' ? [lateral, up, longitudinal] : [lateral, longitudinal, up];
    const sample = (measuredAt: number, forward: number, throttle: number, steering = 0,
        { lateral = 0, up = 0, yawRate = 0, brake = 0, gear = observation.gear, gearAvailable = true,
            speed = Math.hypot(lateral, forward) * 3.6, longitudinalForce = 0, sampleIndex }: MotionOptions = {}) => {
        const telemetry: DrivingTelemetrySample = { ...observation, measuredAt, sampleIndex, context: { ...observation.context, game },
            speed, localVelocity: axes(lateral, forward, up), gForce: axes(0, longitudinalForce, 0),
            yawRate, gear, gearAvailable, controls: { throttle, brake, steering } };
        monitor.observe(telemetry);
        recovery.observe(telemetry);
    };
    return { monitor, recovery, sample };
}

it('signals reverse exploration from a stop in the last 500 ms while below 5 km/h', () => {
    const { recovery, sample } = setup();
    for (let at = 0; at <= 600; at += 100) sample(at, 4.9 / 3.6, 0.8);
    expect(recovery.isForwardBlocked(600)).toBe(false);

    sample(700, 0, 0.8);
    expect(recovery.isForwardBlocked(700)).toBe(true);
    for (let at = 800; at <= 1200; at += 100) sample(at, 4.9 / 3.6, 0.8);
    expect(recovery.isForwardBlocked(1200)).toBe(true);
    expect(recovery.isForwardBlocked(1201)).toBe(false);
});

it.each([
    { speed: 0.049, blocked: true },
    { speed: 0.05, blocked: false },
])('treats $speed km/h as blocked=$blocked with throttle', ({ speed, blocked }) => {
    const { monitor, recovery, sample } = setup();
    sample(0, speed / 3.6, 0.8, 0, { speed });
    sample(100, speed / 3.6, 0.8, 0, { speed });
    expect(recovery.isForwardBlocked(100)).toBe(blocked);
    expect(monitor.penaltyBetween(0, 100).vertical < 0).toBe(blocked);
});

it('requires fresh telemetry and starts a new stop history after a telemetry gap', () => {
    const { recovery, sample } = setup();
    sample(0, 0, 0.8);
    expect(recovery.isForwardBlocked(250)).toBe(true);
    expect(recovery.isForwardBlocked(251)).toBe(false);

    sample(251, 1, 0.8);
    expect(recovery.isForwardBlocked(251)).toBe(false);
    sample(300, 0, 0.8);
    expect(recovery.isForwardBlocked(300)).toBe(true);
});

it.each([
    { cause: 'reaching 5 km/h', speed: 5, throttle: 0.8 },
    { cause: 'dropping to 5% throttle', speed: 4, throttle: 0.05 },
])('clears the reverse exploration stop history after $cause', ({ speed, throttle }) => {
    const { recovery, sample } = setup();
    sample(0, 0, 0.8);
    sample(100, speed / 3.6, throttle);
    expect(recovery.isForwardBlocked(100)).toBe(false);
    sample(200, 1, 0.8);
    expect(recovery.isForwardBlocked(200)).toBe(false);
});

it.each([
    { cause: 'reverse gear', options: { gear: -1 } },
    { cause: 'neutral gear', options: { gear: 0 } },
    { cause: 'missing gear telemetry', options: { gearAvailable: false } },
    { cause: 'braking', options: { brake: 0.5 } },
    { cause: 'steady forward motion', options: { speed: 35 } },
])('does not signal blocked forward motion with $cause', ({ options }) => {
    const { recovery, sample } = setup();
    for (let at = 0; at <= 700; at += 100) sample(at, 0, 0.8, 0, options);
    expect(recovery.isForwardBlocked(700)).toBe(false);
});

it('signals blocked forward motion with rising speed and longitudinal G-force after a stop', () => {
    const { recovery, sample } = setup();
    sample(0, 0, 0.8);
    sample(100, 0.1, 0.8, 0, { longitudinalForce: -0.4 });
    sample(200, 0.3, 0.8, 0, { longitudinalForce: -0.4 });
    expect(recovery.isForwardBlocked(200)).toBe(true);
});

describe.each(['acc', 'iracing'])('%s blocked motion', (game) => {
    it.each([
        { direction: 'forward', gear: 2, motion: 'steady', velocityLoss: 0, force: 0 },
        { direction: 'forward', gear: 2, motion: 'slowing', velocityLoss: 0.001, force: 0.4 },
        { direction: 'reverse', gear: -1, motion: 'steady', velocityLoss: 0, force: 0 },
        { direction: 'reverse', gear: -1, motion: 'slowing', velocityLoss: 0.001, force: -0.4 },
    ])('clears the penalty after 500 ms of $motion $direction motion',
        ({ gear, force, velocityLoss }) => {
            const { monitor, sample } = setup(game);
            sample(0, 0, 0.8, 0, { gear });
            for (let at = 120; at <= 840; at += 120) {
                const velocity = Math.sign(gear) * (1 - at * velocityLoss);
                sample(at, velocity, 0.8, 0, { gear, longitudinalForce: force });
            }
            expect(monitor.penaltyBetween(570, 620).vertical).toBeCloseTo(-0.1);
            expect(monitor.penaltyBetween(620, 840).vertical).toBe(0);
        });

    it.each([1, -1])('gives a reversal from direction %i grace and starts recovery after crossing zero', (oldDirection) => {
        const { monitor, sample } = setup(game);
        sample(0, oldDirection * 2, 0.5, 0, { gear: oldDirection });
        sample(100, oldDirection * 1.6, 0, 0, { gear: oldDirection, brake: 0.5 });
        sample(200, oldDirection * 1.4, 0, 0, { gear: 0 });
        const newDirection = -oldDirection;
        for (let at = 300; at <= 2000; at += 100) {
            // It takes 700 ms to cross zero, then only 300 ms to reach a steady crawl.
            const velocityInGear = Math.min(300, at - 1000) / 600;
            sample(at, newDirection * velocityInGear, 0.8, 0, {
                gear: at === 600 ? 0 : newDirection, gearAvailable: at !== 700,
            });
        }
        expect(monitor.penaltyBetween(0, 1000).vertical).toBe(0);
        expect(monitor.penaltyBetween(1000, 1100).vertical).toBeLessThan(0);
        expect(monitor.penaltyBetween(1550, 1600).vertical).toBeLessThan(0);
        expect(monitor.penaltyBetween(1600, 2000).vertical).toBe(0);
    });

    it('ramps up only the horizontal penalty after repeated sideways rebounds', () => {
        const { monitor, sample } = setup(game);
        for (let at = 0; at <= 2000; at += 50) {
            const bump = at % 400 < 200 ? 1 : -1;
            sample(at, 20, 0, -0.3, { lateral: bump, yawRate: bump * 0.3 });
        }
        // One fall and one return are insufficient. The next fall confirms repetition at 600 ms.
        expect(monitor.penaltyBetween(0, 600)).toEqual({ vertical: 0, horizontal: 0 });
        expect(monitor.penaltyBetween(600, 700).horizontal).toBeCloseTo(-0.02222);
        expect(monitor.penaltyBetween(600, 1600).horizontal).toBeCloseTo(-1.55);
        expect(monitor.penaltyBetween(600, 1000).horizontal + monitor.penaltyBetween(1000, 1600).horizontal).toBeCloseTo(-1.55);
        const fullPenalty = monitor.penaltyBetween(1500, 2000);
        expect(fullPenalty.vertical).toBe(0);
        expect(fullPenalty.horizontal).toBeCloseTo(-1);
        expect(monitor.penaltyBetween(1500, 1525).horizontal).toBeCloseTo(-0.05);
        expect(monitor.penaltyBetween(1525, 1550).horizontal).toBeCloseTo(-0.05);
        for (let at = 2050; at <= 3000; at += 50) sample(at, 20, 0, -0.3);
        expect(monitor.penaltyBetween(2800, 3000)).toEqual({ vertical: 0, horizontal: 0 });
    });

    it.each([-1, 1])('recognizes two shallow glances with light steering in direction %s', (sign) => {
        const { monitor, sample } = setup(game);
        for (let at = 0; at <= 2800; at += 50) {
            // Briefly deflect away from the wall, then drift back at the same forward speed.
            const rebounding = (at >= 300 && at < 500) || (at >= 1500 && at < 1700);
            sample(at, 20, 0.4, sign * 0.05, { lateral: sign * (rebounding ? -0.18 : 0.15) });
        }
        expect(monitor.penaltyBetween(0, 1500).horizontal).toBe(0);
        expect(monitor.penaltyBetween(1600, 2000).horizontal).toBeLessThan(0);
        expect(monitor.penaltyBetween(2650, 2800).horizontal).toBe(0);
    });

    it.each([-1, 1])('allows a bumpy corner with consistent yaw in direction %s', (sign) => {
        const { monitor, sample } = setup(game);
        // Light steering on the approach must not mask the yaw once the corner begins.
        for (let at = -1500; at < 0; at += 25) sample(at, 20, 0.4, sign * 0.05);
        for (let at = 0; at <= 2000; at += 25) {
            const lateral = Math.cos(at * Math.PI / 100);
            sample(at, 20 + lateral, 0.4, sign * 0.3, { lateral, yawRate: at % 200 === 0 ? 0 : sign * 0.2 });
        }
        expect(monitor.penaltyBetween(0, 2000).horizontal).toBe(0);
    });

    it('smooths rapid velocity jitter and ignores a single jolt or up/down bouncing', () => {
        const { monitor, sample } = setup(game);
        for (let at = 0; at <= 2000; at += 10) {
            const jitter = at % 20 === 0 ? 0.6 : -0.6;
            const jolt = at >= 500 && at < 600 ? 3 : 0;
            const up = at % 400 < 200 ? 3 : -3;
            sample(at, jitter + jolt, 0.8, 0.3, { lateral: jitter + jolt, up });
        }
        expect(monitor.penaltyBetween(0, 2000).horizontal).toBe(0);
    });
});

it('starts the penalty when the car reaches 0 km/h with more than 5% throttle', () => {
    const { monitor, sample } = setup();
    sample(0, -5 / 3.6, 0.8);
    sample(100, -4.9 / 3.6, 0.8);
    sample(200, 0, 0.05);
    sample(300, -0.02, 0.8);
    sample(400, 0, 0.8);
    sample(500, -4.9 / 3.6, 0.8);
    expect(monitor.penaltyBetween(0, 400).vertical).toBe(0);
    expect(monitor.penaltyBetween(400, 500).vertical).toBeCloseTo(-0.02222);
});

it('ends longitudinal recovery when measured speed is zero despite residual local velocity', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 500; at += 100) sample(at, 0.1, 0.8);
    sample(600, 0.001, 0.8, 0, { speed: 0 });
    sample(700, 0.001, 0.8);
    expect(monitor.penaltyBetween(600, 700).vertical).toBeLessThan(0);
});

it.each([
    { elapsed: 500, penalty: -0.02222 },
    { elapsed: 501, penalty: 0 },
])('scores $penalty when the first sample after shift grace is $elapsed ms after a stop', ({ elapsed, penalty }) => {
    const { monitor, sample } = setup();
    sample(0, 2, 0.8, 0, { gear: 1 });
    sample(100, 0, 0.8, 0, { gear: -1 });
    for (const at of [250, 400, 100 + elapsed, 200 + elapsed]) {
        sample(at, 0.5, 0.8, 0, { gear: -1 });
    }
    expect(monitor.penaltyBetween(0, 200 + elapsed).vertical).toBeCloseTo(penalty);
});

it.each([
    { scenario: 'a rebound above 5 km/h with short bursts of forward motion', velocityAt: (at: number) => at % 200 < 100 ? 2 : -2 },
    { scenario: 'increasing speed against the selected gear', velocityAt: (at: number) => -at / 360 },
    { scenario: 'an increase in speed without longitudinal velocity', velocityAt: () => 0 },
])('keeps penalizing a blocked car through $scenario', ({ velocityAt }) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1400; at += 50) {
        const forward = at >= 600 ? velocityAt(at) : 0;
        sample(at, forward, 0.8, 0, { gear: 1, lateral: at >= 600 ? 0.1 : 0, longitudinalForce: -0.4 });
    }
    expect(monitor.penaltyBetween(600, 1400).vertical).toBeCloseTo(-1.6);
});

it.each([
    { interruption: 'a stop', velocity: 0 },
    { interruption: 'movement against the gear', velocity: -0.5 },
])('restarts the recovery timer after $interruption', ({ velocity }) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) {
        sample(at, at === 0 ? 0 : at === 300 ? velocity : 0.5, 0.8);
    }
    expect(monitor.penaltyBetween(750, 850).vertical).toBeCloseTo(-0.2);
    expect(monitor.penaltyBetween(850, 1000).vertical).toBe(0);
});

it('allows a slowing crawl after recovery and resumes the penalty when the car stops', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) {
        sample(at, at > 0 && at <= 800 ? 1 - at / 1000 : 0, 0.8);
    }
    expect(monitor.penaltyBetween(450, 500).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(550, 850).vertical).toBe(0);
    expect(monitor.penaltyBetween(850, 1000).vertical).toBeLessThan(0);
});

it('continues recovery through a forward upshift', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 650; at += 50) {
        const gear = at < 250 ? 1 : 2;
        sample(at, at === 0 ? 0 : 0.5, 0.8, 0, { gear });
    }
    expect(monitor.penaltyBetween(450, 500).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(550, 650).vertical).toBe(0);
});

it('preserves prior blockage and re-arms after a failed reversal with repeated rebounds', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at < 400; at += 50) sample(at, 0, 0.8, 0, { gear: 1 });
    for (let at = 400; at <= 1600; at += 50) {
        const velocity = at % 200 === 100 ? -0.2 : 0;
        sample(at, velocity, 0.8, 0, { gear: -1 });
    }
    expect(monitor.penaltyBetween(0, 400).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(400, 900).vertical).toBe(0);
    expect(monitor.penaltyBetween(900, 1600).vertical).toBeLessThan(0);
});

it('penalizes reversing wall rebounds without a gear change', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1200; at += 50) {
        sample(at, at === 0 ? 0 : at % 200 < 100 ? 0.5 : -0.3, 0.8, 0, { gear: 1 });
    }
    expect(monitor.penaltyBetween(600, 1200).vertical).toBeCloseTo(-1.2);
});

it('requires a new stop after a telemetry gap', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 400; at += 50) sample(at, at === 0 ? 0 : 0.5, 0.8);
    for (let at = 750; at <= 1350; at += 50) sample(at, 0.5, 0.8);
    sample(1400, 0, 0.8);
    sample(1450, 0.5, 0.8);
    expect(monitor.penaltyBetween(400, 750).vertical).toBe(0);
    expect(monitor.penaltyBetween(750, 1400).vertical).toBe(0);
    expect(monitor.penaltyBetween(1400, 1450).vertical).toBeLessThan(0);
});

it('counts distinct telemetry frames at the same time and ignores duplicate sequence numbers', () => {
    const { monitor, sample } = setup();
    let sampleIndex = 0;
    for (let at = 0; at <= 1050; at += 50) {
        sample(at, 0.5, 0.8, 0, { sampleIndex: sampleIndex++ });
        if (at === 400) sample(at, 0, 0.8, 0, { sampleIndex: sampleIndex++ });
        if (at === 900) sample(at, 0, 0.8, 0, { sampleIndex: sampleIndex - 1 });
    }
    expect(monitor.penaltyBetween(900, 950).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(950, 1050).vertical).toBe(0);
});

it('stops penalizing at 5% throttle and requires a new stop when throttle increases', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1450; at += 50) {
        const throttle = at < 500 || at >= 850 ? 0.8 : 0.05;
        sample(at, at === 0 || at === 900 ? 0 : 0.5, throttle);
    }
    expect(monitor.penaltyBetween(300, 450).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(500, 900).vertical).toBe(0);
    expect(monitor.penaltyBetween(900, 950).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(1400, 1450).vertical).toBeLessThan(0);
});

it('penalizes holding the throttle in neutral', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) sample(at, 0, 0.8, 0, { gear: 0 });
    expect(monitor.penaltyBetween(850, 1000).vertical).toBeCloseTo(-0.3);
});

it('waits for a new stop after missing gear telemetry', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1150; at += 50) {
        sample(at, at === 0 || at === 350 || at === 600 ? 0 : 0.5, 0.8, 0, {
            gear: 1, gearAvailable: at < 300 || at >= 550,
        });
    }
    expect(monitor.penaltyBetween(0, 300).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(300, 600).vertical).toBe(0);
    expect(monitor.penaltyBetween(600, 650).vertical).toBeLessThan(0);
});

it('requires continued steering in one direction and fresh bumps after a telemetry gap', () => {
    const { monitor, sample } = setup();
    const bump = (at: number, steer: number) => sample(at, 20, 0.4, steer, { lateral: at % 200 === 0 ? 1 : -1 });
    for (let at = 0; at <= 1200; at += 100) bump(at, 0.02);
    for (let at = 1300; at <= 2500; at += 100) bump(at, at % 600 < 300 ? 0.3 : -0.3);
    expect(monitor.penaltyBetween(0, 2500).horizontal).toBe(0);
    for (let at = 2600; at <= 4000; at += 100) bump(at, 0.3);
    expect(monitor.penaltyBetween(3500, 4000).horizontal).toBeLessThan(0);
    for (let at = 4400; at <= 5000; at += 100) bump(at, 0.3);
    expect(monitor.penaltyBetween(4000, 4700).horizontal).toBe(0);
    expect(monitor.penaltyBetween(4700, 5000).horizontal).toBeLessThan(0);
});

it.each([10, 100, 200])('charges both penalties with sustained evidence sampled every %i ms', (interval) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 2600; at += interval) {
        const bounce = Math.cos(at * Math.PI / 200);
        sample(at, 0, 0.8, 0.3, { lateral: at === 0 ? 0 : bounce });
    }
    const penalty = monitor.penaltyBetween(2000, 2600);
    expect(penalty.vertical).toBeCloseTo(-1.2);
    expect(penalty.horizontal).toBeCloseTo(-1.2);
});

it('tracks throttle and steering independently and clears evidence on reset', () => {
    const { monitor, sample } = setup();
    const bump = (at: number, throttle: number, steering: number) => {
        const bounce = at % 400 < 200 ? 1 : -1;
        sample(at, 0, throttle, steering, { lateral: at === 0 ? 0 : bounce });
    };
    for (let at = 0; at <= 1600; at += 100) bump(at, 0.8, 0.3);
    for (let at = 1700; at <= 1900; at += 100) bump(at, 0.8, -0.3);
    expect(monitor.penaltyBetween(1600, 1900).vertical).toBeCloseTo(-0.6);
    expect(monitor.penaltyBetween(1600, 1900).horizontal).toBe(0);
    for (let at = 2000; at <= 3000; at += 100) bump(at, 0.8, -0.3);
    expect(monitor.penaltyBetween(2900, 3000).horizontal).toBeCloseTo(-0.2);
    for (let at = 3100; at <= 3500; at += 100) bump(at, 0, -0.3);
    expect(monitor.penaltyBetween(3000, 3100).vertical).toBeCloseTo(-0.2);
    expect(monitor.penaltyBetween(3100, 3500).vertical).toBe(0);
    expect(monitor.penaltyBetween(3000, 3500).horizontal).toBeCloseTo(-1);
    monitor.reset();
    expect(monitor.penaltyBetween(3000, 3500)).toEqual({ vertical: 0, horizontal: 0 });
    bump(3600, 0.8, -0.3);
    bump(3700, 0.8, -0.3);
    expect(monitor.penaltyBetween(3500, 3700).horizontal).toBe(0);
});

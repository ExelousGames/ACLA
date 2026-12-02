import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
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
    upForce?: number;
    sampleIndex?: number;
}

function setup(game = 'acc') {
    const monitor = new DrivingBlockedMotionMonitor();
    const { observation } = trainingFixture();
    const axes = (lateral: number, longitudinal: number, up: number): [number, number, number] =>
        game === 'iracing' ? [lateral, up, longitudinal] : [lateral, longitudinal, up];
    const sample = (measuredAt: number, forward: number, throttle: number, steering = 0,
        { lateral = 0, up = 0, yawRate = 0, brake = 0, gear = observation.gear, gearAvailable = true,
            speed = Math.hypot(lateral, forward) * 3.6, longitudinalForce = 0, upForce = 0, sampleIndex }: MotionOptions = {}) => {
        const telemetry: DrivingTelemetrySample = { ...observation, measuredAt, sampleIndex, context: { ...observation.context, game },
            speed, localVelocity: axes(lateral, forward, up), gForce: axes(0, longitudinalForce, upForce),
            yawRate, gear, gearAvailable, controls: { throttle, brake, steering } };
        monitor.observe(telemetry);
    };
    return { monitor, sample };
}

it.each([0, 2])('requires fresh, sustained low-speed blockage to signal reverse exploration at %i km/h', (speed) => {
    const { monitor, sample } = setup();
    for (let at = 0; at < 500; at += 100) sample(at, speed / 3.6, 0.8);
    sample(499, speed / 3.6, 0.8);
    expect(monitor.isForwardBlocked(499)).toBe(false);
    sample(500, speed / 3.6, 0.8);
    expect(monitor.isForwardBlocked(500)).toBe(true);
    expect(monitor.isForwardBlocked(751)).toBe(false);
    sample(800, speed / 3.6, 0.8);
    expect(monitor.isForwardBlocked(800)).toBe(false);
    for (let at = 900; at <= 1300; at += 100) sample(at, speed / 3.6, 0.8);
    expect(monitor.isForwardBlocked(1300)).toBe(true);
    sample(1400, speed / 3.6, 0);
    expect(monitor.isForwardBlocked(1400)).toBe(false);
});

it.each([
    { cause: 'reverse gear', options: { gear: -1 } },
    { cause: 'neutral gear', options: { gear: 0 } },
    { cause: 'missing gear telemetry', options: { gearAvailable: false } },
    { cause: 'braking', options: { brake: 0.5 } },
    { cause: 'steady forward motion', options: { speed: 35 } },
])('does not signal blocked forward motion with $cause', ({ options }) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 700; at += 100) sample(at, 0, 0.8, 0, options);
    expect(monitor.isForwardBlocked(700)).toBe(false);
});

it('stops signaling blocked forward motion when acceleration begins', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 500; at += 100) sample(at, 0, 0.8);
    expect(monitor.isForwardBlocked(500)).toBe(true);
    sample(600, 0.1, 0.8, 0, { longitudinalForce: -0.4 });
    sample(700, 0.3, 0.8, 0, { longitudinalForce: -0.4 });
    expect(monitor.isForwardBlocked(700)).toBe(false);
});

describe.each(['acc', 'iracing'])('%s blocked motion', (game) => {
    it.each([
        { direction: 'forward', gear: 2, force: -0.4 },
        { direction: 'reverse', gear: -1, force: 0.4 },
    ])('clears the penalty after 500 ms of increasing speed and matching G in $direction', ({ gear, force }) => {
        const { monitor, sample } = setup(game);
        for (let at = 0; at <= 840; at += 120) {
            const speed = at / 80;
            sample(at, Math.sign(gear) * speed / 3.6, 0.8, 0, { gear, speed, longitudinalForce: force, upForce: -force });
        }
        expect(monitor.penaltyBetween(450, 500).vertical).toBeCloseTo(-0.1);
        expect(monitor.penaltyBetween(500, 840).vertical).toBe(0);
    });

    it.each([1, -1])('allows a deliberate reversal from gear direction %i through zero speed', (oldDirection) => {
        const { monitor, sample } = setup(game);
        sample(0, oldDirection * 2, 0.5, 0, { gear: oldDirection });
        sample(100, oldDirection * 1.6, 0, 0, { gear: oldDirection, brake: 0.5 });
        sample(200, oldDirection * 1.4, 0, 0, { gear: 0 });
        const newDirection = -oldDirection;
        for (let at = 300; at <= 2000; at += 100) {
            // It takes 700 ms to cross zero, then only 300 ms to reach a steady crawl.
            const velocityInGear = Math.min(300, at - 1000) / 600;
            sample(at, newDirection * velocityInGear, 0.8, 0, {
                gear: at === 600 ? 0 : newDirection, gearAvailable: at !== 700, longitudinalForce: -newDirection * 0.4,
            });
        }
        expect(monitor.penaltyBetween(0, 2000).vertical).toBe(0);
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

it.each([
    { scenario: 'steady speed with matching G-force', speedAt: () => 2, force: -0.4 },
    { scenario: 'falling speed with matching G-force', speedAt: (at: number) => 20 - at / 100, force: -0.4 },
    { scenario: 'repeated rebounds with matching G-force', speedAt: (at: number) => at % 200 < 100 ? 6 : 1, force: -0.4 },
    { scenario: 'increasing speed with zero G-force', speedAt: (at: number) => at / 100, force: 0 },
    { scenario: 'increasing speed with the wrong G-force sign', speedAt: (at: number) => at / 100, force: 0.4 },
])('keeps penalizing a blocked car through $scenario', ({ speedAt, force }) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1400; at += 50) {
        const speed = at >= 600 ? speedAt(at) : 0;
        sample(at, speed / 3.6, 0.8, 0, { speed, longitudinalForce: force });
    }
    expect(monitor.penaltyBetween(600, 1400).vertical).toBeCloseTo(-1.6);
});

it.each([
    { interruption: 'zero G-force', disturbedForce: 0 },
    { interruption: 'a wrong G-force sign', disturbedForce: 0.4 },
])('restarts the recovery timer after $interruption during increasing speed', ({ disturbedForce }) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) {
        sample(at, at / 360, 0.8, 0, { longitudinalForce: at === 300 ? disturbedForce : -0.4 });
    }
    expect(monitor.penaltyBetween(750, 850).vertical).toBeCloseTo(-0.2);
    expect(monitor.penaltyBetween(850, 1000).vertical).toBe(0);
});

it('allows a steady crawl after recovery and resumes the penalty when the car slows again', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) {
        const speed = at <= 800 ? Math.min(at, 500) / 200 : 1;
        sample(at, speed / 3.6, 0.8, 0, { speed, longitudinalForce: at <= 500 ? -0.4 : 0 });
    }
    expect(monitor.penaltyBetween(450, 500).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(500, 850).vertical).toBe(0);
    expect(monitor.penaltyBetween(850, 1000).vertical).toBeLessThan(0);
});

it('continues recovery through a forward upshift', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 650; at += 50) {
        const gear = at < 250 ? 1 : 2;
        sample(at, at / 360, 0.8, 0, { gear, longitudinalForce: -0.4 });
    }
    expect(monitor.penaltyBetween(450, 500).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(500, 650).vertical).toBe(0);
});

it('preserves prior blockage and re-arms after a failed reversal with repeated rebounds', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at < 400; at += 50) sample(at, 0, 0.8, 0, { gear: 1 });
    for (let at = 400; at <= 1600; at += 50) {
        const velocity = at % 200 === 100 ? -0.2 : 0;
        sample(at, velocity, 0.8, 0, { gear: -1, longitudinalForce: 0.4 });
    }
    expect(monitor.penaltyBetween(0, 400).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(400, 1000).vertical).toBe(0);
    expect(monitor.penaltyBetween(1000, 1600).vertical).toBeLessThan(0);
});

it.each([true, false])('penalizes reversing wall rebounds without a gear change (gear telemetry %s)', (gearAvailable) => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1200; at += 50) {
        sample(at, at % 200 < 100 ? 0.5 : -0.3, 0.8, 0, { gear: 1, gearAvailable });
    }
    expect(monitor.penaltyBetween(600, 1200).vertical).toBeCloseTo(-1.2);
});

it('restarts recovery after a telemetry gap', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 400; at += 50) sample(at, at / 360, 0.8, 0, { longitudinalForce: -0.4 });
    for (let at = 750; at <= 1350; at += 50) sample(at, (at - 750) / 360, 0.8, 0, { longitudinalForce: -0.4 });
    expect(monitor.penaltyBetween(400, 750).vertical).toBe(0);
    expect(monitor.penaltyBetween(1200, 1250).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(1250, 1350).vertical).toBe(0);
});

it('counts distinct telemetry frames at the same time and ignores duplicate sequence numbers', () => {
    const { monitor, sample } = setup();
    let sampleIndex = 0;
    for (let at = 0; at <= 1050; at += 50) {
        sample(at, at / 360, 0.8, 0, { sampleIndex: sampleIndex++, longitudinalForce: -0.4 });
        if (at === 400) sample(at, (at + 1) / 360, 0.8, 0, { sampleIndex: sampleIndex++, longitudinalForce: 0.4 });
        if (at === 900) sample(at, (at + 1) / 360, 0.8, 0, { sampleIndex: sampleIndex - 1, longitudinalForce: 0.4 });
    }
    expect(monitor.penaltyBetween(900, 950).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(950, 1050).vertical).toBe(0);
});

it('stops penalizing at 5% throttle and requires a new recovery period when throttle increases', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1450; at += 50) {
        const throttle = at < 500 || at >= 850 ? 0.8 : 0.05;
        const speed = (at >= 850 ? at - 850 : at) / 100;
        sample(at, speed / 3.6, throttle, 0, { speed, longitudinalForce: -0.4 });
    }
    expect(monitor.penaltyBetween(300, 450).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(500, 850).vertical).toBe(0);
    expect(monitor.penaltyBetween(1300, 1350).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(1350, 1450).vertical).toBe(0);
});

it('penalizes holding the throttle in neutral', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) sample(at, 0, 0.8, 0, { gear: 0 });
    expect(monitor.penaltyBetween(850, 1000).vertical).toBeCloseTo(-0.3);
});

it('uses the direction of travel to evaluate recovery when gear telemetry is unavailable', () => {
    const { monitor, sample } = setup();
    for (let at = 0; at <= 1000; at += 50) sample(at, 0, 0.8, 0, { gear: 0, gearAvailable: false });
    for (let at = 1050; at <= 1650; at += 50) {
        const speed = 0.1 + (at - 1050) / 100;
        sample(at, -speed / 3.6, 0.8, 0, { speed, gear: 0, gearAvailable: false, longitudinalForce: 0.4 });
    }
    expect(monitor.penaltyBetween(0, 1000).vertical).toBe(0);
    expect(monitor.penaltyBetween(1500, 1550).vertical).toBeLessThan(0);
    expect(monitor.penaltyBetween(1550, 1650).vertical).toBe(0);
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
        sample(at, 4, 0.8, 0.3, { speed: 0, lateral: bounce });
    }
    const penalty = monitor.penaltyBetween(2000, 2600);
    expect(penalty.vertical).toBeCloseTo(-1.2);
    expect(penalty.horizontal).toBeCloseTo(-1.2);
});

it('tracks throttle and steering independently and clears evidence on reset', () => {
    const { monitor, sample } = setup();
    const bump = (at: number, throttle: number, steering: number) => {
        const bounce = at % 400 < 200 ? 1 : -1;
        sample(at, 4, throttle, steering, { speed: 0, lateral: bounce });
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

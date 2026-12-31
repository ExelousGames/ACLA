import { drivingAnalogDecision, drivingLogStdOffsets, gearExplorationBucket, MAX_LOG_STD, MIN_LOG_STD } from './driving-exploration';
import { cloneConfig } from './driving-model-config';

function seededDraws() {
    let seed = 42;
    return () => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return seed / 4294967296;
    };
}

it('draws uniform warm-up controls directly in action space, even with extreme actor outputs', () => {
    const draw = jest.fn().mockReturnValueOnce(0).mockReturnValueOnce(0.875);
    const result = drivingAnalogDecision([50, -50], [-20, 2], [5, 1], 'uniform', draw);
    expect(result.controls).toEqual([-1, 0.75]);
    expect(result.latent.every(Number.isFinite)).toBe(true);
    expect(result.variances).toEqual([1 / 3, 1 / 3]);
    expect(draw).toHaveBeenCalledTimes(2);
});

it.each(['uniform', 'policy'] as const)('calibrates independent axes and successive %s draws', (mode) => {
    const random = seededDraws();
    const means = [0.5, -0.3], sigmas = [0.3, 0.12];
    const rows = Array.from({ length: 12000 }, () => {
        const result = drivingAnalogDecision(means, sigmas.map(Math.log), [0, 0], mode, random);
        return mode === 'uniform' ? result.controls.map(x => x * Math.sqrt(3))
            : result.latent.map((x, axis) => (x - means[axis]) / sigmas[axis]);
    });
    const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
    for (const axis of [0, 1]) {
        const values = rows.map(row => row[axis]);
        expect(Math.abs(average(values))).toBeLessThan(0.03);
        expect(Math.abs(average(values.map(x => x * x)) - 1)).toBeLessThan(0.04);
        expect(Math.abs(average(values.slice(1).map((x, i) => x * values[i])))).toBeLessThan(0.03);
    }
    expect(Math.abs(average(rows.map(([a, b]) => a * b)))).toBeLessThan(0.03);
});

it('uses the learned diagonal Gaussian and scales it before the final tanh', () => {
    const config = cloneConfig();
    config.learning.pedalExplorationSigma = 0.1;
    config.learning.steeringExplorationSigma = 0.025;
    const random = jest.fn().mockReturnValueOnce(Math.exp(-0.5)).mockReturnValueOnce(0)
        .mockReturnValueOnce(Math.exp(-2)).mockReturnValueOnce(0.5);
    const prediction = drivingAnalogDecision([0.2, -0.3], [Math.log(0.4), Math.log(0.2)],
        drivingLogStdOffsets(config), 'policy', random);
    expect(prediction.controls[0]).toBeCloseTo(Math.tanh(0.2 + 0.8), 10);
    expect(prediction.controls[1]).toBeCloseTo(Math.tanh(-0.3 - 0.2), 10);
    expect(prediction.variances[0]).toBeCloseTo(0.64, 10);
    expect(prediction.variances[1]).toBeCloseTo(0.01, 10);
});

it('bounds the final covariance after applying the user scales and never samples during evaluation', () => {
    const draw = jest.fn(() => 0);
    const means = [0.4, -0.5], logStds = [-19, 1], offsets = [-3, 4];
    const fixed = drivingAnalogDecision(means, logStds, offsets, undefined, draw);
    expect(draw).not.toHaveBeenCalled();
    expect(fixed.controls).toEqual(means.map(Math.tanh));
    const sampled = drivingAnalogDecision(means, logStds, offsets, 'policy', draw);
    expect(sampled.variances).toEqual([Math.exp(MIN_LOG_STD) ** 2, Math.exp(MAX_LOG_STD) ** 2]);
    expect(sampled.latent.every(Number.isFinite)).toBe(true);
    expect(sampled.controls.every(x => Math.abs(x) <= 1)).toBe(true);
});

it('starts a fresh direction bucket on fractional time boundaries', () => {
    expect([0, 0.1, 0.2, 0.3, 0.4, 1].map(time => gearExplorationBucket(time, 2.5))).toEqual([0, 0, 0, 0, 1, 2]);
    expect(gearExplorationBucket(0.3 - 0.1, 10)).toBe(2);
});

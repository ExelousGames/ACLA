/** Shared by live scoring and recorded training for every model. */
export const DRIVING_REWARD = Object.freeze({
    progressLimit: 0.02,
    steeringPedalPerSecond: 1,
    progressWeight: 100,
    steeringChangeWeight: 0.05,
    pedalChangeWeight: 0.05,
    pedalReversalWindowMs: 500,
    highGearReversePerSecond: 1,
    totalLimit: 10,
});

export function steeringPedalRate(cautionPercent: number): number {
    return DRIVING_REWARD.steeringPedalPerSecond * cautionPercent / 100;
}

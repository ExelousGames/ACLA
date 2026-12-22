/** Shared by live scoring and recorded training for every model. */
export const DRIVING_REWARD = Object.freeze({
    progressLimit: 0.02,
    timingWeight: 0.01,
    progressWeight: 100,
    steeringChangeWeight: 0.05,
    pedalChangeWeight: 0.05,
    pedalReversalWindowMs: 500,
    totalLimit: 10,
});

/** Conservative loss coefficient for the plan and per-step critics. */
export const CQL_PENALTY_WEIGHT = 1;

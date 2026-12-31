import React from 'react';
import { steeringFrequencyMultiplier, type DrivingPlanScore } from './driving-plan-costs';
import { CONTROL_CHANGE_REFERENCE_MS } from './driving-control-changes';
import { DRIVING_REWARD as weights } from './driving-reward-settings';

export function PlanScoringGuide({ steps }: { steps: number }) {
    return <div className="driving-plan-score">
        <strong>Expected return = critic estimate − calculated costs</strong>
        <p className="driving-note">The critics learn from track progress, impacts, blocked motion and time on or off track.
            Their training targets exclude control costs. Kestrel subtracts discounted control costs once across the proposed {steps}-step plan.</p>
        <details>
            <summary>How Kestrel calculates control costs</summary>
            <ul>
                <li>Steering while braking or applying throttle costs {weights.steeringPedalPerSecond} × |steering| × |pedal| × (caution / 100) points per second.</li>
                <li>When steering reverses or resumes after a pause, the previous movement costs {weights.steeringChangeWeight} × squared steering travel.
                    Kestrel multiplies the plan’s total steering cost once by 1 + (reversals per second × {CONTROL_CHANGE_REFERENCE_MS / 1000} s).</li>
                <li>Two pedal reversals less than {weights.pedalReversalWindowMs} ms apart trigger a cost for the movement between them.
                    Each change costs {weights.pedalChangeWeight} × squared pedal change × {CONTROL_CHANGE_REFERENCE_MS} ms ÷ interval length.</li>
                <li>Requesting reverse in second gear or higher costs {weights.highGearReversePerSecond} point per second.
                    QR-SAC and IQL use the measured gear at the start of each recorded interval.</li>
            </ul>
        </details>
    </div>;
}

export function DrivingPlanScorePanel({ score: { costs, learned, expectedReturn } }: { score: DrivingPlanScore }) {
    return <section className="driving-plan-score" aria-label="Proposed plan score">
        <strong>Proposed plan score</strong>
        <dl className="driving-score-equation" aria-label="Critic estimate minus calculated costs equals expected return">
            <div><dt>Critic estimate</dt><dd>{learned?.toFixed(4) ?? '—'}</dd></div>
            <div><dt>Calculated costs</dt><dd>{costs.total.toFixed(4)}</dd></div>
            <div><dt>Expected return</dt><dd>{expectedReturn?.toFixed(4) ?? '—'}</dd></div>
        </dl>
        {learned === undefined && <p className="driving-note">No critic estimate is available for this plan.</p>}
        <dl className="driving-details" aria-label="Discounted control costs">
            {costs.steeringPedal !== undefined && <><dt>Steering and pedal overlap</dt><dd>{costs.steeringPedal.toFixed(4)}</dd></>}
            <dt>Steering movement</dt><dd>{costs.steeringChange.toFixed(4)}</dd>
            <dt>Pedal reversals</dt><dd>{costs.pedalChange.toFixed(4)}</dd>
            <dt>Reverse request in second gear or higher</dt><dd>{costs.highGearReverse?.toFixed(4) ?? '—'}</dd>
        </dl>
        {costs.highGearReverse !== undefined && <p className="driving-note">Kestrel predicts forward or reverse without forecasting individual gears.
            It estimates the reverse request cost using the starting gear for every step of the plan.</p>}
        <p className="driving-note">Steering reversals · {costs.reversals} ({costs.reversalHz.toFixed(2)}/s)
            {' · '}Steering cost includes a {steeringFrequencyMultiplier(costs.reversalHz).toFixed(2)}× multiplier.</p>
    </section>;
}

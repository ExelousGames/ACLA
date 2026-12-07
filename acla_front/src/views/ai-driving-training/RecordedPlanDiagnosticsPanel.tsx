import React from 'react';
import type { RecordedPlanDiagnostics } from './driving-recorded-evaluation';

function countRatio(count: number, total: number) {
    return `${count.toLocaleString()} / ${total.toLocaleString()}`;
}

function signed(value: number) {
    const rounded = value.toFixed(3);
    if (Number(rounded) === 0) return '0.000';
    return value > 0 ? `+${rounded}` : rounded;
}

export default function RecordedPlanDiagnosticsPanel({ diagnostics }: { diagnostics: RecordedPlanDiagnostics }) {
    const { tolerance, totalPlans, completePlans, matchingPlans, totals, byStep } = diagnostics;
    const matchRate = completePlans ? ` (${(matchingPlans / completePlans * 100).toFixed(1)}%)` : '';

    return <section className="driving-plan-diagnostics" aria-labelledby="recorded-plan-diagnostics-title">
        <h3 id="recorded-plan-diagnostics-title">Recorded action-plan diagnostics</h3>
        <dl className="driving-details">
            <dt>Full plans matched</dt>
            <dd>{completePlans ? countRatio(matchingPlans, completePlans) + matchRate : 'No complete plans'}</dd>
            <dt>Plans with labels for every control</dt><dd>{countRatio(completePlans, totalPlans)}</dd>
            <dt>Actions matched on all controls</dt><dd>{countRatio(totals.matchedActions, totals.gearTargets)}</dd>
        </dl>
        <p id="recorded-plan-diagnostics-key" className="driving-note">
            Every action in a matching plan must have the correct driving direction and pedal and steering within ±{tolerance}.
            Direction and all-control counts use steps with an engaged gear. Neutral frames still contribute pedal and steering errors.
            Bias is predicted minus recorded.
            Positive pedal bias means more throttle or less brake. Forecast times are relative to the input frame, which is never scored against its own action.
        </p>
        <div className="driving-plan-diagnostics-scroll" role="region" aria-label="Per-step results" tabIndex={0}>
            <table aria-label="Recorded action-plan steps" aria-describedby="recorded-plan-diagnostics-key">
                <thead><tr>
                    <th scope="col">Forecast time</th>
                    <th scope="col">Labeled actions</th>
                    <th scope="col">Pedal bias</th>
                    <th scope="col">Pedal MAE</th>
                    <th scope="col">Steering bias</th>
                    <th scope="col">Steering MAE</th>
                    <th scope="col">Direction match</th>
                    <th scope="col">All controls match</th>
                </tr></thead>
                <tbody>{byStep.map((step) => <tr key={step.timeSeconds}>
                    <th scope="row">{step.timeSeconds} s</th>
                    <td>{step.actionTargets.toLocaleString()}</td>
                    <td>{step.actionTargets ? signed(step.pedalBias) : '—'}</td>
                    <td>{step.actionTargets ? step.pedalError.toFixed(3) : '—'}</td>
                    <td>{step.actionTargets ? signed(step.steeringBias) : '—'}</td>
                    <td>{step.actionTargets ? step.steeringError.toFixed(3) : '—'}</td>
                    <td>{countRatio(step.gearMatches, step.gearTargets)}</td>
                    <td>{countRatio(step.matchedActions, step.gearTargets)}</td>
                </tr>)}</tbody>
            </table>
        </div>
    </section>;
}

import React, { useId, useState } from 'react';
import type { RecordedPlanDiagnostics } from './driving-recorded-evaluation';

function countRatio(count: number, total: number) {
    return `${count.toLocaleString()} / ${total.toLocaleString()}`;
}

function fullPlanMatches(count: number, total: number) {
    return total ? `${countRatio(count, total)} (${(count / total * 100).toFixed(1)}%)` : 'No complete plans';
}

function signed(value: number) {
    const rounded = value.toFixed(3);
    if (Number(rounded) === 0) return '0.000';
    return value > 0 ? `+${rounded}` : rounded;
}

function velocityErrors(values: readonly number[]) {
    return values.map(value => value.toFixed(2)).join(' / ');
}

export default function RecordedPlanDiagnosticsPanel({ diagnostics }: { diagnostics: RecordedPlanDiagnostics }) {
    const { tolerance, byClipLabel } = diagnostics;
    const [selectedLabel, setSelectedLabel] = useState<string | null>();
    const selected = byClipLabel.find(({ clipLabel }) => clipLabel === selectedLabel) ?? byClipLabel[0];
    const titleId = useId();
    const keyId = useId();
    const stepsId = useId();
    if (!selected) return null;

    return <section className="driving-plan-diagnostics" aria-labelledby={titleId}>
        <h3 id={titleId}>Recorded action-plan diagnostics</h3>
        <div className="driving-plan-diagnostics-scroll driving-plan-diagnostics-overview" role="region" aria-label="Clip label results" tabIndex={0}>
            <table aria-label="Recorded action-plan results by clip label" aria-describedby={keyId}>
                <thead><tr>
                    <th scope="col">Clip label</th>
                    <th scope="col">Plans matched on all controls</th>
                    <th scope="col">Complete control plans</th>
                    <th scope="col">Actions matched on all controls</th>
                    <th scope="col">Speed MAE (km/h)</th>
                    <th scope="col">Local velocity MAE (X / Y / Z, m/s)</th>
                </tr></thead>
                <tbody>{byClipLabel.map(({ clipLabel, matchingPlans, completePlans, totalPlans, totals }) => <tr key={clipLabel ?? ''}>
                    <th scope="row">{clipLabel ?? 'Unlabeled'}</th>
                    <td>{fullPlanMatches(matchingPlans, completePlans)}</td>
                    <td>{countRatio(completePlans, totalPlans)}</td>
                    <td>{countRatio(totals.matchedActions, totals.gearTargets)}</td>
                    <td>{totals.speedErrorKmh.toFixed(2)}</td>
                    <td>{velocityErrors(totals.localVelocityErrorMps)}</td>
                </tr>)}</tbody>
            </table>
        </div>
        <p id={keyId} className="driving-note">
            Complete control plans have a recorded target for every control at every forecast time. A control plan matches when each step has the correct driving direction
            and pedal and steering within ±{tolerance}.
            Direction and all-control counts use steps with an engaged gear. Neutral frames still contribute pedal, steering and motion errors.
            Bias is predicted minus recorded. Positive pedal bias means more throttle or less brake. Forecast times are relative to the input frame.
        </p>
        {byClipLabel.length > 1 ? <label className="driving-plan-diagnostics-select">
            Clip label for forecast steps
            <select value={selected.clipLabel ?? ''} aria-controls={stepsId} onChange={(event) => setSelectedLabel(event.target.value || null)}>
                {byClipLabel.map(({ clipLabel }) => <option key={clipLabel ?? ''} value={clipLabel ?? ''}>{clipLabel ?? 'Unlabeled'}</option>)}
            </select>
        </label> : <h4>Forecast steps for {selected.clipLabel ?? 'Unlabeled'}</h4>}
        <div className="driving-plan-diagnostics-scroll" role="region" aria-label="Per-step results" tabIndex={0}>
            <table id={stepsId} aria-label="Recorded action-plan steps" aria-describedby={keyId}>
                <thead><tr>
                    <th scope="col">Forecast time</th>
                    <th scope="col">Labeled actions</th>
                    <th scope="col">Pedal bias</th>
                    <th scope="col">Pedal MAE</th>
                    <th scope="col">Steering bias</th>
                    <th scope="col">Steering MAE</th>
                    <th scope="col">Direction match</th>
                    <th scope="col">All controls match</th>
                    <th scope="col">Speed MAE (km/h)</th>
                    <th scope="col">Local velocity MAE (X / Y / Z, m/s)</th>
                </tr></thead>
                <tbody>{selected.byStep.map((step) => <tr key={step.timeSeconds}>
                    <th scope="row">{step.timeSeconds} s</th>
                    <td>{step.actionTargets.toLocaleString()}</td>
                    <td>{step.actionTargets ? signed(step.pedalBias) : '—'}</td>
                    <td>{step.actionTargets ? step.pedalError.toFixed(3) : '—'}</td>
                    <td>{step.actionTargets ? signed(step.steeringBias) : '—'}</td>
                    <td>{step.actionTargets ? step.steeringError.toFixed(3) : '—'}</td>
                    <td>{countRatio(step.gearMatches, step.gearTargets)}</td>
                    <td>{countRatio(step.matchedActions, step.gearTargets)}</td>
                    <td>{step.actionTargets ? step.speedErrorKmh.toFixed(2) : '—'}</td>
                    <td>{step.actionTargets ? velocityErrors(step.localVelocityErrorMps) : '—'}</td>
                </tr>)}</tbody>
            </table>
        </div>
    </section>;
}

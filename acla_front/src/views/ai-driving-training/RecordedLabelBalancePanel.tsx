import { memo, useId } from 'react';
import type { RecordedLabelBalance } from './recorded-driving-balance';

const statuses = { excluded: '0% weight', missing: 'Missing', low: 'Low', ok: 'OK', unavailable: '—' };

export default memo(function RecordedLabelBalancePanel({ balance }: { balance: RecordedLabelBalance }) {
    const title = useId();
    const missing = balance.filter(row => row.status === 'missing').length;
    const low = balance.filter(row => row.status === 'low').length;
    const unavailable = balance.some(row => row.status === 'unavailable');
    const warning = missing + low > 0;
    const rows = balance.slice().sort((a, b) => (b.eligible ?? 0) - (a.eligible ?? 0)
        || b.samples - a.samples || Number(a.status === 'excluded') - Number(b.status === 'excluded'));
    return <section className="driving-label-balance" aria-labelledby={title} data-warning={warning}>
        <h3 id={title}>Label balance</h3>
        <div className="driving-label-summary" role="status">
            {warning && <strong>Warning</strong>}
            {missing > 0 && <span>{missing} {missing === 1 ? 'label has' : 'labels have'} no eligible samples.</span>}
            {low > 0 && <span>{low} {low === 1 ? 'label has' : 'labels have'} fewer than half the highest eligible count ({rows[0].eligible?.toLocaleString()}).</span>}
            {unavailable && <span>Eligible counts are unavailable for this outcome mix.</span>}
            {!warning && !unavailable && <span>No imbalance detected among enabled labels.</span>}
        </div>
        <p className="driving-note">Each sample is one plan from the training split. Eligible samples match the training method, outcome mix and label weights.</p>
        <div className="driving-label-scroll" role="region" tabIndex={0} aria-label="Scrollable label counts">
            <table aria-label="Training samples by label">
                <thead><tr>
                    <th scope="col">Label</th><th scope="col">Clips</th><th scope="col">Samples</th>
                    <th scope="col">Eligible</th><th scope="col">Status</th>
                </tr></thead>
                <tbody>{rows.map(({ category, clips, samples, eligible, status }) =>
                    <tr key={category} data-status={status}>
                        <th scope="row">{category}</th>
                        <td>{clips.toLocaleString()}</td>
                        <td>{samples.toLocaleString()}</td>
                        <td>{eligible?.toLocaleString() ?? '—'}</td>
                        <td><span>{status === 'missing' && samples ? 'Filtered' : statuses[status]}</span></td>
                    </tr>)}</tbody>
            </table>
        </div>
    </section>;
});

import { memo, useId } from 'react';
import type { RecordedLabelBalance } from './recorded-driving-balance';

const statuses = { excluded: 'Excluded', unused: 'Unused', missing: 'Missing', filtered: 'Filtered', low: 'Low', ok: 'OK', unavailable: '—' };

function warnings(rows: RecordedLabelBalance['groups'][number]['rows']) {
    return (['missing', 'filtered', 'low'] as const).flatMap(status => {
        const count = rows.filter(row => row.status === status).length;
        return count ? [`${count} ${status}`] : [];
    }).join(' · ');
}

export default memo(function RecordedLabelBalancePanel({ balance }: { balance: RecordedLabelBalance }) {
    const title = useId();
    const { clips, samples, eligible, groups } = balance;
    const rows = groups.flatMap(group => group.rows);
    const summary = warnings(rows);
    return <section className="driving-label-balance" aria-labelledby={title} data-warning={Boolean(summary)}>
        <div className="driving-label-total">
            <h3 id={title}>Label balance</h3>
            <span>{clips.toLocaleString()} {clips === 1 ? 'clip' : 'clips'} · {samples.toLocaleString()} {samples === 1 ? 'sample' : 'samples'}
                {eligible !== null && ` · ${eligible.toLocaleString()} eligible`}</span>
        </div>
        <div className="driving-label-summary" role="status">
            {summary && <><strong>Warning</strong><span>{summary}</span></>}
            {eligible === null && <span>Eligible counts are unavailable for this outcome mix.</span>}
            {!summary && eligible !== null && <span>No imbalance detected among enabled labels.</span>}
        </div>
        <p className="driving-note">Each training plan counts once in the total and once per category before repeated draws.
            Blank fields count under Unspecified in their category.
            {rows.some(row => row.status === 'filtered') && ' Filtered labels have samples, but none pass the training method, outcome mix and label weights.'}
            {rows.some(row => row.status === 'low') && ' Low means fewer than half the highest eligible count in that category.'}</p>
        <div className="driving-label-scroll" role="region" tabIndex={0} aria-label="Scrollable label counts">
            <table aria-label="Training samples by label">
                <thead><tr>
                    <th scope="col">Label</th><th scope="col">Clips</th><th scope="col">Samples</th>
                    <th scope="col">Eligible</th><th scope="col">Status</th>
                </tr></thead>
                {groups.map(group => <tbody key={group.title} aria-label={group.title}>
                    <tr className="driving-label-category">
                        <th scope="rowgroup">{group.title}</th>
                        <td colSpan={4}>{warnings(group.rows)}</td>
                    </tr>
                    {group.rows.map(({ category, clips, samples, eligible, status }) =>
                        <tr key={category} data-status={status}>
                            <th scope="row">{category}</th>
                            <td>{clips.toLocaleString()}</td>
                            <td>{samples.toLocaleString()}</td>
                            <td>{eligible?.toLocaleString() ?? '—'}</td>
                            <td><span>{statuses[status]}</span></td>
                        </tr>)}
                </tbody>)}
            </table>
        </div>
    </section>;
});

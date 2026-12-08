import { useApi } from '../lib/useApi.js';
import { FEATURE, lakh, pct, shortDate } from '../lib/api.js';

function WeekBars({ weekly }) {
  const W = 560, H = 220, L = 40, B = 34, T = 14;
  const slot = (W - L) / weekly.length;
  const Y = (v) => T + (1 - v) * (H - T - B);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="New-tactic fraud caught each week, fixed model vs weekly retraining">
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line x1={L} x2={W} y1={Y(v)} y2={Y(v)} className="grid" />
          <text x={L - 6} y={Y(v) + 4} textAnchor="end" className="axis">{pct(v)}</text>
        </g>
      ))}
      {weekly.map((w, i) => {
        const x = L + i * slot + slot * 0.18;
        const bw = slot * 0.3;
        const a = w.static.recall_new ?? 0;
        const b = w.continual.recall_new ?? 0;
        return (
          <g key={w.week}>
            <rect x={x} y={Y(a)} width={bw} height={Y(0) - Y(a)} fill="var(--line-2)" rx="3" />
            <rect x={x + bw + 4} y={Y(b)} width={bw} height={Y(0) - Y(b)} fill="var(--green)" rx="3" />
            <text x={x + bw / 2} y={Y(a) - 5} textAnchor="middle" className="axis">{pct(a)}</text>
            <text x={x + bw * 1.5 + 4} y={Y(b) - 5} textAnchor="middle" className="axis val">{pct(b)}</text>
            <text x={x + bw + 2} y={H - 12} textAnchor="middle" className="axis">Week {w.week}</text>
          </g>
        );
      })}
    </svg>
  );
}

function DriftChart({ days, firstNew }) {
  const W = 1000, H = 260, L = 40, R = 12, T = 16, B = 30;
  const max = Math.max(10, ...days.map((d) => d.missed_7d), ...days.map((d) => d.expected_7d)) * 1.1;
  const X = (i) => L + (i / (days.length - 1)) * (W - L - R);
  const Y = (v) => T + (1 - v / max) * (H - T - B);
  const line = days.map((d, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(d.missed_7d).toFixed(1)}`).join('');
  const newIdx = days.findIndex((d) => d.day >= String(firstNew).slice(0, 10));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Missed fraud reports over the last 7 days, each day">
      {days.map((d, i) =>
        d.alarm ? <rect key={d.day} x={X(i) - (W - L - R) / (days.length - 1) / 2} y={T} width={(W - L - R) / (days.length - 1)} height={H - T - B} fill="var(--stamp-soft)" /> : null,
      )}
      {[0, 0.5, 1].map((f) => (
        <g key={f}>
          <line x1={L} x2={W - R} y1={Y(f * max)} y2={Y(f * max)} className="grid" />
          <text x={L - 6} y={Y(f * max) + 4} textAnchor="end" className="axis">{Math.round(f * max)}</text>
        </g>
      ))}
      <path d={days.map((d, i) => `${i ? 'L' : 'M'}${X(i)},${Y(d.expected_7d)}`).join('')} className="ref" fill="none" />
      <path d={line} fill="none" stroke="var(--stamp)" strokeWidth="2.5" />
      {newIdx >= 0 && (
        <g>
          <line x1={X(newIdx)} x2={X(newIdx)} y1={T} y2={H - B} stroke="var(--ink)" strokeDasharray="3 3" />
          <text x={X(newIdx) + 5} y={T + 11} className="axis">first new-tactic fraud</text>
        </g>
      )}
      {days.map((d, i) => (i % 7 === 0 ? <text key={d.day} x={X(i)} y={H - 10} textAnchor="middle" className="axis">{shortDate(d.day)}</text> : null))}
    </svg>
  );
}

export default function Learning() {
  const { data: r, error } = useApi('/api/learning');
  if (error) return <div className="page error">Could not load: {error.message}</div>;
  if (!r) return <div className="page muted">Loading…</div>;
  const mat = r.label_maturity;
  const c = r.conformal;
  const d = r.drift;
  const days = r.drift_days;
  const firstAlarm = days.find((x) => x.alarm);
  const moved = firstAlarm?.moved?.map((m) => FEATURE[m.feature] || m.feature) || [];
  const list = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}` : xs[0]);
  const lagDays = d.first_alarm ? Math.round((new Date(d.first_alarm) - new Date(String(d.first_new_tactic).slice(0, 10))) / 864e5) : null;
  const seeds = r.across_seeds;
  const net = (k) => r.weekly.reduce((s, w) => s + w[k].net_saving, 0);

  return (
    <div className="page prose-page">
      <header className="page-head">
        <h1>How it keeps up with new fraud</h1>
        <p>
          Fraudsters change tactics, and the bank only learns about fraud days after it happens. These four pieces are how FinGuard
          copes, each measured on the four test weeks.
        </p>
      </header>

      <section className="split-2">
        <div className="panel">
          <h2>Retraining every week</h2>
          <WeekBars weekly={r.weekly} />
          <div className="legend-inline small">
            <span><i style={{ background: 'var(--line-2)' }} />Fixed model from week 9</span>
            <span><i style={{ background: 'var(--green)' }} />Retrained each week</span>
          </div>
          <p className="small">
            Share of <b>new-tactic</b> fraud caught. Each Monday the model relearns from the reports that have arrived. Over the four weeks it
            caught <b>{pct(r.time_split.recall_new_tactics)}</b> of new-tactic fraud against <b>{pct(r.static_split.recall_new_tactics)}</b>{' '}
            for a model frozen in week 9, and saved <b>{lakh(net('continual'))}</b> against {lakh(net('static'))}.
          </p>
        </div>

        <div className="panel">
          <h2>Leaving out the newest week</h2>
          <ul className="bars">
            {[0, 1, 2].map((h) => (
              <li key={h} className={mat.chosen === h ? 'hl-ink' : ''}>
                <span className="bars-label">{h === 0 ? 'Train on everything' : `Hold back ${h} week${h > 1 ? 's' : ''}`}</span>
                <span className="bars-track">
                  <i style={{ width: `${mat[h].recall_true * 100}%`, background: mat.chosen === h ? 'var(--ink)' : 'var(--line-2)' }} />
                </span>
                <span className="num bars-val">{pct(mat[h].recall_true)}</span>
              </li>
            ))}
          </ul>
          <p className="small">
            Fraud caught in the validation weeks. Most fraud from the last few days has not been reported yet, so training on it teaches the
            model that fresh fraud is genuine. Holding the newest week back fixes that, and validation chose{' '}
            <b>{mat.chosen} week{mat.chosen > 1 ? 's' : ''}</b>. The held-back week is not wasted: it is what calibrates the confidence
            bands below.
          </p>
        </div>
      </section>

      <section className="panel">
        <div className="spread">
          <h2>Drift alarm</h2>
          <span className="small muted">Shaded days: alarm on</span>
        </div>
        <DriftChart days={days} firstNew={d.first_new_tactic} />
        <div className="legend-inline small">
          <span><i style={{ background: 'var(--stamp)' }} />Fraud reports in the last 7 days for payments the model let through</span>
          <span><i className="dash" />Normal level</span>
        </div>
        <p className="small">
          The alarm watches fraud reports for payments the model allowed. It went off{' '}
          <b>{lagDays != null ? `${lagDays} day${lagDays === 1 ? '' : 's'}` : '—'}</b> after the first new-tactic fraud and raised{' '}
          <b>{d.validation_alarm_days}</b> false alarm{d.validation_alarm_days === 1 ? '' : 's'} in the {d.validation_days} calm validation days.
          {moved.length > 0 && <> On its first day it named {list(moved)} as what had changed most.</>}
          {' '}It reacts days late because it relies on the same late reports the model learns from.
        </p>
      </section>

      <section className="split-2">
        <div className="panel">
          <h2>Confidence bands</h2>
          <table className="table compact">
            <thead>
              <tr>
                <th>Landed in the right band</th>
                <th className="num">Promise</th>
                <th className="num">Validation</th>
                <th className="num">Test</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Known fraud tactics</td>
                <td className="num">90%</td>
                <td className="num">{pct(c.validation.fraud_in_fraud_band)}</td>
                <td className="num">{pct(c.test.fraud_in_fraud_band_known)}</td>
              </tr>
              <tr>
                <td>New fraud tactics</td>
                <td className="num">90%</td>
                <td className="num muted">none yet</td>
                <td className="num stamp-text">{pct(c.test.fraud_in_fraud_band_new)}</td>
              </tr>
              <tr>
                <td>Genuine payments</td>
                <td className="num">90%</td>
                <td className="num">{pct(c.validation.genuine_in_genuine_band)}</td>
                <td className="num">{pct(c.test.genuine_in_genuine_band)}</td>
              </tr>
            </tbody>
          </table>
          <p className="small">
            Every payment is marked fraud-like, normal or unsure using conformal prediction. The promise held where payments looked like the
            past and broke for the new tactics, which is exactly what conformal guarantees warn about. The drift alarm is what tells you
            to stop trusting the bands. {pct(c.test.unsure_share)} of payments were marked unsure.
          </p>
        </div>

        <div className="panel">
          <h2>Is it luck?</h2>
          {seeds ? (
            <>
              <table className="table compact">
                <thead>
                  <tr>
                    <th>Across {seeds.seeds.length} different datasets</th>
                    <th className="num">Average</th>
                    <th className="num">Range</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['Fraud caught', 'recall', pct],
                    ['Held that were fraud', 'precision', pct],
                    ['New tactics, frozen model', 'recall_new_static', pct],
                    ['New tactics, retrained weekly', 'recall_new_continual', pct],
                    ['Rings caught', 'rings_caught_share', pct],
                    ['Net saved (₹ lakh)', 'net_saving_lakh', (v) => v.toFixed(1)],
                    ['False ring groups', 'false_ring_groups', (v) => v.toFixed(1).replace('.0', '')],
                    ['Drift false-alarm days (of 14)', 'drift_alarm_days_validation', (v) => v.toFixed(1).replace('.0', '')],
                  ].map(([label, k, f]) => (
                    <tr key={k}>
                      <td>{label}</td>
                      <td className="num">{f(seeds[k].mean)}</td>
                      <td className="num muted">
                        {f(seeds[k].min)} – {f(seeds[k].max)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="small">The whole pipeline, from generating data to testing, was rerun on {seeds.seeds.length} differently generated datasets. The live demo and the charts above use the first, which came out best, so read the averages here as the honest numbers. On one dataset the drift alarm was noisy.</p>
            </>
          ) : (
            <p className="muted small">Seed comparison not available.</p>
          )}
        </div>
      </section>
    </div>
  );
}

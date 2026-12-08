import { useApi } from '../lib/useApi.js';
import { LOOKALIKE, pct, SCENARIO } from '../lib/api.js';

const NICE = {
  amount_vs_usual: 'Amount vs usual',
  amount_z: 'Amount outside normal range',
  tx_last_1h: 'Payments in last hour',
  amount_last_1h: 'Spent in last hour',
  tx_last_24h: 'Payments in 24 hours',
  secs_since_last: 'Time since last payment',
  hour: 'Hour of day',
  is_night: 'Night-time',
  new_device: 'New device',
  new_ip: 'New network',
  new_city: 'New city',
  new_merchant: 'New merchant for account',
  device_accounts_7d: 'Accounts on device (7 days)',
  ip_accounts_7d: 'Accounts on network (7 days)',
  merchant_accounts_7d: 'Customers of merchant (7 days)',
  merchant_age_days: 'Merchant age',
  account_age_days: 'Account age',
  account_tx_count: 'Account history length',
  amount_log: 'Amount',
  is_transfer: 'Is a transfer',
  channel_netbanking: 'Net banking',
  channel_card: 'Card',
};

function Bars({ rows, max = 1, fmt = (v) => pct(v), accent }) {
  return (
    <ul className="bars">
      {rows.map((r) => (
        <li key={r.label} className={r.highlight ? 'hl' : ''}>
          <span className="bars-label">{r.label}</span>
          <span className="bars-track">
            <i style={{ width: `${(r.value / max) * 100}%`, background: r.highlight ? 'var(--stamp)' : accent || 'var(--ink)' }} />
          </span>
          <span className="num bars-val">{fmt(r.value)}</span>
        </li>
      ))}
    </ul>
  );
}

export default function Model() {
  const { data: r, error } = useApi('/api/report');
  if (error) return <div className="page error">Could not load the report: {error.message}</div>;
  if (!r) return <div className="page muted">Loading…</div>;
  const rs = r.random_split;
  const ts = r.time_split;
  const scen = Object.entries(r.per_scenario).sort((a, b) => b[1].recall - a[1].recall);
  const imp = Object.entries(r.feature_importance).slice(0, 8);

  return (
    <div className="page prose-page">
      <header className="page-head">
        <h1>How good is the model, honestly?</h1>
        <p>
          The first version of FinGuard reported a near-perfect score. Most of it came from testing the wrong way. Here is the same
          model, measured two ways.
        </p>
      </header>

      <section className="compare">
        <div className="panel compare-card">
          <span className="muted small">Shuffled test (the usual way)</span>
          <b className="big num">{rs.roc_auc.toFixed(4)}</b>
          <span className="small">ROC-AUC · catches {pct(rs.recall)} of fraud</span>
          <p className="small muted">Test payments are mixed in between training payments, so the model has already seen each fraud campaign.</p>
        </div>
        <div className="panel compare-card compare-honest">
          <span className="muted small">Future weeks (how it is really used)</span>
          <b className="big num">{ts.roc_auc.toFixed(4)}</b>
          <span className="small">
            ROC-AUC · catches {pct(ts.recall)} of fraud · {pct(ts.precision)} of holds are fraud
          </span>
          <p className="small muted">Learns only from fraud reports that had arrived, retrains weekly, and is tested on weeks 9–12, which include two tactics it has never seen.</p>
        </div>
      </section>

      <section className="split-2">
        <div className="panel">
          <h2>Fraud caught, by tactic (weeks 9–12)</h2>
          <Bars rows={scen.map(([k, v]) => ({ label: SCENARIO[k], value: v.recall, highlight: v.new_tactic }))} />
          <p className="small">
            Known tactics: <b>{pct(ts.recall_known_tactics)}</b> caught. New tactics: <b className="stamp-text">{pct(ts.recall_new_tactics)}</b>,
            up from {pct(r.static_split.recall_new_tactics)} for a model frozen in week 9. Slow rings are the hardest; ring detection
            catches them as groups instead.
          </p>
        </div>
        <div className="panel">
          <h2>What the model pays attention to</h2>
          <Bars rows={imp.map(([k, v]) => ({ label: NICE[k] || k, value: v }))} max={imp[0][1]} fmt={(v) => v.toFixed(2)} accent="var(--green)" />
          <p className="tiny muted">Random-forest feature importance.</p>
        </div>
      </section>

      <section className="panel">
        <h2>Genuine customers it held by mistake</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Genuine behaviour that looks like fraud</th>
              <th className="num">Payments</th>
              <th className="num">Held</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(r.lookalikes_held).map(([k, v]) => (
              <tr key={k}>
                <td style={{ textTransform: 'capitalize' }}>{LOOKALIKE[k]}</td>
                <td className="num">{v.transactions}</td>
                <td className="num">{pct(v.held, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="small">
          About {ts.false_alerts_per_day.toFixed(1)} genuine payments a day are held. Large payday transfers are the most common false alarm.
        </p>
      </section>

      <section className="panel">
        <h2>Leaks fixed in this version</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Leak in the first version</th>
              <th>Why it inflated the score</th>
              <th>Fix</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Ring accounts named “AR…”, devices “DR…”, IPs “10.x”, merchants “MSUS…”</td>
              <td>The ID itself revealed the answer</td>
              <td>One ID format for everyone</td>
            </tr>
            <tr>
              <td>Feature: the account's past fraud labels</td>
              <td>In reality fraud is confirmed days or weeks later</td>
              <td>Removed</td>
            </tr>
            <tr>
              <td>Graph counts over the whole dataset</td>
              <td>Each payment could “see” future payments</td>
              <td>Counts only from the past 7 days, computed one payment at a time</td>
            </tr>
            <tr>
              <td>Training on labels known instantly</td>
              <td>A bank hears about fraud days later, and some never</td>
              <td>Only reports that had arrived are used; median delay {r.dataset.median_report_days} days, {pct(1 - r.dataset.reported_share)} never reported</td>
            </tr>
            <tr>
              <td>Only a shuffled test</td>
              <td>Fraud campaigns appear in both training and test</td>
              <td>Train on earlier weeks, test once on later weeks</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="panel">
        <h2>The data</h2>
        <p>
          {r.dataset.transactions.toLocaleString('en-IN')} synthetic UPI, card and net-banking payments by {r.dataset.accounts.toLocaleString('en-IN')} accounts
          over 12 weeks, {pct(r.dataset.fraud_rate, 1)} fraud. Genuine customers also do suspicious-looking things: families share a phone,
          students share hostel Wi-Fi, people travel and move rent money on payday. {r.dataset.false_disputes} genuine payments were wrongly
          reported as fraud. Split: train {r.dataset.split.train}, choose settings on {r.dataset.split.validation}, test once on{' '}
          {r.dataset.split.test}.
        </p>
      </section>
    </div>
  );
}

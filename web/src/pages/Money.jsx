import { useMemo, useState } from 'react';
import { useApi } from '../lib/useApi.js';
import { lakh, pct } from '../lib/api.js';

const STEPS = Array.from({ length: 97 }, (_, i) => Math.round((0.02 + i * 0.01) * 100) / 100);

function outcome(s, t, review, friction) {
  let alerts = 0, tp = 0, fp = 0, stopped = 0, missed = 0, missedN = 0, fraudN = 0;
  for (let i = 0; i < s.risk.length; i++) {
    const a = s.risk[i] >= t;
    const f = s.fraud[i] === 1;
    if (f) fraudN++;
    if (a) {
      alerts++;
      if (f) { tp++; stopped += s.amount[i]; } else fp++;
    } else if (f) { missed += s.amount[i]; missedN++; }
  }
  const cost = alerts * review + fp * friction;
  return { t, alerts, tp, fp, stopped, missed, missedN, cost, net: stopped - cost, recall: tp / Math.max(1, fraudN), precision: tp / Math.max(1, alerts) };
}

function Curve({ points, best, pick, chosen, onPick }) {
  const W = 640, H = 280, L = 64, R = 16, T = 16, B = 40;
  const ys = points.map((p) => p.net);
  const lo = Math.min(0, ...ys), hi = Math.max(...ys);
  const X = (t) => L + ((t - 0.02) / 0.96) * (W - L - R);
  const Y = (v) => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - B);
  const path = points.map((p, i) => `${i ? 'L' : 'M'}${X(p.t).toFixed(1)},${Y(p.net).toFixed(1)}`).join('');
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => lo + f * (hi - lo));
  const at = (t) => points.find((p) => p.t === t) || points[0];
  const onMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const t = Math.round(Math.min(0.98, Math.max(0.02, 0.02 + (((e.clientX - rect.left) / rect.width) * W - L) / (W - L - R) * 0.96)) * 100) / 100;
    onPick(t);
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="curve" role="img" aria-label="Net saving by alert threshold" onClick={onMove}>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} className="grid" />
          <text x={L - 8} y={Y(v) + 4} textAnchor="end" className="axis">{lakh(v).replace(' lakh', 'L').replace(' crore', 'Cr')}</text>
        </g>
      ))}
      {[0.1, 0.3, 0.5, 0.7, 0.9].map((t) => (
        <text key={t} x={X(t)} y={H - 14} textAnchor="middle" className="axis">{t.toFixed(1)}</text>
      ))}
      <text x={(L + W - R) / 2} y={H - 1} textAnchor="middle" className="axis">alert threshold (risk score)</text>
      <path d={path} fill="none" stroke="var(--green)" strokeWidth="2.5" />
      <line x1={X(0.5)} x2={X(0.5)} y1={T} y2={H - B} className="ref" />
      <text x={X(0.5) + 4} y={T + 12} className="axis">usual 0.5</text>
      {chosen != null && (
        <>
          <line x1={X(chosen)} x2={X(chosen)} y1={T} y2={H - B} className="ref ref-ink" />
          <text x={X(chosen) - 4} y={T + 12} textAnchor="end" className="axis">validated {chosen}</text>
        </>
      )}
      <circle cx={X(best.t)} cy={Y(best.net)} r="5" fill="var(--green)" />
      <circle cx={X(pick)} cy={Y(at(pick).net)} r="6" fill="none" stroke="var(--stamp)" strokeWidth="2.5" />
    </svg>
  );
}

export default function Money() {
  const scores = useApi('/api/scores');
  const report = useApi('/api/report');
  const [review, setReview] = useState(150);
  const [friction, setFriction] = useState(100);
  const [pick, setPick] = useState(0.4);

  const points = useMemo(() => (scores.data ? STEPS.map((t) => outcome(scores.data, t, review, friction)) : []), [scores.data, review, friction]);
  if (scores.error) return <div className="page error">Could not load scores: {scores.error.message}</div>;
  if (!points.length) return <div className="page muted">Loading…</div>;
  const best = points.reduce((a, b) => (b.net > a.net ? b : a));
  const cur = points.find((p) => p.t === pick) || best;
  const half = points.find((p) => p.t === 0.5);
  const m = report.data?.money;
  const days = m?.test_days || 28;

  return (
    <div className="page">
      <header className="page-head">
        <h1>Where should the alert line be?</h1>
        <p>
          Every held payment costs an analyst's time and annoys the customer if it was genuine; every missed fraud costs its full amount.
          The best line is the one that saves the most money, not the one with the best accuracy.
        </p>
      </header>

      {m && (
        <div className="facts">
          <div>
            <b className="num">{lakh(m.at_chosen.net_saving)}</b>
            <span>net saved in 4 test weeks at the line chosen on validation data ({m.chosen_threshold})</span>
          </div>
          <div>
            <b className="num">{lakh(m.at_0_5.net_saving)}</b>
            <span>at the textbook line of 0.5: {lakh(m.at_chosen.net_saving - m.at_0_5.net_saving)} less</span>
          </div>
          <div>
            <b className="num">{lakh(m.no_model_loss)}</b>
            <span>the fraud loss with no model at all</span>
          </div>
        </div>
      )}

      <div className="money-grid">
        <section className="panel">
          <div className="spread">
            <h2>Net saving at each line (weeks 9–12)</h2>
            <span className="small muted">Click the chart to inspect a line</span>
          </div>
          <Curve points={points} best={best} pick={pick} chosen={m?.chosen_threshold} onPick={setPick} />
          <p className="small">
            Looking back at these test weeks with your costs, the best line would have been <b className="num">{best.t.toFixed(2)}</b>, saving <b className="num">{lakh(best.net)}</b>
            {half && <> ({lakh(best.net - half.net)} more than 0.5)</>}. In real use you only know this afterwards, which is why the line is chosen on earlier weeks.
          </p>
        </section>

        <aside className="panel">
          <h2>Your costs</h2>
          <label className="field">
            <span className="spread">
              Analyst review per alert <b className="num">₹{review}</b>
            </span>
            <input type="range" min="20" max="2000" step="10" value={review} onChange={(e) => setReview(Number(e.target.value))} />
          </label>
          <label className="field">
            <span className="spread">
              Cost of delaying a genuine customer <b className="num">₹{friction}</b>
            </span>
            <input type="range" min="0" max="2000" step="10" value={friction} onChange={(e) => setFriction(Number(e.target.value))} />
          </label>
          <label className="field">
            <span className="spread">
              Inspect line <b className="num">{pick.toFixed(2)}</b>
            </span>
            <input type="range" min="0.02" max="0.98" step="0.01" value={pick} onChange={(e) => setPick(Number(e.target.value))} />
          </label>
          <table className="table compact">
            <tbody>
              <tr><td>Held per day</td><td className="num">{(cur.alerts / days).toFixed(1)}</td></tr>
              <tr><td>Fraud caught</td><td className="num">{pct(cur.recall)}</td></tr>
              <tr><td>Held that were fraud</td><td className="num">{pct(cur.precision)}</td></tr>
              <tr><td>Genuine customers delayed</td><td className="num">{cur.fp}</td></tr>
              <tr><td>Fraud stopped</td><td className="num">{lakh(cur.stopped)}</td></tr>
              <tr><td>Fraud missed</td><td className="num">{lakh(cur.missed)}</td></tr>
              <tr><td>Review and friction cost</td><td className="num">{lakh(cur.cost)}</td></tr>
              <tr className="tr-total"><td>Net saving</td><td className="num">{lakh(cur.net)}</td></tr>
            </tbody>
          </table>
        </aside>
      </div>
    </div>
  );
}

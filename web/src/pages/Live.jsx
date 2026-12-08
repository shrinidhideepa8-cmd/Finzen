import { useState } from 'react';
import { useFeed } from '../lib/useFeed.js';
import { BAND, FEATURE, LOOKALIKE, lakh, pct, rupees, SCENARIO, shortDate } from '../lib/api.js';
import { WhatIf } from '../components/WhatIf.jsx';

const time = (t) => t.slice(11, 16);
const day = (t) => new Date(t.replace(' ', 'T')).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' });

function RiskBar({ risk, threshold }) {
  return (
    <span className="riskbar" title={`Risk ${pct(risk)}`}>
      <i style={{ width: `${Math.max(2, risk * 100)}%` }} className={risk >= threshold ? 'hot' : risk >= 0.15 ? 'warm' : ''} />
      <b style={{ left: `${threshold * 100}%` }} />
    </span>
  );
}

function Detail({ ev, threshold, onRing }) {
  if (!ev) {
    return (
      <div className="panel detail empty">
        <h2>Pick a payment</h2>
        <p className="muted">Select any row to see its risk, the reasons behind it, and what the investigation later found.</p>
      </div>
    );
  }
  const verdictRight = ev.alert === ev.fraud;
  return (
    <div className="panel detail">
      <div className="spread">
        <span className="muted small">{ev.id}</span>
        {ev.alert ? <span className="stamp">Held</span> : <span className="pill pill-ok">Allowed</span>}
      </div>
      <div className="detail-amount num">{rupees(ev.amount, 2)}</div>
      <p className="muted">
        {ev.type} · {ev.category.replace('_', ' ')} · {ev.channel.toUpperCase()} · {ev.city}
        <br />
        {day(ev.time)}, {time(ev.time)} · account {ev.account}
      </p>
      <div>
        <div className="spread small">
          <span>Risk score</span>
          <b className="num">{pct(ev.risk)}</b>
        </div>
        <RiskBar risk={ev.risk} threshold={threshold} />
        <p className="tiny muted">Payments at or above {pct(threshold)} are held for review. The line marks that point.</p>
      </div>
      {ev.band && (
        <div className="band-row">
          <span className={`pill ${BAND[ev.band].cls}`}>{BAND[ev.band].short}</span>
          <span className="small muted">
            {ev.band === 'unsure'
              ? ev.alert
                ? 'Held, but the model cannot promise this is fraud: payments with this score have turned out both ways.'
                : 'Allowed, but the score is not low enough to promise it is genuine. These are the first payments to recheck when the drift alarm is on.'
              : `${BAND[ev.band].label}. While payments resemble the past, at most 10% of ${ev.band === 'fraud' ? 'fraud' : 'genuine payments'} fall outside this band.`}
          </span>
        </div>
      )}
      {ev.reasons.length > 0 ? (
        <div>
          <h3>Why it looks unusual</h3>
          <ul className="reasons">
            {ev.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
      ) : (
        <p className="muted small">Nothing about this payment stands out from the customer's normal behaviour.</p>
      )}
      {ev.ring && (
        <button className="btn btn-ghost" onClick={() => onRing(ev.ring)}>
          This account belongs to suspected ring {ev.ring}. View ring
        </button>
      )}
      <div className={`truth ${verdictRight ? 'truth-ok' : 'truth-bad'}`}>
        <span className="tiny">Investigation outcome</span>
        <b>{ev.fraud ? `Fraud: ${SCENARIO[ev.scenario]}` : ev.lookalike && ev.lookalike !== 'none' ? `Genuine: ${LOOKALIKE[ev.lookalike]}` : 'Genuine payment'}</b>
        <span className="small">
          {ev.alert && ev.fraud && 'Held correctly: the money was stopped.'}
          {ev.alert && !ev.fraud && 'False alarm: a genuine customer was delayed.'}
          {!ev.alert && ev.fraud && 'Missed: this fraud went through.'}
          {!ev.alert && !ev.fraud && 'Allowed correctly.'}
        </span>
      </div>
    </div>
  );
}

function Status({ stats, onLearn }) {
  if (!stats?.model) return null;
  const d = stats.drift;
  return (
    <div className="status-strip">
      <span className="small">
        <b>Model in use:</b> learned from payments up to {shortDate(stats.model.trained_until)}, using {stats.model.labels_used.toLocaleString('en-IN')} fraud reports.
        It is retrained every week.
      </span>
      {d?.alarm && (
        <button className="drift-alarm" onClick={onLearn}>
          <b>Drift alarm.</b> {d.missed_7d} fraud reports in the last 7 days were for payments the model let through (normally about {Math.round(d.expected_7d)}).
          {d.moved?.length ? ` What changed most: ${d.moved.map((m) => FEATURE[m.feature] || m.feature).join(', ')}.` : ''}
        </button>
      )}
    </div>
  );
}

export default function Live({ onRing, onLearn }) {
  const { events, stats, status, setPaused } = useFeed();
  const [selected, setSelected] = useState(null);
  const [filter, setFilter] = useState('all');
  const threshold = stats?.threshold ?? 0.4;
  const shown = events.filter((e) => (filter === 'held' ? e.alert : filter === 'unsure' ? e.band === 'unsure' : filter === 'risky' ? e.risk >= 0.15 : true));

  return (
    <div className="live">
      <section className="kpis" aria-label="Since the feed started">
        <div className="kpi kpi-hero">
          <span>Net saved</span>
          <b className="num">{stats ? lakh(stats.net_saving) : '—'}</b>
          <small>fraud stopped minus review costs</small>
        </div>
        <div className="kpi">
          <span>Fraud stopped</span>
          <b className="num">{stats ? lakh(stats.stopped_amount) : '—'}</b>
          <small>{stats ? `${stats.true_alerts} payments held correctly` : ''}</small>
        </div>
        <div className="kpi">
          <span>Held for review</span>
          <b className="num">{stats ? stats.alerts.toLocaleString('en-IN') : '—'}</b>
          <small>{stats && stats.alerts ? `${pct(stats.true_alerts / stats.alerts)} were real fraud` : ''}</small>
        </div>
        <div className="kpi">
          <span>Fraud missed</span>
          <b className="num">{stats ? lakh(stats.missed_amount) : '—'}</b>
          <small>{stats ? `${stats.missed} payments` : ''}</small>
        </div>
        <div className="kpi kpi-progress">
          <span>Payments scored</span>
          <b className="num">{stats ? stats.processed.toLocaleString('en-IN') : '—'}</b>
          {stats && (
            <span className="progress" aria-label="Progress through the test weeks">
              <i style={{ width: `${(stats.position / stats.total) * 100}%` }} />
            </span>
          )}
          <small>of {stats ? stats.total.toLocaleString('en-IN') : '…'} in weeks 9–12</small>
        </div>
      </section>

      <Status stats={stats} onLearn={onLearn} />

      {status === 'waking' && (
        <div className="notice">Waking the server. The free hosting plan sleeps when nobody is watching; this takes about 30–50 seconds.</div>
      )}

      <div className="live-grid">
        <section className="panel feed" onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(false)}>
          <div className="feed-head">
            <h2>
              Live payments <span className={`dot dot-${status}`} aria-label={status} />
            </h2>
            <div className="seg" role="tablist" aria-label="Filter">
              {[
                ['all', 'All'],
                ['risky', 'Risky'],
                ['unsure', 'Unsure'],
                ['held', 'Held'],
              ].map(([k, l]) => (
                <button key={k} role="tab" aria-selected={filter === k} onClick={() => setFilter(k)}>
                  {l}
                </button>
              ))}
            </div>
          </div>
          <p className="tiny muted feed-note">Replaying weeks 9–12 through the model that was live each week, one payment at a time. Hover to pause.</p>
          <ol className="ledger">
            {shown.map((e) => (
              <li key={e.id}>
                <button className={`row ${e.alert ? 'row-held' : ''} ${selected?.id === e.id ? 'row-sel' : ''}`} onClick={() => setSelected(e)}>
                  <span className="r-time num">{time(e.time)}</span>
                  <span className="r-main">
                    <b>{e.category.replace('_', ' ')}</b>
                    <span className="muted tiny">
                      {e.channel.toUpperCase()} · {e.city}
                      {e.ring && ` · ring ${e.ring}`}
                    </span>
                  </span>
                  <span className="r-amt num">{rupees(e.amount)}</span>
                  <RiskBar risk={e.risk} threshold={threshold} />
                  <span className="r-flag">
                    {e.alert ? <span className="stamp stamp-sm">Held</span> : e.band === 'unsure' ? <span className="pill pill-unsure tiny-pill">Unsure</span> : null}
                  </span>
                </button>
              </li>
            ))}
            {!shown.length && <li className="muted small pad">{status === 'live' ? 'Waiting for matching payments…' : 'Connecting to the live feed…'}</li>}
          </ol>
        </section>

        <aside className="side">
          <Detail ev={selected} threshold={threshold} onRing={onRing} />
          <WhatIf />
        </aside>
      </div>
    </div>
  );
}

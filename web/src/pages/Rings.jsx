import { useEffect, useState } from 'react';
import { get, lakh, LOOKALIKE, pct, rupees, SCENARIO } from '../lib/api.js';

const median = (xs) => { const a = [...xs].sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : null; };
const when = (t) => new Date(t.replace(' ', 'T')).toLocaleString('en-IN', { day: 'numeric', month: 'short', hour: 'numeric' });
const span = (h) => (h == null ? '—' : h < 48 ? `${Math.round(h)} hours` : `${(h / 24).toFixed(1)} days`);
import { useApi } from '../lib/useApi.js';

const KIND = {
  device: { label: 'Same phone or computer', color: 'var(--stamp)' },
  ip: { label: 'Same network', color: 'var(--amber)' },
  merchant: { label: 'Same small merchant', color: 'var(--ink-3)' },
};

function RingGraph({ ring }) {
  const W = 520;
  const H = 380;
  const pad = 38;
  const pos = Object.fromEntries(ring.nodes.map((n) => [n.id, { x: pad + n.x * (W - 2 * pad), y: pad + n.y * (H - 2 * pad) }]));
  const kind = (e) => (e.device ? 'device' : e.ip ? 'ip' : 'merchant');
  return (
    <figure className="graph">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Network of ${ring.size} linked accounts`}>
        {ring.edges.map((e) => {
          const a = pos[e.a];
          const b = pos[e.b];
          const k = kind(e);
          return <line key={e.a + e.b} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={KIND[k].color} strokeWidth={k === 'merchant' ? 1 : 1.8} strokeOpacity={k === 'merchant' ? 0.5 : 0.8} />;
        })}
        {ring.nodes.map((n) => (
          <g key={n.id} transform={`translate(${pos[n.id].x},${pos[n.id].y})`}>
            <circle r="13" fill="var(--paper)" stroke="var(--ink)" strokeWidth="2" />
            <text y="31" textAnchor="middle" className="node-label">
              {n.id}
            </text>
          </g>
        ))}
      </svg>
      <figcaption className="legend">
        {Object.entries(KIND).map(([k, v]) => (
          <span key={k}>
            <i style={{ background: v.color }} />
            {v.label}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

export default function Rings({ selectedId, onSelect }) {
  const list = useApi('/api/rings');
  const report = useApi('/api/report');
  const [ring, setRing] = useState(null);
  const rings = list.data || [];
  const current = selectedId || rings[0]?.id;

  useEffect(() => {
    if (!current) return;
    setRing(null);
    get(`/api/rings/${current}`).then(setRing).catch(() => setRing(null));
  }, [current]);

  const r = report.data?.rings;

  return (
    <div className="page">
      <header className="page-head">
        <h1>Fraud rings</h1>
        <p>
          Some fraud is invisible one payment at a time. Every six hours, FinGuard links accounts from the past two weeks that share
          phones, networks or small merchants, finds tight groups, and scores them. Nothing here uses hindsight: each group is shown as
          it looked when it was first flagged.
        </p>
      </header>

      {r && (
        <div className="facts">
          <div>
            <b className="num">
              {r.caught} of {r.true_rings}
            </b>
            <span>
              real rings flagged while active, with {r.false_groups} false group{r.false_groups === 1 ? '' : 's'}
            </span>
          </div>
          <div>
            <b className="num">{span(median(r.by_type.burst_ring?.hours_to_catch || []))}</b>
            <span>
              typical wait for a burst ring after its first fraud payment; slow rings took {span(median(r.by_type.slow_ring?.hours_to_catch || []))}
            </span>
          </div>
          <div>
            <b className="num">{r.rescued_by_rings}</b>
            <span>later fraud payments ({lakh(r.rescued_amount)}) from flagged accounts that the payment model alone would have let through</span>
          </div>
        </div>
      )}

      <div className="rings-grid">
        <ul className="ring-list" aria-label="Flagged groups">
          {list.error && <li className="error">Could not load rings: {list.error.message}</li>}
          {rings.map((g) => (
            <li key={g.id}>
              <button className={`ring-item ${g.id === current ? 'on' : ''}`} onClick={() => onSelect(g.id)}>
                <span className="spread">
                  <b>Group {g.id}</b>
                  <span className="num">score {g.score.toFixed(2)}</span>
                </span>
                <span className="muted small">
                  Flagged {when(g.detected_at)} · {g.size} accounts · {lakh(g.amount)}
                </span>
                <span className={`pill ${g.true_ring ? 'pill-bad' : 'pill-neutral'}`}>
                  {g.true_ring ? `Confirmed: ${SCENARIO[g.true_type]}` : g.lookalike ? `False alarm: ${LOOKALIKE[g.lookalike]}` : 'False alarm'}
                </span>
              </button>
            </li>
          ))}
        </ul>

        <section className="panel ring-detail">
          {!ring ? (
            <p className="muted">Loading group…</p>
          ) : (
            <>
              <div className="spread">
                <h2>Group {ring.id}</h2>
                <span className="muted small">Flagged {when(ring.detected_at)}, using the two weeks before</span>
              </div>
              <RingGraph ring={ring} />
              <dl className="ring-stats">
                <div>
                  <dt>Accounts</dt>
                  <dd className="num">{ring.size}</dd>
                </div>
                <div>
                  <dt>Links per possible pair</dt>
                  <dd className="num">{pct(ring.density)}</dd>
                </div>
                <div>
                  <dt>Shared-phone links</dt>
                  <dd className="num">{ring.shared_device_links}</dd>
                </div>
                <div>
                  <dt>Shared-network links</dt>
                  <dd className="num">{ring.shared_ip_links}</dd>
                </div>
                <div>
                  <dt>Money into a merchant only they pay</dt>
                  <dd className="num">{pct(ring.funnel)}</dd>
                </div>
                <div>
                  <dt>Accounts under 3 weeks old</dt>
                  <dd className="num">{pct(ring.young_share)}</dd>
                </div>
                <div>
                  <dt>Payments that were fraud</dt>
                  <dd className="num">{pct(ring.fraud_share)}</dd>
                </div>
                <div>
                  <dt>Group score</dt>
                  <dd className="num">{ring.score.toFixed(2)}</dd>
                </div>
              </dl>
              <h3>Payments by these accounts in the test weeks</h3>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Account</th>
                      <th>Device</th>
                      <th>Network</th>
                      <th className="num">Amount</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ring.sample.map((t) => (
                      <tr key={t.transaction_id} className={t.is_fraud ? 'tr-fraud' : ''}>
                        <td className="nowrap">{t.timestamp.slice(5, 16)}</td>
                        <td>{t.account_id}</td>
                        <td>{t.device_id}</td>
                        <td>{t.ip_address}</td>
                        <td className="num">{rupees(t.amount)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="tiny muted">Shaded rows were confirmed as fraud.</p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}

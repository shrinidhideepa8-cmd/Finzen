import { useEffect, useState } from 'react';
import { get, lakh, pct, rupees, SCENARIO } from '../lib/api.js';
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
          Some fraud is invisible one payment at a time. These groups of accounts were found by linking accounts that share phones,
          networks or small merchants, then scoring how tightly knit and how new they are.
        </p>
      </header>

      {r && (
        <div className="facts">
          <div>
            <b className="num">
              {r.caught} of {r.true_rings}
            </b>
            <span>real rings in the test weeks were flagged, with {r.false_groups} false alarms</span>
          </div>
          <div>
            <b className="num">{r.rescued_by_rings}</b>
            <span>fraud payments ({lakh(r.rescued_amount)}) the transaction model missed but ring detection caught</span>
          </div>
          <div>
            <b className="num">
              {r.by_type.burst_ring?.caught}/{r.by_type.burst_ring?.rings} · {r.by_type.slow_ring?.caught}/{r.by_type.slow_ring?.rings}
            </b>
            <span>burst rings vs the new slow rings caught; slow rings are the honest weak spot</span>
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
                  {g.size} accounts · {g.transactions} payments · {lakh(g.amount)}
                </span>
                <span className={`pill ${g.true_ring ? 'pill-bad' : 'pill-neutral'}`}>
                  {g.true_ring ? `Confirmed: ${SCENARIO[g.true_type]}` : 'Not a known ring'}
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
                <span className="muted small">
                  {ring.first_seen.slice(0, 10)} to {ring.last_seen.slice(0, 10)}
                </span>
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
                  <dt>Accounts under 3 weeks old</dt>
                  <dd className="num">{pct(ring.young_share)}</dd>
                </div>
                <div>
                  <dt>Payments that were fraud</dt>
                  <dd className="num">{pct(ring.fraud_share)}</dd>
                </div>
              </dl>
              <h3>First payments in this group</h3>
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

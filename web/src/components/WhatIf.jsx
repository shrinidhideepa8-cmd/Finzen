import { useState } from 'react';
import { pct, post } from '../lib/api.js';

const START = { amount: 25000, usual_amount: 1500, hour: 2, new_device: true, new_network: true, new_city: false, payments_last_hour: 0, transfer: true, channel: 'netbanking' };

// Build a payment by hand and see how the model reacts.
export function WhatIf() {
  const [open, setOpen] = useState(false);
  const [f, setF] = useState(START);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState('');
  const set = (k, v) => setF((o) => ({ ...o, [k]: v }));

  const run = async (e) => {
    e.preventDefault();
    setErr('');
    try {
      setRes(await post('/api/whatif', { ...f, amount: Number(f.amount), usual_amount: Number(f.usual_amount) }));
    } catch (x) {
      setErr(x.message);
    }
  };

  if (!open) {
    return (
      <div className="panel">
        <h2>Try a payment yourself</h2>
        <p className="muted small">Change the amount, time and device and see how the risk score reacts.</p>
        <button className="btn btn-primary" onClick={() => setOpen(true)}>
          Open the payment builder
        </button>
      </div>
    );
  }

  return (
    <form className="panel whatif" onSubmit={run}>
      <h2>Try a payment yourself</h2>
      <div className="grid-2">
        <label className="field">
          <span>Amount (₹)</span>
          <input className="input num" type="number" min="1" value={f.amount} onChange={(e) => set('amount', e.target.value)} />
        </label>
        <label className="field">
          <span>Customer's usual (₹)</span>
          <input className="input num" type="number" min="1" value={f.usual_amount} onChange={(e) => set('usual_amount', e.target.value)} />
        </label>
        <label className="field">
          <span>Hour of day</span>
          <input className="input num" type="number" min="0" max="23" value={f.hour} onChange={(e) => set('hour', Number(e.target.value))} />
        </label>
        <label className="field">
          <span>Payments in last hour</span>
          <input className="input num" type="number" min="0" max="50" value={f.payments_last_hour} onChange={(e) => set('payments_last_hour', Number(e.target.value))} />
        </label>
        <label className="field">
          <span>Channel</span>
          <select className="input" value={f.channel} onChange={(e) => set('channel', e.target.value)}>
            <option value="upi">UPI</option>
            <option value="card">Card</option>
            <option value="netbanking">Net banking</option>
            <option value="atm">ATM</option>
          </select>
        </label>
      </div>
      <div className="checks">
        {[
          ['new_device', 'New phone or computer'],
          ['new_network', 'New network'],
          ['new_city', 'New city'],
          ['transfer', 'Money transfer'],
        ].map(([k, l]) => (
          <label key={k} className="check">
            <input type="checkbox" checked={f[k]} onChange={(e) => set(k, e.target.checked)} />
            {l}
          </label>
        ))}
      </div>
      <button className="btn btn-primary">Score this payment</button>
      {err && <p className="error small">{err}</p>}
      {res && (
        <div className={`whatif-res ${res.alert ? 'res-held' : 'res-ok'}`}>
          <div className="spread">
            <b>{res.alert ? 'Would be held for review' : 'Would be allowed'}</b>
            <span className="num">Risk {pct(res.risk)}</span>
          </div>
          {res.reasons.length > 0 && (
            <ul className="reasons">
              {res.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </form>
  );
}

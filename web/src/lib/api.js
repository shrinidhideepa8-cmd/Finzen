// Render's blueprint passes a bare service name ("finguard-api-ab12"),
// so add the scheme and public domain when they are missing.
function toUrl(value) {
  let v = value.replace(/\/$/, '');
  if (/^https?:\/\//.test(v)) return v;
  if (!v.includes('.')) v += '.onrender.com';
  return `https://${v}`;
}

export const API_URL = toUrl(import.meta.env.VITE_API_URL || 'http://localhost:8000');

export async function get(path) {
  const res = await fetch(API_URL + path);
  if (!res.ok) throw new Error(`Request failed (${res.status})`);
  return res.json();
}

export async function post(path, body) {
  const res = await fetch(API_URL + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail?.[0]?.msg || `Request failed (${res.status})`);
  return data;
}

export const rupees = (n, digits = 0) =>
  '₹' + Number(n).toLocaleString('en-IN', { maximumFractionDigits: digits, minimumFractionDigits: digits });

// ₹34,45,204 → "₹34.5 lakh"; keeps big totals readable
export function lakh(n) {
  if (Math.abs(n) >= 1e7) return `₹${(n / 1e7).toFixed(2)} crore`;
  if (Math.abs(n) >= 1e5) return `₹${(n / 1e5).toFixed(1)} lakh`;
  return rupees(n);
}

export const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;

export const SCENARIO = {
  none: 'Genuine',
  account_takeover: 'Account takeover',
  card_testing: 'Card testing',
  burst_ring: 'Mule ring (burst)',
  slow_ring: 'Slow ring (new tactic)',
  sim_swap: 'SIM swap (new tactic)',
};

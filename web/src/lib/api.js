// Render's blueprint passes a bare service name ("finguard-api-ab12"),
// so add the scheme and public domain when they are missing.
export function toUrl(value) {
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
  if (!res.ok) throw new Error((typeof data.detail === 'string' ? data.detail : data.detail?.[0]?.msg) || `Request failed (${res.status})`);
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

export const LOOKALIKE = {
  traveller: 'a customer travelling',
  payday: 'a payday rent or family transfer',
  new_phone: 'a customer on a new phone',
  night_gamer: 'late-night game top-ups',
  hostel: 'students sharing hostel Wi-Fi',
};

export const BAND = {
  fraud: { label: 'Looks like known fraud', short: 'Fraud-like', cls: 'pill-bad' },
  genuine: { label: 'Looks like a normal payment', short: 'Normal', cls: 'pill-ok' },
  unsure: { label: 'Not sure either way', short: 'Unsure', cls: 'pill-unsure' },
};

export const FEATURE = {
  amount_vs_usual: 'amount vs usual',
  amount_z: 'amount outside normal range',
  tx_last_1h: 'payments in the last hour',
  amount_last_1h: 'spent in the last hour',
  tx_last_24h: 'payments in 24 hours',
  secs_since_last: 'time since last payment',
  hour: 'hour of day',
  is_night: 'night-time',
  new_device: 'new device',
  new_ip: 'new network',
  new_city: 'new city',
  new_merchant: 'new merchant for the account',
  device_accounts_7d: 'accounts on the device',
  ip_accounts_7d: 'accounts on the network',
  merchant_accounts_7d: 'customers of the merchant',
  merchant_age_days: 'how new the merchant is',
  account_age_days: 'how new the account is',
  account_tx_count: 'account history length',
  amount_log: 'amount',
  is_transfer: 'transfers',
  channel_netbanking: 'net banking',
  channel_card: 'card payments',
};

export const shortDate = (t) => new Date(String(t).slice(0, 10) + 'T00:00').toLocaleDateString('en-IN', { day: 'numeric', month: 'short' });

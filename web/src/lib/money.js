// Net saving at an alert line, computed in the browser from /api/scores.
export function outcome(s, t, review, friction) {
  let alerts = 0, tp = 0, fp = 0, stopped = 0, missed = 0, fraudN = 0;
  for (let i = 0; i < s.risk.length; i++) {
    const held = s.risk[i] >= t;
    const fraud = s.fraud[i] === 1;
    if (fraud) fraudN++;
    if (held) {
      alerts++;
      if (fraud) { tp++; stopped += s.amount[i]; } else fp++;
    } else if (fraud) missed += s.amount[i];
  }
  const cost = alerts * review + fp * friction;
  return { t, alerts, tp, fp, stopped, missed, cost, net: stopped - cost, recall: tp / Math.max(1, fraudN), precision: tp / Math.max(1, alerts) };
}

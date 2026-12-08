import { describe, expect, it } from 'vitest';
import { lakh, toUrl } from '../api.js';
import { outcome } from '../money.js';

describe('toUrl', () => {
  it('turns a bare Render service name into a URL', () => {
    expect(toUrl('finguard-api-ab12')).toBe('https://finguard-api-ab12.onrender.com');
    expect(toUrl('finguard-api.onrender.com')).toBe('https://finguard-api.onrender.com');
    expect(toUrl('http://localhost:8000/')).toBe('http://localhost:8000');
  });
});

describe('lakh', () => {
  it('formats Indian amounts', () => {
    expect(lakh(3445204)).toBe('₹34.5 lakh');
    expect(lakh(25000000)).toBe('₹2.50 crore');
    expect(lakh(950)).toBe('₹950');
  });
});

describe('outcome', () => {
  const s = { risk: [0.9, 0.6, 0.2, 0.1], fraud: [1, 0, 1, 0], amount: [10000, 500, 4000, 300] };
  it('counts money stopped, missed and costs at a line', () => {
    const o = outcome(s, 0.5, 150, 100);
    expect(o.alerts).toBe(2);
    expect(o.stopped).toBe(10000);
    expect(o.missed).toBe(4000);
    expect(o.cost).toBe(2 * 150 + 100);
    expect(o.net).toBe(10000 - 400);
    expect(o.recall).toBe(0.5);
    expect(o.precision).toBe(0.5);
  });
  it('holding nothing saves nothing', () => {
    expect(outcome(s, 1.01, 150, 100).net).toBe(0);
  });
});

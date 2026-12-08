import { useEffect, useState } from 'react';
import Live from './pages/Live.jsx';
import Rings from './pages/Rings.jsx';
import Model from './pages/Model.jsx';
import Money from './pages/Money.jsx';
import Learning from './pages/Learning.jsx';

const TABS = [
  { key: 'live', label: 'Live monitor' },
  { key: 'rings', label: 'Fraud rings' },
  { key: 'model', label: 'Honest testing' },
  { key: 'learning', label: 'Keeping up' },
  { key: 'money', label: 'Alert line' },
];

// tiny hash router: #/live, #/rings/G004, #/model, #/money
const parse = () => {
  const [, tab = 'live', id = null] = window.location.hash.replace(/^#/, '').split('/');
  return { tab: TABS.some((t) => t.key === tab) ? tab : 'live', id };
};

export default function App() {
  const [route, setRoute] = useState(parse);
  useEffect(() => {
    const on = () => setRoute(parse());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  const go = (tab, id) => {
    window.location.hash = `/${tab}${id ? `/${id}` : ''}`;
    window.scrollTo(0, 0);
  };

  return (
    <div className="shell">
      <header className="top">
        <a href="#/live" className="brand">
          <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">
            <rect width="32" height="32" rx="8" fill="#0E3B2E" />
            <path d="M16 5l9 3.5v6.2c0 5.6-3.8 10.4-9 12.3-5.2-1.9-9-6.7-9-12.3V8.5z" fill="none" stroke="#F6F8F5" strokeWidth="2.2" />
            <path d="M12 16.5l3 3 5.5-6" fill="none" stroke="#5FD39A" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          FinGuard
        </a>
        <nav aria-label="Main">
          {TABS.map((t) => (
            <a key={t.key} href={`#/${t.key}`} aria-current={route.tab === t.key ? 'page' : undefined}>
              {t.label}
            </a>
          ))}
        </nav>
        <a className="gh" href="https://github.com/shrinidhideepa8-cmd/fin-guard-ai">Source</a>
      </header>
      <main className="main">
        {route.tab === 'live' && <Live onRing={(id) => go('rings', id)} onLearn={() => go('learning')} />}
        {route.tab === 'learning' && <Learning />}
        {route.tab === 'rings' && <Rings selectedId={route.id} onSelect={(id) => go('rings', id)} />}
        {route.tab === 'model' && <Model />}
        {route.tab === 'money' && <Money />}
      </main>
      <footer className="foot">
        Synthetic data only: no real people, cards or bank accounts. A portfolio project by Shrinidhi S K.
      </footer>
    </div>
  );
}

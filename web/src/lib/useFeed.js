import { useEffect, useRef, useState } from 'react';
import { API_URL } from './api.js';

const KEEP = 60;

// Subscribes to the server's live feed (Server-Sent Events).
export function useFeed() {
  const [events, setEvents] = useState([]);
  const [stats, setStats] = useState(null);
  const [status, setStatus] = useState('connecting'); // connecting | live | waking | offline
  const paused = useRef(false);
  const buffer = useRef([]);

  useEffect(() => {
    let es;
    let wakeTimer = setTimeout(() => setStatus((s) => (s === 'connecting' ? 'waking' : s)), 3000);
    const connect = () => {
      es = new EventSource(`${API_URL}/api/feed`);
      es.onmessage = (m) => {
        const msg = JSON.parse(m.data);
        clearTimeout(wakeTimer);
        setStatus('live');
        if (msg.stats) setStats(msg.stats);
        if (msg.recent) {
          setEvents(msg.recent.slice().reverse());
          return;
        }
        if (paused.current) {
          buffer.current.unshift(msg.event);
          return;
        }
        setEvents((prev) => [msg.event, ...prev].slice(0, KEEP));
      };
      es.onerror = () => setStatus((s) => (s === 'live' ? 'connecting' : s));
    };
    connect();
    return () => {
      clearTimeout(wakeTimer);
      es?.close();
    };
  }, []);

  const setPaused = (p) => {
    paused.current = p;
    if (!p && buffer.current.length) {
      setEvents((prev) => [...buffer.current, ...prev].slice(0, KEEP));
      buffer.current = [];
    }
  };

  return { events, stats, status, setPaused };
}

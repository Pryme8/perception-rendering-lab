// How much picture the card gets to draw, on "Automatic". It is slow to give anything up and quick to win it back: a stutter, or a few, change nothing.
// Frames are looked at in stretches of a second and a half, by their middle one, so single long frames do not count at all.
//   down: 8 of the last 10 stretches slow (about 12 seconds of it); 5 in a row when it hardly moves (under 22 pictures a second), 3 right after trying a better level
//   up:   6 good stretches in a row with room on the card; without that room it is tried all the same after a while: 45 seconds, then twice as long each time it fails, 6 minutes at most
export function createQuality({ at = 0, last, cost, change }) {
  const q = { at, rest: 10, good: 0, trying: 0, wait: 45, since: 0, past: [], list: [] }, mid = a => a.slice().sort((x, y) => x - y)[a.length >> 1];
  const go = (i, rest) => { q.at = i; q.past.length = q.list.length = q.good = q.since = 0; q.rest = rest; change(i); };
  /** nothing counts for this many seconds: the way in, a film, another level */
  q.pause = s => { q.rest = Math.max(q.rest, s); q.list.length = 0; };
  /** ms: since the last picture; load: how long the card worked on one; even: held at about 60 */
  q.frame = (ms, load, even) => {
    if (q.rest > 0) { q.rest -= Math.min(ms, 100) / 1000; return; } q.list.push([ms, load]); let sum = 0; for (const f of q.list) sum += f[0]; if (sum < 1500 || q.list.length < 9) return;
    const m = mid(q.list.map(f => f[0])), l = mid(q.list.map(f => f[1])); q.list.length = 0; q.since += sum / 1000; if (q.trying > 0 && (q.trying -= sum / 1000) <= 0) q.wait = 45;                                      // it held
    q.past.push(m > 45 ? 2 : m > 21 ? 1 : 0); if (q.past.length > 10) q.past.shift(); const row = (n, v) => q.past.length >= n && q.past.slice(-n).every(p => p >= v);
    if (q.at < last && (q.past.filter(Boolean).length >= 8 || row(5, 2) || q.trying > 0 && row(3, 1))) { if (q.trying > 0) q.wait = Math.min(q.wait * 2, 360); q.trying = 0; return go(q.at + 1, 2); }
    q.good = m < (even ? 19 : 17.5) ? q.good + 1 : 0; if (q.at > 0 && q.good >= 6 && (q.wait === 45 && l * cost(q.at - 1) / cost(q.at) < 13 || q.since > q.wait)) { q.trying = 30; go(q.at - 1, 2); }
  }; return q;
}

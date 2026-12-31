// Goes into the head of the released page (build-release.mjs puts it there). A browser may keep an old copy of the page for a while: ask once for the newest,
// and if that was built later than this one, load it. Once for each build, and never after the menu has let one in.
(() => { const of = d => (d.querySelector('meta[name=build]')?.content ?? '').split(' '), [mine, at] = of(document), stop = new AbortController(); setTimeout(() => stop.abort(), 8000);
  fetch(location.href, { cache: 'reload', signal: stop.signal }).then(r => r.ok ? r.text() : '').then(t => { const [next, then] = of(new DOMParser().parseFromString(t, 'text/html')); if (!next || next === mine || !(+then > +at)) return;
    const go = document.getElementById('go'); if (go && !go.disabled || sessionStorage.getItem('newest') === next) return; sessionStorage.setItem('newest', next); location.reload(); }).catch(() => { /* no network, or nowhere to note that it was tried: play this one */ }); })();

// Life in the painted menu: the fire on the slab one points at, the slider rails, and turning the settings page. The menu works without it too.
const $ = i => document.getElementById(i), menu = $('menu');
/** a flame drawn in three flat tones, like the painting; it runs only while a slab is lit */
const fire = (() => {
  const c = Object.assign(document.createElement('canvas'), { className: 'fire' }), g = c.getContext('webgl', { premultipliedAlpha: true, antialias: false }); if (!g) return null;
  const sh = (t, s) => { const q = g.createShader(t); g.shaderSource(q, s); g.compileShader(q); if (!g.getShaderParameter(q, g.COMPILE_STATUS)) console.warn(g.getShaderInfoLog(q)); return q; }, p = g.createProgram();
  g.attachShader(p, sh(g.VERTEX_SHADER, 'attribute vec2 a;varying vec2 v;void main(){v=a*.5+.5;gl_Position=vec4(a,0,1);}'));
  g.attachShader(p, sh(g.FRAGMENT_SHADER, `precision highp float;varying vec2 v;uniform vec2 size;uniform vec4 slab;uniform float t,on,flare;
float h(vec2 p){p=fract(p*vec2(.1031,.1130));p+=dot(p,p.yx+33.33);return fract((p.x+p.y)*p.x);}float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
float tongues(vec2 q,float k,float s){q.x+=(n(vec2(q.x*1.6+s,q.y*1.3-t*1.5))-.5)*.5*q.y;float a=n(vec2(q.x*3.2*k+s,q.y*.7-t*1.7)),b=n(vec2(q.x*7.5*k-s,q.y*1.6-t*2.9));return a*.66+b*.34;}
void main(){vec2 px=v*size,q=(px-slab.xy)/slab.w;float w=slab.z/slab.w,x=q.x/w;          /* q: slab heights, from its lower left corner */
 float ends=smoothstep(.42,1.,abs(x*2.-1.)),f=tongues(q,1.,3.),tip=smoothstep(.0,.085,x)*smoothstep(1.,.915,x),tall=(.10+1.05*ends+flare*.6)*on*tip;          /* flames stand on the lower edge: tall at both ends, low under the words */
 float a=1.-(q.y-.03)/max(tall*max(f*2.1-.38,.03),.004);
 float f2=tongues(q,1.15,41.),b=q.y>.95?1.-(q.y-.95)/max((.06+.55*ends+flare*.5)*on*tip*max(f2*2.2-.55,.0),.004):0.;       /* and lick over the upper edge */
 float side=smoothstep(.0,.012,x)*smoothstep(1.,.988,x);a=max(a,b)*side*step(.035+.05*(1.-smoothstep(.0,.02,min(x,1.-x))),q.y);float e=.035;
 vec3 c=mix(vec3(.80,.17,.03),vec3(1.,.52,.08),smoothstep(.26-e,.26+e,a));c=mix(c,vec3(1.,.83,.32),smoothstep(.52-e,.52+e,a));c=mix(c,vec3(1.,.96,.74),smoothstep(.76-e,.76+e,a));
 float al=smoothstep(.0,.06,a);gl_FragColor=vec4(c*al,al);}`));
  g.linkProgram(p); g.useProgram(p); g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), g.STATIC_DRAW); g.enableVertexAttribArray(0); g.bindAttribLocation(p, 0, 'a'); g.linkProgram(p); g.useProgram(p); g.vertexAttribPointer(0, 2, g.FLOAT, false, 0, 0);
  const u = Object.fromEntries(['size', 'slab', 't', 'on', 'flare'].map(k => [k, g.getUniformLocation(p, k)])); let at = null, on = 0, flare = 0, last = 0, t = Math.random() * 40, going = false;
  const draw = now => { const dt = Math.min((now - last) / 1000, .05); last = now; t += dt; on += ((at ? 1 : 0) - on) * (1 - Math.exp(-dt * 9)); flare *= Math.exp(-dt * 3.2);
    const b = c.parentElement; if (!b || !at && on < .02) { going = false; c.remove(); return; } const r = Math.min(devicePixelRatio || 1, 1.5), R = c.getBoundingClientRect(), S = b.getBoundingClientRect(), W = Math.round(R.width * r), H = Math.round(R.height * r); if (c.width !== W || c.height !== H) c.width = W, c.height = H;
    g.viewport(0, 0, W, H); g.uniform2f(u.size, W, H); g.uniform4f(u.slab, (S.left - R.left) * r, (R.bottom - S.bottom) * r, S.width * r, S.height * r); g.uniform1f(u.t, t); g.uniform1f(u.on, on); g.uniform1f(u.flare, flare); g.drawArrays(g.TRIANGLES, 0, 3); requestAnimationFrame(draw); };
  return { to(b) { if (b === at) return; if (b) { if (c.parentElement !== b) on = 0, b.prepend(c); at = b; if (!going) going = true, last = performance.now(), requestAnimationFrame(draw); } else at = null; }, flare() { flare = 1; }, canvas: c };
})();
const lit = () => { const b = [...document.querySelectorAll('.slab:not(:disabled)')].find(b => b.matches(':hover') || b.matches(':focus-visible')); fire?.to(b ?? null); };
if (!matchMedia('(prefers-reduced-motion:reduce)').matches) for (const k of ['pointerover', 'pointerout', 'focusin', 'focusout', 'click']) document.addEventListener(k, () => requestAnimationFrame(lit)); document.addEventListener('pointerdown', q => { if (q.target.closest?.('.slab')) fire?.flare(); });
// the glowing part of a rail ends under its knob; the keys - and + move the mouse speed without an event, so look again whenever the menu comes up
const rails = () => { for (const m of document.querySelectorAll('.rail input')) m.parentElement.style.setProperty('--p', (m.value - m.min) / (m.max - m.min) * 100 + '%'); }; document.addEventListener('input', rails); new MutationObserver(rails).observe(menu, { attributes: true, attributeFilter: ['class'] }); rails(); setTimeout(rails, 1500);
// a small server drops a request now and then while the whole temple loads: ask again
for (const m of menu.querySelectorAll('img')) { let n = 0; const again = () => { if (n++ < 4) setTimeout(() => { m.src = m.src.split('?')[0] + '?again=' + n; }, 400 * n); }; m.addEventListener('error', again); if (m.complete) m.naturalWidth ? m.classList.add('in') : again(); }
let soon = 0; const then = i => { clearTimeout(soon); soon = setTimeout(() => $(i).focus({ focusVisible: false }), 330); }; // the keyboard follows once the other one is there
$('more').onclick = () => { menu.classList.add('open'); then('back'); }; $('back').onclick = () => { menu.classList.remove('open'); then('more'); };

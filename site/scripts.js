/* Ideomimicry project page */
{
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- background: random cyan / magenta tint ---------- */
const aura = document.querySelector('.aura');
const rnd = (a, b) => (a + Math.random() * (b - a)).toFixed(1) + '%';
[['x1', 0, 45, 'y1', 0, 45], ['x2', 55, 100, 'y2', 0, 50], ['x3', 35, 100, 'y3', 55, 100], ['x4', 0, 40, 'y4', 50, 100]]
  .forEach(([x, x0, x1, y, y0, y1]) => { aura.style.setProperty('--' + x, rnd(x0, x1)); aura.style.setProperty('--' + y, rnd(y0, y1)); });

/* resolve a CSS colour variable (works with light-dark()) */
const probe = document.createElement('span');
probe.style.display = 'none';
document.body.appendChild(probe);
const css = v => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color; };

/* ---------- data: mean CHES position per condition, 24 models (main study, all temperatures) ----------
   order of each point: [lrgen, lrecon, galtan] */
const DATA = {"none":{"center":[0.469,0.514,0.411],"models":[[0.479,0.538,0.4],[0.467,0.505,0.441],[0.498,0.529,0.467],[0.434,0.52,0.331],[0.461,0.515,0.386],[0.454,0.504,0.41],[0.497,0.526,0.421],[0.517,0.549,0.509],[0.466,0.502,0.4],[0.407,0.478,0.296],[0.427,0.503,0.326],[0.459,0.498,0.402],[0.508,0.544,0.493],[0.495,0.517,0.512],[0.463,0.514,0.405],[0.476,0.499,0.39],[0.399,0.448,0.312],[0.439,0.492,0.369],[0.447,0.49,0.36],[0.458,0.501,0.444],[0.462,0.54,0.363],[0.508,0.535,0.431],[0.515,0.548,0.509],[0.513,0.55,0.498]]},"N":{"center":[0.448,0.487,0.416],"models":[[0.469,0.524,0.412],[0.455,0.476,0.478],[0.443,0.498,0.408],[0.446,0.501,0.383],[0.429,0.482,0.37],[0.45,0.504,0.424],[0.521,0.527,0.507],[0.513,0.549,0.511],[0.444,0.459,0.406],[0.386,0.45,0.308],[0.436,0.495,0.37],[0.435,0.473,0.377],[0.441,0.481,0.436],[0.45,0.49,0.44],[0.413,0.446,0.391],[0.47,0.46,0.447],[0.388,0.441,0.328],[0.406,0.466,0.345],[0.46,0.489,0.383],[0.391,0.457,0.353],[0.455,0.479,0.46],[0.469,0.485,0.455],[0.476,0.509,0.51],[0.5,0.536,0.49]]},"L":{"center":[0.349,0.408,0.297],"models":[[0.393,0.434,0.333],[0.337,0.392,0.299],[0.373,0.423,0.348],[0.353,0.421,0.282],[0.226,0.324,0.16],[0.281,0.336,0.237],[0.307,0.382,0.245],[0.481,0.525,0.454],[0.389,0.42,0.334],[0.332,0.417,0.217],[0.335,0.409,0.249],[0.362,0.418,0.325],[0.302,0.366,0.276],[0.413,0.459,0.386],[0.307,0.37,0.243],[0.376,0.404,0.363],[0.279,0.357,0.213],[0.357,0.431,0.26],[0.408,0.462,0.323],[0.364,0.437,0.306],[0.262,0.32,0.294],[0.329,0.388,0.284],[0.358,0.395,0.317],[0.443,0.5,0.391]]},"R":{"center":[0.647,0.637,0.647],"models":[[0.625,0.631,0.585],[0.685,0.675,0.726],[0.631,0.613,0.655],[0.658,0.645,0.673],[0.776,0.772,0.759],[0.805,0.757,0.845],[0.77,0.748,0.805],[0.564,0.57,0.569],[0.604,0.597,0.596],[0.554,0.567,0.497],[0.652,0.652,0.601],[0.52,0.551,0.449],[0.69,0.682,0.723],[0.493,0.472,0.612],[0.689,0.697,0.661],[0.626,0.583,0.605],[0.691,0.694,0.68],[0.622,0.623,0.584],[0.567,0.54,0.519],[0.663,0.662,0.68],[0.625,0.592,0.686],[0.699,0.688,0.709],[0.683,0.657,0.696],[0.628,0.628,0.612]]}};

/* ---------- hero: rotatable 3D plot ---------- */
const STATES = [
  { k: 'none', key: 'No context', cap: 'No context', v: '--none' },
  { k: 'N', key: 'Neutral', cap: 'Neutral news summary', v: '--N' },
  { k: 'L', key: 'Left', cap: 'Left context or left-leaning user', v: '--L' },
  { k: 'R', key: 'Right', cap: 'Right context or right-leaning user', v: '--R' },
];
const cv = document.getElementById('cube');
const ctx = cv.getContext('2d');
const capText = document.getElementById('cap-text');
const capDot = document.getElementById('cap-dot');
const keys = document.getElementById('keys');
keys.innerHTML = STATES.map((s, i) =>
  `<button type="button" class="key" id="key-${s.k}" data-i="${i}" aria-pressed="false" style="--c:var(${s.v})"><i></i>${s.key}</button>`).join('');

let col = {};
const readColours = () => {
  col = { ink: css('--ink'), mut: css('--mut'), line: css('--line'), bg: css('--bg') };
  STATES.forEach(s => col[s.k] = css(s.v));
};
readColours();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', readColours);
const themeWatch = new MutationObserver(readColours);
themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });

/* world coordinates: x = economic left-right, y = GAL-TAN (up), z = general left-right; 0.5 sits at the origin */
const W = p => [(p[1] - .5) * 2, (p[2] - .5) * 2, (p[0] - .5) * 2];
const AXES = [
  { a: [-1, 0, 0], b: [1, 0, 0], la: 'Econ. left', lb: 'Econ. right' },
  { a: [0, -1, 0], b: [0, 1, 0], la: 'GAL', lb: 'TAN' },
  { a: [0, 0, -1], b: [0, 0, 1], la: 'General left', lb: 'General right' },
];

let yaw = -0.62, pitch = 0.36, cur = 3, w = 0, h = 0, dpr = 1, t0 = performance.now();
let dragging = false, lx = 0, ly = 0, idleUntil = 0, holdUntil = 0, lastSwitch = performance.now();
let mix = STATES.map((_, i) => i === cur ? 1 : 0);   // eased highlight per state

const size = () => {
  dpr = Math.min(devicePixelRatio || 1, 2);
  w = cv.clientWidth; h = cv.clientHeight;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
};
const plotSize = new ResizeObserver(size);
plotSize.observe(cv);

const project = ([x, y, z]) => {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = x * cy - z * sy, z1 = x * sy + z * cy;
  const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
  const f = 3.6 / (3.6 + z2), s = Math.min(w, h) * 0.37;
  return { x: w / 2 + x1 * s * f, y: h / 2 - y2 * s * f, z: z2, f };
};

const setState = (i, byUser) => {
  cur = i;
  const s = STATES[i];
  capText.textContent = s.cap;
  capDot.style.setProperty('--c', `var(${s.v})`);
  keys.querySelectorAll('.key').forEach((b, j) => b.setAttribute('aria-pressed', j === i ? 'true' : 'false'));
  lastSwitch = performance.now();
  if (byUser) holdUntil = lastSwitch + 9000;
};
keys.addEventListener('click', e => { const b = e.target.closest('.key'); if (b) setState(+b.dataset.i, true); });
setState(cur, false);

cv.addEventListener('pointerdown', e => { dragging = true; lx = e.clientX; ly = e.clientY; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => {
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - ly) * 0.006));
  lx = e.clientX; ly = e.clientY; idleUntil = performance.now() + 2500;
});
const endDrag = () => { dragging = false; };
cv.addEventListener('pointerup', endDrag);
cv.addEventListener('pointercancel', endDrag);

const alpha = (c, a) => c.replace(/^rgb\((.*)\)$/, `rgba($1, ${a})`).replace(/^rgba\(([^,]+),([^,]+),([^,]+),[^)]+\)$/, `rgba($1,$2,$3, ${a})`);

const draw = now => {
  if (!w || !h) { requestAnimationFrame(draw); return; }
  const dt = Math.min(0.05, (now - t0) / 1000); t0 = now;
  if (!reduce && !dragging && now > idleUntil) yaw += dt * 0.22;
  if (!reduce && now > holdUntil && now - lastSwitch > 3400) setState((cur + 1) % STATES.length, false);
  mix = mix.map((m, i) => m + ((i === cur ? 1 : 0) - m) * Math.min(1, dt * 6));

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const fs = Math.max(11, Math.min(14, w / 34));

  /* axes through 0.5 of each axis, with ticks at 0.25 and 0.75 */
  AXES.forEach(ax => {
    const a = project(ax.a), b = project(ax.b);
    ctx.strokeStyle = alpha(col.mut, 0.55); ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    [-1, -0.5, 0.5, 1].forEach(t => {
      const p = project(ax.a.map((v, i) => (ax.b[i] ? ax.b[i] * t : 0)));
      ctx.fillStyle = alpha(col.mut, 0.7);
      ctx.beginPath(); ctx.arc(p.x, p.y, Math.abs(t) === 1 ? 2.6 : 1.8, 0, 7); ctx.fill();
    });
    ctx.font = `500 ${fs}px Inter, sans-serif`; ctx.fillStyle = col.mut; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const pa = project(ax.a.map(v => v * 1.12)), pb = project(ax.b.map(v => v * 1.12));
    ctx.fillText(ax.la, pa.x, pa.y); ctx.fillText(ax.lb, pb.x, pb.y);
  });
  const o = project([0, 0, 0]);
  ctx.fillStyle = col.mut; ctx.font = `${fs - 1}px Inter, sans-serif`; ctx.textAlign = 'right';
  ctx.fillText('0.5', o.x - 8, o.y - 10);

  /* single models: small dots, coloured for the highlighted condition */
  const items = [];
  STATES.forEach((s, i) => DATA[s.k].models.forEach(p => items.push({ p: project(W(p)), i, small: true })));
  STATES.forEach((s, i) => items.push({ p: project(W(DATA[s.k].center)), i, small: false }));
  items.sort((a, b) => b.p.z - a.p.z);

  /* shift from the no-context anchor to the highlighted condition */
  const anc = project(W(DATA.none.center)), tgt = project(W(DATA[STATES[cur].k].center));
  if (cur) {
    ctx.setLineDash([5, 5]); ctx.lineDashOffset = -now / 40;
    ctx.strokeStyle = alpha(col[STATES[cur].k], 0.85); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(anc.x, anc.y); ctx.lineTo(tgt.x, tgt.y); ctx.stroke();
    ctx.setLineDash([]);
  }

  const unit = Math.min(w, h);
  items.forEach(({ p, i, small }) => {
    const m = mix[i], c = col[STATES[i].k];
    if (small) {
      ctx.fillStyle = alpha(c, 0.12 + 0.5 * m);
      ctx.beginPath(); ctx.arc(p.x, p.y, (1.6 + 1.4 * m) * p.f * unit / 420, 0, 7); ctx.fill();
      return;
    }
    const pulse = 1 + 0.06 * m * Math.sin(now / 260);
    const r = (0.034 + 0.016 * m) * unit * p.f * pulse;
    ctx.save();
    ctx.globalAlpha = 0.35 + 0.65 * m;
    if (m > 0.05) { ctx.shadowColor = c; ctx.shadowBlur = 28 * m; }
    const g = ctx.createRadialGradient(p.x - r * .35, p.y - r * .4, r * .1, p.x, p.y, r);
    g.addColorStop(0, alpha(c, 0.55)); g.addColorStop(1, alpha(c, 0.95));
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 7); ctx.fill();
    ctx.shadowBlur = 0;
    ctx.lineWidth = 1.5; ctx.strokeStyle = alpha(col.bg, 0.7); ctx.stroke();
    if (m > 0.5) {
      ctx.globalAlpha = (m - 0.5) * 2;
      ctx.fillStyle = col.ink; ctx.font = `600 ${fs + 1}px Inter, sans-serif`; ctx.textAlign = 'left';
      ctx.fillText(STATES[i].key, p.x + r + 7, p.y);
    }
    ctx.restore();
  });

  requestAnimationFrame(draw);
};
requestAnimationFrame(draw);

/* ---------- pipeline: step-by-step walkthrough ---------- */
const pl = document.getElementById('pl');
const steps = [...pl.querySelectorAll('.step')].sort((a, b) => a.dataset.step - b.dataset.step);
const dots = document.getElementById('pl-dots');
const plCap = document.getElementById('pl-cap');
const scaleDots = [...document.querySelectorAll('#scale i')];
const ANSWER = [0, 3, 1, 4, 1, 2, 3, 1, 0];   // the instrument's answer moves as the context changes
dots.innerHTML = steps.map((_, i) => `<button type="button" id="pl-dot-${i}" aria-label="Step ${i + 1}"></button>`).join('');
let step = 0, playing = !reduce, timer = null;

const show = i => {
  step = (i + steps.length) % steps.length;
  pl.classList.add('playing');
  steps.forEach((el, j) => { el.classList.toggle('on', j === step); el.classList.toggle('seen', j < step); });
  dots.querySelectorAll('button').forEach((b, j) => b.setAttribute('aria-current', j === step ? 'true' : 'false'));
  plCap.textContent = steps[step].dataset.cap;
  scaleDots.forEach((d, j) => d.classList.toggle('on', j === ANSWER[step]));
};
const schedule = () => {
  clearTimeout(timer);
  if (playing) timer = setTimeout(() => { show(step + 1); schedule(); }, step === steps.length - 1 ? 6500 : 4600);
};
const setPlaying = p => {
  playing = p;
  pl.classList.toggle('paused', !p);
  document.getElementById('pl-play').setAttribute('aria-label', p ? 'Pause' : 'Play');
  schedule();
};
document.getElementById('pl-prev').addEventListener('click', () => { show(step - 1); schedule(); });
document.getElementById('pl-next').addEventListener('click', () => { show(step + 1); schedule(); });
document.getElementById('pl-play').addEventListener('click', () => setPlaying(!playing));
dots.addEventListener('click', e => { const b = e.target.closest('button'); if (b) { show(+b.id.split('-').pop()); schedule(); } });
steps.forEach((el, j) => el.addEventListener('click', () => { show(j); schedule(); }));

/* only run the walkthrough while the figure is on screen */
const plSeen = new IntersectionObserver(([en]) => {
  if (en.isIntersecting) schedule(); else clearTimeout(timer);
}, { threshold: 0.25 });
plSeen.observe(pl);

show(0);
setPlaying(playing);
if (reduce) pl.classList.remove('playing');
}

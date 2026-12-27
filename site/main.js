const $ = id => document.getElementById(id);
const clamp = (x, min = 0, max = 1) => Math.min(max, Math.max(min, x));
const mix = (a, b, t) => a + (b - a) * t;
const smooth = t => (t = clamp(t)) * t * (3 - 2 * t);

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const isNarrow = () => innerWidth <= 820;   // same breakpoint as style.css
const steps = [...document.querySelectorAll('.step')];

// ---- The stack of words ------------------------------------------------------------------------
// The scroll position decides which words have landed and how much room each one gets. The heights
// always add up to the same total, so a word that lands squashes the ones below. Springs follow.

const WORDS = ['SQUSH', 'QWEN4', 'CONTEXT', 'IMAGES', 'SPEED', 'AGENTS'];   // one per step, bottom to top
const CONTEXT = 2, SPEED = 4;
const COLORS = [   // dark, light
  [[14, 96, 42], [92, 222, 110]],
  [[4, 78, 60], [54, 198, 150]],
  [[48, 120, 16], [158, 232, 88]],
  [[10, 88, 38], [78, 212, 104]],
  [[88, 140, 8], [200, 242, 100]],
  [[4, 84, 54], [70, 208, 140]],
].map(pair => pair.map(rgb => rgb.map(v => v / 255)));

const stage = $('stage'), canvas = $('words');
const jelly = createJelly(canvas, WORDS, COLORS);
// share: part of the stack height; lift: 0 landed, 1 waiting above the stack, more is off screen
const springs = WORDS.map((_, i) => ({ share: i ? 0 : 1, shareV: 0, lift: i ? 1 : 0, liftV: 0, wobble: 0, wobbleV: 0 }));

let view = null;            // sizes and positions, set by layout()
let contextSize = 1;        // set by the slider: 1, 1/2 or 1/4
let held = -1;              // word under a pressed pointer
let running = false, lastFrame = 0;
let quality = 1, slowness = 0, fullQuality = true;

function animate() {
  if (running || !view) return;
  running = true;
  lastFrame = 0;
  requestAnimationFrame(frame);
}

function setQuality(full) {
  fullQuality = full;
  jelly.resize(view.width, view.height, view.ratio * (full ? 1 : quality));
}

function layout() {
  const { width, height } = stage.getBoundingClientRect(), narrow = isNarrow();
  const w = Math.min(width * (narrow ? .72 : .80), height * (narrow ? 1.02 : .94));
  const h = Math.min(w * .80, height * (narrow ? .46 : .50)), depth = w * .3;
  const above = .1686 * depth + .9135 * h, below = .2274 * w + .1686 * depth;
  const x = (width - .829 * w) / 2;
  const y = narrow ? height - below - 14 : Math.min(height - below - 30, (height + above - below) / 2 + 34);
  view = {
    width, height, w, h, depth, x, y,   // x, y: bottom left corner of the stack
    ratio: Math.min(devicePixelRatio || 1, 2),
    // a step's word lands while its top crosses this part of the screen
    landFrom: innerHeight * (narrow ? .76 : .60),
    landLength: innerHeight * (narrow ? .30 : .38),
    stepTops: steps.map(step => step.getBoundingClientRect().top + scrollY),
  };
  setQuality(true);

  // shadow: an ellipse on the floor, in the same projection as the words
  const project = (px, pz) => [x + .829 * px - .5592 * pz, y + .9135 * .02 * w + .2274 * px + .3372 * pz];
  const sw = w * 1.16, sh = depth * 1.7;
  const o = project(-w * .07, -sh / 2), a = project(w * 1.09, -sh / 2), b = project(-w * .07, sh / 2);
  const matrix = [(a[0] - o[0]) / sw, (a[1] - o[1]) / sw, (b[0] - o[0]) / sh, (b[1] - o[1]) / sh, ...o];
  Object.assign($('shadow').style, { width: `${sw}px`, height: `${sh}px`, transform: `matrix(${matrix})` });
  animate();
}

// 0 at the top, i when the word of step i has landed and settled
const progress = () => view.stepTops.slice(1)
  .reduce((sum, top) => sum + clamp((scrollY + view.landFrom - top) / view.landLength), 0);

function targets(p) {
  const last = WORDS.length - 1;
  const weights = WORDS.map((_, i) => {
    let weight = i ? smooth((p - i + 1) * 1.5 - .25) * mix(1, .34, smooth((p - i) / 1.7)) : mix(1, .2, smooth(p / 2.2));
    if (i === CONTEXT) weight *= contextSize;
    if (i === held) weight *= .35;
    return mix(weight, .6, smooth(p - last));   // all alike in the final step
  });
  const total = weights.reduce((a, b) => a + b);
  return weights.map((weight, i) => ({
    share: weight / total,
    lift: !i ? 0 : p < i - 1.02 ? 2.2 : 1 - smooth((p - i + 1) * 1.7),
  }));
}

// moves a spring towards its target, returns true while it is still moving
function follow(s, target, dt) {
  if (reducedMotion) {
    Object.assign(s, target, { wobble: 0 });
    return false;
  }
  for (let i = 0; i < 2; i++) {
    const h = dt / 2;
    s.shareV += ((target.share - s.share) * 230 - s.shareV * 13) * h;
    s.share += s.shareV * h;
    s.liftV += ((target.lift - s.lift) * 170 - s.liftV * 20) * h;
    s.lift += s.liftV * h;
    s.wobbleV += (-s.wobble * 190 - s.wobbleV * 7 + s.shareV * 16) * h;
    s.wobble += s.wobbleV * h;
  }
  return Math.abs(target.share - s.share) + Math.abs(s.shareV) * .06 + Math.abs(target.lift - s.lift)
    + Math.abs(s.liftV) * .05 + Math.abs(s.wobble) * .05 + Math.abs(s.wobbleV) * .006 > .0012;
}

function frame(now) {
  const elapsed = lastFrame ? now - lastFrame : 0;
  const dt = clamp(elapsed / 1000 || .008, .002, .032);
  lastFrame = now;

  // The GPU may be busy running the model: if frames are slow, draw fewer pixels while moving.
  if (elapsed) slowness = slowness * .9 + (elapsed > 21 ? .1 : 0);
  if (slowness > .45 && quality > .5) {
    quality = Math.max(.5, quality - .2);
    slowness = 0;
    setQuality(false);
  }

  const { w, h, depth, x, y } = view, goal = targets(progress());
  let moving = false, stacked = 0;
  jelly.clear();
  springs.forEach((s, i) => {
    if (follow(s, goal[i], dt)) moving = true;
    const inAir = clamp(s.lift), height = Math.max(s.share * h, inAir * h * .19);
    const bottom = stacked + inAir * h * .27 + Math.max(0, s.lift - 1) * h;
    stacked += Math.max(0, s.share) * h;
    if (height < 1 || s.lift > 1.9) return;
    const bulge = .008 + .035 * clamp(1 - height / (w * .3));
    jelly.draw(i, x, y - .9135 * (bottom + height), w, height, depth, clamp(s.wobble, -1.3, 1.3), bulge);
  });

  if (moving) return requestAnimationFrame(frame);
  running = false;
  if (!fullQuality) {   // at rest: one last sharp frame
    setQuality(true);
    animate();
  }
}

function wordAt(event) {
  if (!view) return -1;
  const { w, h, depth, x, y } = view, box = canvas.getBoundingClientRect();
  const px = event.clientX - box.left - x, py = event.clientY - box.top;
  const up = (y - py + .2274 * px / .829) / .9135, reach = depth * .3;
  if (px < -reach || px > w * .829 + reach || up < -reach) return -1;
  let top = 0;
  return springs.findIndex((s, i) => {
    top += s.share * h;
    const isTop = i === springs.length - 1 || springs[i + 1].share < .02;
    return up < top + (isTop ? reach : 0);
  });
}

if (jelly) {
  document.fonts.load('900 100px Rubik').then(() => {
    jelly.prepare(0);
    jelly.prepare(1);
    layout();
    springs[0].wobbleV = 9;
    // the other words one at a time, so the page never freezes
    const prepareNext = i => i < WORDS.length && setTimeout(() => { jelly.prepare(i); animate(); prepareNext(i + 1); }, 30);
    prepareNext(2);

    addEventListener('resize', layout);
    new ResizeObserver(layout).observe(document.querySelector('.steps'));
  });

  addEventListener('scroll', () => {
    if (quality < 1 && fullQuality && !running && view) setQuality(false);
    animate();
  }, { passive: true });

  let lastX = 0;
  canvas.addEventListener('pointermove', event => {
    const i = wordAt(event);
    canvas.style.cursor = i < 0 ? '' : 'pointer';
    if (i >= 0 && event.pointerType !== 'touch') {
      springs[i].wobbleV += clamp((event.clientX - lastX) * .22, -5, 5);
      animate();
    }
    lastX = event.clientX;
  });
  canvas.addEventListener('pointerdown', event => { held = wordAt(event); animate(); });
  for (const type of ['pointerup', 'pointercancel', 'blur']) addEventListener(type, () => { held = -1; animate(); });

  // until the first scroll, the word waiting on top moves now and then
  if (!reducedMotion) {
    const nudge = setInterval(() => {
      if (scrollY > 40) return clearInterval(nudge);
      if (document.hidden) return;
      springs[1].liftV += 1.5;
      springs[1].wobbleV += 5;
      animate();
    }, 3200);
  }
}

// ---- Steps: reached when their node meets the solid part of the thread --------------------------

let stepObserver;
function observeSteps() {
  stepObserver?.disconnect();
  const style = getComputedStyle(document.querySelector('.steps'));
  const head = innerHeight * style.getPropertyValue('--head') / 100;
  const line = Math.round(head - (isNarrow() ? 34 : 80) * style.getPropertyValue('--zoom'));   // node to top of the step
  const crossing = new Set();
  stepObserver = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) crossing[isIntersecting ? 'add' : 'delete'](target);
    let current = steps.findLastIndex(step => crossing.has(step));
    if (current < 0) current = steps[0].getBoundingClientRect().top > 0 ? 0 : steps.length - 1;
    steps.forEach((step, i) => {
      step.classList.toggle('reached', i <= current);
      step.classList.toggle('current', i === current);
    });
  }, { rootMargin: `-${line}px 0px -${innerHeight - line - 2}px 0px` });
  steps.forEach(step => stepObserver.observe(step));
}
observeSteps();
addEventListener('resize', observeSteps);

// ---- Context slider -----------------------------------------------------------------------------

const slider = $('context-length'), stages = document.querySelectorAll('.stages div');
function updateContext() {
  const tokens = +slider.value, active = tokens <= 74 ? 0 : tokens <= 139 ? 1 : 2;
  slider.style.setProperty('--fill', `${(tokens - slider.min) / (slider.max - slider.min) * 100}%`);
  $('context-tokens').textContent = `${tokens === 262 ? '262,144' : tokens + 'k'} tokens`;
  $('context-bits').textContent = `${16 >> active} bit`;
  stages.forEach((stage, i) => stage.classList.toggle('active', i === active));
  contextSize = 1 / 2 ** active;
  animate();
}
slider.addEventListener('input', updateContext);
updateContext();   // browsers may restore the slider on reload

// ---- Speed: types code at the measured rate -----------------------------------------------------

const CODE = `def press(cache, stage):
    """Convert the KV cache to a smaller type."""
    for layer in cache.layers:
        layer.keys = quantize(layer.keys, stage)
        layer.values = quantize(layer.values, stage)
    cache.stage = stage
    return cache


def generate(model, prompt, cache):
    tokens = model.tokenize(prompt)
    while not model.done(tokens):
        if cache.full():
            press(cache, next_stage(cache))
        draft = model.draft(tokens, n=2)
        tokens += model.verify(draft, cache)
        yield model.detokenize(tokens[-1:])


`;
const CHARS_PER_TOKEN = 4, LINES = 7;
const terminal = $('terminal'), speeds = $('speeds');
let rate = 178, typed = 0, typing = 0;

// the text is CODE in a loop: one full copy scrolled away, one being typed
const showCode = () => {
  terminal.textContent = (CODE + CODE.slice(0, typed % CODE.length)).split('\n').slice(-LINES).join('\n');
};
showCode();
if (!reducedMotion) {
  new IntersectionObserver(([entry]) => {
    clearInterval(typing);
    if (!entry.isIntersecting) return;
    let last = performance.now();
    typing = setInterval(() => {
      const now = performance.now();
      typed += rate * CHARS_PER_TOKEN * Math.min(100, now - last) / 1000;
      last = now;
      showCode();
    }, 40);
  }).observe(terminal);
}
speeds.addEventListener('click', event => {
  const chosen = event.target.closest('button');
  if (!chosen) return;
  for (const button of speeds.children) button.setAttribute('aria-pressed', button === chosen);
  rate = +chosen.dataset.rate;
  springs[SPEED].wobbleV += 9;
  animate();
});

// ---- Tabs and copy buttons ----------------------------------------------------------------------

// [data-tabs]: the first child holds the buttons, the others are their panels, in the same order
for (const tabs of document.querySelectorAll('[data-tabs]')) {
  const [bar, ...panels] = tabs.children, buttons = [...bar.querySelectorAll('button')];
  buttons.forEach((button, i) => button.addEventListener('click', () => {
    buttons.forEach((other, j) => other.setAttribute('aria-pressed', i === j));
    panels.forEach((panel, j) => { panel.hidden = i !== j; });
  }));
}

for (const button of document.querySelectorAll('.copy')) {
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(button.previousElementSibling.textContent);
      button.textContent = 'Copied';
    } catch {
      button.textContent = 'Select it';
    }
    setTimeout(() => { button.textContent = 'Copy'; }, 1400);
  });
}

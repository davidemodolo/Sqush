// Isometric jelly words on a WebGL2 canvas.
//
// Each word is one quad. For every pixel the fragment shader walks a ray through the extruded
// letters, described by a distance field of the text, so edges are sharp at any size and a word can
// be squashed by changing its height. Text height is 72 units (cap height of Rubik at 100px).
//
// createJelly(canvas, words, colors) returns null without WebGL2, otherwise:
//   prepare(i)                                   build the distance field of a word (a few ms)
//   resize(width, height, ratio)                 CSS size of the canvas and pixel ratio
//   clear()
//   draw(i, x, y, width, height, depth, wobble, bulge)   x, y: top left corner, on the middle plane

const JELLY_VERTEX = `#version 300 es
in vec2 corner;
uniform vec4 bounds;
uniform vec2 canvas;
out vec2 screen;
void main() {
  screen = mix(bounds.xy, bounds.zw, corner);
  vec2 p = screen / canvas * 2. - 1.;
  gl_Position = vec4(p.x, -p.y, 0, 1);
}`;

const JELLY_FRAGMENT = `#version 300 es
precision highp float;
in vec2 screen;
out vec4 color;
uniform sampler2D field;
uniform vec2 origin;
uniform vec4 box;     // width, height, depth, bulge
uniform vec3 glyph;   // text width, padding, texels per unit
uniform float wobble, ratio;
uniform vec3 dark, light;

// The view is orthographic, rotateX(-24deg) rotateY(-34deg). In the word's own space (x right,
// y down, z towards the viewer) going one unit deeper moves the ray by STEP.
const vec3 STEP = vec3(-.6744, .5370, -1.);
const vec3 VIEW = vec3(.5107, .4067, .7573);
const float EDGE = 4.7;   // how much the letters swell between the two faces, in text units
float bevel;

vec2 toText(vec3 p) {
  float up = 1. - clamp(p.y / box.y, -.2, 1.2), side = 1. - 2. * up;
  float x = p.x - wobble * box.x * (.055 * up * up + .012 * sin((1. - up) * 5. + p.z / box.z * 2.5));
  x = (x - box.x * .5) / (1. + box.w * (1. - side * side)) + box.x * .5;
  return vec2(x / box.x * glyph.x, p.y / box.y * 72.);
}

// distance from the outline of the swollen letters, positive inside
float outline(vec3 p) {
  vec2 q = toText(p), margin = vec2(glyph.y * .9);
  vec2 c = clamp(q, -margin, vec2(glyph.x, 72.) + margin);
  return texture(field, (c + glyph.y) * glyph.z / vec2(textureSize(field, 0))).r - length(q - c);
}

float bevelPosition(float z) { return clamp((abs(z) - (box.z * .5 - bevel)) / bevel, 0., 1.); }

float solid(vec3 p) {
  float q = bevelPosition(p.z);
  return outline(p) - EDGE * (1. - sqrt(max(0., 1. - q * q)));
}

vec3 shade(vec3 p) {
  vec2 scale = vec2(glyph.x / box.x, 72. / box.y);
  vec2 e = max(vec2(.9), 1.2 * scale / ratio) / scale;
  vec3 ex = vec3(e.x, 0, 0), ey = vec3(0, e.y, 0);
  float d = outline(p), q = bevelPosition(p.z), front = step(0., p.z);
  vec2 slope = vec2(outline(p + ex) - outline(p - ex), outline(p + ey) - outline(p - ey)) / (2. * e);
  vec2 inward = normalize(slope / scale + 1e-6);
  float slant = EDGE * q / max(.03, sqrt(max(0., 1. - q * q))) / bevel * sign(p.z);
  vec3 n = normalize(vec3(-slope.x, slope.y, slant + 1e-4));
  float deep = clamp(.5 - p.z / box.z, 0., 1.), up = clamp(1. - p.y / box.y, 0., 1.);
  float face = smoothstep(EDGE - .9, EDGE + .1, d) * front * smoothstep(.80, .97, q);

  // sides: medium green going dark towards the back, with a bright lip around the front face
  vec3 side = mix(mix(dark, light, .66), dark, pow(deep, .8));
  side *= 1. - .16 * clamp(n.x, 0., 1.);
  side = mix(side, light, .34 * clamp(-n.y, 0., 1.) * (1. - deep));
  side = mix(side, light * 1.12, smoothstep(.93, .995, q) * front * .55 * (1. - face));
  float gloss = max(dot(n, normalize(normalize(vec3(-.30, .80, .52)) + VIEW)), 0.);
  side = mix(side, vec3(.95, 1., .92), smoothstep(.965, .995, gloss) * .42 * (1. - deep * .6));
  side = mix(side, light * 1.1 + .04, pow(clamp(1. - dot(n, VIEW), 0., 1.), 4.) * .40);

  // front: bright, lit from the top, with a wet rim just inside the edge
  float in1 = d - EDGE;
  vec3 top = mix(mix(dark, light, .80), light * 1.06 + vec3(.05, .03, .05), up);
  top = mix(top, light * 1.1 + .05, (1. - smoothstep(0., 7., in1)) * .22);
  float lit = dot(inward, normalize(vec2(.45, .89)));
  float rim = smoothstep(.5, 1.2, in1) * (1. - smoothstep(2.1, 2.9, in1));
  top = mix(top, vec3(1), rim * smoothstep(.35, .9, lit) * .70);
  top = mix(top, mix(dark, light, .45), (1. - smoothstep(0., 3.4, in1)) * clamp(-lit, 0., 1.) * .55);
  return min(mix(side, top, face), 1.);
}

void main() {
  bevel = box.z * .34;
  vec2 s = screen - origin;
  vec3 start;                                        // where the ray meets the front plane
  start.z = box.z * .5;
  start.x = (s.x + .5592 * start.z) / .8290;
  start.y = (s.y - .2274 * start.x - .3372 * start.z) / .9135;

  float speed = length(STEP.xy * vec2(glyph.x / box.x, 72. / box.y));   // text units per unit of depth
  float minStep = clamp(2.6, box.z / 110., box.z / 36.), t = 0., pixel = 1. / ratio;
  vec3 dx = vec3(1. / .8290, -.2274 / (.8290 * .9135), 0) * pixel, dy = vec3(0, pixel / .9135, 0);
  float minSlope = .7 * min(glyph.x / box.x, 72. / box.y) * pixel;
  color = vec4(0);

  // two layers, so the soft edge of a letter blends with what is behind it
  for (int layer = 0; layer < 2; layer++) {
    float best = -1e3, bestT = t, previous = t;      // the deepest point of the ray gives the edge coverage
    bool hit = false;
    for (int i = 0; i < 120; i++) {
      if (t > box.z) { if (previous >= box.z) break; t = box.z; }
      vec3 p = start + STEP * t;
      float f = solid(p);
      if (f > best) { best = f; bestT = t; }
      if (f > 0.) { hit = true; break; }
      previous = t;
      t += max(-outline(p) / speed * .92, minStep);
    }
    if (!hit && best < -6.) break;

    float surface = bestT;
    if (hit) {
      float a = previous, b = t;
      for (int i = 0; i < 6; i++) { float m = (a + b) * .5; if (solid(start + STEP * m) > 0.) b = m; else a = m; }
      surface = b;
      for (int i = 1; i < 5; i++) {
        float w = min(surface + minStep * float(i) * .8, box.z), f = solid(start + STEP * w);
        if (f > best) { best = f; bestT = w; }
      }
    }
    if (best < 1.6) {
      float w = minStep * .7;
      for (int i = 0; i < 6; i++) {
        float nearT = max(bestT - w, 0.), farT = min(bestT + w, box.z);
        float f1 = solid(start + STEP * nearT), f2 = solid(start + STEP * farT);
        if (f1 > best && f1 >= f2) { best = f1; bestT = nearT; } else if (f2 > best) { best = f2; bestT = farT; }
        w *= .6;
      }
    }

    vec3 p = start + STEP * bestT;
    float f = solid(p);
    float coverage = clamp(.5 + best / max(length(vec2(solid(p + dx), solid(p + dy)) - f), minSlope), 0., 1.);
    if (coverage > .004) color += (1. - color.a) * coverage * vec4(shade(start + STEP * surface), 1);
    if (color.a > .98 || !hit) break;

    t = max(surface, bestT) + minStep;               // leave this letter
    for (int i = 0; i < 60 && t <= box.z && solid(start + STEP * t) > 0.; i++) t += minStep;
    if (t > box.z) break;
  }
}`;

function createJelly(canvas, words, colors) {
  const gl = canvas.getContext('webgl2', { antialias: false, powerPreference: 'low-power' });
  if (!gl) return null;

  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, JELLY_VERTEX], [gl.FRAGMENT_SHADER, JELLY_FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  const uniform = {};
  for (const name of ['bounds', 'canvas', 'origin', 'box', 'glyph', 'wobble', 'ratio', 'dark', 'light']) {
    uniform[name] = gl.getUniformLocation(program, name);
  }
  const corner = gl.getAttribLocation(program, 'corner');
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  const fields = [];

  return {
    prepare(i) { fields[i] ??= distanceField(gl, words[i]); },

    resize(width, height, ratio) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform2f(uniform.canvas, width, height);
      gl.uniform1f(uniform.ratio, ratio);
    },

    clear() { gl.clear(gl.COLOR_BUFFER_BIT); },

    draw(i, x, y, width, height, depth, wobble, bulge) {
      if (!fields[i]) return;
      const { texture, textWidth } = fields[i], margin = width * .07 + 8;
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform4f(uniform.bounds,
        x - .2796 * depth - margin,
        y - .1686 * depth - Math.min(margin, 14 + height * .12),
        x + .829 * width + .2796 * depth + margin,
        y + .2274 * width + .9135 * height + .1686 * depth + Math.min(margin, 14 + height * .2) + height * .1);
      gl.uniform2f(uniform.origin, x, y);
      gl.uniform4f(uniform.box, width, height, depth, bulge);
      gl.uniform3f(uniform.glyph, textWidth, FIELD_PADDING, FIELD_SCALE);
      gl.uniform1f(uniform.wobble, wobble);
      gl.uniform3fv(uniform.dark, colors[i][0]);
      gl.uniform3fv(uniform.light, colors[i][1]);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

const FIELD_SCALE = 3, FIELD_PADDING = 26, FIELD_SWELL = 4.5;

// Draws the text and turns it into a texture of distances from its outline, positive inside.
function distanceField(gl, text) {
  const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d', { willReadFrequently: true });
  const spacing = 2.5, setFont = () => { ctx.font = '900 100px Rubik'; ctx.letterSpacing = spacing + 'px'; };
  setFont();
  const textWidth = ctx.measureText(text).width - spacing;
  const w = canvas.width = Math.ceil((textWidth + 2 * FIELD_PADDING) * FIELD_SCALE);
  const h = canvas.height = Math.ceil((72 + 2 * FIELD_PADDING) * FIELD_SCALE);
  setFont();   // resizing the canvas reset it
  ctx.setTransform(FIELD_SCALE, 0, 0, FIELD_SCALE, FIELD_PADDING * FIELD_SCALE, (FIELD_PADDING + 71) * FIELD_SCALE);
  ctx.fillText(text, 0, 0);

  const pixels = ctx.getImageData(0, 0, w, h).data;
  const outside = new Float64Array(w * h), inside = new Float64Array(w * h);
  for (let i = 0; i < outside.length; i++) {
    const a = pixels[i * 4 + 3] / 255;
    outside[i] = a === 1 ? 0 : a === 0 ? 1e20 : Math.max(0, .5 - a) ** 2;
    inside[i] = a === 1 ? 1e20 : a === 0 ? 0 : Math.max(0, a - .5) ** 2;
  }
  squaredDistances(outside, w, h);
  squaredDistances(inside, w, h);
  let field = new Float32Array(w * h);
  for (let i = 0; i < field.length; i++) {
    field[i] = (Math.sqrt(inside[i]) - Math.sqrt(outside[i])) / FIELD_SCALE + FIELD_SWELL;
  }
  for (let pass = 0; pass < 4; pass++) field = blur(field, w, h);

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, w, h, 0, gl.RED, gl.FLOAT, field);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  return { texture, textWidth };
}

// Exact squared euclidean distance transform, in place (Felzenszwalb and Huttenlocher).
function squaredDistances(grid, w, h) {
  const size = Math.max(w, h), v = new Int32Array(size), z = new Float64Array(size + 1), f = new Float64Array(size);
  const line = (n, offset, stride) => {
    for (let q = 0; q < n; q++) f[q] = grid[offset + q * stride];
    let k = 0;
    v[0] = 0; z[0] = -1e20; z[1] = 1e20;
    for (let q = 1; q < n; q++) {
      let s;
      do {
        const r = v[k];
        s = (f[q] - f[r] + q * q - r * r) / (q - r) / 2;
      } while (s <= z[k] && --k > -1);
      v[++k] = q; z[k] = s; z[k + 1] = 1e20;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      grid[offset + q * stride] = (q - v[k]) ** 2 + f[v[k]];
    }
  };
  for (let x = 0; x < w; x++) line(h, x, w);
  for (let y = 0; y < h; y++) line(w, y * w, 1);
}

function blur(src, w, h) {
  const out = src.slice();
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      out[i] = (src[i] * 4 + (src[i - 1] + src[i + 1] + src[i - w] + src[i + w]) * 2
        + src[i - 1 - w] + src[i + 1 - w] + src[i - 1 + w] + src[i + 1 + w]) / 16;
    }
  }
  return out;
}

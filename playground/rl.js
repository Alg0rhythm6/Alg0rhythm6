// Reaching task + evolution strategies (ES) for a 3-joint planar arm.
// Shared by the playground page and the README animation generator.
(function (root) {
  const L = [1.0, 0.85, 0.32], SH = { x: 0, y: 0.55 }, DT = 1 / 30, T = 75, VMAX = 3.0;
  const NF = 13, NP = NF * 3;

  function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function gauss(r) { let u = 0, v = 0; while (!u) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  function fk(q) {
    const a1 = q[0], a2 = a1 + q[1], a3 = a2 + q[2];
    const p1 = { x: SH.x + L[0] * Math.cos(a1), y: SH.y + L[0] * Math.sin(a1) };
    const p2 = { x: p1.x + L[1] * Math.cos(a2), y: p1.y + L[1] * Math.sin(a2) };
    const g = { x: p2.x + L[2] * Math.cos(a3), y: p2.y + L[2] * Math.sin(a3) };
    return { p1, p2, g, a: [a1, a2, a3] };
  }

  // features: error (dx, dy) times sin/cos of each absolute link angle, plus a bias
  function feats(q, t) {
    const f = fk(q), dx = t.x - f.g.x, dy = t.y - f.g.y, out = new Array(NF);
    for (let i = 0; i < 3; i++) {
      const s = Math.sin(f.a[i]), c = Math.cos(f.a[i]);
      out[i * 4] = dx * s; out[i * 4 + 1] = dx * c; out[i * 4 + 2] = dy * s; out[i * 4 + 3] = dy * c;
    }
    out[12] = 1;
    return out;
  }

  function act(w, q, t) {
    const f = feats(q, t), a = [0, 0, 0];
    for (let j = 0; j < 3; j++) { let s = 0; for (let i = 0; i < NF; i++) s += w[j * NF + i] * f[i]; a[j] = Math.max(-VMAX, Math.min(VMAX, s)); }
    return a;
  }

  function sampleTarget(r) {
    for (;;) {
      const x = -1.6 + r() * 3.4, y = 0.15 + r() * 1.5;
      const d = Math.hypot(x - SH.x, y - SH.y);
      if (d > 0.5 && d < 1.95) return { x, y };
    }
  }
  function sampleStart(r) { return [0.6 + r() * 1.9, -1.8 + r() * 1.6, -1 + r() * 2]; }

  // one episode; returns total reward (higher is better) and optionally the path
  function rollout(w, q0, t, keep) {
    const q = q0.slice(), path = keep ? [] : null;
    let R = 0;
    for (let k = 0; k < T; k++) {
      const a = act(w, q, t);
      for (let j = 0; j < 3; j++) q[j] += a[j] * DT;
      const g = fk(q).g, d = Math.hypot(g.x - t.x, g.y - t.y);
      R -= d + 0.01 * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      if (keep) path.push(q.slice());
    }
    return keep ? { R: R / T, path } : R / T;
  }

  function ES(seed, targetFn) {
    const tgt = targetFn || sampleTarget;
    const r = rng(seed || 7);
    const w = Array.from({ length: NP }, () => gauss(r) * 0.35);
    const m = new Array(NP).fill(0), v = new Array(NP).fill(0);
    let gen = 0;
    const pop = 12, sigma = 0.15, lr = 0.08, tasks = 4;
    function evaluate(wt, set) { let s = 0; for (const [q0, t] of set) s += rollout(wt, q0, t); return s / set.length; }
    function step() {
      const set = Array.from({ length: tasks }, () => [sampleStart(r), tgt(r)]);
      const eps = [], R = [];
      for (let p = 0; p < pop; p++) {
        const e = Array.from({ length: NP }, () => gauss(r));
        const wp = w.map((x, i) => x + sigma * e[i]), wn = w.map((x, i) => x - sigma * e[i]);
        eps.push(e); R.push([evaluate(wp, set), evaluate(wn, set)]);
      }
      // rank-normalise the 2*pop returns
      const flat = R.flat(), idx = flat.map((_, i) => i).sort((a, b) => flat[a] - flat[b]), rank = new Array(flat.length);
      idx.forEach((k, i) => (rank[k] = i / (flat.length - 1) - 0.5));
      const gr = new Array(NP).fill(0);
      for (let p = 0; p < pop; p++) { const s = rank[2 * p] - rank[2 * p + 1]; for (let i = 0; i < NP; i++) gr[i] += s * eps[p][i]; }
      gen++;
      for (let i = 0; i < NP; i++) { // Adam ascent
        const g = gr[i] / (pop * sigma);
        m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g;
        w[i] += lr * (m[i] / (1 - 0.9 ** gen)) / (Math.sqrt(v[i] / (1 - 0.999 ** gen)) + 1e-8);
      }
      return evaluate(w, set);
    }
    return { w, step, get gen() { return gen; }, rng: r };
  }

  // fraction of random tasks where the gripper ends within 8 cm of the target
  function successRate(w, r, n) {
    let ok = 0;
    for (let i = 0; i < n; i++) {
      const t = sampleTarget(r), res = rollout(w, sampleStart(r), t, true), g = fk(res.path[T - 1]).g;
      if (Math.hypot(g.x - t.x, g.y - t.y) < 0.08) ok++;
    }
    return ok / n;
  }

  // ---- Clean-up task: trash appears at a random spot on the table, the arm picks it up,
  // lifts it and throws it into a bin that never moves.
  const BIN = { w: 0.7, h: 0.34, c: -1.4 }, TRASH = { lo: 0.5, hi: 1.8 }, BSZ = 0.2, GRAV = 9.8, TDT = 1 / 60;
  const sampleTrash = r => TRASH.lo + r() * (TRASH.hi - TRASH.lo);
  const trashCtx = x => (x - (TRASH.lo + TRASH.hi) / 2) / ((TRASH.hi - TRASH.lo) / 2);

  // gripper pointing straight down, elbow up
  function ik(x, y) {
    let dx = x - SH.x, dy = y + L[2] - SH.y, d = Math.hypot(dx, dy);
    const dmax = L[0] + L[1] - 1e-3; if (d > dmax) { dx *= dmax / d; dy *= dmax / d; d = dmax; }
    const c2 = Math.max(-1, Math.min(1, (d * d - L[0] * L[0] - L[1] * L[1]) / (2 * L[0] * L[1])));
    const s2 = -(dx >= 0 ? 1 : -1) * Math.sqrt(1 - c2 * c2), q2 = Math.atan2(s2, c2);
    const q1 = Math.atan2(dy, dx) - Math.atan2(L[1] * s2, L[0] + L[1] * c2);
    return [q1, q2, -Math.PI / 2 - q1 - q2];
  }
  const liftPose = x => ik(x, 0.5);

  // throw policy: 12 weights map where the trash was picked up (c, c²) to three joint speeds and a release time
  function throwPlan(p, x) {
    const c = trashCtx(x), o = [0, 1, 2, 3].map(k => p[3 * k] + p[3 * k + 1] * c + p[3 * k + 2] * c * c);
    return { w: [0, 1, 2].map(j => 7 * Math.tanh(o[j])), tr: 0.1 + 0.5 / (1 + Math.exp(-o[3])) };
  }
  function throwSim(p, x, keep) {
    const { w, tr } = throwPlan(p, x), q = liftPose(x), path = keep ? [q.slice()] : null;
    let t = 0, prev = fk(q).g, g = prev;
    while (t < tr) {
      const ramp = Math.min(1, t / 0.12);
      for (let j = 0; j < 3; j++) q[j] += w[j] * ramp * TDT;
      t += TDT; prev = g; g = fk(q).g;
      if (keep) path.push(q.slice());
    }
    const vx = (g.x - prev.x) / TDT, vy = (g.y - prev.y) / TDT;
    // shaping signal: where the can's bottom would pass the rim height on the way down
    const hb = BSZ / 2, yT = BIN.h + hb, a = -GRAV / 2, cc = g.y - yT, disc = vy * vy - 4 * a * cc;
    let miss;
    if (disc >= 0) miss = Math.abs(g.x + vx * (-vy - Math.sqrt(disc)) / (2 * a) - BIN.c);
    else { const tf = (-vy - Math.sqrt(Math.max(0, vy * vy - 4 * a * (g.y - hb)))) / (2 * a); miss = Math.abs(g.x + vx * Math.max(0, tf) - BIN.c) + 1; }
    // the real outcome comes from simulating the flight with solid bin walls
    const fl = flight({ x: g.x, y: g.y, vx, vy }, keep);
    return { miss, inside: fl.inside, rel: { x: g.x, y: g.y, vx, vy }, path, fly: fl.path };
  }

  // the bin's walls are solid: the can bounces off them instead of passing through
  const WALL = 0.05;
  const binWalls = () => [[BIN.c - BIN.w / 2 - WALL, BIN.c - BIN.w / 2], [BIN.c + BIN.w / 2, BIN.c + BIN.w / 2 + WALL]];
  function flight(c, keep) {
    const hb = BSZ / 2, walls = binWalls(), SUB = 4, h = TDT / SUB, path = keep ? [] : null;
    let { x, y, vx, vy } = c, ang = 0, spin = -vx * 2, still = 0;
    for (let k = 0; k < 360; k++) {
      let touch = false;
      for (let s = 0; s < SUB; s++) {
        vy -= GRAV * h; x += vx * h; y += vy * h; ang += spin * h;
        for (const [w0, w1] of walls) {
          const ox = Math.min(x + hb, w1) - Math.max(x - hb, w0), oy = Math.min(y + hb, BIN.h) - Math.max(y - hb, 0);
          if (ox <= 0 || oy <= 0) continue;
          touch = true;
          if (oy < ox && y > BIN.h) { y += oy; if (vy < 0) vy = -vy * 0.3; vx = vx * 0.8 + Math.sign(x - (w0 + w1) / 2 || 1) * 4 * h; }   // on the rim: tips off
          else { const dir = x < (w0 + w1) / 2 ? -1 : 1; x += dir * ox; if (vx * dir < 0) vx = -vx * 0.35; }  // hit the side
        }
        if (y < hb) { y = hb; touch = true; if (vy < 0) vy = Math.abs(vy) < 0.4 ? 0 : -vy * 0.3; vx *= 0.85; }
        if (touch) { spin *= 0.9; const q = Math.round(ang / (Math.PI / 2)) * Math.PI / 2; ang += (q - ang) * 0.25; }
      }
      if (keep) path.push({ x, y, a: ang });
      still = touch && Math.hypot(vx, vy) < 0.05 ? still + 1 : 0;
      if (still > 6 || Math.abs(x) > 3.2) break;
    }
    const [[, l], [r]] = walls;
    return { path, inside: x > l && x < r && y < BIN.h };
  }
  const throwReward = (p, x) => { const s = throwSim(p, x); return -Math.min(s.miss, 4) + (s.inside ? 0.5 : 0); };

  function ThrowES(seed) {
    const r = rng(seed || 3), NPT = 12;
    const w = Array.from({ length: NPT }, () => gauss(r) * 0.6);
    const m = new Array(NPT).fill(0), v = new Array(NPT).fill(0);
    let gen = 0;
    const pop = 10, tasks = 6;
    function step() {
      // stratified spots so every generation sees the whole table; step size shrinks as it learns
      const xs = Array.from({ length: tasks }, (_, i) => TRASH.lo + (i + r()) / tasks * (TRASH.hi - TRASH.lo));
      const sigma = 0.25 * Math.max(0.3, 0.99 ** gen), lr = 0.06 * Math.max(0.15, 0.985 ** gen);
      const score = wt => xs.reduce((s, x) => s + throwReward(wt, x), 0) / tasks;
      const eps = [], R = [];
      for (let k = 0; k < pop; k++) {
        const e = Array.from({ length: NPT }, () => gauss(r));
        eps.push(e); R.push([score(w.map((x, i) => x + sigma * e[i])), score(w.map((x, i) => x - sigma * e[i]))]);
      }
      const flat = R.flat(), idx = flat.map((_, i) => i).sort((a, b) => flat[a] - flat[b]), rank = new Array(flat.length);
      idx.forEach((k, i) => (rank[k] = i / (flat.length - 1) - 0.5));
      gen++;
      for (let i = 0; i < NPT; i++) {
        let g = 0; for (let k = 0; k < pop; k++) g += (rank[2 * k] - rank[2 * k + 1]) * eps[k][i];
        g /= pop * sigma;
        m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g;
        w[i] += lr * (m[i] / (1 - 0.9 ** gen)) / (Math.sqrt(v[i] / (1 - 0.999 ** gen)) + 1e-8);
      }
      return score(w);
    }
    return { w, step, get gen() { return gen; } };
  }

  // the reach policy for this task practises on trash positions
  const trashTarget = r => ({ x: sampleTrash(r), y: BSZ / 2 });

  // fraction of n evenly spaced trash spots that are picked up AND land in the bin
  function cleanSuccess(reachW, throwW, n) {
    let ok = 0;
    const r = rng(11);
    for (let i = 0; i < n; i++) {
      const x = TRASH.lo + (i + 0.5) / n * (TRASH.hi - TRASH.lo), t = { x, y: BSZ / 2 };
      const res = rollout(reachW, sampleStart(r), t, true), g = fk(res.path[T - 1]).g;
      if (Math.hypot(g.x - t.x, g.y - t.y) < 0.08 && throwSim(throwW, x).inside) ok++;
    }
    return ok / n;
  }

  root.RL = { L, SH, DT, T, fk, act, rollout, ES, rng, sampleTarget, sampleStart, successRate,
    BIN, WALL, TRASH, BSZ, GRAV, TDT, flight, sampleTrash, ik, liftPose, throwSim, ThrowES, trashTarget, cleanSuccess };
})(typeof window !== 'undefined' ? window : globalThis);

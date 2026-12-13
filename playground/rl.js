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

  // w is a PPO policy network (uses its mean) or the 39 weights of the linear ES policy
  function act(w, q, t) {
    if (w.act) return w.act(q, t);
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
  // the bin sits beyond the arm's reach (about 2.17 m), so the can has to be thrown, not carried in
  const BIN = { w: 0.7, h: 0.34, c: -2.7 }, TRASH = { lo: 0.5, hi: 1.8 }, BSZ = 0.2, GRAV = 9.8, TDT = 1 / 60;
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

  // a throw policy maps where the trash was picked up to three joint speeds and a release time.
  // p is the PPO policy network (uses its mean), {o} for one sampled action, or the old 12-weight quadratic
  function throwPlan(p, x) {
    const c = trashCtx(x);
    const o = p.o || (p.mean ? p.mean(c) : [0, 1, 2, 3].map(k => p[3 * k] + p[3 * k + 1] * c + p[3 * k + 2] * c * c));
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
  // one physics tick for a loose can (x, y, vx, vy, a, spin): gravity, the bin's walls and the table.
  // Returns true if it touched something.
  function canSub(c, h, walls) {
    const hb = BSZ / 2; let touch = false;
    c.vy -= GRAV * h; c.x += c.vx * h; c.y += c.vy * h; c.a += c.spin * h;
    for (const [w0, w1] of walls) {
      const ox = Math.min(c.x + hb, w1) - Math.max(c.x - hb, w0), oy = Math.min(c.y + hb, BIN.h) - Math.max(c.y - hb, 0);
      if (ox <= 0 || oy <= 0) continue;
      touch = true;
      if (oy < ox && c.y > BIN.h) { c.y += oy; if (c.vy < 0) c.vy = -c.vy * 0.3; c.vx = c.vx * 0.8 + Math.sign(c.x - (w0 + w1) / 2 || 1) * 4 * h; }   // on the rim: tips off
      else { const dir = c.x < (w0 + w1) / 2 ? -1 : 1; c.x += dir * ox; if (c.vx * dir < 0) c.vx = -c.vx * 0.35; }  // hit the side
    }
    if (c.y < hb) { c.y = hb; touch = true; if (c.vy < 0) c.vy = Math.abs(c.vy) < 0.4 ? 0 : -c.vy * 0.3; c.vx *= 0.85; }
    if (touch) { c.spin *= 0.9; const q = Math.round(c.a / (Math.PI / 2)) * Math.PI / 2; c.a += (q - c.a) * 0.25; }
    return touch;
  }
  const inBin = c => { const [[, l], [r]] = binWalls(); return c.x > l && c.x < r && c.y < BIN.h; };
  function flight(c0, keep) {
    const walls = binWalls(), SUB = 4, h = TDT / SUB, path = keep ? [] : null;
    const c = { x: c0.x, y: c0.y, vx: c0.vx, vy: c0.vy, a: 0, spin: -c0.vx * 2 };
    let still = 0;
    for (let k = 0; k < 360; k++) {
      let touch = false;
      for (let s = 0; s < SUB; s++) touch = canSub(c, h, walls) || touch;
      if (keep) path.push({ x: c.x, y: c.y, a: c.a });
      still = touch && Math.hypot(c.vx, c.vy) < 0.05 ? still + 1 : 0;
      if (still > 6 || Math.abs(c.x) > 4.2) break;
    }
    return { path, inside: inBin(c) };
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

  // ---- PPO for the throw: a small tanh MLP outputs the mean of a Gaussian over the four throw
  // settings, a second MLP estimates the value (expected reward) of each trash spot.
  function MLP(sizes, r, outScale) {
    const L = [];
    for (let i = 0; i + 1 < sizes.length; i++) {
      const n = sizes[i], m = sizes[i + 1], sc = (i + 2 === sizes.length ? outScale : 1) / Math.sqrt(n);
      L.push({ n, m, W: Float64Array.from({ length: n * m }, () => gauss(r) * sc), b: new Float64Array(m),
        gW: new Float64Array(n * m), gb: new Float64Array(m) });
    }
    function forward(x) {
      const acts = [x];
      L.forEach((l, i) => {
        const inp = acts[i], out = new Array(l.m);
        for (let k = 0; k < l.m; k++) { let z = l.b[k]; for (let j = 0; j < l.n; j++) z += l.W[k * l.n + j] * inp[j]; out[k] = i + 1 < L.length ? Math.tanh(z) : z; }
        acts.push(out);
      });
      return acts;
    }
    function backward(acts, g) {
      for (let i = L.length - 1; i >= 0; i--) {
        const l = L[i], inp = acts[i], gi = new Array(l.n).fill(0);
        for (let k = 0; k < l.m; k++) {
          l.gb[k] += g[k];
          for (let j = 0; j < l.n; j++) { l.gW[k * l.n + j] += g[k] * inp[j]; gi[j] += g[k] * l.W[k * l.n + j]; }
        }
        if (i > 0) g = gi.map((v, j) => v * (1 - inp[j] * inp[j]));
      }
    }
    const params = () => L.flatMap(l => [[l.W, l.gW], [l.b, l.gb]]);
    return { forward, backward, params, out: x => forward(x).at(-1) };
  }
  function Adam(pairs, lr) {  // lr: a number or a function returning the current step size
    const st = pairs.map(([p]) => [new Float64Array(p.length), new Float64Array(p.length)]);
    let t = 0;
    return () => {
      t++;
      const a = typeof lr === 'function' ? lr() : lr;
      pairs.forEach(([p, g], i) => {
        const [m, v] = st[i];
        for (let k = 0; k < p.length; k++) {
          m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
          p[k] -= a * (m[k] / (1 - 0.9 ** t)) / (Math.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8); g[k] = 0;
        }
      });
    };
  }
  function ThrowPPO(seed, opt = {}) {
    const r = rng(seed || 3), A = 4, H = 32, N = opt.N || 64, EPOCHS = opt.epochs || 10, CLIP = 0.2;
    const LR = opt.lr || 3e-3, DECAY = opt.decay || 0.995, FLOOR = opt.floor || 0.3;
    const pi = MLP([1, H, H, A], r, 0.1), vf = MLP([1, H, 1], r, 0.1);
    const logstd = new Float64Array(A).fill(-0.3), glogstd = new Float64Array(A);
    // the policy's step size shrinks as it learns so a good throw is not unlearned
    const optPi = Adam([...pi.params(), [logstd, glogstd]], () => LR * Math.max(FLOOR, DECAY ** upd)), optV = Adam(vf.params(), 1e-2);
    const policy = { mean: c => pi.out([c]) };
    let gen = 0, upd = 0;
    // canPick(x), if given, says whether the arm actually picks up trash at x: you can only practise
    // throwing a can you are holding, so spots it cannot pick up yet are left out of the batch
    function step(canPick) {
      // a batch of throws from trash spots spread over the whole table
      const B = [];
      for (let i = 0; i < N; i++) {
        const x = TRASH.lo + (i + r()) / N * (TRASH.hi - TRASH.lo);
        if (canPick && !canPick(x)) continue;
        const c = trashCtx(x), mu = pi.out([c]);
        const a = mu.map((m, k) => m + Math.exp(logstd[k]) * gauss(r));
        let lp = 0; for (let k = 0; k < A; k++) lp += -((a[k] - mu[k]) ** 2) / (2 * Math.exp(2 * logstd[k])) - logstd[k];
        B.push({ c, a, lp, ret: throwReward({ o: a }, x) });
      }
      gen++;
      const M = B.length;
      if (M < 4) return null;   // nothing in hand to learn from yet
      upd++;
      // advantage = reward minus the value net's estimate, normalised over the batch
      B.forEach(b => (b.adv = b.ret - vf.out([b.c])[0]));
      const mean = B.reduce((s, b) => s + b.adv, 0) / M, sd = Math.sqrt(B.reduce((s, b) => s + (b.adv - mean) ** 2, 0) / M) + 1e-8;
      B.forEach(b => (b.adv = (b.adv - mean) / sd));
      for (let e = 0; e < EPOCHS; e++) {
        for (const b of B) {
          const acts = pi.forward([b.c]), mu = acts.at(-1);
          let lp = 0; for (let k = 0; k < A; k++) lp += -((b.a[k] - mu[k]) ** 2) / (2 * Math.exp(2 * logstd[k])) - logstd[k];
          const ratio = Math.exp(lp - b.lp);
          // clipped surrogate: only push while the ratio is inside [1-ε, 1+ε] in the helpful direction
          if ((b.adv > 0 && ratio < 1 + CLIP) || (b.adv < 0 && ratio > 1 - CLIP)) {
            const coef = -ratio * b.adv / M, g = new Array(A);
            for (let k = 0; k < A; k++) {
              const s2 = Math.exp(2 * logstd[k]), d = b.a[k] - mu[k];
              g[k] = coef * d / s2; glogstd[k] += coef * (d * d / s2 - 1);
            }
            pi.backward(acts, g);
          }
          const va = vf.forward([b.c]); vf.backward(va, [(va.at(-1)[0] - b.ret) / M]);
        }
        optPi(); optV();
        for (let k = 0; k < A; k++) logstd[k] = Math.max(-3, Math.min(0.5, logstd[k]));
      }
      return B.reduce((s, b) => s + b.ret, 0) / M;
    }
    return { w: policy, step, get gen() { return gen; }, logstd };
  }

  // ---- PPO for reaching: every step the policy network sees the error to the target and the
  // arm's pose, and outputs a Gaussian over the three joint speeds. Advantages come from GAE.
  function obs(q, t) {
    const f = fk(q), o = feats(q, t).slice(0, 12);
    o.push(t.x - f.g.x, t.y - f.g.y);
    for (let i = 0; i < 3; i++) o.push(Math.sin(f.a[i]), Math.cos(f.a[i]));
    return o;
  }
  const clampV = a => a.map(v => Math.max(-VMAX, Math.min(VMAX, v)));
  function ReachPPO(seed, targetFn, opt = {}) {
    const tgt = targetFn || sampleTarget, r = rng(seed || 7), A = 3, H = 32;
    const EPS = opt.episodes || 8, EPOCHS = opt.epochs || 6, MB = 120, CLIP = 0.2, GAM = 0.99, LAM = 0.95;
    const pi = MLP([20, H, H, A], r, 0.1), vf = MLP([21, H, H, 1], r, 0.1);
    const logstd = new Float64Array(A).fill(opt.std0 ?? -0.2), glogstd = new Float64Array(A);
    let gen = 0;
    const optPi = Adam([...pi.params(), [logstd, glogstd]], () => (opt.lr || 1e-3) * Math.max(0.3, 0.995 ** gen));
    const optV = Adam(vf.params(), opt.vlr || 3e-3);
    const policy = { act: (q, t) => clampV(pi.out(obs(q, t))) };
    const logp = (a, mu) => { let s = 0; for (let k = 0; k < A; k++) s += -((a[k] - mu[k]) ** 2) / (2 * Math.exp(2 * logstd[k])) - logstd[k]; return s; };
    function step() {
      const B = [];
      let total = 0;
      for (let e = 0; e < EPS; e++) {
        const q = sampleStart(r), t = tgt(r), ep = [];
        for (let k = 0; k < T; k++) {
          const o = obs(q, t), mu = pi.out(o), a = mu.map((m, j) => m + Math.exp(logstd[j]) * gauss(r)), ac = clampV(a);
          for (let j = 0; j < 3; j++) q[j] += ac[j] * DT;
          const g = fk(q).g, d = Math.hypot(g.x - t.x, g.y - t.y);
          const rew = -(d + 0.01 * (ac[0] * ac[0] + ac[1] * ac[1] + ac[2] * ac[2]));
          const vo = o.concat(k / T);
          ep.push({ o, vo, a, lp: logp(a, mu), rew, v: vf.out(vo)[0] });
          total += rew;
        }
        // generalised advantage estimation, backwards through the episode
        let adv = 0;
        for (let k = T - 1; k >= 0; k--) {
          const nv = k + 1 < T ? ep[k + 1].v : 0, delta = ep[k].rew + GAM * nv - ep[k].v;
          adv = delta + GAM * LAM * adv; ep[k].adv = adv; ep[k].ret = adv + ep[k].v;
        }
        B.push(...ep);
      }
      const n = B.length, mean = B.reduce((s, b) => s + b.adv, 0) / n, sd = Math.sqrt(B.reduce((s, b) => s + (b.adv - mean) ** 2, 0) / n) + 1e-8;
      B.forEach(b => (b.nadv = (b.adv - mean) / sd));
      for (let e = 0; e < EPOCHS; e++) {
        for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [B[i], B[j]] = [B[j], B[i]]; }
        for (let s0 = 0; s0 < n; s0 += MB) {
          const mb = B.slice(s0, s0 + MB), m = mb.length;
          for (const b of mb) {
            const acts = pi.forward(b.o), mu = acts.at(-1), ratio = Math.exp(logp(b.a, mu) - b.lp);
            if ((b.nadv > 0 && ratio < 1 + CLIP) || (b.nadv < 0 && ratio > 1 - CLIP)) {
              const coef = -ratio * b.nadv / m, g = new Array(A);
              for (let k = 0; k < A; k++) { const s2 = Math.exp(2 * logstd[k]), d = b.a[k] - mu[k]; g[k] = coef * d / s2; glogstd[k] += coef * (d * d / s2 - 1); }
              pi.backward(acts, g);
            }
            const va = vf.forward(b.vo); vf.backward(va, [(va.at(-1)[0] - b.ret) / m]);
          }
          optPi(); optV();
          for (let k = 0; k < A; k++) logstd[k] = Math.max(-3, Math.min(0.5, logstd[k]));
        }
      }
      gen++;
      return total / (EPS * T);
    }
    return { w: policy, step, get gen() { return gen; }, rng: r, logstd };
  }

  // ---- End-to-end clean-up: ONE policy controls the whole thing, every step at 30 Hz.
  // It sees the arm's pose and speed, whether it holds the can, where the can and the bin are,
  // and outputs three joint speeds plus a gripper event (grab when empty, let go when holding).
  // Reward: get closer to the can, +1 for picking it up, while holding get closer to a release
  // that would land in the bin, +5 if the can ends up in the bin. The shaping terms are
  // differences of a potential, so they guide exploration without changing what is best.
  const E2E = { T: 150, VM: 6, NO: 19, HOLD_R: 0.13, JERK: 0.1, GRAB_V: 1, SHARP: 0, TIME: 0, CAN_R: 0.09, SUB: 6 };
  function e2eObs(s) {
    const f = fk(s.q), g = f.g, o = [];
    for (let i = 0; i < 3; i++) o.push(Math.sin(f.a[i]), Math.cos(f.a[i]));
    for (let j = 0; j < 3; j++) o.push(s.qd[j] / E2E.VM);
    o.push(s.hold ? 1 : 0, s.hold ? 0 : s.can.x - g.x, s.hold ? 0 : s.can.y - g.y, BIN.c - g.x, BIN.h + 0.25 - g.y, s.vg.x / 6, s.vg.y / 6, s.t / E2E.T, s.hold ? 0 : s.can.vx / 6, s.hold ? 0 : s.can.vy / 6);
    return o;
  }
  // where the can would land (horizontally) if let go now: bottom passing the rim height, else the floor
  function landingMiss(g, v) {
    const hb = BSZ / 2, a = -GRAV / 2;
    let disc = v.y * v.y - 4 * a * (g.y - (BIN.h + hb));
    if (disc >= 0) return Math.abs(g.x + v.x * (-v.y - Math.sqrt(disc)) / (2 * a) - BIN.c);
    disc = Math.max(0, v.y * v.y - 4 * a * (g.y - hb));
    return Math.abs(g.x + v.x * Math.max(0, (-v.y - Math.sqrt(disc)) / (2 * a)) - BIN.c) + 0.5;
  }
  function e2eReset(x, q0) {
    const q = q0.slice();
    return { q, qd: [0, 0, 0], vg: { x: 0, y: 0 }, hold: false, can: { x, y: BSZ / 2, a: 0, vx: 0, vy: 0, spin: 0 }, t: 0, done: false, m: 0, out: null, still: 0 };
  }
  // one control step; u: raw joint actions (squashed by tanh), ev: 1 = gripper closed, 0 = open. Returns the reward.
  // the forearm and the wrist/gripper are capsules; a can they run into gets pushed, or kicked flying
  const ARM_PARTS = [['p1', 'p2', 0.05], ['p2', 'g', 0.03]];
  function bump(c, fa, fb, h) {
    const R = E2E.CAN_R; let hit = 0;
    for (const [ka, kb, rad] of ARM_PARTS) {
      const A = fb[ka], B = fb[kb], ex = B.x - A.x, ey = B.y - A.y;
      const t = Math.max(0, Math.min(1, ((c.x - A.x) * ex + (c.y - A.y) * ey) / (ex * ex + ey * ey)));
      const px = A.x + ex * t, py = A.y + ey * t, dx = c.x - px, dy = c.y - py, d = Math.hypot(dx, dy);
      if (d >= R + rad || d < 1e-9) continue;
      const nx = dx / d, ny = dy / d;
      // velocity of the touching point on the arm
      const A0 = fa[ka], B0 = fa[kb], vx = (px - (A0.x + (B0.x - A0.x) * t)) / h, vy = (py - (A0.y + (B0.y - A0.y) * t)) / h;
      c.x = px + nx * (R + rad); c.y = Math.max(BSZ / 2, py + ny * (R + rad));
      const rvx = c.vx - vx, rvy = c.vy - vy, vn = rvx * nx + rvy * ny;
      if (vn < 0) {
        c.vx -= 1.5 * vn * nx; c.vy -= 1.5 * vn * ny;            // bounces off the arm (restitution 0.5)
        const vt = -rvx * ny + rvy * nx;
        c.vx += 0.3 * vt * ny; c.vy -= 0.3 * vt * nx; c.spin -= vt * 4;   // a glancing blow sets it spinning
        hit = Math.max(hit, -vn);
      }
    }
    return hit;
  }
  function e2eStep(s, u, ev, keep) {
    const g0 = fk(s.q).g, q0 = s.q.slice();
    let jerk = 0;
    for (let j = 0; j < 3; j++) { const v = E2E.VM * Math.tanh(u[j]); jerk += (v - s.qd[j]) ** 2; s.qd[j] = v; s.q[j] += v * DT; }
    const g = fk(s.q).g;
    s.vg = { x: (g.x - g0.x) / DT, y: (g.y - g0.y) / DT };
    let r = -0.003 * (s.qd[0] ** 2 + s.qd[1] ** 2 + s.qd[2] ** 2) / (E2E.VM ** 2);
    if (s.t > 0) r -= E2E.JERK * jerk / (E2E.VM ** 2);           // shaking: joint speeds that jump from one step to the next
    if (g.y < 0.03) r -= 0.05;                                   // don't plough through the table
    if (!s.hold) {
      const c = s.can, d0 = Math.hypot(g0.x - c.x, g0.y - c.y);
      // it can close on the can only when it ends the step at the can, moving gently relative to it
      if (ev && Math.hypot(g.x - c.x, g.y - c.y) < E2E.HOLD_R && Math.hypot(s.vg.x - c.vx, s.vg.y - c.vy) < E2E.GRAB_V) {
        s.hold = true; r += 1; s.m = landingMiss(g, s.vg); s.out = { pick: true };
        r += 2 * (d0 - Math.hypot(g.x - c.x, g.y - c.y));
      } else {
        // otherwise the arm moves through the step in small slices, shoving the can wherever it touches it
        const walls = binWalls(), n = E2E.SUB, h = DT / n;
        let fa = fk(q0), touch = false;
        for (let k = 1; k <= n; k++) {
          const fb = fk(q0.map((v, j) => v + (s.q[j] - v) * k / n));
          touch = canSub(c, h, walls) || touch;
          bump(c, fa, fb, h); fa = fb;
        }
        const d1 = Math.hypot(g.x - c.x, g.y - c.y);
        r += 2 * (d0 - d1) + E2E.SHARP * (Math.exp(-d1 * d1 / 0.01) - Math.exp(-d0 * d0 / 0.01)) - E2E.TIME;
        // a kicked can that comes to rest in the bin, or out of reach, ends the round
        s.still = touch && Math.hypot(c.vx, c.vy) < 0.05 ? s.still + 1 : 0;
        const gone = Math.hypot(c.x - SH.x, c.y - SH.y) > L[0] + L[1] + L[2] - 0.05 || Math.abs(c.x) > 4.2;
        if (inBin(c) && s.still > 3) { s.done = true; r -= 1; s.out = { pick: false, kickedIn: true }; }
        else if (gone && (s.still > 3 || Math.abs(c.x) > 4.2)) { s.done = true; r -= 1; s.out = { pick: false, lost: true }; }
      }
    } else {
      s.can = { x: g.x, y: g.y, a: 0, vx: s.vg.x, vy: s.vg.y, spin: 0 };
      const m = landingMiss(g, s.vg);
      r += 1.5 * (s.m - m); s.m = m;
      if (!ev) {                                                  // the gripper opens: the can flies on its own
        const fl = flight({ x: g.x, y: g.y, vx: s.vg.x, vy: s.vg.y }, keep), end = keep ? fl.path.at(-1) : null;
        s.hold = false; s.done = true;
        s.out = { pick: true, inside: fl.inside, miss: m, fly: fl.path, rel: s.t };
        r += fl.inside ? 5 : -0.5 * Math.min(m, 3);
      }
    }
    s.t++;
    if (!s.done && s.t >= E2E.T) {
      s.done = true;
      if (!s.out) { if (inBin(s.can)) { r -= 1; s.out = { pick: false, kickedIn: true }; } else s.out = { pick: false, d: Math.hypot(g.x - s.can.x, g.y - s.can.y) }; }
      else if (s.hold) { r -= 1; s.out = { pick: true, inside: false, held: true, miss: s.m }; }
    }
    return r;
  }
  function E2EPPO(seed, opt = {}) {
    // four Gaussian actions: three joint speeds (squashed by tanh) and the gripper, closed when above 0;
    // as the noise shrinks with training, what it does while learning and while running become the same
    const r = rng(seed || 5), A = 4, H = opt.H || 48;
    const EPS = opt.episodes || 24, EPOCHS = opt.epochs || 5, MB = 256, CLIP = 0.2, GAM = 0.99, LAM = 0.95;
    const pi = MLP([E2E.NO, H, H, A], r, 0.1), vf = MLP([E2E.NO, H, H, 1], r, 0.1);
    pi.params().at(-1)[0][3] = opt.gripBias ?? 0;             // the gripper starts out half open, half closed
    const logstd = new Float64Array(A).fill(opt.std0 ?? -0.5), glogstd = new Float64Array(A);
    let gen = 0;
    const optPi = Adam([...pi.params(), [logstd, glogstd]], () => (opt.lr || 1e-3) * Math.max(0.3, 0.997 ** gen));
    const optV = Adam(vf.params(), opt.vlr || 2e-3);
    const policy = { act: s => { const o = pi.out(e2eObs(s)); return { u: o.slice(0, 3), ev: o[3] > 0 ? 1 : 0 }; } };
    const logp = (u, out) => { let l = 0; for (let k = 0; k < A; k++) l += -((u[k] - out[k]) ** 2) / (2 * Math.exp(2 * logstd[k])) - logstd[k]; return l; };
    function step() {
      const B = []; let total = 0, ins = 0;
      for (let e = 0; e < EPS; e++) {
        const s = e2eReset(sampleTrash(r), sampleStart(r)), ep = [];
        while (!s.done) {
          const o = e2eObs(s), out = pi.out(o);
          const u = out.map((m, k) => m + Math.exp(logstd[k]) * gauss(r));
          const lp = logp(u, out), rew = e2eStep(s, u, u[3] > 0 ? 1 : 0, false);
          ep.push({ o, u, lp, rew, v: vf.out(o)[0] }); total += rew;
        }
        if (s.out && s.out.inside) ins++;
        let adv = 0;
        for (let k = ep.length - 1; k >= 0; k--) {
          const nv = k + 1 < ep.length ? ep[k + 1].v : 0, delta = ep[k].rew + GAM * nv - ep[k].v;
          adv = delta + GAM * LAM * adv; ep[k].adv = adv; ep[k].ret = adv + ep[k].v;
        }
        B.push(...ep);
      }
      const n = B.length, mean = B.reduce((a, b) => a + b.adv, 0) / n, sd = Math.sqrt(B.reduce((a, b) => a + (b.adv - mean) ** 2, 0) / n) + 1e-8;
      B.forEach(b => (b.nadv = (b.adv - mean) / sd));
      for (let e = 0; e < EPOCHS; e++) {
        for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [B[i], B[j]] = [B[j], B[i]]; }
        for (let s0 = 0; s0 < n; s0 += MB) {
          const mb = B.slice(s0, s0 + MB), m = mb.length;
          for (const b of mb) {
            const acts = pi.forward(b.o), out = acts.at(-1), ratio = Math.exp(logp(b.u, out) - b.lp);
            if ((b.nadv > 0 && ratio < 1 + CLIP) || (b.nadv < 0 && ratio > 1 - CLIP)) {
              const coef = -ratio * b.nadv / m, g = new Array(A);
              for (let k = 0; k < A; k++) { const s2 = Math.exp(2 * logstd[k]), d = b.u[k] - out[k]; g[k] = coef * d / s2; glogstd[k] += coef * (d * d / s2 - 1); }
              pi.backward(acts, g);
            }
            const va = vf.forward(b.o); vf.backward(va, [(va.at(-1)[0] - b.ret) / m]);
          }
          optPi(); optV();
          for (let k = 0; k < A; k++) logstd[k] = Math.max(-2.5, Math.min(0.5, logstd[k]));
          // the gripper's noise follows a schedule instead: it shrinks so the network itself must
          // decide when to let go, rather than leaning on lucky noise that is gone when it just runs
          logstd[3] = Math.max(-2.5, -0.5 - gen / (opt.gripDecay || 400));
        }
      }
      gen++;
      return { reward: total / EPS, inside: ins / EPS };
    }
    // weights as plain arrays, so a copy of the policy can run elsewhere (another thread, a recording)
    const snapshot = () => pi.params().map(([p]) => Array.from(p));
    return { w: policy, step, get gen() { return gen; }, logstd, snapshot };
  }
  // a policy that only runs (no training), built from a snapshot
  function E2EPolicy(snap, H = 48) {
    const pi = MLP([E2E.NO, H, H, 4], rng(1), 0.1);
    pi.params().forEach(([p], i) => p.set(snap[i]));
    return { act: s => { const o = pi.out(e2eObs(s)); return { u: o.slice(0, 3), ev: o[3] > 0 ? 1 : 0 }; } };
  }
  // run the policy deterministically for one episode; with keep, record every frame
  function e2eRollout(policy, x, q0, keep) {
    const s = e2eReset(x, q0), frames = keep ? [{ q: s.q.slice(), can: { ...s.can }, hold: false }] : null;
    while (!s.done) {
      const { u, ev } = policy.act(s); e2eStep(s, u, ev, keep);
      if (keep) frames.push({ q: s.q.slice(), can: { ...s.can }, hold: s.hold });
    }
    return { out: s.out, frames, q: s.q };
  }
  function e2eSuccess(policy, n) {
    const r = rng(11); let pick = 0, ins = 0;
    for (let i = 0; i < n; i++) {
      const x = TRASH.lo + (i + 0.5) / n * (TRASH.hi - TRASH.lo), o = e2eRollout(policy, x, sampleStart(r), false).out;
      if (o.pick) pick++; if (o.inside) ins++;
    }
    return { pick: pick / n, inside: ins / n };
  }

  // the reach policy for this task practises on trash positions
  const trashTarget = r => ({ x: sampleTrash(r), y: BSZ / 2 });

  // does the reach policy pick up trash at x, starting from a random pose?
  function canPick(reachW, x, r) {
    const t = { x, y: BSZ / 2 }, res = rollout(reachW, sampleStart(r), t, true), g = fk(res.path[T - 1]).g;
    return Math.hypot(g.x - t.x, g.y - t.y) < 0.08;
  }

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
    BIN, WALL, TRASH, BSZ, GRAV, TDT, flight, sampleTrash, ik, liftPose, throwSim, ThrowES, ThrowPPO, ReachPPO, trashTarget, canPick, cleanSuccess,
    E2E, e2eObs, e2eReset, e2eStep, E2EPPO, E2EPolicy, e2eRollout, e2eSuccess };
})(typeof window !== 'undefined' ? window : globalThis);

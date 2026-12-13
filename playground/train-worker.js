// Trains the end-to-end clean-up policy off the main thread, so the page stays smooth.
// Messages in: {cmd:'start', seed}, {cmd:'train', n} (n generations, then report),
// {cmd:'run', on} (train nonstop). Out, after each report: {gen, rate, pick, snap}, where snap is
// a copy of the weights the page loads into the policy it shows on screen.
// same version tag as the page, so the page and the trainer never run different copies of rl.js
importScripts('rl.js' + location.search);
let L = null, running = false, timer = 0;
const report = () => { const s = RL.e2eSuccess(L.w, 20); postMessage({ gen: L.gen, rate: s.inside, pick: s.pick, snap: L.snapshot() }); };
function loop() {
  timer = 0;
  if (!L || !running) return;
  L.step(); report();
  timer = setTimeout(loop, 0);
}
onmessage = e => {
  const m = e.data;
  if (m.cmd === 'start') { L = RL.E2EPPO(m.seed); report(); }
  if (m.cmd === 'train' && L && !running) { for (let i = 0; i < m.n; i++) L.step(); report(); }
  if (m.cmd === 'run') { running = m.on; if (running && !timer) timer = setTimeout(loop, 0); }
};

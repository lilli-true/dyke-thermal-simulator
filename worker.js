// Web Worker: runs the Python solver (solver.py) in Pyodide so the page stays responsive.
importScripts('https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js');

let py = null, sim = null;

async function init() {
  postMessage({ type: 'status', msg: 'Loading Python (Pyodide)…' });
  py = await loadPyodide();
  postMessage({ type: 'status', msg: 'Loading numpy and scipy…' });
  await py.loadPackage(['numpy', 'scipy']);
  py.FS.writeFile('solver.py', await (await fetch('solver.py')).text());   // single-file solver (see SOLVER_WALKTHROUGH.md)
  sim = py.pyimport('solver');
  postMessage({ type: 'ready' });
}
const ready = init().catch(err => postMessage({ type: 'error', msg: 'Pyodide failed to load: ' + err }));

onmessage = async (e) => {
  await ready;
  if (!sim || e.data.type !== 'run') return;
  try {
    const progress = (frac, t, dt) => postMessage({ type: 'progress', frac, t, dt });
    const metaStr = sim.run_for_web(JSON.stringify(e.data.params), progress);
    const proxy = sim.get_frames();
    const pb = proxy.getBuffer();
    const frames = pb.data.slice();          // copy out of the WASM heap (Float32Array)
    pb.release(); proxy.destroy();
    postMessage({ type: 'result', meta: JSON.parse(metaStr), frames }, [frames.buffer]);
  } catch (err) {
    postMessage({ type: 'error', msg: String(err) });
  }
};

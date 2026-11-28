importScripts('https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js');
const ready=(async()=>{const py=await loadPyodide();await py.loadPackage(['numpy','scipy']);const r=await fetch('solver.py');if(!r.ok)throw Error('Cannot load solver.py');py.FS.writeFile('solver.py',await r.text());return py;})();
ready.then(()=>postMessage({ready:true})).catch(e=>postMessage({error:String(e)}));
onmessage=async({data})=>{try{const py=await ready;py.globals.set('params_json',JSON.stringify(data));const result=await py.runPythonAsync('import json\nfrom solver import simulate\njson.dumps(simulate(json.loads(params_json)))');postMessage({result:JSON.parse(result)});}catch(e){postMessage({error:String(e)});}};

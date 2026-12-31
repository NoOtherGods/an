// node render.mjs            -> all frames      node render.mjs 3 21 58.9 -> stills at those seconds
import {createRequire} from 'module';import http from 'http';import fs from 'fs';import path from 'path';
const require=createRequire('/opt/node22/lib/node_modules/');const {chromium}=require('playwright');
const root=import.meta.dirname,out=process.env.OUT||path.join(root,'frames'),FPS=30,DUR=75,args=process.argv.slice(2).map(Number);fs.mkdirSync(out,{recursive:true});
const types={'.js':'text/javascript','.html':'text/html','.json':'application/json'};
const srv=http.createServer((q,r)=>{const f=path.join(root,decodeURIComponent(q.url.split('?')[0]));fs.readFile(f,(e,b)=>{r.writeHead(e?404:200,{'content-type':types[path.extname(f)]||'application/octet-stream'});r.end(b)})}).listen(0);
await new Promise(r=>srv.on('listening',r));
const jobs=args.length?args.map(t=>[t,`still_${t}.jpg`]):Array.from({length:FPS*DUR},(_,i)=>[i/FPS,`f${String(i).padStart(5,'0')}.jpg`]).filter(j=>!fs.existsSync(path.join(out,j[1])));
let i=0;const t0=Date.now(),K=Math.min(+process.env.JOBS||4,jobs.length);
await Promise.all(Array.from({length:K},async()=>{const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});const p=await b.newPage();p.on('pageerror',e=>console.log('ERR',e.message));p.on('console',m=>/error/i.test(m.type())&&console.log(m.text().slice(0,900)));
  await p.goto(`http://localhost:${srv.address().port}/index.html?still`);await p.waitForFunction('window.ready',null,{timeout:30000});
  while(i<jobs.length){const[t,f]=jobs[i++];const tmp=path.join(out,f+'.tmp');fs.writeFileSync(tmp,Buffer.from(await p.evaluate(t=>window.frame(t),t),'base64'));fs.renameSync(tmp,path.join(out,f));if(i%150==0)console.log(i,'/',jobs.length,((Date.now()-t0)/1000).toFixed(0)+'s')}
  await b.close()}));
console.log('done',jobs.length,((Date.now()-t0)/1000).toFixed(1)+'s');srv.close();

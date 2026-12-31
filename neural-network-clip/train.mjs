// Finds a starting network where turning ONE first-row valve changes the answer, then trains it by gradient descent.
import {rng,forward,argmax,dense,WORDS} from './net.js';import fs from 'fs';
const S=[4,6,6,4],E=dense(S),cp=w=>w.map(r=>r.slice());
const probs=w=>{const h=forward(S,E,w)[3].map(v=>Math.exp(6*v));const z=h.reduce((a,b)=>a+b);return h.map(v=>v/z)};
const loss=w=>-Math.log(probs(w)[0]);
const step=(w,lr)=>{const g=w.map((r,l)=>r.map((_,k)=>{const o=r[k],e=1e-4;r[k]=o+e;const a=loss(w);r[k]=o-e;const b=loss(w);r[k]=o;return(a-b)/(2*e)}));return w.map((r,l)=>r.map((v,k)=>Math.min(1,Math.max(.04,v-lr*g[l][k]))))};
let best=null;
for(let seed=1;seed<60000;seed++){
  const r=rng(seed),w0=E.map(e=>e.map(()=>.12+.76*r()));
  const p0=probs(w0);const gap=(p,i)=>p[i]-Math.max(...p.filter((_,j)=>j!==i));if(argmax(p0)!==1||gap(p0,1)<.03)continue;
  for(let k=0;k<E[1].length;k++){
    const w1=cp(w0);const to=w0[1][k]<.5?1:.04;w1[1][k]=to;
    const p1=probs(w1);if(argmax(p1)!==2||gap(p1,2)<.03)continue;
    let w=cp(w1),snaps=[],hist=[];for(let i=0;i<60;i++){w=step(w,.05);hist.push([argmax(probs(w)),cp(w),probs(w)])}
    let mid=-1,mg=0;hist.forEach((h,i)=>{if(h[0]===3||h[0]===1){const g=gap(h[2],h[0]);if(g>mg){mg=g;mid=i}}});const end=hist[59];
    if(end[0]!==0||end[2][0]<.6||mid<0)continue;
    const sc=Math.min(gap(p0,1),gap(p1,2))+.3*Math.max(...hist.slice(0,40).map(h=>h[0]===3||h[0]===1?gap(h[2],h[0]):0));
    if(!best||sc>best.sc)best={sc,seed,twist:k,to,w0,w1,w2:hist[mid][1],w3:end[1],says:[1,2,hist[mid][0],0].map(i=>WORDS[i]),p:[p0,p1,hist[mid][2],end[2]]};
  }}
if(!best)throw'none';fs.writeFileSync('net.json',JSON.stringify(best));
console.log(best.seed,best.twist,best.to,best.w0[1][best.twist],best.says,best.p.map(p=>p.map(x=>x.toFixed(2)).join(' ')));

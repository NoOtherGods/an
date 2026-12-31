// A tiny real network. Every weight is a valve opening between 0 (shut) and 1 (open).
export function rng(seed){let a=seed>>>0;return()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296}}
export const WORDS=['time','table','hill','dream'];
// edges[l] = [[from,to],...]; edges[0] comes from the single input. w[l][k] matches edges[l][k].
export function forward(sizes,edges,w){
  let prev=[1];const out=[];
  for(let l=0;l<sizes.length;l++){
    const s=new Float64Array(sizes[l]),n=new Float64Array(sizes[l]);
    edges[l].forEach(([a,b],k)=>{s[b]+=w[l][k]*prev[a];n[b]+=1});
    let m=0;for(let j=0;j<s.length;j++){s[j]/=n[j]||1;m+=s[j]/s.length}
    const h=s.length===1?[Math.min(1,.35+s[0]*.7)]:Array.from(s,v=>1/(1+Math.exp(-16*(v-m))));
    out.push(h);prev=h;
  }
  return out;
}
export const argmax=a=>a.indexOf(Math.max(...a));
export function dense(sizes){return sizes.map((n,l)=>{const m=l?sizes[l-1]:1,e=[];for(let a=0;a<m;a++)for(let b=0;b<n;b++)e.push([a,b]);return e})}

import * as THREE from 'three';
import {mergeGeometries} from './node_modules/three/examples/jsm/utils/BufferGeometryUtils.js';
import {rng,forward,argmax,dense,WORDS} from './net.js';
const NET=await (await fetch('net.json')).json();
const W=1080,H=1920,V3=THREE.Vector3;
const GOLD='#d99a12',OX='#7a1020',INK='#15161a',GREY='#8b8f96';
const cl=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),lerp=(a,b,p)=>a+(b-a)*p;
const ez=p=>{p=cl(p);return p*p*p*(p*(p*6-15)+10)};          // glide
const R=(t,a,b)=>ez((t-a)/(b-a));
const pop=p=>{p=cl(p);const c=1.6;return p<=0?0:1+(c+1)*Math.pow(p-1,3)+c*Math.pow(p-1,2)};

/* ---------- the six networks: 1, 5, 10, 20, 100, 1000 ---------- */
const row=(n,dx)=>Array.from({length:n},(_,i)=>[(i-(n-1)/2)*dx,0]);
const grid=(a,b,d)=>{const o=[];for(let j=0;j<b;j++)for(let i=0;i<a;i++)o.push([(i-(a-1)/2)*d,(j-(b-1)/2)*d]);return o};
const near=(A,B,d)=>{const e=[];A.forEach((p,a)=>B.forEach((q,b)=>{if(Math.abs(p[0]-q[0])<d&&Math.abs(p[1]-q[1])<d)e.push([a,b])}));return e};
const defs=[
 {L:[row(1,1)],gap:4,cap:4.6,pr:.17,nr:.62,vr:.62},
 {L:[row(2,3.4),row(1,1),row(2,3.4)],gap:3.5,cap:3.6,pr:.14,nr:.55,vr:.46},
 {L:[row(3,2.7),row(4,2.5),row(3,2.7)],gap:4.2,cap:3.6,pr:.11,nr:.5,vr:.34},
 {L:[grid(2,2,3),grid(3,2,2.9),grid(3,2,2.9),grid(2,2,3)],gap:4.2,cap:3.8,pr:.09,nr:.5,vr:.3},
 {L:Array(5).fill(grid(5,4,2.3)),gap:4.4,cap:5,pr:.07,nr:.46,vr:.26,local:1},
 {L:Array(10).fill(grid(10,10,2.3)),gap:4.6,cap:9,pr:.065,nr:.5,vr:.27,local:1}];
const nets=defs.map((d,s)=>{
  const sizes=d.L.map(l=>l.length),nl=sizes.length,h=(nl-1)*d.gap,r=rng(77+s),pos=[],layer=[],off=[];
  d.L.forEach((l,i)=>{off.push(pos.length);l.forEach(([x,z])=>{pos.push(new V3(x,h/2-i*d.gap,z));layer.push(i)})});
  const edges=d.local?d.L.map((l,i)=>i?near(d.L[i-1],l,2.4):l.map((_,b)=>[0,b])):dense(sizes);
  const w=edges.map(e=>e.map(()=>s==0?.6:.12+.8*r()));
  const pipes=[];edges.forEach((e,l)=>e.forEach(([a,b],k)=>pipes.push({l,k,a:l?off[l-1]+a:-1,b:off[l]+b,t:s==0?.45:(l==0?.62:.5)+(((a*7+b*3+k)%5)-2)*(sizes[l]>1&&s>1?.055:0)})));
  sizes.at(-1)&&d.L[nl-1].forEach((_,j)=>pipes.push({l:nl,k:j,a:off[nl-1]+j,b:-2,t:.5}));
  return{...d,s,sizes,nl,h,pos,layer,off,edges,w,pipes,params:edges.reduce((n,e)=>n+e.length,0),src:new V3(0,h/2+d.cap,0),out:new V3(0,-h/2-d.cap*(s==0?.8:1),0)};
});
nets[3].w=NET.w0;
// carry each neuron on into the next, bigger network: nearest free seat
nets.slice(0,5).forEach((n,s)=>{const m=nets[s+1],used=new Set(),sx=Math.max(1,...m.pos.map(p=>p.x)),so=Math.max(1,...n.pos.map(p=>p.x));
  m.from=new Int32Array(m.pos.length).fill(-1);
  n.pos.forEach((p,i)=>{let b=-1,bd=1e9;m.pos.forEach((q,j)=>{if(used.has(j))return;const d=Math.abs(p.y-q.y)+.6*Math.abs(p.x-q.x*(s<3?1:.5))+.6*Math.abs(p.z-q.z);if(d<bd){bd=d;b=j}});used.add(b);m.from[b]=i})});

/* ---------- timing ---------- */
const GROW=[[27.3,28.6],[29.3,30.5],[31.2,32.5],[55.0,57.3],[58.2,61.2]];     // size changes
const FLOW=[[17.9,2.6],[28.3,1],[30.3,1],[32.4,1.2],[56.9,1.2],[62.6,6.2]];  // when flow enters each size, seconds to cross it
const TW=[35.9,37.6],TRAIN=[[45.6,47.4],[49.0,51.0]],LAG=.28;
export const T={GROW,FLOW,TW,TRAIN,DUR:75};
const twl=1,mix=(A,B,p)=>p<=0?A:p>=1?B:A.map((r,l)=>r.map((v,k)=>lerp(v,B[l][k],p)));
function wAt(s,t){
  if(s==0){const o=lerp(lerp(lerp(lerp(.3,1,R(t,4.7,6.3)),.1,R(t,6.8,8.3)),.75,R(t,9,10.6)),.75,0);return[[o]]}
  if(s!=3)return nets[s].w;
  if(t<TRAIN[0][0])return mix(NET.w0,NET.w1,R(t,...TW));
  return t<TRAIN[1][0]?mix(NET.w1,NET.w2,R(t,...TRAIN[0])):mix(NET.w2,NET.w3,R(t,...TRAIN[1]));
}
const cache={};
function levels(s,t){ if(s!=0&&s!=3)return cache[s]??=forward(nets[s].sizes,nets[s].edges,nets[s].w);
  const n=nets[s];return n.sizes.map((_,l)=>forward(n.sizes,n.edges,wAt(s,t-LAG*l))[l]);}
const answer=t=>WORDS[argmax(forward(nets[3].sizes,nets[3].edges,wAt(3,t-LAG*4))[3])];

/* ---------- renderer and materials ---------- */
const cv=document.getElementById('c'),ctx=cv.getContext('2d');
const gl=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});gl.setSize(W,H,false);gl.setClearColor(0xffffff);
gl.shadowMap.enabled=true;gl.shadowMap.type=THREE.PCFSoftShadowMap;
const scene=new THREE.Scene(),cam=new THREE.PerspectiveCamera(26,W/H,.5,2000);
const U={uT:{value:0},uFog:{value:new THREE.Vector2(50,90)}};
const LIT=`uniform vec2 uFog;uniform float uT;
vec3 shade(vec3 c,vec3 n,vec3 v,float gloss){vec3 L=normalize(vec3(.35,.8,.6));float d=.5+.5*dot(n,L);float s=pow(max(dot(n,normalize(L+v)),0.),60.)*gloss;return c*mix(.55,1.06,d)+s;}
vec3 fog(vec3 c,float d){return mix(c,vec3(1.),.88*smoothstep(uFog.x,uFog.y,d));}`;
const mat=(vs,fs,o={})=>new THREE.ShaderMaterial({uniforms:{...U,...(o.u||{})},vertexShader:vs,fragmentShader:LIT+fs,side:o.side??THREE.FrontSide});
const IVS=(a,b)=>`${a}varying vec3 vN,vP,vL;varying float vD;void main(){${b}vec4 p=vec4(position,1.);mat3 m=mat3(modelMatrix);vec3 n=normal;
#ifdef USE_INSTANCING
p=instanceMatrix*p;mat3 im=mat3(instanceMatrix);n=im*(n/vec3(dot(im[0],im[0]),dot(im[1],im[1]),dot(im[2],im[2])));
#endif
p=modelMatrix*p;vN=normalize(m*n);vP=p.xyz;vL=position;vec4 q=viewMatrix*p;vD=-q.z;gl_Position=projectionMatrix*q;}`;
const pipeMat=mat(IVS('attribute vec4 aF;varying vec4 vF;varying vec3 vA;','vF=aF;vA=normalize(mat3(instanceMatrix)[1]);'),`
varying vec3 vN,vP,vL,vA;varying float vD;varying vec4 vF;
void main(){vec3 v=normalize(cameraPosition-vP);vec3 q=normalize(v-vA*dot(v,vA));vec3 n=normalize(vN);float c=clamp(dot(n,q),0.,1.),s=sqrt(1.-c*c),e=max(fwidth(s),.02);
float g=.5-vL.y;                                   // 0 at the top end, 1 at the bottom
vec3 glass=mix(vec3(.965,.97,.975),vec3(.60,.62,.65),smoothstep(.55,1.,s));glass=shade(glass,n,v,.35);
float w=vF.x<.015?0.:.16+.66*vF.x;float in_=(1.-smoothstep(w-e,w+e,s))*(1.-smoothstep(vF.y-.015,vF.y,g))*step(.001,w);
float u=g*vF.z*2.2-uT*3.4;float band=.5+.5*sin(u+.6*sin(u*.5));
vec3 gold=mix(vec3(.80,.52,.03),vec3(1.,.78,.22),band*.75+.25*c);
vec3 col=mix(glass,gold,in_);col=mix(col,vec3(.48,.06,.12),vF.w*in_*.85);
gl_FragColor=vec4(fog(col,vD),1.);}`);
const solid=mat(IVS('attribute vec3 color;varying vec3 vC;','vC=color;'),`varying vec3 vN,vP,vL,vC;varying float vD;void main(){vec3 v=normalize(cameraPosition-vP),n=normalize(vN);if(!gl_FrontFacing)n=-n;gl_FragColor=vec4(fog(shade(vC,n,v,.45),vD),1.);}`,{side:THREE.DoubleSide});
const ballMat=mat(IVS('attribute vec2 aF;varying vec2 vF;','vF=aF;'),`varying vec3 vN,vP,vL;varying float vD;varying vec2 vF;
void main(){vec3 v=normalize(cameraPosition-vP),n=normalize(vN);float y=vL.y+.035*sin(vL.x*5.+uT*3.)*step(.01,vF.x);float lv=-1.05+2.0*vF.x;float e=max(fwidth(y),.01);
float f=(1.-smoothstep(lv-e,lv+e,y))*step(.005,vF.x);vec3 ink=vec3(.095,.1,.115);float rim=pow(1.-max(dot(n,v),0.),3.);
vec3 g=mix(vec3(.83,.55,.04),vec3(1.,.8,.25),.5+.5*n.y);vec3 c=mix(ink+rim*.35,g,f);c=mix(c,vec3(1.,.86,.45),vF.y*.7);
gl_FragColor=vec4(fog(shade(c,n,v,.6),vD),1.);}`);
const GRID=`varying vec3 vP;varying float vD;uniform float uLv;uniform int uAx;
float ln(vec2 p,float s,float px){vec2 q=p/s,f=fwidth(q);vec2 d=abs(fract(q-.5)-.5)/f;vec2 a=1.-smoothstep(vec2(px*.5-.5),vec2(px*.5+.5),d);a*=1.-smoothstep(.12,.4,f);return max(a.x,a.y);}
void main(){vec2 p=uAx==0?vP.xz:vP.xy;float k=floor(uLv),r=uLv-k,s=pow(3.,k);
float a=max(ln(p,s,2.6)*(1.-smoothstep(.35,.95,r)),max(ln(p,s*3.,2.6),0.));
float far=uAx==0?1.-smoothstep(uFog.y*1.0,uFog.y*2.2,vD):1.;
vec3 base=uAx==0?vec3(.985):vec3(1.);gl_FragColor=vec4(mix(base,vec3(.80,.805,.81),a*far),1.);}`;
const gvs=`varying vec3 vP;varying float vD;void main(){vec4 p=modelMatrix*vec4(position,1.);vP=p.xyz;vec4 q=viewMatrix*p;vD=-q.z;gl_Position=projectionMatrix*q;}`;
const uLv={value:0},plane=new THREE.PlaneGeometry(1,1);
const floor=new THREE.Mesh(plane,mat(gvs,GRID,{u:{uLv,uAx:{value:0}}})),wall=new THREE.Mesh(plane,mat(gvs,GRID,{u:{uLv,uAx:{value:1}}}));
floor.rotation.x=-Math.PI/2;const sh=new THREE.Mesh(plane,new THREE.ShadowMaterial({opacity:.16,transparent:true}));sh.rotation.x=-Math.PI/2;sh.receiveShadow=true;
const sun=new THREE.DirectionalLight(0xffffff,1);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);sun.shadow.radius=6;scene.add(floor,wall,sh,sun,sun.target);

const tint=(g,c)=>{g=g.index?g.toNonIndexed():g;const k=new THREE.Color().setStyle(c,THREE.LinearSRGBColorSpace),a=new Float32Array(g.attributes.position.count*3);for(let i=0;i<a.length;i+=3)k.toArray(a,i);g.setAttribute('color',new THREE.BufferAttribute(a,3));return g};
function wheelGeo(hi){const S=hi?[14,48]:[5,14],p=[tint(new THREE.TorusGeometry(1,.17,...S),OX)];
  for(let i=0;i<3;i++){const g=new THREE.CylinderGeometry(.1,.1,1,hi?12:4);g.translate(0,.5,0);g.rotateZ(i*2*Math.PI/3);p.push(tint(g,OX))}
  const hub=new THREE.CylinderGeometry(.27,.27,.34,hi?24:6);hub.rotateX(Math.PI/2);p.push(tint(hub,OX));
  const st=new THREE.CylinderGeometry(.13,.13,1,hi?16:4);st.rotateX(Math.PI/2);st.translate(0,0,-.5);p.push(tint(st,INK));
  if(hi){const d=new THREE.SphereGeometry(.12,16,12);d.translate(0,1,.14);p.push(tint(d,'#ffffff'))}
  return mergeGeometries(p)}
const collarGeo=hi=>{const p=[tint(new THREE.CylinderGeometry(1,1,1,hi?32:6),INK)];if(hi)for(const y of[-.5,.5]){const g=new THREE.CylinderGeometry(1.22,1.22,.16,32);g.translate(0,y,0);p.push(tint(g,INK))}return mergeGeometries(p)};
const inst=(g,m,n)=>{const o=new THREE.InstancedMesh(g,m,n);o.frustumCulled=false;o.castShadow=true;scene.add(o);return o};
nets.forEach((n,s)=>{const P=n.pipes.length,hi=s<4;
  const pg=new THREE.CylinderGeometry(1,1,1,hi?20:6,1,true);n.aP=new THREE.InstancedBufferAttribute(new Float32Array(P*4),4);pg.setAttribute('aF',n.aP);n.mP=inst(pg,pipeMat,P);
  n.mW=inst(wheelGeo(hi),solid,n.params);n.mC=inst(collarGeo(hi),solid,n.params);
  const bg=new THREE.SphereGeometry(1,hi?40:14,hi?28:10);n.aB=new THREE.InstancedBufferAttribute(new Float32Array(n.pos.length*2),2);bg.setAttribute('aF',n.aB);n.mB=inst(bg,ballMat,n.pos.length)});
const funnel=new THREE.Mesh(mergeGeometries([tint(new THREE.CylinderGeometry(1,.34,1,48,1,true),'#e9ebee'),tint(new THREE.TorusGeometry(1,.07,12,64).rotateX(Math.PI/2).translate(0,.5,0),INK),tint(new THREE.CylinderGeometry(.36,.36,.3,32).translate(0,-.55,0),INK)]),solid);
const spout=new THREE.Mesh(mergeGeometries([tint(new THREE.CylinderGeometry(.42,.42,.5,32),INK),tint(new THREE.CylinderGeometry(.55,.55,.14,32).translate(0,-.3,0),INK)]),solid);
funnel.castShadow=spout.castShadow=true;scene.add(funnel,spout);

/* ---------- camera: [time, focus x,y,z, visible height, turn, tilt] ---------- */
const N=nets,vy=N[0].src.y-(N[0].cap)*.45;
const KEY=[[0,.0,vy,0,4.6,.42,.12],[4.2,0,vy,0,4.0,.34,.12],[10.4,0,vy,0,4.0,.26,.12],[12.2,0,5.0,0,8,.18,.10],[17.6,0,4.9,0,8,.14,.10],[20.6,0,.4,0,7.4,.2,.12],[26.9,0,.5,0,12.5,.24,.12],
 [28.7,0,0,0,21,.22,.13],[29.3,0,0,0,21.2,.22,.13],[30.6,0,0,0,24.5,.27,.14],[31.2,0,0,0,24.7,.28,.14],[32.7,0,0,0,30,.36,.15],
 [34.6,0,0,0,30,.42,.15],[35.8,0,.2,0,25,.36,.14],[38.6,0,.2,0,24.6,.34,.14],[40.6,0,0,0,30,.42,.15],[54.4,0,0,0,30.5,.78,.16],
 [57.4,0,0,0,43,.62,.17],[58.1,0,0,0,43.3,.62,.17],[61.4,0,0,0,94,.5,.18],[75,0,0,0,92,.27,.14]];
function camAt(t){let i=0;while(i<KEY.length-2&&t>KEY[i+1][0])i++;const a=KEY[i],b=KEY[i+1],p=ez((t-a[0])/(b[0]-a[0])),o=[];for(let k=1;k<7;k++)o.push(k==4?Math.exp(lerp(Math.log(a[k]),Math.log(b[k]),p)):lerp(a[k],b[k],p));return o}

/* ---------- one frame ---------- */
const M=new THREE.Matrix4,Q=new THREE.Quaternion,Q2=new THREE.Quaternion,Y=new V3(0,1,0),Zq=new V3(0,0,1),d=new V3,X=new V3,Z=new V3,p0=new V3,sc=new V3,B=new THREE.Matrix4;
const twP=N[3].pipes.findIndex(p=>p.l==twl&&p.k==NET.twist);
export const state={};
function build(n,t,k){ // k: 0 hidden, 1 fully grown ; n.P holds live neuron positions
  const vis=k.hold>0||k.pipe>.001||k.ball>.001;for(const m of[n.mP,n.mW,n.mC,n.mB])m.visible=vis;if(!vis)return;
  const lev=levels(n.s,t),[f0,fd]=FLOW[n.s],seg=n.nl+1,front=n.s==0?(t-f0)/fd*2:(t-f0)/fd*seg,wt=wAt(n.s,t);
  const amb=n.s==0&&t<13?1:0,drain=n.s==0?R(t,12.2,14):0;
  n.pos.forEach((_,i)=>{const l=n.layer[i],on=cl((front-l-.85)/.5);const a=lev[l][i-n.off[l]];
    let fl=Math.exp(-Math.pow((front-l-1.1)*1.6,2))*.8;if(n.s==3){const x=(t-TW[0]-.5)/LAG;if(x>0&&(l>=2||i-n.off[1]==n.edges[1][NET.twist][1]&&l==1))fl=Math.max(fl,Math.exp(-Math.pow((x-l*1.6)*.55,2)))}
    if(n.s==5&&t>66)fl*=.9;
    const s=n.nr*(n.born&&n.from[i]<0?k.ball:1)*k.hold*(1+.16*fl);M.compose(n.P[i],Q.identity(),sc.set(s,s,s));n.mB.setMatrixAt(i,M);n.aB.setXY(i,Math.max(on*(.12+.8*a),n.born&&n.from[i]>=0?n.keep[n.from[i]]*(1-k.g):0),fl)});
  n.mB.instanceMatrix.needsUpdate=n.aB.needsUpdate=true;
  let j=0;n.pipes.forEach((p,i)=>{const a=p.a<0?n.S:n.P[p.a],b=p.b==-2?n.O:n.P[p.b];d.subVectors(a,b);const len=d.length();d.divideScalar(len);
    Z.copy(Zq).addScaledVector(d,-d.z).normalize();X.crossVectors(d,Z);B.makeBasis(X,d,Z);Q.setFromRotationMatrix(B);
    const r=n.pr*k.pipe;p0.addVectors(a,b).multiplyScalar(.5);M.compose(p0,Q,sc.set(r,len,r));n.mP.setMatrixAt(i,M);
    const valve=p.l<n.nl,w=valve?wt[p.l][p.k]:1,up=p.a<0?1:lev[p.l-1][p.a-n.off[p.l-1]];
    let flow=w*up,fill=cl(front-p.l,0,1);if(n.s==0){if(t<14){fill=p.l==0?1:0;flow=w*(1-drain)}}
    const x=n.s==3?(t-TW[0]-.5)/LAG-p.l*1.6:-9,hot=n.s==3&&(p.l>twl&&(p.l>2||p.a==n.off[1]+n.edges[1][NET.twist][1])||i==twP)?Math.exp(-Math.pow(x*.5,2)):0;
    n.aP.setXYZW(i,flow,fill,len,hot);
    if(valve){const spot=n.s==3?R(t,34.4,35.5)*(1-R(t,39.6,40.8)):0,tw=i==twP?1+2.2*spot:1-.62*spot,vr=n.vr*k.pipe*tw;p0.lerpVectors(a,b,p.t);
      M.compose(p0,Q,sc.set(n.pr*1.5*k.pipe*Math.sqrt(tw),n.vr*.9*k.pipe*tw,n.pr*1.5*k.pipe*Math.sqrt(tw)));n.mC.setMatrixAt(j,M);
      p0.addScaledVector(Z,n.pr+vr*.85+(i==twP?spot*1.6:0));Q2.setFromAxisAngle(Zq,-w*Math.PI*2.6);Q.multiply(Q2);M.compose(p0,Q,sc.set(vr,vr,vr));n.mW.setMatrixAt(j,M);if(i==twP)n.tw=p0.clone();j++}
  });
  n.mP.instanceMatrix.needsUpdate=n.aP.needsUpdate=n.mW.instanceMatrix.needsUpdate=n.mC.instanceMatrix.needsUpdate=true;
}
const HID={pipe:0,ball:0,hold:0};
export function draw(t){
  let s=0,p=0;GROW.forEach(([a,b],i)=>{if(t>=a){s=i+1;p=(t-a)/(b-a)}});if(s==0)p=1;p=cl(p);
  const n=N[s],o=s?N[s-1]:null,g=ez(p);
  n.born=s>0&&p<1;if(n.born){const ol=levels(o.s,t),q=FLOW[o.s],fr=(t-q[0])/q[1]*(o.s?o.nl+1:2);n.keep=o.pos.map((_,i)=>{const l=o.layer[i];return cl((fr-l-.85)/.5)*(.12+.8*ol[l][i-o.off[l]])})}const S0=o?o.src:n.src,O0=o?o.out:n.out;
  n.S=S0.clone().lerp(n.src,g);n.O=O0.clone().lerp(n.out,g);
  n.P=n.pos.map((q,i)=>!o||n.from[i]>=0?(o?o.pos[n.from[i]].clone().lerp(q,g):q):q.clone().multiplyScalar(lerp(.8,1,g)));
  N.forEach(m=>{if(m!==n&&m!==o)build(m,t,HID)});
  build(n,t,{pipe:o?R(p,.3,.95):1,ball:o?ez((p-.25)/.7):1,hold:1,g:ez((p-.2)/.8)});
  if(o){o.S=n.S;o.O=n.O;o.P=o.pos.map(q=>q);if(p<1){for(let i=0;i<n.from.length;i++)if(n.from[i]>=0)o.P[n.from[i]]=n.P[i];build(o,t,{pipe:1-R(p,.15,.75),ball:0.002,hold:0})}else build(o,t,HID)}
  const cp=[1,1.05,1.05,1.15,1.7,3],cs=s?lerp(cp[s-1],cp[s],g):1;funnel.scale.setScalar(.72*cs);funnel.position.copy(n.S).y+=.42*cs;spout.scale.setScalar(.6*cs);spout.position.copy(n.O);
  // camera and room
  const[cx,cy,cz,vh,az,el]=camAt(t),D=vh/2/Math.tan(cam.fov*Math.PI/360);
  const oy=-vh*.035;                                              // leave room up top for the counter
  cam.position.set(cx+D*Math.sin(az)*Math.cos(el),cy-oy+D*Math.sin(el),cz+D*Math.cos(az)*Math.cos(el));cam.lookAt(cx,cy-oy,cz);cam.near=D*.1;cam.far=D*12;cam.updateProjectionMatrix();cam.updateMatrixWorld();
  U.uT.value=t;const rad=s?lerp(Math.max(2,...o.pos.map(q=>q.length())),Math.max(...n.pos.map(q=>q.length())),g):2;U.uFog.value.set(D+rad*.05,D+rad*2.3+vh*.4);
  const fy=Math.min(n.O.y-1.2*cs,-6)-vh*.02;floor.position.y=fy;sh.position.y=fy+.01*vh/10;floor.scale.set(D*14,D*14,1);sh.scale.set(vh*4,vh*4,1);
  wall.scale.set(D*14,D*14,1);wall.position.z=-(vh*.55+rad+3);uLv.value=Math.log(vh/13)/Math.log(3);
  const sr=Math.max(9,vh*.75);sun.position.set(sr*.25,sr*1.6,sr*.35);const sc_=sun.shadow.camera;sc_.left=sc_.bottom=-sr;sc_.right=sc_.top=sr;sc_.near=.1;sc_.far=sr*5;sc_.updateProjectionMatrix();sh.material.opacity=.15;
  gl.render(scene,cam);ctx.globalAlpha=1;ctx.drawImage(gl.domElement,0,0,W,H);overlay(t,s,p,n);
}

/* ---------- labels, counter, sentence ---------- */
const pr=v=>{const q=v.clone().project(cam);return[(q.x+1)/2*W,(1-q.y)/2*H]};
const F=(w,s)=>`${w} ${s}px "Inter Display","Inter",sans-serif`;
const vis=(t,a,b,f=.4)=>Math.min(R(t,a,a+f),1-R(t,b-f,b));
function txt(s,x,y,font,col,al='center'){ctx.font=font;ctx.fillStyle=col;ctx.textAlign=al;ctx.textBaseline='middle';ctx.fillText(s,x,y)}
function chip(s,x,y,sz,a,o={}){if(a<=.001)return 0;ctx.font=F(600,sz);const w=o.w||ctx.measureText(s).width+sz*1.1,h=sz*1.75,k=o.k??1;ctx.save();ctx.translate(x,y);ctx.scale(k,k);ctx.globalAlpha=a;
  ctx.shadowColor='rgba(20,22,28,.16)';ctx.shadowBlur=26;ctx.shadowOffsetY=8;ctx.fillStyle=o.bg||'#fff';ctx.beginPath();ctx.roundRect(-w/2,-h/2,w,h,sz*.32);ctx.fill();ctx.shadowColor='transparent';ctx.lineWidth=o.lw||3;ctx.strokeStyle=o.bd||INK;ctx.stroke();
  txt(s,0,sz*.04,F(600,sz),o.fg||INK);ctx.restore();return w}
function label(s,sub,pt,dx,dy,a){if(a<=.001)return;const[x,y]=pr(pt),Y=y+dy;let X=x+dx;ctx.save();if(dx>0&&sub){ctx.font=F(500,34);X=Math.min(X,W-70-ctx.measureText(sub).width)}ctx.globalAlpha=a;ctx.strokeStyle=INK;ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(x+dx*.0,y);ctx.lineTo(lerp(x,X,a),lerp(y,Y,a));ctx.stroke();ctx.fillStyle=INK;ctx.beginPath();ctx.arc(x,y,7,0,7);ctx.fill();
  const al=dx>0?'left':'right',o=dx>0?14:-14;txt(s,X+o,Y,F(700,54),INK,al);if(sub)txt(sub,X+o,Y+50,F(500,34),'#5d6169',al);ctx.restore()}
function sentence(t,x,y,sz,a,blank,col,k=1){ // "Once upon a [ ]"
  if(a<=.001)return 0;ctx.save();ctx.globalAlpha=a;ctx.font=F(600,sz);const base='Once upon a',w1=ctx.measureText(base).width,gap=sz*.45;ctx.font=F(700,sz);const w2=blank?ctx.measureText(blank).width+sz*.9:sz*2.6,w=w1+gap+w2,h=sz*1.55;let L=x-w/2;
  ctx.fillStyle='rgba(255,255,255,.9)';ctx.beginPath();ctx.roundRect(L-sz*.5,y-h*.72,w+sz,h*1.44,sz*.4);ctx.fill();
  txt(base,L,y,F(600,sz),INK,'left');const cx=L+w1+gap+w2/2;
  if(blank){ctx.translate(cx,y);ctx.scale(k,k);ctx.fillStyle=col;ctx.beginPath();ctx.roundRect(-w2/2,-h/2,w2,h,sz*.3);ctx.fill();txt(blank,0,sz*.03,F(700,sz),'#fff')}
  else{ctx.strokeStyle='#a9adb4';ctx.lineWidth=3;ctx.setLineDash([10,9]);ctx.beginPath();ctx.roundRect(cx-w2/2,y-h/2,w2,h,sz*.3);ctx.stroke()}ctx.restore();return L+w}
function mark(ok,x,y,a){if(a<=0)return;ctx.save();ctx.translate(x,y);const k=pop(a);ctx.scale(k,k);ctx.fillStyle=ok?INK:OX;ctx.beginPath();ctx.arc(0,0,38,0,7);ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=8;ctx.lineCap='round';ctx.beginPath();if(ok){ctx.moveTo(-15,1);ctx.lineTo(-4,13);ctx.lineTo(17,-12)}else{ctx.moveTo(-12,-12);ctx.lineTo(12,12);ctx.moveTo(12,-12);ctx.lineTo(-12,12)}ctx.stroke();ctx.restore()}
const NUM=[['0.21','0.84','0.47'],['0.66','0.09','0.58'],['0.13','0.35','0.92']];
function overlay(t,s,p,n){
  // parameter
  const w0=N[0].src.clone();w0.y-=N[0].cap*.45;w0.z=N[0].pr+N[0].vr*.85;
  label('Parameter','a setting you can turn',w0.clone().add(new V3(.34,.52,0)),60,-190,vis(t,8.7,11.4));
  // words -> tokens -> numbers
  const words=['Once','upon','a'],xs=[-250,20,235];const[fx,fy]=pr(n.S),spread=1;
  if(t<18.8&&t>10.8)words.forEach((w,i)=>{const a=R(t,11.3+i*.45,11.7+i*.45),fly=ez((t-17.0-i*.28)/.8),nm=R(t,14.9+i*.25,15.5+i*.25),y0=fy-330-60*nm;
    const x=lerp(fx+lerp(xs[i],(i-1)*205,nm),fx,fly),y=lerp(y0+(1-a)*-40,fy-30,fly),al=a*(1-cl((fly-.8)*5)),k=1-.72*fly;
    if(nm<.5)chip(w,x,y,64,al*(1-nm*2),{});
    if(nm>.5){ctx.save();ctx.translate(x,y);ctx.scale(k,k);ctx.globalAlpha=al*(nm*2-1);ctx.shadowColor='rgba(20,22,28,.16)';ctx.shadowBlur=26;ctx.fillStyle='#fff';ctx.beginPath();ctx.roundRect(-82,-120,164,240,22);ctx.fill();ctx.shadowColor='transparent';ctx.strokeStyle=GOLD;ctx.lineWidth=4;ctx.stroke();NUM[i].forEach((v,j)=>txt(v,0,(j-1)*68,F(600,52),'#a97200'));ctx.restore()}});
  const ta=vis(t,13.1,17.0);if(ta>0){ctx.globalAlpha=ta;const nb=R(t,15.1,15.7);ctx.globalAlpha=ta*(1-nb);txt('Tokens',fx,fy-500,F(700,58),INK);ctx.globalAlpha=ta*nb;txt('Numbers',fx,fy-585,F(700,58),INK);ctx.globalAlpha=1}
  // neuron
  label('Neuron','adds up what flows in',N[0].pos[0].clone().add(new V3(.55,.2,.2)),90,-190,vis(t,20.6,25.2));
  // counter
  const ca=R(t,24.6,25.4);if(ca>0){const sz=N.map(m=>m.pos.length),pm=N.map(m=>m.params),g=s?ez(p):1,f=v=>Math.round(s?Math.exp(lerp(Math.log(v[s-1]),Math.log(v[s]),g)):v[0]);const c=f(sz),q=f(pm);ctx.globalAlpha=ca;
    txt(c.toLocaleString('en-US'),84,200,F(700,150),INK,'left');txt(c==1?'neuron':'neurons',90,304,F(600,46),INK,'left');
    ctx.fillStyle=OX;ctx.beginPath();ctx.arc(104,366,13,0,7);ctx.fill();txt(q.toLocaleString('en-US')+(q==1?' parameter':' parameters'),130,367,F(500,38),'#5d6169','left');ctx.globalAlpha=1}
  // the prompt above the network, answer below it
  const[ox,oy]=pr(n.O);
  const sa=R(t,32.8,33.6)*(1-R(t,54.2,54.9)),sb=R(t,61.6,62.5)*(1-R(t,69.6,70.1));
  const yy=Math.min(oy+110,1760);
  if(sa>0){const show=t>33.9,a=answer(t);let c0=33.9,ok=null;
    const ch=[33.9,TW[1]-.1];let last=33.9;{let pw=answer(33.9);for(let u=33.9;u<=t;u+=1/60){const v=answer(u);if(v!=pw){last=u;pw=v}}}
    const good=a=='time';const ex=sentence(t,W/2,yy,62,sa,show?a:null,good?GOLD:INK,.82+.18*pop((t-last)/.35));
    const mk=t>43.6&&t<45.4?(t-43.6)/.3:t>47.6&&t<48.9?(t-47.6)/.3:0;if(mk&&!good)mark(false,ex+8,yy-52,cl(mk));if(good)mark(true,ex+8,yy-52,cl((t-last-.25)/.3))}
  label('One valve','',(N[3].tw||N[3].out),-135,-120,vis(t,35.0,39.0));
  if(sb>0)sentence(t,W/2,yy,62,sb,null,INK);
  const fin=(t-69.7)/.55;if(fin>0){const k=pop(fin);const e=R(t,69.9,71.2);sentence(t,W/2,yy,lerp(62,86,e),1,'time',GOLD,cl(k,0,1.2))}
}
window.frame=t=>{draw(t);return new Promise(r=>cv.toBlob(b=>b.arrayBuffer().then(a=>{let s='';const u=new Uint8Array(a);for(let i=0;i<u.length;i+=32768)s+=String.fromCharCode(...u.subarray(i,i+32768));r(btoa(s))}),'image/jpeg',.95))};
await Promise.all([600,700,500].map(w=>document.fonts.load(F(w,40))));
window.ready=1;
if(!new URLSearchParams(location.search).has('still')){const z=performance.now();(function l(){draw(((performance.now()-z)/1000)%75);requestAnimationFrame(l)})()}

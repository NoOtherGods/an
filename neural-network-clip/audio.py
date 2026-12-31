"""Ambient bed and effects, synthesised from scratch. Writes audio.wav (no voice)."""
import numpy as np, wave
SR=48000;D=75;N=SR*D;t=np.arange(N)/SR;rg=np.random.default_rng(4);dry=np.zeros((N,2));wet=np.zeros((N,2))
def add(x,at,g=1,pan=0,send=.4):
    i=int(at*SR);x=x[:max(0,N-i)];p=np.array([np.cos((pan+1)*np.pi/4),np.sin((pan+1)*np.pi/4)])*1.4*g
    y=x[:,None]*p;dry[i:i+len(x)]+=y;wet[i:i+len(x)]+=y*send
def env(n,a,r):e=np.ones(n);A=int(a*SR);Q=int(r*SR);e[:A]=np.sin(np.linspace(0,np.pi/2,A))**2;e[-Q:]*=np.cos(np.linspace(0,np.pi/2,Q))**2;return e
def band(x,lo,hi):
    f=np.fft.rfftfreq(len(x),1/SR);X=np.fft.rfft(x);return np.fft.irfft(X/(1+(f/hi)**4)*(1-1/(1+(f/lo)**4)),len(x))
hz=lambda m:440*2**((m-69)/12)
# pad: slow warm chords
for at,ln,ch in [(0,13,[38,50,57,62,66]),(11,16,[35,47,54,59,62]),(25,16,[43,50,55,59,66]),(39,16,[40,47,52,59,62]),(53,12,[43,50,57,62,66]),(62,13,[38,50,57,62,69,74])]:
    n=int(min(ln,D-at)*SR);u=np.arange(n)/SR;e=env(n,3,3.2)
    for k,m in enumerate(ch):
        for dt in(-.0018,.0018):
            f=hz(m)*(1+dt);x=sum(np.sin(2*np.pi*f*h*u+rg.random()*6)/h**2.2 for h in(1,2,3));add(x*e*(1+.15*np.sin(2*np.pi*.13*u+k)),at,.017,np.sign(dt)*.6,.6)
def bell(m,g,at,pan=0,dec=1.1):
    u=np.arange(int(dec*3*SR))/SR;f=hz(m);x=sum(a*np.sin(2*np.pi*f*r*u)*np.exp(-u*q/dec) for r,a,q in((1,1,2.2),(2.0,.35,4),(3.01,.14,7)));x[:96]*=np.linspace(0,1,96);add(x,at,g,pan,.8)
def tick(at,g,pan=0):
    n=int(.05*SR);u=np.arange(n)/SR;add((rg.normal(size=n)*np.exp(-u*380)*.5+np.sin(2*np.pi*1900*u)*np.exp(-u*160)*.5),at,g,pan,.25)
def turn(a,b,g,k):
    for x in a+(b-a)*(.5+np.arcsin(np.linspace(-.96,.96,k))/np.pi):tick(x,g*rg.uniform(.7,1.1),rg.uniform(-.2,.2))
def whoosh(at,ln,g):
    n=int(ln*SR);u=np.linspace(0,1,n);x=band(rg.normal(size=n),120,700)*np.sin(np.pi*u)**2;add(x,at,g,0,.6)
# water: louder as the valve opens
w=band(rg.normal(size=N),250,1500)
lv=np.interp(t,[0,.8,4.7,6.3,6.8,8.3,9,10.6,12.2,13.6,17.8,18.6,24,27,62,63,68,71,75],[0,.35,.35,1,1,.12,.12,.7,.7,0,0,.8,.6,.12,.1,.4,.5,.1,0])
dry+=(w*lv*.028*(1+.2*np.sin(2*np.pi*.7*t)))[:,None]
turn(4.7,6.3,.10,11);turn(6.8,8.3,.10,11);turn(9,10.6,.09,9)
for i,m in enumerate((69,71,74)):bell(m,.05,11.35+.45*i,(i-1)*.4,.6);bell(m+12,.028,15.05+.25*i,(i-1)*.4,.5);bell(m-12,.05,17.65+.28*i,0,.7)
bell(62,.12,19.7,0,1.6)
for (a,b),g in zip([(27.3,28.6),(29.3,30.5),(31.2,32.5),(55,57.3),(58.2,61.2)],[.10,.10,.11,.17,.24]):whoosh(a-.1,b-a+.5,g)
for a,ln,k,ms in((28.3,1,3,(62,66,69)),(30.3,1,3,(64,69,71)),(32.4,1.2,4,(62,66,69,74)),(56.9,1.2,5,(62,66,69,74,78)),(62.6,6.2,10,(50,54,57,62,64,66,69,71,74,78))):
    for i in range(k):bell(ms[i],.055,a+ln*(i+1)/(k+1),(i%3-1)*.4,.9)
turn(35.9,37.6,.13,13)
for i,m in enumerate((66,69,73,76)):bell(m,.05,36.6+.4*i,(-1)**i*.4,.8)
def wrong(at):
    for m in(47,53):bell(m,.13,at,0,.45)
wrong(43.6);wrong(47.6)
turn(45.6,47.4,.06,34);turn(49,51,.06,38)
for m,d in((69,0),(74,.12),(78,.24)):bell(m,.09,51.9+d,0,1.2)
for i,m in enumerate((62,69,74,78,81,86)):bell(m,.11,69.8+.07*i,(i-2.5)*.2,1.9)
# reverb
n=int(2.6*SR);u=np.arange(n)/SR;L=N+n
for c in(0,1):
    ir=band(rg.normal(size=n)*np.exp(-u*2.6),180,5200);ir/=np.sqrt((ir**2).sum());dry[:,c]+=.55*np.fft.irfft(np.fft.rfft(wet[:,c],L)*np.fft.rfft(ir,L),L)[:N]
dry*=(np.clip(t/1.0,0,1)*np.clip((D-t)/1.6,0,1))[:,None];dry*=.5/np.abs(dry).max()
with wave.open('audio.wav','wb') as f:f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((dry*32767).astype('<i2').tobytes())

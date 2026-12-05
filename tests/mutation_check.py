"""Mutation check: inject known bugs one at a time and confirm the test suite fails each time.
Run with `make mutate` (about 1 minute). Not collected by unittest discovery (no test_ prefix)."""
import shutil, subprocess, os, sys, tempfile
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
MUTS=[
 ("risk clamp removed","src/mmagent/exchange.py","    bs = min(q.bid_size, max(0, max_inv - inv))\n    asz = min(q.ask_size, max(0, max_inv + inv))","    bs = q.bid_size\n    asz = q.ask_size"),
 ("fill ignores order size","src/mmagent/exchange.py","take = e[3] if e[3] < remaining else remaining","take = e[3]"),
 ("asks sorted high-to-low","src/mmagent/exchange.py","self.asks.sort(key=lambda e: (e[0], e[1]))","self.asks.sort(key=lambda e: (-e[0], e[1]))"),
 ("soft inventory band removed","src/mmagent/agents.py","bid_scale = 1.0 if f <= 0 else max(0.0, 1.0 - f / p.soft)","bid_scale = 1.0"),
 ("inventory sign flipped","src/mmagent/sim.py","self.inv += s * qty\n                        self.cash -= s * px * qty","self.inv -= s * qty\n                        self.cash -= s * px * qty"),
 ("flow shift removed","src/mmagent/agents.py","centre = o.mid + p.beta * flow_dir * tox","centre = o.mid"),
 ("inventory skew sign flipped","src/mmagent/agents.py","r = centre - p.gamma * sig2 * p.horizon * o.inv","r = centre + p.gamma * sig2 * p.horizon * o.inv"),
 ("kill-switch never trips","src/mmagent/agents.py","if self.peak - eq > p.max_dd:","if False:"),
 ("spike detector off","src/mmagent/agents.py","if vol >= p.spike_min and vol > p.spike_k * self.tv:","if False:"),
 ("exceptions not caught","src/mmagent/sim.py","        except Exception:\n            raw = NO_QUOTE\n            self.errors += 1","        except ZeroDivisionError:\n            raw = NO_QUOTE\n            self.errors += 1"),
 ("params reach one agent only","src/mmagent/app.py","                for ep in self.eps.values():\n                    ep.sc = sc            # same parameters for every agent at the same tick","                self.eps['adaptive'].sc = sc"),
 ("jump hits one agent only","src/mmagent/app.py","                for ep in self.eps.values():\n                    ep.push_jump(jump)","                self.eps['adaptive'].push_jump(jump)"),
 ("host-header guard removed","src/mmagent/app.py","        if not self.loopback_only:\n            return True","        if True:\n            return True"),
 ("delayed quote applied immediately","src/mmagent/sim.py","            self.qpipe.append(q)\n            q = sanitize(self.qpipe.pop(0), self.inv, self.max_inv)","            self.qpipe.append(q)\n            self.qpipe.pop(0)"),
 ("stale quote skips inventory re-check","src/mmagent/sim.py","q = sanitize(self.qpipe.pop(0), self.inv, self.max_inv)","q = self.qpipe.pop(0)"),
 ("fifo age never resets","src/mmagent/sim.py","n = n + 1 if last == q else 0","n = n + 1"),
 ("portfolio kill-switch disabled","src/mmagent/multi.py","if peak - eq > dd_limit:","if False:"),
]
caught=0
for name,f,old,new in MUTS:
    d=tempfile.mkdtemp(); shutil.copytree(ROOT+'/src',d+'/src'); shutil.copytree(ROOT+'/tests',d+'/tests')
    s=open(d+'/'+f).read(); assert s.count(old)==1,(name,s.count(old)); open(d+'/'+f,'w').write(s.replace(old,new))
    r=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],cwd=d,env={**os.environ,'PYTHONPATH':d+'/src'},capture_output=True,text=True,timeout=300)
    ok = r.returncode!=0
    caught+=ok; print(("CAUGHT " if ok else "MISSED ")+name, flush=True)
    shutil.rmtree(d)
print(caught,"/",len(MUTS))

"""Source-extracted MultiStepWrapper.step with a minimal deterministic env shim.
Not the native Gymnasium/GR00T suite. Boundary contract only.
"""
from pathlib import Path
from collections import defaultdict,deque,Counter
from enum import Enum
from itertools import product
import json
import numpy as np

class AggregateMethod(str,Enum):
    MAX='max';MIN='min';MEAN='mean';SUM='sum'
def aggregate(data,method=AggregateMethod.MAX):
    return {'max':np.max,'min':np.min,'mean':np.mean,'sum':np.sum}[method](data)
def dict_take_last_n(x,n):return {k:np.array(list(v)[-n:]) for k,v in x.items()}
def compress_dict_list(ds):return {k:np.array([d[k] for d in ds]) for k in ds[0]}
class Base:
    def __init__(self,n,term,trunc,limit,success,enabled):
        self.n_action_steps=n;self.term=term;self.trunc=trunc;self.max_episode_steps=limit;self.success=success;self.terminate_on_success=enabled
        self.video_delta_indices=np.array([0]);self.state_delta_indices=None;self.reward_agg_method='max';self.reset()
    def reset(self):
        self.i=0;self.obs=[0];self.reward=[];self.done=[];self.info=defaultdict(lambda:deque(maxlen=self.n_action_steps+1))
    def step(self,act):
        self.i+=1;assert act['action'].shape==(1,);return self.i,float(self.i),self.i==self.term,self.i==self.trunc,{'success':self.i==self.success}
    def _get_obs(self,*args):return self.obs[-1]
    def _add_info(self,info):
        for k,v in info.items():self.info[k].append(v)

def load(name):
    src=Path(__file__).with_name(name+'_step.txt').read_text();h=2166136261
    for c in src:h=((h^ord(c))*16777619)&0xffffffff
    assert h=={'head':0x94eb54c1,'base':0x94cf5a26}[name]
    ns=globals().copy();exec('class Wrapper(Base):\n'+src,ns);return ns['Wrapper']

def expected(start,n,term,trunc,limit,success,enabled):
    stop=min([start+n]+[t for t in (term,trunc,limit) if t is not None and start<t<=start+n]);m=stop-start
    terminated=term==stop or (enabled and success is not None and start<success<=stop)
    truncated=trunc==stop or limit==stop
    return stop,terminated,truncated,[False]*(m-1)+[terminated or truncated]

def check(wrapper,n,term,trunc,limit,success,enabled):
    w=wrapper(n,term,trunc,limit,success,enabled);action={'action':np.zeros((n,1))};start=0
    for k in range(2):
        stop,te,tr,ds=expected(start,n,term,trunc,limit,success,enabled)
        try:o,r,t,z,info=w.step(action)
        except Exception as e:return 'exception_'+type(e).__name__
        if w.i!=stop or info['n_env_steps']!=stop-start or o!=stop:return 'step_count'
        if bool(t)!=te or bool(z)!=tr:return 'flags'
        if info['dones'].tolist()!=ds or bool(w.done[-1])!=(te or tr):return 'dones'
        if r!=stop or info['rewards'].tolist()!=list(range(start+1,stop+1)):return 'reward'
        if te or tr:
            try:w.step(action)
            except RuntimeError:pass
            except Exception as e:return 'post_end_'+type(e).__name__
            else:return 'post_end_accepted'
            if w.i!=stop:return 'post_end_advanced'
            w.reset();o,r,t,z,info=w.step(action);s,te,tr,ds=expected(0,n,term,trunc,limit,success,enabled)
            if w.i!=s or bool(t)!=te or bool(z)!=tr or info['dones'].tolist()!=ds:return 'reset'
            break
        start=stop
    return 'pass'

def main():
    base,head=load('base'),load('head');counts={k:Counter() for k in ('base','head')};ncase=0
    for n in range(1,5):
        points=[None]+list(range(1,2*n+1))
        for term,trunc,limit,success,enabled in product(points,points,points,points,(False,True)):
            ncase+=1
            for name,cls in [('base',base),('head',head)]:counts[name][check(cls,n,term,trunc,limit,success,enabled)]+=1
    out=dict(cases=ncase,results={k:dict(v) for k,v in counts.items()});print(json.dumps(out,indent=2));Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n');assert counts['head']['pass']==ncase
if __name__=='__main__':main()

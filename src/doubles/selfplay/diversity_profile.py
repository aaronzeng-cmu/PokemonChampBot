"""Output-only wall timings around unchanged calls; no comparison shortcuts."""
from collections import defaultdict
import ctypes
import time


class Measurements:
    def __init__(self,enabled=False):
        self.enabled=enabled;self.rows=defaultdict(lambda:[0,0]);self.depth=defaultdict(int)

    def call(self,key,fn,*args,**kwargs):
        if not self.enabled:return fn(*args,**kwargs)
        nested=self.depth[key];self.depth[key]+=1;start=time.perf_counter_ns()
        try:return fn(*args,**kwargs)
        finally:
            self.depth[key]-=1
            if not nested:self.rows[key][0]+=1;self.rows[key][1]+=time.perf_counter_ns()-start

    def report(self):
        return {'schema':'strict-native-comparison-timings-v1','enabled':self.enabled,
            'rows':{k:{'calls':v[0],'seconds':v[1]/1e9} for k,v in sorted(self.rows.items())},
            'scope':'Wall timings, not CPU counters. FFI rows are disjoint calls; export API rows include their FFI time and decoding/structure conversion. Never sum overlapping API/FFI rows. Construction/verification and file IO are not fully classified.',
            'acceptance_semantics_changed':False,'native_code_changed':False}

    def pool(self,base,*args,**kwargs):
        timing=self
        if not self.enabled:return base(*args,**kwargs)
        class Observed(base):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw);self.lib=Library(self.lib,timing)
            def _json(self,*a,**kw):return timing.call('api.json-export',super()._json,*a,**kw)
            def _trusted_json(self,*a,**kw):return timing.call('api.json-export',super()._trusted_json,*a,**kw)
            def mechanic_events_trusted(self,*a,**kw):return timing.call('api.json-export',super().mechanic_events_trusted,*a,**kw)
            def state_trusted(self,*a,**kw):return timing.call('api.structure-export',super().state_trusted,*a,**kw)
            def preview_state_trusted(self,*a,**kw):return timing.call('api.structure-export',super().preview_state_trusted,*a,**kw)
            def history_trusted(self,*a,**kw):return timing.call('api.structure-export',super().history_trusted,*a,**kw)
        return timing.call('pool.construction-and-verification',Observed,*args,**kwargs)


class Function:
    def __init__(self,fn,timing,name):
        object.__setattr__(self,'_fn',fn);object.__setattr__(self,'_timing',timing);object.__setattr__(self,'_name',name)
    def __call__(self,*args,**kwargs):return self._timing.call('ffi.'+self._name,self._fn,*args,**kwargs)
    def __getattr__(self,name):return getattr(self._fn,name)
    def __setattr__(self,name,value):setattr(self._fn,name,value)


class Library:
    def __init__(self,lib,timing):self.lib=lib;self.timing=timing;self.cache={}
    def __getattr__(self,name):
        fn=getattr(self.lib,name)
        if not isinstance(fn,ctypes._CFuncPtr):return fn
        if name not in self.cache:self.cache[name]=Function(fn,self.timing,name)
        return self.cache[name]

"""Public batch-reset convenience layer over the audited native step engine.

Reset validation/projection is measured Python work; transitions use the single
native batch call. Reset results are independent and atomic per environment.
"""
from src.doubles.selfplay.fast_env import FastPool


class FastBatchPool(FastPool):
    def reset(self,index,teams,seed,*,information_mode="cts"):
        fields={"name","species","ability","gender","level","nature","item","evs","points","ivs","moves"}
        if not isinstance(teams,list) or len(teams)!=2 or any(not isinstance(t,list) or len(t)!=6 for t in teams):
            raise ValueError("Two six-member team arrays required")
        if any(not isinstance(s,dict) or set(s)-fields for t in teams for s in t):
            raise ValueError("Unknown set fields are outside the exact slice contract")
        return super().reset(index,teams,seed,information_mode=information_mode)

    def step_batch(self,operations,*,project=True):
        for _,choices in operations:
            if isinstance(choices,list):
                for choice in choices:
                    if isinstance(choice,dict) and "codes" in choice:
                        codes=choice["codes"]
                        if not isinstance(codes,list) or any(not isinstance(c,int) or isinstance(c,bool) for c in codes):
                            raise ValueError("Action codes require integers")
        return super().step_batch(operations,project=project)

    def reset_batch(self, operations):
        if not isinstance(operations,list) or not 1<=len(operations)<=self.width:
            raise ValueError("Reset batch requires 1..pool-width operations")
        indices=[]
        for op in operations:
            if not isinstance(op,dict) or set(op)-{"index","teams","seed","information_mode"} or not {"index","teams","seed"}<=set(op):
                raise ValueError("Bad reset operation fields")
            index=self.index(op["index"])
            if index in indices:raise ValueError("Repeated reset environment")
            indices.append(index)
        results=[]
        for op in operations:
            try:
                views=self.reset(op["index"],op["teams"],op["seed"],information_mode=op.get("information_mode","cts"))
                results.append({"ok":True,"views":views,"error":None})
            except (ValueError,TypeError,KeyError) as exc:
                results.append({"ok":False,"views":None,"error":{"code":"unsupported_or_invalid_reset","message":str(exc)}})
        return results

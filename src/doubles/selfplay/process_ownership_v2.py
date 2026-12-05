"""Birth-aware lifetime registry; unknown status is never evidence of exit."""
import time
import psutil


class OwnedProcesses:
    def __init__(self, process_factory=None, clock=None):
        self.factory=process_factory or psutil.Process
        self.clock=clock or time.time
        self.records={}
        self.errors=[]
        self.observations=[]

    def error(self, pid, operation, exc, *, required=True):
        row={'pid':pid,'operation':operation,'error':type(exc).__name__,'detail':str(exc),
             'at':self.clock(),'required':required}
        self.errors.append(row)
        return row

    def discover(self,pid,*,source):
        try:
            p=self.factory(pid); birth=p.create_time()
        except psutil.NoSuchProcess:
            self.observations.append({'pid':pid,'source':source,'status':'exited-before-birth-inspection','at':self.clock()})
            return
        except psutil.Error as exc:
            self.error(pid,'discover-birth',exc); return
        key=(pid,birth)
        if key in self.records: return
        row={'pid':pid,'created':birth,'first_observed':self.clock(),'last_observed':self.clock(),
             'discovery_source':source,'cpu':0.,'peak_rss':0,'status':'discovered','metadata':{}}
        self.records[key]=row
        for name in ('name','exe','cmdline','ppid'):
            try: row['metadata'][name]=getattr(p,name)()
            except psutil.Error as exc: self.error(pid,'metadata-'+name,exc,required=False)
        parent=row['metadata'].get('ppid')
        if parent:
            try: row['metadata']['parent_created']=self.factory(parent).create_time()
            except psutil.Error as exc: self.error(parent,'metadata-parent-birth',exc,required=False)

    def inspect(self,key,*,counters=True):
        row=self.records[key];pid,birth=key
        try:
            p=self.factory(pid)
            if p.create_time()!=birth:
                row.update(status='birth-replaced',exit_observed=self.clock());return 'gone',0
            if not p.is_running() or p.status()==psutil.STATUS_ZOMBIE:
                row.update(status='exit-confirmed',exit_observed=self.clock());return 'gone',0
            rss=0
            if counters:
                cpu=p.cpu_times();rss=p.memory_info().rss
                row['cpu']=max(row['cpu'],cpu.user+cpu.system);row['peak_rss']=max(row['peak_rss'],rss)
                row['last_rss']=rss
            row.update(status='live',last_observed=self.clock())
            return 'live',rss
        except psutil.NoSuchProcess:
            row.update(status='exit-confirmed',exit_observed=self.clock());return 'gone',0
        except psutil.Error as exc:
            self.error(pid,'status-and-counters' if counters else 'status',exc)
            row.update(status='unknown',last_observed=self.clock());return 'unknown',0

    def sample(self,discovered_pids=()):
        for pid in discovered_pids:self.discover(pid,source='kernel-job-membership')
        live=[];unknown=[];rss=0
        # Always sample every previously owned birth, including reparented orphans.
        for key in list(self.records):
            status,memory=self.inspect(key)
            if status=='live':live.append(key);rss+=memory
            elif status=='unknown':unknown.append(key)
        return {'live':live,'unknown':unknown,'rss':rss,
                'cpu':sum(r['cpu'] for r in self.records.values()),'complete':not unknown and not self.required_errors}

    @property
    def required_errors(self):
        return [r for r in self.errors if r['required']]

import json, sqlite3, uuid, hashlib
from contextlib import closing
from datetime import datetime, timezone

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def dumps(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'))

class Store:
    def __init__(self,data):
        self.data=data;data.mkdir(parents=True,exist_ok=True);self.path=data/'paperagent.sqlite3'
        with closing(self.connect()) as c, c:
            c.executescript('''PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,input TEXT NOT NULL,status TEXT NOT NULL,stage TEXT NOT NULL,created_at TEXT,updated_at TEXT,result TEXT,error TEXT,model_calls INTEGER DEFAULT 0,usage TEXT DEFAULT '{}');
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT,created_at TEXT,stage TEXT,kind TEXT,detail TEXT);
            CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY,value TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,name TEXT,pages INTEGER,chunks TEXT,sha256 TEXT);
            ''')
    def connect(self):
        c=sqlite3.connect(self.path,timeout=20);c.row_factory=sqlite3.Row;return c
    def create(self,request):
        rid=uuid.uuid4().hex
        with closing(self.connect()) as c,c:
            c.execute('INSERT INTO runs(id,input,status,stage,created_at,updated_at) VALUES(?,?,?,?,?,?)',(rid,dumps(request),'queued','queued',now(),now()))
        self.event(rid,'queued','status','任务已创建');return rid
    def get(self,rid):
        with closing(self.connect()) as c:r=c.execute('SELECT * FROM runs WHERE id=?',(rid,)).fetchone()
        if not r:return None
        out=dict(r)
        for k in ('input','result','usage'):out[k]=json.loads(out[k]) if out[k] else None
        return out
    def list(self):
        with closing(self.connect()) as c:rows=c.execute('SELECT id,input,status,stage,created_at,updated_at,model_calls FROM runs ORDER BY created_at DESC,id DESC LIMIT 50').fetchall()
        return [dict(r,input=json.loads(r['input'])) for r in rows]
    def update(self,rid,**values):
        allowed={'status','stage','result','error'}
        if not values.keys()<=allowed:raise ValueError('invalid update')
        encoded={k:dumps(v) if k=='result' else v for k,v in values.items()};encoded['updated_at']=now()
        with closing(self.connect()) as c,c:c.execute('UPDATE runs SET '+','.join(k+'=?' for k in encoded)+' WHERE id=?',(*encoded.values(),rid))
    def event(self,rid,stage,kind,detail):
        with closing(self.connect()) as c,c:
            c.execute('INSERT INTO events(run_id,created_at,stage,kind,detail) VALUES(?,?,?,?,?)',(rid,now(),stage,kind,dumps(detail)))
    def events(self,rid,after=0):
        with closing(self.connect()) as c:rows=c.execute('SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id LIMIT 200',(rid,after)).fetchall()
        return [dict(r,detail=json.loads(r['detail'])) for r in rows]
    def use_model(self,rid,limit,token_limit=None):
        with closing(self.connect()) as c,c:
            c.execute('BEGIN IMMEDIATE')
            count,raw=c.execute('SELECT model_calls,usage FROM runs WHERE id=?',(rid,)).fetchone()
            usage=json.loads(raw)
            reason=None
            if count>=limit:
                reason='MODEL_CALL_BUDGET_EXCEEDED'
            elif token_limit is not None and usage.get('total_tokens',0)>=token_limit:
                reason='TOKEN_BUDGET_EXCEEDED'
            if not reason:
                c.execute('UPDATE runs SET model_calls=model_calls+1 WHERE id=?',(rid,))
                return
            if token_limit is not None and usage.get('budget_stop') != reason:
                usage['budget_stop']=reason
                c.execute('UPDATE runs SET usage=? WHERE id=?',(dumps(usage),rid))
                c.execute('INSERT INTO events(run_id,created_at,stage,kind,detail) VALUES(?,?,?,?,?)',
                          (rid,now(),'budget','warning',dumps('达到任务总 Token 限额' if reason=='TOKEN_BUDGET_EXCEEDED'
                                                            else '达到任务模型调用次数限额')))
        raise ValueError(reason)
    def add_usage(self,rid,usage):
        with closing(self.connect()) as c,c:
            c.execute('BEGIN IMMEDIATE');old=json.loads(c.execute('SELECT usage FROM runs WHERE id=?',(rid,)).fetchone()[0])
            prompt=max(0,int(usage.get('prompt_tokens') or 0))
            response=max(0,int(usage.get('completion_tokens') or 0))
            total=max(0,int(usage.get('total_tokens') or (prompt+response)))
            for name,count in (('prompt_tokens',prompt),('completion_tokens',response),('total_tokens',total)):
                old[name]=old.get(name,0)+count
            c.execute('UPDATE runs SET usage=? WHERE id=?',(dumps(old),rid))
    def set_active_ms(self,rid,milliseconds):
        with closing(self.connect()) as c,c:
            c.execute('BEGIN IMMEDIATE')
            usage=json.loads(c.execute('SELECT usage FROM runs WHERE id=?',(rid,)).fetchone()[0])
            usage['active_ms']=max(usage.get('active_ms',0),milliseconds)
            c.execute('UPDATE runs SET usage=? WHERE id=?',(dumps(usage),rid))
    def cached(self,key,*,max_age=86400):
        with closing(self.connect()) as c:r=c.execute('SELECT value,created_at FROM cache WHERE key=?',(key,)).fetchone()
        if not r:return None
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(r['created_at'])).total_seconds()
        return json.loads(r['value']) if max_age is None or age<max_age else None
    def cache(self,key,value):
        with closing(self.connect()) as c,c:c.execute('INSERT OR REPLACE INTO cache VALUES(?,?,?)',(key,dumps(value),now()))
    def add_document(self,name,pages,chunks,blob):
        rid=uuid.uuid4().hex
        with closing(self.connect()) as c,c:c.execute('INSERT INTO documents VALUES(?,?,?,?,?)',(rid,name,pages,dumps(chunks),hashlib.sha256(blob).hexdigest()))
        return {'id':rid,'name':name,'pages':pages,'chunks':len(chunks)}
    def document(self,rid):
        with closing(self.connect()) as c:r=c.execute('SELECT * FROM documents WHERE id=?',(rid,)).fetchone()
        return dict(r,chunks=json.loads(r['chunks'])) if r else None
    def mark_interrupted(self):
        with closing(self.connect()) as c,c:c.execute("UPDATE runs SET status='interrupted',error='服务重启，需手动恢复',updated_at=? WHERE status IN ('running','queued')",(now(),))

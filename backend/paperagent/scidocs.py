"""Read-only keyword search over the public BEIR SciDocs snapshot."""
import re
import sqlite3
from contextlib import closing
from pathlib import Path

INDEX=Path(__file__).resolve().parents[2]/'resources'/'scidocs.db'

def lookup(query):
    with closing(sqlite3.connect(INDEX.as_uri()+'?mode=ro',uri=True)) as db:
        examples=[dict(id=k,title=t) for k,t in db.execute('SELECT id,title FROM topics ORDER BY id LIMIT 5')]
        stop={'a','an','on','in','and','with','from','for','using','the','of','by','to'}
        terms=list(dict.fromkeys(w for w in re.findall('[a-z0-9]+',query.lower()) if w not in stop))[:18]
        rows=[]
        if terms:
            expr=' OR '.join('"'+w+'"' for w in terms)
            rows=[dict(id=k,title=t,abstract=a[:700]) for k,t,a in db.execute(
                'SELECT id,title,abstract FROM papers WHERE papers MATCH ? ORDER BY bm25(papers,0,3,1) LIMIT 8',(expr,))]
        comparison=[]
        if query and db.execute("SELECT 1 FROM sqlite_master WHERE name='gpu_hits'").fetchone():
            comparison=[dict(method=m,id=k,title=t) for m,k,t in db.execute(
                'SELECT g.method,g.doc,g.title FROM gpu_hits g JOIN topics q ON q.id=g.topic WHERE q.title=? ORDER BY g.rowid LIMIT 3',(query.strip(),))]
        return dict(examples=examples,results=rows,comparison=comparison)


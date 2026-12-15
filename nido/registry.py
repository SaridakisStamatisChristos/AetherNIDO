"""Atomic bounded local experiment registry, no arbitrary deserialization."""
from pathlib import Path
import json
import os
import tempfile

class ExperimentRegistry:
    def __init__(self,path):
        self.path=Path(path)
    def load(self):
        if not self.path.exists():return {}
        if self.path.stat().st_size>64*1024*1024:raise ValueError("registry size limit")
        data=json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data,dict) or data.get("schema")!=1 or not isinstance(data.get("runs"),dict) or len(data["runs"])>12:
            raise ValueError("invalid registry schema")
        for key,row in data["runs"].items():
            if not isinstance(key,str) or not isinstance(row,dict) or row.get("state") not in ("running","completed","failed","interrupted") or not isinstance(row.get("settings"),dict):
                raise ValueError("invalid experiment record")
        return data["runs"]
    def save(self,runs):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,temp=tempfile.mkstemp(dir=self.path.parent,prefix=".nido-registry-")
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as out:
                json.dump({"schema":1,"runs":runs},out,allow_nan=False)
                out.flush();os.fsync(out.fileno())
            os.replace(temp,self.path)
        finally:
            if os.path.exists(temp):os.unlink(temp)

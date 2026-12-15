"""Build optional local C++ shared library, never invoked on import."""
from pathlib import Path
import os,platform,subprocess
root=Path(__file__).resolve().parents[1]
src=root/"native"/"rank.cpp"
target=root/"nido"/("_rank.dll" if os.name=="nt" else "_rank.dylib" if platform.system()=="Darwin" else "_rank.so")
if os.name=="nt":
    cmd=["cl","/nologo","/O2","/std:c++17","/EHsc","/LD",str(src),"/link","/OUT:"+str(target)]
else:
    cmd=[os.environ.get("CXX","c++"),"-O3","-std=c++17","-fPIC","-pthread","-dynamiclib" if platform.system()=="Darwin" else "-shared",str(src),"-o",str(target)]
subprocess.run(cmd,cwd=root,check=True)
print(target)

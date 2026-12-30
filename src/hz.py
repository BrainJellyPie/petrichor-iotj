"""Other warning horizons: all inputs are computed for a window of h hours, and PETRICHOR is compared with the methods without neural networks.  Arguments: h"""

import os, subprocess, sys

H = sys.argv[1]
D = os.path.dirname(os.path.abspath(__file__))
C = os.environ["ADAGE_CACHE"]
e = dict(os.environ, ADAGE_HZ=H, ADAGE_BASE=f"{C}/hz{H}")
os.makedirs(e["ADAGE_BASE"], exist_ok=True)
subprocess.run([sys.executable, f"{D}/build.py"], env=e, check=True)
for rep in ("0", "1"):
    subprocess.run([sys.executable, f"{D}/main.py", "3", rep, "sky", "full", "light"], env=e, check=True)

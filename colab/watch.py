"""A cell beside a training that a shell started: it prints load and memory. Without a running cell Colab takes the
machine for idle. The file /content/stop ends it; the machine costs until colab/tpu.sh down."""

import os
import shutil
import time

while not os.path.exists("/content/stop"):
    free = int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6
    print(time.strftime("%H:%M"), f"load {os.getloadavg()[0]:.0f}, free: {free:.0f} GB of memory,",
          f"{shutil.disk_usage('/content').free / 1e9:.0f} GB of disk", flush=True)
    time.sleep(60)

"""Dell-only power policy. Unknown battery state fails closed."""
import datetime
from pathlib import Path
import time


def power_state(root=Path('/sys/class/power_supply')):
    try:
        if any(p.read_text().strip() == '1' for p in root.glob('AC*/online')):
            return 'ac'
        levels = [int(p.read_text()) for p in root.glob('BAT*/capacity')]
        if levels and all(50 < level <= 100 for level in levels):
            return 'battery'
    except (ValueError, OSError):
        pass
    return 'pause'


def wait_for_power(latched=False, read=power_state, sleep=time.sleep):
    start = time.monotonic()
    waiting = False
    while True:
        if (datetime.datetime.now(datetime.timezone.utc).date() > datetime.date(2027,1,18)
                or Path('phase14/fitting/STOP').exists()):
            raise SystemExit(75)
        state = read()
        if state == 'ac' or (state == 'battery' and not latched):
            if waiting:
                print('AC restored, resuming', flush=True)
                return time.monotonic() - start
            return 0
        if not waiting:
            print('Power pause: waiting for AC', flush=True)
        waiting = latched = True
        sleep(10)

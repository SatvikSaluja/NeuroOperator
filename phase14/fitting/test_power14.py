from pathlib import Path
from tempfile import TemporaryDirectory
from power14 import power_state, wait_for_power

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    ac, bat = root/'AC0'/'online', root/'BAT1'/'capacity'
    ac.parent.mkdir()
    bat.parent.mkdir()
    assert power_state(root) == 'pause'
    ac.write_text('0')
    for level in (100, 51, 50, 49, 0):
        bat.write_text(str(level))
        assert power_state(root) == ('battery' if level > 50 else 'pause')
    ac.write_text('1')
    assert power_state(root) == 'ac'
    states = iter(['pause','battery','ac'])
    delays = []
    wait_for_power(read=states.__next__, sleep=delays.append)
    assert delays == [10,10]
    print('50% boundary and AC-only resume passed')

"""Compare resulting weights, not serialized optimizer or runtime metadata."""

from pathlib import Path
import sys, torch

work = Path(sys.argv[1])
for policy in ("constant", "cosine"):
    published = torch.load(f"phase9/{policy}.pt", weights_only=True)
    assert sorted(published) == [11, 29, 67]
    for seed, state in published.items():
        p = work / f"phase8/cache/long9-{policy}-{seed}-7200.pt"
        replay = torch.load(p, weights_only=True)
        assert replay["step"] == 7200
        assert state.keys() == replay["state"].keys()
        for k, v in state.items():
            torch.testing.assert_close(v, replay["state"][k], rtol=0, atol=0)
    print(policy, "all three 7200-update states matched exactly")

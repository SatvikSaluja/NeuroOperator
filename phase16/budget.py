from design import *


def trace(H):
    return np.trace(np.linalg.inv(H), axis1=-1, axis2=-2)


def allocate(a, z, obs, B, G, policy, s):
    d = len(a)
    M = G.mean(0)
    pending = False
    remaining = 16
    used = []
    checks = []
    events = []
    p = a.copy()
    H = B.copy()
    A = B.copy()
    rhs = z["J"][0].T @ (obs[0] - z["y"][0]) / s**2
    fresh = False
    M0 = M.copy()
    while remaining:
        delta = trace(H) - trace(H + M0)
        uncert = (trace(H) - trace(H + G)).std(0)
        delta[used] = -np.inf
        uncert[checks + used] = -np.inf
        move = np.linalg.solve(A, rhs)
        values = dict(
            measure=float(delta.max()),
            verify=float(4 * uncert.max()),
            update=4 * float(move @ move),
        )
        if not fresh:
            values["refresh"] = 2 * abs(float(trace(H) - trace(A)))
        cost = {"measure": 4, "verify": 1, "update": 1, "refresh": 2}
        if policy in ("adapt", "reserve"):
            reserve = {"measure": 1, "verify": 5, "refresh": 5, "update": 0}
            options = [
                k
                for k in values
                if cost[k] + (reserve[k] if policy == "reserve" else 0) <= remaining
            ]
            if not options:
                break
            action = max(options, key=values.get)
            if values[action] < 1e-8:
                if policy == "reserve" and pending:
                    action = "update"
                else:
                    break
        else:
            schedule = (
                [
                    "verify",
                    "verify",
                    "measure",
                    "update",
                    "measure",
                    "measure",
                    "update",
                ]
                if policy == "fixed"
                else ["measure"] * 3 + ["update"]
            )
            if len(events) == len(schedule):
                break
            action = schedule[len(events)]
        if action == "measure":
            pending = True
        if action == "update":
            pending = False
        remaining -= cost[action]
        events.append(action)
        if action == "verify":
            j = uncert.argmax()
            checks.append(j)
            M0[j] = z["F"][j + 1]
        elif action == "measure":
            j = delta.argmax()
            used.append(j)
            fresh = False
            H = H + M0[j]
        elif action == "refresh":
            fresh = True
            H = A.copy()
        else:
            p = np.clip(p + move, 0, 1)
        ids = [0] + [u + 1 for u in used]
        T = z["J"][ids].reshape(-1, d) / s
        A = T.T @ T + 1600 * np.eye(d)
        rhs = T.T @ ((obs[ids] - z["y"][ids]).flatten() / s) - A @ (p - a)

    if policy == "reserve":
        assert not pending
    return p, events, remaining, used, checks, fresh


def run(n):
    W, Y, J = setup(n)
    rows = []
    for i in range(192, 384):
        guard()
        z = dict(np.load(C / f"{n}-{i}.npz"))
        obs = observations(n, i, z)
        a, b = params(n, i)
        d = len(a)
        s = noise(n)
        B, V = basis(z["F"])
        G = info(n, predict(i, W, Y, J)[1][:, :32])
        for policy in ["adapt", "fixed", "measure"]:
            p, events, remaining, used, checks, fresh = allocate(
                a, z, obs, B, G, policy, s
            )
            rows.append(
                dict(
                    system=n,
                    i=i,
                    split="id" if i < 320 else "shift",
                    policy=policy,
                    spent=(16 - remaining) / 4,
                    measure=len(used),
                    verify=len(checks),
                    update=events.count("update"),
                    refresh=events.count("refresh"),
                    fresh_at_end=int(fresh),
                    mae=abs(p - b).mean(),
                    rmse=np.sqrt(np.mean((p - b) ** 2)),
                    actions=" ".join(events),
                )
            )
    write(P / f"budget-{n}.csv", rows)


if __name__ == "__main__":
    run(sys.argv[1])

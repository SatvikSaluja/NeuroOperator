from network import *

d = stack("inverse16-", 6)
ref = stack("jac", 6)["y"]


def jac(y):
    return (y[:, 1::2] - y[:, ::2])[:, :, :, ::4] / 0.002


rows = []
for seed in [0, *seeds]:
    if seed:
        p = d["p"].repeat(4, 0)
        p[:, :, :2] += np.tile(
            [[-0.001, 0], [0.001, 0], [0, -0.001], [0, 0.001]], (6, 1)
        )[:, None]
        y = forecast(
            model("frozen", seed), d["x"].repeat(4, 0), p, d["m"].repeat(4, 0)
        ).reshape(ref.shape)
    else:
        y = ref
    for label, sl in [
        ("E", slice(0, None, 2)),
        ("I", slice(1, None, 2)),
        ("both", slice(None)),
    ]:
        for i in range(6):
            J = jac(y)[i, :, sl].reshape(2, -1)
            B = jac(ref)[i, :, sl].reshape(2, -1)
            rank = np.linalg.matrix_rank(J)
            w = (
                3.92 * np.sqrt(np.diag(np.linalg.inv(J @ J.T / 4)))
                if rank == 2
                else [np.nan] * 2
            )
            for k, param in enumerate(["E", "I"]):
                v = metrics(y[i, :, sl], ref[i, :, sl])
                rows.append(
                    dict(
                        seed=seed,
                        case=i,
                        obs=label,
                        gain=param,
                        mV=v["mV"],
                        relative=v["relative"],
                        rank=rank,
                        width=w[k],
                        ratio=np.linalg.norm(J[k]) / np.linalg.norm(B[k]),
                        cos=np.dot(J[k], B[k])
                        / (np.linalg.norm(J[k]) * np.linalg.norm(B[k])),
                        sensitivity_error=np.linalg.norm(J[k] - B[k])
                        / np.linalg.norm(B[k]),
                    )
                )
write("sensitivity", rows)

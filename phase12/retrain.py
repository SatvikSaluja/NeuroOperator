import sys, json, os

sys.path.insert(0, "phase11")
os.makedirs("phase10/cache", exist_ok=True)
import train as t

t.C = t.Path(os.environ.get("RETRAIN_DIR", "phase12/cache/retrain"))
t.C.mkdir(parents=True, exist_ok=True)
k = "w60-11-512-7200"
z = t.np.load("phase12/fit_inputs.npz")
x, y, vx, b = [t.torch.from_numpy(z[n]) for n in ("x", "y", "vx", "b")]
t.fit(11, "w60", 512, 7200, 7200, (x, y), (vx, b))
w = t.torch.load(t.C / (k + ".pt"), weights_only=False)[1]
q = t.np.load(t.C / (k + "-7200.npz"))
a = t.score(q["v"], q["b"], 2)
b = json.load(open("phase12/retrain.json"))["archived"]
assert all(t.np.array_equal(w[i].numpy(), z[i]) for i in w)
assert t.np.array_equal(a, b)
print("Exact match for all tensors and four validation metrics")

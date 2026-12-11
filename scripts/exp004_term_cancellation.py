"""EXPLORATORY post-hoc check for Experiment 004 (not pre-registered; added after the confirmatory run).
Do the cue-specific parts of the U terms (dendritic D_mean, memory beta*M, inhibition -g_I*I) partly cancel?
Noise-free trials, Task A, delay 6, seeds 501-520, unchanged network. Compares the norm of the summed
cue-specific U deviation with the individual term norms, and the cosine between memory and inhibition terms."""
import json
import numpy as np
from neurogenesis.exp004_encoding import run_trial
from neurogenesis.exp001b import network_config
from neurogenesis.experiment_runner import rng_for
from neurogenesis.network import Network

out = {}
for mem in ("dual", "none"):
    rows = []
    for seed in range(501, 521):
        net = Network(network_config(mem), rng_for(seed, 0))
        C = np.array([run_trial(net, c, 6, 0.0, "all", None)["comp"] for c in range(4)])   # (cue, K, 5, n)
        cs = C - C.mean(0, keepdims=True)
        D, M, I = cs[:, :, 0], cs[:, :, 3], cs[:, :, 4]
        tot = D + M + I
        n = lambda X: np.linalg.norm(X, axis=-1).mean(0)                                   # mean over cues, per step
        cos = (M * I).sum(-1) / np.maximum(np.linalg.norm(M, axis=-1) * np.linalg.norm(I, axis=-1), 1e-30)
        rows.append(dict(D=n(D), M=n(M), I=n(I), total=n(tot), cos_MI=cos.mean(0)))
    agg = {k: np.mean([r[k] for r in rows], axis=0).round(5).tolist() for k in rows[0]}
    agg["total_over_max_term"] = (np.array(agg["total"]) / np.maximum(np.max([agg["D"], agg["M"], agg["I"]], axis=0), 1e-30)).round(3).tolist()
    out[mem] = agg
print(json.dumps(out, indent=1))
json.dump(out, open("results/experiment_004/posthoc_term_cancellation.json", "w"), indent=1)

"""Size of the tree models of a station and number of comparisons per warning."""

import os, pickle, numpy as np

m = pickle.load(open(os.environ["ADAGE_CACHE"] + "/res/sky_full_K3_r0_model.pkl", "rb"))


def size(model):
    """Trees, leaves, mean and largest number of comparisons."""

    def depths(n, k=0):
        if "left_child" not in n:
            return [(k, n.get("leaf_count", 1))]
        return depths(n["left_child"], k + 1) + depths(n["right_child"], k + 1)

    q = [depths(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]
    mean = sum(sum(k * c for k, c in t) / sum(c for _, c in t) for t in q)
    return len(q), sum(len(t) for t in q), mean, sum(max(k for k, _ in t) for t in q)


trees, leaves, mean, most = np.sum([size(m["kept"]["model"][0])] + [size(x[2]) for x in m["models"]], 0)
branches = leaves - trees
print(
    f"{trees:.0f} trees, {branches:.0f} branches, {leaves:.0f} leaves, {(10 * branches + 4 * leaves) / 1000:.0f} kB"
)
print(
    f"comparisons per warning: {mean:.0f} on average, {most:.0f} at most; {most * 200 / 48e6 * 1000:.0f} ms at 48 MHz with 200 cycles each"
)

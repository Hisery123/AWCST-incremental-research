"""Run a named stage over slices x seeds. Each run is independent and never overwrites.

  python grid.py --stage P0 --slices 151508 --seeds 42 43 44
  python grid.py --stage P1 --slices 151507 151508 151669 151673 --seeds 42 43 44 --base graphst

Set AWCST_DATA_DIR (folder with <slice>.h5ad), optionally AWCST_OUT_DIR and RSCRIPT.
"""
import argparse
import traceback

import awcst2

LEGACY = dict(norm_scope="hvg", zero_center=1, sym=0)
GRAPHST = dict(norm_scope="all", zero_center=0, sym=1)

# P0: protocol factorial. PCA dimension, clusterer and refinement are evaluated
# post hoc from every run, so only training-side switches need separate runs.
P0 = {
    "P0_legacy":   LEGACY,                                   # = B1
    "P0_fixedw":   dict(LEGACY, weight="fixed"),             # = B3, paired seeds
    "P0_nozc":     dict(LEGACY, zero_center=0),
    "P0_sym":      dict(LEGACY, sym=1),
    "P0_normall":  dict(LEGACY, norm_scope="all"),
    "P0_graphst":  GRAPHST,
    "P0_graphst_fixedw": dict(GRAPHST, weight="fixed"),
    "P0_graphst_noCL":   dict(GRAPHST, lam=0.0),
}


def p1(base):
    b = {"legacy": LEGACY, "graphst": GRAPHST, "normall": P0["P0_normall"]}[base]
    return {
        "M0_base":        b,
        "M0_fixedw":      dict(b, weight="fixed"),
        "A1_localmmd":    dict(b, weight="local_mmd"),
        "A1_shuffled":    dict(b, weight="local_mmd", shuffle_w=1),
        "A2_prior":       dict(b, weight="prior"),
        "A2_shuffled":    dict(b, weight="prior", shuffle_w=1),
        "B_excl1":        dict(b, weight="fixed", neg_excl_hops=1),
        "B_excl2":        dict(b, weight="fixed", neg_excl_hops=2),
        "B_excl2_feat":   dict(b, weight="fixed", neg_excl_hops=2, neg_excl_feat=1),
        "C_gate":         dict(b, weight="fixed", fusion="gate"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["P0", "P1"], required=True)
    ap.add_argument("--base", choices=["legacy", "graphst", "normall"], default="graphst")
    ap.add_argument("--slices", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--only", nargs="*", help="subset of variant names")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--label_key")
    ap.add_argument("--h5ad", help="explicit file; only valid with a single slice")
    g = ap.parse_args()
    assert not (g.h5ad and len(g.slices) > 1), "--h5ad needs exactly one slice"
    variants = P0 if g.stage == "P0" else p1(g.base)
    if g.only:
        variants = {k: v for k, v in variants.items() if k in g.only}
    failed = []
    for sl in g.slices:
        for seed in g.seeds:
            for tag, kw in variants.items():
                argv = ["--slice", sl, "--seed", str(seed), "--tag", tag,
                        "--epochs", str(g.epochs)]
                if g.h5ad:
                    argv += ["--h5ad", g.h5ad]
                if g.label_key:
                    argv += ["--label_key", g.label_key]
                for k, v in kw.items():
                    argv += [f"--{k}", str(v)]
                try:
                    awcst2.run(awcst2.parser().parse_args(argv))
                except Exception:
                    failed.append((tag, sl, seed))
                    traceback.print_exc()
    print("FAILED RUNS:", failed if failed else "none")

import pandas as pd, os, ast

def main():
    BASE = os.getcwd()
    OUT = os.path.join(BASE, "results", "56_pySCENIC")
    CIS = os.path.join(BASE, "data", "cistarget")
    FEATHERS = [os.path.join(CIS, "hg38_500bp.mc9nr.genes_vs_motifs.rankings.feather")]
    MOTIF2TF = os.path.join(CIS, "motifs-v9-nr.hgnc-m0.001-o0.0.tbl")
    from pyscenic.utils import modules_from_adjacencies
    from pyscenic.prune import prune2df
    ex = pd.read_csv(os.path.join(OUT, "microglia_counts_filtered.tsv.gz"), sep="\t", index_col=0)
    adj = pd.read_csv(os.path.join(OUT, "grn_adjacencies.tsv"), sep="\t", header=None, names=["TF", "target", "importance"])
    modules = modules_from_adjacencies(adj, ex)
    sel = [m for m in modules if m.name.split("(")[0] in ("AHRR","SOX13","SOX11","SOX10","SNAI1","SMC3")]
    print("modules:", [m.name for m in sel], flush=True)
    from distributed import LocalCluster, Client
    cluster = LocalCluster(n_workers=1, threads_per_worker=1, memory_limit="6GB", processes=True, silence_logs=50)
    client = Client(cluster)
    from ctxcore.rnkdb import FeatherRankingDatabase
    rnkdbs = [FeatherRankingDatabase(fname=f, name=os.path.basename(f)) for f in FEATHERS]
    df = prune2df(rnkdbs, sel, MOTIF2TF, client_or_address=client)
    client.close(); cluster.close()
    print("df shape:", df.shape, "nlevels:", df.columns.nlevels)
    print("index name:", df.index.name, "index sample:", list(df.index[:3]))
    d = df.copy()
    if d.columns.nlevels == 2:
        d.columns = d.columns.droplevel(0)
    print("flat cols:", d.columns.tolist())
    r0 = d.iloc[0]
    print("Context:", r0["Context"], type(r0["Context"]))
    tg = r0["TargetGenes"]
    print("TargetGenes type:", type(tg))
    tg2 = ast.literal_eval(tg) if isinstance(tg, str) else tg
    print("parsed sample:", list(tg2)[:3])

if __name__ == "__main__":
    main()

import pandas as pd
def main():
    from arboreto.algo import grnboost2
    from distributed import LocalCluster, Client
    ex = pd.read_csv(r"results/56_pySCENIC/microglia_counts_filtered.tsv.gz", sep="\t", index_col=0)
    tfs = pd.read_csv(r"data/cistarget/allTFs_hg38.txt", header=None)[0].str.strip()
    tf_names = [t for t in tfs if t in ex.columns][:30]
    genes = tf_names + [c for c in ex.columns if c not in tf_names][:500]
    exs = ex[genes]
    cluster = LocalCluster(n_workers=2, threads_per_worker=2, memory_limit="8GB",
                           processes=True, silence_logs=40, dashboard_address=None)
    client = Client(cluster)
    adj = grnboost2(expression_data=exs, tf_names=tf_names, client_or_address=client, seed=0)
    client.close(); cluster.close()
    print("SMOKE OK, edges:", len(adj))
if __name__ == "__main__":
    main()

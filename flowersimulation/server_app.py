"""flowersimulation: A 3-layer Hierarchical Federated Learning (HFL) ServerApp."""

import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from flowersimulation.hfl import (
    aggregate_global_round,
    build_edge_train_messages,
    build_leader_messages_with_satellite_failures,
    build_run_tag,
    create_global_strategy,
    group_replies_by_cluster,
    partition_nodes_into_clusters,
    rename_metric_prefix,
    sample_cluster_nodes,
    summarize_cluster_replies,
    wait_for_available_nodes,
)
from flowersimulation.task import (
    create_log_reg_and_instantiate_parameters,
    get_model_params,
    get_payload_size_bytes,
    global_evaluate,
    set_all_seeds,
    set_model_params,
)

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the 3-layer HFL ServerApp."""

    # 1. Set global seed at the start
    seed = int(context.run_config["seed"])
    set_all_seeds(seed)
    sampling_rng = random.Random(seed)
    satellite_rng = np.random.default_rng(seed + 10000)

    # 2. Read run config (baseline + HFL parameters)
    fl_algo: str = str(context.run_config["fl-algorithm"])
    dataset_name: str = str(context.run_config["dataset-name"])
    fraction: float = float(context.run_config["fraction"])
    failure_rate: float = float(context.run_config["failure-rate"])
    iid = context.run_config["iid"]
    min_available_clients: int = int(context.run_config["min-available-clients"])

    num_clusters: int = int(context.run_config["num-clusters"])
    edge_rounds: int = int(context.run_config["edge-rounds"])
    num_global_rounds: int = int(context.run_config["num-global-rounds"])
    edge_failure_rate: float = float(context.run_config["edge-failure-rate"])

    balance_type = dataset_name.split("_")[1].replace(".csv", "")
    factors = {
        "fl_algo": fl_algo,
        "dataset_balance_type": balance_type,
        "fraction": fraction,
        "failure_rate": failure_rate,
        "iid": iid,
        "seed": seed,
        "num_clusters": num_clusters,
        "edge_rounds": edge_rounds,
        "num_global_rounds": num_global_rounds,
        "edge_failure_rate": edge_failure_rate,
    }

    print(
        f"HFL | Algorithm: {fl_algo}, Dataset: {dataset_name}, Fraction: {fraction}, "
        f"Sat Failure Rate: {failure_rate}, Edge Failure Rate: {edge_failure_rate}, "
        f"Clusters: {num_clusters}, Edge Rounds (k2): {edge_rounds}, "
        f"Global Rounds: {num_global_rounds}, IID: {iid}, Seed: {seed}"
    )

    # 3. Initialize model and global ArrayRecord
    penalty = context.run_config["penalty"]
    local_epochs = int(context.run_config["local-epochs"])
    model = create_log_reg_and_instantiate_parameters(
        penalty, max_iter_per_round=local_epochs, seed=seed
    )
    global_arrays = ArrayRecord(get_model_params(model))

    # 4. Instantiate per-layer strategies:
    #    - Edge (Cluster Leaders): FedAvg exclusively
    #    - Cloud (Global Server): configured `fl-algorithm` (persistent instance for FedOpt state)
    edge_strategy = FedAvg(fraction_train=fraction, fraction_evaluate=fraction)
    global_strategy = create_global_strategy(fl_algo=fl_algo, fraction=fraction)

    # 5. Discover nodes and partition deterministically into clusters
    min_nodes_required = max(min_available_clients, num_clusters)
    all_node_ids = wait_for_available_nodes(grid, min_available_nodes=min_nodes_required)
    clusters, node_to_cluster = partition_nodes_into_clusters(all_node_ids, num_clusters)
    print(
        f"Partitioned {len(all_node_ids)} FPSOs into {num_clusters} clusters "
        f"(sizes: {[len(clusters[c]) for c in range(num_clusters)]})."
    )

    global_rows: list[dict] = []
    cluster_rows: list[dict] = []
    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    # 6. Initial centralized evaluation (global_round = 0)
    init_eval_metrics = global_evaluate(0, global_arrays, dataset_name, seed=seed)
    init_row = {
        "global_round": 0,
        "total_edge_round": 0,
        "num_leaders_responded": 0,
        "comm_satellite_download_bytes": 0,
        "comm_satellite_upload_bytes": 0,
        "comm_edge_download_bytes_total": 0,
        "comm_edge_upload_bytes_total": 0,
    }
    init_row.update(dict(init_eval_metrics))
    init_row.update(factors)
    global_rows.append(init_row)

    # 7. Hierarchical 3-layer FL loop
    for global_round in range(1, num_global_rounds + 1):
        print(f"\n[GLOBAL ROUND {global_round}/{num_global_rounds}]")

        # 7a. Cloud -> Cluster Leaders distribution
        cluster_arrays: dict[int, ArrayRecord] = {
            c: global_arrays for c in range(num_clusters)
        }
        comm_satellite_download_bytes = num_clusters * get_payload_size_bytes(
            global_arrays
        )
        comm_edge_download_bytes_total = 0
        comm_edge_upload_bytes_total = 0

        # Track per-cluster state across the k2 edge rounds for cloud upload
        cluster_cycle_examples: dict[int, int] = {c: 0 for c in range(num_clusters)}
        cluster_last_metrics: dict[int, MetricRecord | None] = {
            c: None for c in range(num_clusters)
        }

        # 7b. Inner loop: k2 edge rounds (FPSOs <-> Cluster Leaders)
        for edge_round in range(1, edge_rounds + 1):
            total_edge_round = (global_round - 1) * edge_rounds + edge_round
            print(
                f"  [Edge Round {edge_round}/{edge_rounds} "
                f"| Total Edge Round {total_edge_round}]"
            )

            sampled_by_cluster = sample_cluster_nodes(clusters, fraction, sampling_rng)
            edge_messages, edge_dl_by_cluster = build_edge_train_messages(
                cluster_arrays=cluster_arrays,
                sampled_by_cluster=sampled_by_cluster,
                global_round=global_round,
                edge_round=edge_round,
                total_edge_round=total_edge_round,
            )

            # Single batched dispatch across all clusters for simulator parallelism
            all_replies = (
                list(grid.send_and_receive(edge_messages)) if edge_messages else []
            )
            replies_by_cluster = group_replies_by_cluster(
                all_replies, node_to_cluster, num_clusters
            )

            all_valid_edge_replies = []

            # Cluster-level aggregation (FedAvg) + edge evaluation logging
            for cluster_id in range(num_clusters):
                c_replies = replies_by_cluster[cluster_id]
                (
                    valid_replies,
                    num_responded,
                    c_num_examples,
                    c_upload_bytes,
                ) = summarize_cluster_replies(
                    c_replies, weighted_by_key=edge_strategy.weighted_by_key
                )
                all_valid_edge_replies.extend(valid_replies)

                c_download_bytes = edge_dl_by_cluster[cluster_id]
                comm_edge_download_bytes_total += c_download_bytes
                comm_edge_upload_bytes_total += c_upload_bytes

                if valid_replies:
                    agg_c_arrays, agg_c_metrics = edge_strategy.aggregate_train(
                        total_edge_round, valid_replies
                    )
                    if agg_c_arrays is not None:
                        cluster_arrays[cluster_id] = agg_c_arrays
                    if agg_c_metrics is not None:
                        cluster_last_metrics[cluster_id] = agg_c_metrics
                    cluster_cycle_examples[cluster_id] += c_num_examples

                # Evaluate updated cluster model reusing global_evaluate (prefix -> "cluster_")
                c_eval_record = global_evaluate(
                    total_edge_round,
                    cluster_arrays[cluster_id],
                    dataset_name,
                    seed=seed,
                )
                c_eval_metrics = rename_metric_prefix(
                    c_eval_record, old_prefix="global_", new_prefix="cluster_"
                )

                cluster_row = {
                    "global_round": global_round,
                    "edge_round": edge_round,
                    "total_edge_round": total_edge_round,
                    "cluster_id": cluster_id,
                    "num_clients_sampled": len(sampled_by_cluster[cluster_id]),
                    "num_clients_responded": num_responded,
                    "cluster_num_examples": c_num_examples,
                    "comm_edge_download_bytes": c_download_bytes,
                    "comm_edge_upload_bytes": c_upload_bytes,
                }
                cluster_row.update(c_eval_metrics)
                cluster_row.update(factors)
                cluster_rows.append(cluster_row)

            # Aggregate client training metrics for this edge round
            if all_valid_edge_replies:
                agg_train_metrics = edge_strategy.train_metrics_aggr_fn(
                    [msg.content for msg in all_valid_edge_replies],
                    edge_strategy.weighted_by_key,
                )
                train_row = {
                    "round": total_edge_round,
                    "global_round": global_round,
                    "edge_round": edge_round,
                    "total_edge_round": total_edge_round,
                }
                train_row.update(dict(agg_train_metrics))
                train_row.update(factors)
                train_rows.append(train_row)

        # 7c. Satellite upload (Cluster Leaders -> Cloud) & Global Aggregation
        (
            leader_messages,
            surviving_leader_ids,
            comm_satellite_upload_bytes,
        ) = build_leader_messages_with_satellite_failures(
            cluster_arrays=cluster_arrays,
            cluster_train_metrics=cluster_last_metrics,
            cluster_num_examples=cluster_cycle_examples,
            clusters=clusters,
            global_round=global_round,
            satellite_failure_rate=failure_rate,
            sat_rng=satellite_rng,
            weighted_by_key=global_strategy.weighted_by_key,
        )

        global_arrays, _ = aggregate_global_round(
            global_strategy=global_strategy,
            global_round=global_round,
            global_arrays=global_arrays,
            leader_messages=leader_messages,
        )

        # 7d. Global centralized evaluation
        total_edge_round_end = global_round * edge_rounds
        global_eval_metrics = global_evaluate(
            global_round, global_arrays, dataset_name, seed=seed
        )
        global_row = {
            "global_round": global_round,
            "total_edge_round": total_edge_round_end,
            "num_leaders_responded": len(surviving_leader_ids),
            "comm_satellite_download_bytes": comm_satellite_download_bytes,
            "comm_satellite_upload_bytes": comm_satellite_upload_bytes,
            "comm_edge_download_bytes_total": comm_edge_download_bytes_total,
            "comm_edge_upload_bytes_total": comm_edge_upload_bytes_total,
        }
        global_row.update(dict(global_eval_metrics))
        global_row.update(factors)
        global_rows.append(global_row)

        # 7e. Client-side federated evaluation (per global round)
        eval_messages = list(
            global_strategy.configure_evaluate(
                global_round, global_arrays, ConfigRecord(), grid
            )
        )
        if eval_messages:
            eval_replies = list(grid.send_and_receive(eval_messages))
            agg_eval_metrics = global_strategy.aggregate_evaluate(
                global_round, eval_replies
            )
            if agg_eval_metrics is not None:
                eval_row = {
                    "round": global_round,
                    "global_round": global_round,
                    "total_edge_round": total_edge_round_end,
                }
                eval_row.update(dict(agg_eval_metrics))
                eval_row.update(factors)
                eval_rows.append(eval_row)

    # 8. Save final global model and CSV results
    run_tag = build_run_tag(
        fl_algo=fl_algo,
        balance_type=balance_type,
        fraction=fraction,
        failure_rate=failure_rate,
        iid=iid,
        seed=seed,
        num_clusters=num_clusters,
        edge_rounds=edge_rounds,
        edge_failure_rate=edge_failure_rate,
    )

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    print("\nSaving final model to disk...")
    ndarrays = global_arrays.to_numpy_ndarrays()
    set_model_params(model, ndarrays)
    joblib.dump(model, models_dir / f"logreg_model_{run_tag}.pkl")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    pd.DataFrame(global_rows).to_csv(
        results_dir / f"global_metrics_{run_tag}.csv", index=False
    )
    pd.DataFrame(cluster_rows).to_csv(
        results_dir / f"cluster_metrics_{run_tag}.csv", index=False
    )
    pd.DataFrame(train_rows).to_csv(
        results_dir / f"train_metrics_{run_tag}.csv", index=False
    )
    pd.DataFrame(eval_rows).to_csv(
        results_dir / f"eval_metrics_{run_tag}.csv", index=False
    )

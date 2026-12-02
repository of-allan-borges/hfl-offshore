"""Hierarchical Federated Learning (HFL) utilities for 3-layer offshore FL.

Layers:
    1. FPSOs (clients) <-> Cluster Leaders (edge aggregation via FedAvg)
    2. Cluster Leaders <-> Global Cloud Server (global strategy: FedAvg/FedOpt)
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterable

import numpy as np
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAdagrad, FedAdam, FedAvg, FedYogi, Strategy
from flwr.serverapp.strategy.fedopt import FedOpt
from flwr.serverapp.strategy.strategy_utils import validate_message_reply_consistency

from flowersimulation.task import get_payload_size_bytes


def wait_for_available_nodes(
    grid: Grid,
    min_available_nodes: int,
    poll_interval_s: float = 1.0,
) -> list[int]:
    """Wait until at least `min_available_nodes` are registered on the Grid."""
    while True:
        node_ids = sorted(grid.get_node_ids())
        if len(node_ids) >= min_available_nodes:
            return node_ids
        print(
            f"Waiting for nodes to connect: {len(node_ids)} connected "
            f"(minimum required: {min_available_nodes})."
        )
        time.sleep(poll_interval_s)


def partition_nodes_into_clusters(
    node_ids: list[int],
    num_clusters: int,
) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Deterministically partition sorted node IDs into balanced clusters.

    For 55 nodes and 5 clusters, produces 5 clusters of 11 FPSOs each.

    Returns
    -------
    tuple[dict[int, list[int]], dict[int, int]]
        - Mapping `cluster_id -> list[node_id]`
        - Reverse mapping `node_id -> cluster_id`
    """
    if num_clusters < 1:
        raise ValueError(f"num_clusters must be >= 1, got {num_clusters}.")
    sorted_ids = sorted(node_ids)
    if len(sorted_ids) < num_clusters:
        raise ValueError(
            f"Cannot form {num_clusters} clusters from only {len(sorted_ids)} nodes."
        )

    clusters: dict[int, list[int]] = {}
    node_to_cluster: dict[int, int] = {}
    total = len(sorted_ids)

    for cluster_id in range(num_clusters):
        start = (cluster_id * total) // num_clusters
        end = ((cluster_id + 1) * total) // num_clusters
        members = sorted_ids[start:end]
        clusters[cluster_id] = members
        for nid in members:
            node_to_cluster[nid] = cluster_id

    return clusters, node_to_cluster


def sample_cluster_nodes(
    clusters: dict[int, list[int]],
    fraction: float,
    rng: random.Random,
) -> dict[int, list[int]]:
    """Sample a subset of FPSOs inside each cluster using `fraction`."""
    sampled: dict[int, list[int]] = {}
    for cluster_id, members in clusters.items():
        if fraction <= 0.0 or not members:
            sampled[cluster_id] = []
            continue
        sample_size = min(len(members), max(1, int(len(members) * fraction)))
        sampled[cluster_id] = rng.sample(members, sample_size)
    return sampled


def build_edge_train_messages(
    cluster_arrays: dict[int, ArrayRecord],
    sampled_by_cluster: dict[int, list[int]],
    global_round: int,
    edge_round: int,
    total_edge_round: int,
) -> tuple[list[Message], dict[int, int]]:
    """Create a single batch of TRAIN messages for all clusters in one edge round.

    Also computes per-cluster downlink traffic (Leader -> sampled FPSOs).
    """
    messages: list[Message] = []
    edge_download_bytes: dict[int, int] = {}

    for cluster_id, node_ids in sampled_by_cluster.items():
        arrays = cluster_arrays[cluster_id]
        payload_bytes = get_payload_size_bytes(arrays)
        edge_download_bytes[cluster_id] = len(node_ids) * payload_bytes

        if not node_ids:
            continue

        config = ConfigRecord(
            {
                "server-round": total_edge_round,
                "global-round": global_round,
                "edge-round": edge_round,
                "cluster-id": cluster_id,
            }
        )
        record = RecordDict({"arrays": arrays, "config": config})
        group_id = f"g{global_round}-e{edge_round}-c{cluster_id}"

        for node_id in node_ids:
            messages.append(
                Message(
                    content=record,
                    message_type=MessageType.TRAIN,
                    dst_node_id=node_id,
                    group_id=group_id,
                )
            )

    return messages, edge_download_bytes


def group_replies_by_cluster(
    replies: Iterable[Message],
    node_to_cluster: dict[int, int],
    num_clusters: int,
) -> dict[int, list[Message]]:
    """Group received Flower reply Messages by their sender's cluster ID."""
    grouped: dict[int, list[Message]] = {c: [] for c in range(num_clusters)}
    for msg in replies:
        src_node_id = msg.metadata.src_node_id
        cluster_id = node_to_cluster.get(src_node_id)
        if cluster_id is not None:
            grouped[cluster_id].append(msg)
    return grouped


def summarize_cluster_replies(
    replies: list[Message],
    weighted_by_key: str = "num-examples",
) -> tuple[list[Message], int, int, int]:
    """Filter valid replies and compute sample counts and edge upload bytes.

    Returns
    -------
    tuple[list[Message], int, int, int]
        - `valid_replies`: non-error reply Messages
        - `num_responded`: count of valid replies
        - `cluster_num_examples`: sum of `weighted_by_key` across valid replies
        - `comm_edge_upload_bytes`: sum of uploaded bytes from valid FPSOs
    """
    valid_replies = [msg for msg in replies if not msg.has_error()]
    cluster_num_examples = 0
    comm_edge_upload_bytes = 0

    for msg in valid_replies:
        metrics = msg.content["metrics"]
        cluster_num_examples += int(metrics[weighted_by_key])
        if "comm_upload_bytes" in metrics:
            comm_edge_upload_bytes += int(metrics["comm_upload_bytes"])
        elif "arrays" in msg.content:
            comm_edge_upload_bytes += get_payload_size_bytes(msg.content["arrays"])

    return (
        valid_replies,
        len(valid_replies),
        cluster_num_examples,
        comm_edge_upload_bytes,
    )


def build_leader_messages_with_satellite_failures(
    cluster_arrays: dict[int, ArrayRecord],
    cluster_train_metrics: dict[int, MetricRecord | None],
    cluster_num_examples: dict[int, int],
    clusters: dict[int, list[int]],
    global_round: int,
    satellite_failure_rate: float,
    sat_rng: np.random.Generator,
    weighted_by_key: str = "num-examples",
) -> tuple[list[Message], list[int], int]:
    """Simulate satellite link failures (Leader -> Cloud) and build leader Messages.

    Re-injects `"num-examples"` (sum of valid FPSO samples for that cluster) into
    each leader's `MetricRecord` and validates consistency across all surviving
    leader messages using Flower's `validate_message_reply_consistency`.

    Returns
    -------
    tuple[list[Message], list[int], int]
        - `leader_messages`: synthetic reply Messages for surviving cluster leaders
        - `surviving_leader_ids`: cluster IDs whose upload reached the cloud
        - `comm_satellite_upload_bytes`: total bytes uploaded by surviving leaders
    """
    leader_messages: list[Message] = []
    surviving_leader_ids: list[int] = []
    comm_satellite_upload_bytes = 0

    for cluster_id in sorted(clusters.keys()):
        num_examples = int(cluster_num_examples.get(cluster_id, 0))
        metrics = cluster_train_metrics.get(cluster_id)

        # Simulate satellite link dropout (Leader <-> Cloud)
        satellite_failed = bool(sat_rng.random() < satellite_failure_rate)
        if satellite_failed:
            print(
                f"  [Global Round {global_round}] Cluster {cluster_id} leader "
                f"failed satellite upload (failure_rate={satellite_failure_rate})."
            )
            continue

        # Skip clusters that had zero valid FPSO updates during the edge cycle
        if num_examples <= 0 or metrics is None:
            print(
                f"  [Global Round {global_round}] Cluster {cluster_id} skipped "
                f"global upload (no valid edge updates in cycle)."
            )
            continue

        leader_metric_dict = dict(metrics)
        leader_metric_dict[weighted_by_key] = num_examples
        leader_record = RecordDict(
            {
                "arrays": cluster_arrays[cluster_id],
                "metrics": MetricRecord(leader_metric_dict),
            }
        )
        # Use the first FPSO node ID of the cluster as the leader's nominal ID
        leader_node_id = clusters[cluster_id][0]
        leader_msg = Message(
            content=leader_record,
            message_type=MessageType.TRAIN,
            dst_node_id=leader_node_id,
            group_id=f"global-{global_round}-leader-{cluster_id}",
        )

        leader_messages.append(leader_msg)
        surviving_leader_ids.append(cluster_id)
        comm_satellite_upload_bytes += get_payload_size_bytes(
            cluster_arrays[cluster_id]
        )

    if leader_messages:
        validate_message_reply_consistency(
            replies=[msg.content for msg in leader_messages],
            weighted_by_key=weighted_by_key,
            check_arrayrecord=True,
        )

    return leader_messages, surviving_leader_ids, comm_satellite_upload_bytes


def create_global_strategy(fl_algo: str, fraction: float) -> Strategy:
    """Instantiate the Cloud Global strategy (FedAvg or FedOpt variant)."""
    if fl_algo == "FedAvg":
        return FedAvg(fraction_train=fraction, fraction_evaluate=fraction)
    if fl_algo == "FedAdagrad":
        return FedAdagrad(fraction_train=fraction, fraction_evaluate=fraction)
    if fl_algo == "FedAdam":
        return FedAdam(fraction_train=fraction, fraction_evaluate=fraction)
    if fl_algo == "FedYogi":
        return FedYogi(fraction_train=fraction, fraction_evaluate=fraction)
    raise ValueError(f"Algorithm {fl_algo} not supported.")


def aggregate_global_round(
    global_strategy: Strategy,
    global_round: int,
    global_arrays: ArrayRecord,
    leader_messages: list[Message],
) -> tuple[ArrayRecord, MetricRecord | None]:
    """Run global cloud aggregation while preserving FedOpt internal state (`m_t`, `v_t`).

    Synchronizes `global_strategy.current_arrays` before calling `aggregate_train`
    whenever `global_strategy` is a `FedOpt` subclass (`FedAdagrad`, `FedAdam`,
    `FedYogi`), since Flower only sets `current_arrays` inside `configure_train`.
    """
    if not leader_messages:
        print(
            f"  [Global Round {global_round}] WARNING: No cluster leaders "
            f"succeeded; keeping previous global model parameters."
        )
        return global_arrays, None

    if isinstance(global_strategy, FedOpt):
        global_strategy.current_arrays = {
            k: array.numpy() for k, array in global_arrays.items()
        }

    agg_arrays, agg_metrics = global_strategy.aggregate_train(
        global_round, leader_messages
    )
    if agg_arrays is None:
        return global_arrays, agg_metrics
    return agg_arrays, agg_metrics


def rename_metric_prefix(
    metric_record: MetricRecord,
    old_prefix: str,
    new_prefix: str,
) -> dict[str, int | float | list[int] | list[float]]:
    """Rename metric keys starting with `old_prefix` to `new_prefix`."""
    renamed: dict[str, int | float | list[int] | list[float]] = {}
    for key, value in dict(metric_record).items():
        if key.startswith(old_prefix):
            renamed[f"{new_prefix}{key[len(old_prefix):]}"] = value
        else:
            renamed[key] = value
    return renamed


def build_run_tag(
    fl_algo: str,
    balance_type: str,
    fraction: float,
    failure_rate: float,
    iid: int | str,
    seed: int,
    num_clusters: int,
    edge_rounds: int,
    edge_failure_rate: float,
) -> str:
    """Build filename suffix identifying all HFL and baseline experiment factors."""
    return (
        f"{fl_algo}_{balance_type}_"
        f"{int(round(fraction * 100))}_{int(round(failure_rate * 100))}_"
        f"{iid}_{seed}_"
        f"C{num_clusters}_K{edge_rounds}_ef{int(round(edge_failure_rate * 100))}"
    )

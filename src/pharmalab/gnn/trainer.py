import resource
import sys

from ..dl import trainer as training


def graph_batch(batch, device):
    batch = batch.to(device)
    if batch.y.shape != (batch.num_graphs, 1):
        raise ValueError("Для каждого графа требуется одно значение LogS")
    return batch, batch.y


def train_one_epoch(model, dataloader, optimizer, criterion, device, max_grad_norm=5.0):
    nodes, edges = 0, 0

    def unpack(batch, device):
        nonlocal nodes, edges
        nodes += batch.num_nodes
        edges += batch.num_edges
        return graph_batch(batch, device)

    result = training.train_one_epoch(model, dataloader, optimizer, criterion, device,
                                      max_grad_norm, unpack_batch=unpack)
    seconds = result["epoch_time_seconds"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["throughput"] = {
        "graphs_per_second": result["samples_processed"] / seconds,
        "nodes_per_second": nodes / seconds, "edges_per_second": edges / seconds,
        "nodes_processed": nodes, "directed_edges_processed": edges,
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }
    return result


def validate_one_epoch(model, dataloader, criterion, device, *, target_by_id):
    return training.validate_one_epoch(model, dataloader, criterion, device,
                                       target_by_id=target_by_id, unpack_batch=graph_batch)


def fit_model(model, train_loader, validation_loader, config, device, **kwargs):
    config = {**config, "loss_function": config["loss"]["name"], "huber_delta": config["loss"]["delta"],
              "optimizer": {"betas": [0.9, 0.999], "eps": 1e-8, **config["optimizer"]}}
    return training.fit_model(model, train_loader, validation_loader, config, device, **kwargs,
                              train_epoch=train_one_epoch, validate_epoch=validate_one_epoch)

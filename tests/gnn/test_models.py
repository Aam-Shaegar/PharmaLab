import io

import pytest
import torch
from torch.nn import functional as F

from pharmalab.gnn.atom_features import ATOM_STEREO_SLICE
from pharmalab.gnn.bond_features import BOND_STEREO_SLICE
from pharmalab.gnn.message_passing import aggregate_sum
from pharmalab.gnn.models import build_model

from .model_inputs import ARCHITECTURES, graph_batch


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_graph_prediction_and_embedding_shapes(architecture):
    batch = graph_batch()
    model = build_model(architecture).eval()
    with torch.inference_mode():
        prediction = model(batch)
        embeddings = model.encode(batch)
    assert prediction.shape == (batch.num_graphs, 1)
    assert embeddings.shape == (batch.num_graphs, 256)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(embeddings).all()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_backward_and_optimizer_step(architecture):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(515)
        batch = graph_batch()
        model = build_model(architecture, hidden_dim=32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        prediction = model(batch)
        target = torch.linspace(-1, 1, batch.num_graphs).reshape(-1, 1)
        F.huber_loss(prediction, target).backward()
        for parameter in model.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
        before = model.encoder.projection.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(before, model.encoder.projection.weight)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_checkpoint_roundtrip(architecture):
    batch = graph_batch()
    model = build_model(architecture, depth=5, hidden_dim=32).eval()
    with torch.inference_mode():
        prediction = model(batch)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = build_model(architecture, depth=5, hidden_dim=32).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(restored(batch), prediction, atol=0, rtol=0)


@pytest.mark.parametrize("architecture", ("gine", "gatv2", "mpnn"))
def test_edge_aware_operators_use_bond_features(architecture):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        batch = graph_batch(("CCO", "CC(=O)N"))
        changed = batch.clone()
        changed.edge_attr[0:2] = 3
        model = build_model(architecture, hidden_dim=32).eval()
        with torch.inference_mode():
            assert not torch.allclose(model(batch), model(changed), atol=1e-6)


@pytest.mark.parametrize("architecture", ("gcn", "atom_pooling"))
def test_edge_blind_controls_ignore_bond_features(architecture):
    batch = graph_batch()
    changed = batch.clone()
    changed.edge_attr.fill_(7)
    if architecture == "atom_pooling":
        changed.edge_index = changed.edge_index[:, :0]
        changed.edge_attr = changed.edge_attr[:0]
    model = build_model(architecture, hidden_dim=32).eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(batch), model(changed), atol=0, rtol=0)


@pytest.mark.parametrize("ablation", ("no_edges", "no_stereo"))
def test_feature_ablation_leaves_source_graph_intact(ablation):
    batch = graph_batch(("C[C@H](O)F", "F/C=C/F", "C"))
    masked = batch.clone()
    before = batch.clone()
    if ablation == "no_edges":
        masked.edge_attr.zero_()
    else:
        masked.x[:, ATOM_STEREO_SLICE] = 0
        masked.edge_attr[:, BOND_STEREO_SLICE] = 0
    full = build_model("gine", hidden_dim=32).eval()
    reduced = build_model("gine", ablation=ablation, hidden_dim=32).eval()
    reduced.load_state_dict(full.state_dict())
    with torch.inference_mode():
        torch.testing.assert_close(reduced(batch), full(masked), atol=0, rtol=0)
        torch.testing.assert_close(before.x, batch.x)
        torch.testing.assert_close(before.edge_attr, batch.edge_attr)
        torch.testing.assert_close(before.edge_index, batch.edge_index)


def test_three_steps_share_gru_and_message_parameters():
    model = build_model("mpnn", depth=3)
    steps = model.layer_modules()
    assert len(steps) == 3
    assert steps[0][0] is steps[1][0] is steps[2][0]
    batch = graph_batch()
    states = model.node_states(batch)
    assert len(states) == 4
    directed = model.message(states[0], batch.edge_index, batch.edge_attr)
    assert directed.shape == (batch.num_edges, 128)


@pytest.mark.parametrize("architecture", ["gcn", "gine", "gatv2", "atom_pooling"])
def test_convolutional_blocks_have_independent_parameters(architecture):
    model = build_model(architecture, depth=5, hidden_dim=32)
    weights = [{id(p) for p in module[0].parameters()} for module in model.layer_modules()]
    assert len(weights) == 5
    assert len(set.union(*weights)) == sum(map(len, weights))


@pytest.mark.parametrize("residual", [True, False])
def test_recurrent_ablation_removes_only_direct_update_gate_carry(residual):
    batch = graph_batch(("CCO", "C"))
    model = build_model("mpnn", depth=1, hidden_dim=16, residual=residual).eval()
    block = model.layer_modules()[0][0]
    with torch.no_grad():
        initial, actual = model.node_states(batch)
        messages = block.message(initial, batch.edge_index, batch.edge_attr)
        neighbors = aggregate_sum(messages, batch.edge_index[1], batch.num_nodes)
        cell = block.cell
        ir, iz, inn = F.linear(neighbors, cell.weight_ih, cell.bias_ih).chunk(3, dim=1)
        hr, hz, hn = F.linear(initial, cell.weight_hh, cell.bias_hh).chunk(3, dim=1)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        candidate = torch.tanh(inn + reset * hn)
        expected = (1 - update) * candidate
        if residual:
            expected += update * initial
        torch.testing.assert_close(actual, block.norm(expected), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("pooling", ["mean", "sum"])
def test_single_pooling_resizes_regression_head(pooling):
    model = build_model("gine", pooling=pooling)
    assert model.head[0].in_features == 128
    assert model.encode(graph_batch(("C",))).shape == (1, 128)


def test_hybrid_combines_descriptors_without_changing_graph_embeddings():
    batch = graph_batch()
    changed = batch.clone()
    changed.descriptors += 4.0
    model = build_model("hybrid", backbone="mpnn", hidden_dim=32).eval()
    assert model.backbone == "mpnn"
    with torch.inference_mode():
        torch.testing.assert_close(model.encode(changed), model.encode(batch), atol=0, rtol=0)
        assert not torch.allclose(model(changed), model(batch))
    assert model.head[0].in_features == 128


@pytest.mark.parametrize("architecture,kwargs", [
    ("unknown", {}), ("gine", {"pooling": "max"}), ("mpnn", {"depth": 0}),
    ("hybrid", {"backbone": "hybrid"}), ("gatv2", {"hidden_dim": 13}), ("gcn", {"ablation": "random"}),
])
def test_invalid_model_configuration(architecture, kwargs):
    with pytest.raises(ValueError):
        build_model(architecture, **kwargs)

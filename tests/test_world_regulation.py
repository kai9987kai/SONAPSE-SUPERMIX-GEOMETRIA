import numpy as np
import torch

from geometria.baselines import rollout
from geometria.regulation import gcre
from geometria.world_models import order_task as ot


def test_pair_class_is_a_bijection_on_ordered_pairs():
    a = torch.tensor([i for i in range(ot.K) for j in range(ot.K) if i != j])
    b = torch.tensor([j for i in range(ot.K) for j in range(ot.K) if i != j])
    c = ot.pair_class(a, b)
    assert sorted(c.tolist()) == list(range(ot.N_CLASSES))


def test_order_batch_has_two_marked_cues_and_decide_bit():
    x, y = ot.batch(16, 20, torch.Generator().manual_seed(0))
    assert (x[:, :, ot.K].sum(1) == 2).all() and (x[:, -1, -1] == 1).all()
    assert y.min() >= 0 and y.max() < ot.N_CLASSES


def test_wedge_feature_antisymmetric_and_symmetric_control():
    torch.manual_seed(0)
    c = ot.WedgeGRUCell(8, r=4, k=6, antisym=True)
    u, v = torch.randn(3, 4), torch.randn(3, 4)
    f = lambda p, q, s: (p @ c.A.T) * (q @ c.B.T) + s * (p @ c.B.T) * (q @ c.A.T)  # noqa: E731
    assert torch.allclose(f(u, v, -1), -f(v, u, -1), atol=1e-6)
    assert torch.allclose(f(u, v, 1), f(v, u, 1), atol=1e-6)
    assert torch.allclose(f(u, u, -1), torch.zeros(3, 6), atol=1e-6)


def test_matched_params_within_two_percent():
    t = ot.n_params(ot.SeqModel("gru", 32))
    for k in ("lstm", "grass_gru", "sym_gru"):
        assert abs(ot.n_params(ot.SeqModel(k, ot.matched_H(k, t))) - t) / t < 0.02


def test_gcre_baselines_and_decoders():
    tr = gcre.collect(rollout.seeds("train", 6), rng_seed=0)
    te = gcre.collect(rollout.seeds("dev", 3), rng_seed=1)
    assert tr["x"].shape[1] == 55 and tr["y"].shape[1] == gcre.NB and tr["mem"].shape[1] == 3 * gcre.MEM ** 2
    m = gcre.metrics(gcre.train_and_predict("persistence", tr, te), te)
    assert m["change_recall"] == 0 and 0 < m["bit_acc"] < 1
    for kind in ("gcre", "gcre_thr", "residual"):
        p = gcre.train_and_predict(kind, tr, te, epochs=1)
        assert p.shape == te["y"].shape and set(np.unique(p)) <= {0.0, 1.0}

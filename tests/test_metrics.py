from utils.metrics import recall_at_k, average_precision_at_k, ndcg_at_k


def test_recall_at_k():
    truth = [[1, 2, 3], [4], []]
    preds = [[1, 5, 6], [4, 7], [1]]
    # third user ignored (empty truth)
    assert abs(recall_at_k(truth, preds, 3) - ((1/3) + 1) / 2) < 1e-6


def test_map_at_k():
    truth = [[1, 2], [3]]
    preds = [[2, 1, 4], [3, 5]]
    # AP1: (1/1 + 2/2)/2 = 1.0, AP2: 1/1 = 1.0
    assert abs(average_precision_at_k(truth, preds, 3) - 1.0) < 1e-6


def test_ndcg_at_k():
    truth = [[1, 2], [3]]
    preds = [[2, 1, 4], [5, 3]]
    # ensure between 0 and 1 and > 0
    val = ndcg_at_k(truth, preds, 3)
    assert 0.0 <= val <= 1.0
    assert val > 0.0

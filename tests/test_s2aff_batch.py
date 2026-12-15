import pytest

import s2aff
from s2aff import S2AFF


class DummyNERPredictor:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, raw_affiliations):
        return [self.prediction for _ in raw_affiliations]


class DummyBatchRORIndex:
    def __init__(self):
        self.ror_dict = {
            "ror_early": {"name": "Early Org"},
            "ror_a": {"name": "Org A"},
            "ror_b": {"name": "Org B"},
        }

    def extract_ror(self, raw_affiliation):
        if "EARLY" in raw_affiliation:
            return "ror_early"
        return None

    def extract_grid_and_map_to_ror(self, _):
        return None

    def extract_isni_and_map_to_ror(self, _):
        return None

    def get_candidates_from_main_affiliation_rust_batch(
        self, mains, addresses, early_candidates_list
    ):
        # first non-early item has candidates, second has none
        return [["ror_a", "ror_b"], []], [[0.6, 0.4], []]


class DummyBatchPairwiseModel:
    def __init__(self):
        self.calls = []

    def batch_predict_with_rust_backend(self, affiliations, candidates_list, scores_list):
        self.calls.append(
            (list(affiliations), [list(c) for c in candidates_list], [list(s) for s in scores_list])
        )
        return [["ror_b", "ror_a"]], [[0.9, 0.2]]


def test_s2aff_batch_predict_rust_backend(monkeypatch):
    monkeypatch.setattr(
        s2aff, "parse_ner_prediction", lambda *_: (["Main"], ["Child"], ["Address"], ["early"])
    )
    monkeypatch.setattr(s2aff, "rust_available", lambda: True)

    ner = DummyNERPredictor([{"Example": "B-MAIN"}])
    ror_index = DummyBatchRORIndex()
    ror_index.ror_version = "v2.15-2026-10-20"
    pairwise = DummyBatchPairwiseModel()

    model = S2AFF(
        ner,
        ror_index,
        pairwise,
        pipeline="rust",
        look_for_extractable_ids=True,
    )

    raw_affiliations = [
        "EARLY affiliation with ror id",
        "Standard affiliation",
        "No candidates affiliation",
    ]

    outputs = model.predict(raw_affiliations)

    assert pairwise.calls
    assert pairwise.calls[0][0] == ["Standard affiliation"]
    assert outputs[0]["stage2_candidates"] == ["ror_early"]
    assert outputs[0]["stage2_scores"] == [1.0]
    assert outputs[1]["stage2_candidates"] == ["ror_b", "ror_a"]
    assert outputs[1]["stage2_scores"] == [0.9, 0.2]
    assert outputs[2]["stage2_candidates"] == ["NO_CANDIDATES_FOUND"]
    assert outputs[2]["stage2_scores"] == [0.0]
    assert [o["ror_version"] for o in outputs] == ["v2.15-2026-10-20"] * 3


def test_s2aff_init_falls_back_without_rust(monkeypatch):
    monkeypatch.setattr(s2aff, "rust_available", lambda: False)

    model = S2AFF(
        DummyNERPredictor([{"Example": "B-MAIN"}]),
        DummyBatchRORIndex(),
        DummyBatchPairwiseModel(),
        pipeline="rust",
    )

    assert model.stage1_pipeline == "python"
    assert model.stage2_pipeline == "python"


class DummyPythonRORIndex(DummyBatchRORIndex):
    def get_candidates_from_main_affiliation_python(self, main, address, early_candidates):
        return ["ror_a", "ror_b"], [0.6, 0.4]


class DummyPairwiseModel:
    def predict(self, raw_affiliation, candidates, scores):
        return ["ror_b", "ror_a"], [0.9, 0.2]


def test_s2aff_per_item_predict_reports_ror_version(monkeypatch):
    monkeypatch.setattr(
        s2aff, "parse_ner_prediction", lambda *_: (["Main"], [], [], [])
    )
    ror_index = DummyPythonRORIndex()
    ror_index.ror_version = "v2.15-2026-10-20"
    model = S2AFF(DummyNERPredictor([{"Example": "B-MAIN"}]), ror_index, DummyPairwiseModel(), pipeline="python")

    outputs = model.predict(["EARLY affiliation", "Standard affiliation"])

    assert [o["stage2_candidates"][0] for o in outputs] == ["ror_early", "ror_b"]
    assert [o["ror_version"] for o in outputs] == ["v2.15-2026-10-20"] * 2


class CountingRORIndex(DummyBatchRORIndex):
    def __init__(self, n_candidates=150):
        super().__init__()
        self.n_candidates = n_candidates
        self.stage1_calls = []

    def get_candidates_from_main_affiliation_rust_batch(self, mains, addresses, early_candidates_list):
        self.stage1_calls.append(len(mains))
        candidates = [[f"ror_{m[0]}_{j}" for j in range(self.n_candidates)] for m in mains]
        scores = [[1.0 - j / 1000 for j in range(self.n_candidates)] for _ in mains]
        return candidates, scores


class ReversingPairwiseModel:
    def __init__(self):
        self.rerank_calls = []

    def batch_predict_with_rust_backend(self, affiliations, candidates_list, scores_list):
        self.rerank_calls.append([len(c) for c in candidates_list])
        return [list(reversed(c)) for c in candidates_list], [list(reversed(s)) for s in scores_list]


class TextNER:
    def predict(self, raw_affiliations):
        return [[{"text": t}] for t in raw_affiliations]


def _chunked_outputs(monkeypatch, chunk_size, n):
    monkeypatch.setattr(s2aff, "parse_ner_prediction", lambda pred, _: ([pred[0]["text"]], [], [], []))
    monkeypatch.setattr(s2aff, "rust_available", lambda: True)
    ror_index = CountingRORIndex()
    pairwise = ReversingPairwiseModel()
    model = S2AFF(TextNER(), ror_index, pairwise, pipeline="rust", stage_chunk_size=chunk_size)
    outputs = model.predict([f"aff{i}" for i in range(n)])
    return outputs, ror_index, pairwise


def test_chunking_does_not_change_outputs(monkeypatch):
    reference, _, _ = _chunked_outputs(monkeypatch, chunk_size=1000, n=7)
    for chunk_size in (1, 3, 7):
        outputs, ror_index, pairwise = _chunked_outputs(monkeypatch, chunk_size, n=7)
        assert outputs == reference
        assert ror_index.stage1_calls == [min(chunk_size, 7 - i) for i in range(0, 7, chunk_size)]
        assert [len(c) for c in pairwise.rerank_calls] == ror_index.stage1_calls


def test_stage2_gets_top_k_and_outputs_are_cut_to_return_size(monkeypatch):
    outputs, _, pairwise = _chunked_outputs(monkeypatch, chunk_size=2, n=3)
    assert all(n == 100 for call in pairwise.rerank_calls for n in call)
    assert all(len(o["stage1_candidates"]) == 5 for o in outputs)
    assert outputs[0]["stage1_candidates"][0] == "ror_aff0_0"
    assert outputs[0]["stage2_candidates"][0] == "ror_aff0_99"


class MixedRORIndex(CountingRORIndex):
    def get_candidates_from_main_affiliation_rust_batch(self, mains, addresses, early_candidates_list):
        self.stage1_calls.append(len(mains))
        counts = [int(m[0].split("_")[1]) for m in mains]
        candidates = [[f"ror_{m[0]}_{j}" for j in range(n)] for m, n in zip(mains, counts)]
        scores = [[0.9 - j / 1000 for j in range(n)] for n in counts]
        return candidates, scores


def _mixed_outputs(monkeypatch, **kwargs):
    monkeypatch.setattr(s2aff, "parse_ner_prediction", lambda pred, _: ([pred[0]["text"]], [], [], []))
    monkeypatch.setattr(s2aff, "rust_available", lambda: True)
    pairwise = ReversingPairwiseModel()
    model = S2AFF(TextNER(), MixedRORIndex(), pairwise, pipeline="rust", **kwargs)
    texts = ["a_150", "EARLY_0", "b_0", "c_1", "d_2", "e_150", "f_1", "g_3"]
    return model.predict(texts), pairwise


def test_chunking_with_early_ids_and_short_lists_keeps_outputs(monkeypatch):
    reference, _ = _mixed_outputs(monkeypatch, stage_chunk_size=1000)
    assert [o["stage2_candidates"][0] for o in reference[:4]] == [
        "ror_a_150_99",
        "ror_early",
        "NO_CANDIDATES_FOUND",
        "ror_c_1_0",
    ]
    for chunk_size in (1, 2, 3):
        outputs, _ = _mixed_outputs(monkeypatch, stage_chunk_size=chunk_size)
        assert outputs == reference


def test_small_top_k_still_reranks_multi_candidate_items(monkeypatch):
    outputs, pairwise = _mixed_outputs(
        monkeypatch, stage_chunk_size=2, top_k_first_stage=1, number_of_top_candidates_to_return=1
    )
    assert all(n == 1 for call in pairwise.rerank_calls for n in call)
    assert sum(len(call) for call in pairwise.rerank_calls) == 4
    assert outputs[4]["stage1_candidates"] == ["ror_d_2_0"]


def test_top_k_none_reranks_full_lists(monkeypatch):
    outputs, pairwise = _mixed_outputs(monkeypatch, stage_chunk_size=3, top_k_first_stage=None)
    assert sorted(n for call in pairwise.rerank_calls for n in call) == [2, 3, 150, 150]
    assert outputs[0]["stage2_candidates"][0] == "ror_a_150_149"


def test_return_size_none_keeps_full_stage1_lists(monkeypatch):
    outputs, pairwise = _mixed_outputs(monkeypatch, stage_chunk_size=3, number_of_top_candidates_to_return=None)
    assert len(outputs[0]["stage1_candidates"]) == 150
    assert sorted(n for call in pairwise.rerank_calls for n in call) == [2, 3, 100, 100]


def test_negative_top_k_slices_the_full_list(monkeypatch):
    outputs, pairwise = _mixed_outputs(monkeypatch, stage_chunk_size=3, top_k_first_stage=-1)
    assert sorted(n for call in pairwise.rerank_calls for n in call) == [1, 2, 149, 149]
    assert outputs[0]["stage2_candidates"][0] == "ror_a_150_148"


def test_stage_chunk_size_must_be_positive():
    with pytest.raises(ValueError):
        S2AFF(DummyNERPredictor([]), DummyBatchRORIndex(), DummyBatchPairwiseModel(), stage_chunk_size=0)

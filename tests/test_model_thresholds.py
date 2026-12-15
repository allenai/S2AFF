from collections import Counter

from s2aff import S2AFF


class StubNerPredictor:
    def __init__(self):
        self.prediction = [
            {"Alpha": "B-MAIN"},
            {"University": "I-MAIN"},
        ]

    def predict(self, affiliations):
        return [self.prediction for _ in affiliations]


class StubRorIndex:
    def __init__(self, candidates, scores):
        self._candidates = candidates
        self._scores = scores
        self.calls = 0
        self.ror_name_direct_lookup = {}
        self.ror_address_counter = Counter()
        self.ror_dict = {
            candidate: {
                "name": f"Name for {candidate}",
                "aliases": [],
                "labels": [],
                "acronyms": [],
                "addresses": [
                    {
                        "city": "",
                        "state": "",
                        "state_code": None,
                        "country_geonames_id": None,
                        "country_code": "US",
                    }
                ],
                "works_count": 0,
            }
            for candidate in candidates
        }

    def get_candidates_from_main_affiliation(self, main, address, early):
        self.calls += 1
        return list(self._candidates), list(self._scores)

    # Extraction helpers are invoked only when look_for_extractable_ids is True,
    # but we provide them for completeness.
    def extract_ror(self, raw_affiliation):
        return None

    def extract_grid_and_map_to_ror(self, raw_affiliation):
        return None

    def extract_isni_and_map_to_ror(self, raw_affiliation):
        return None


class StubPairwiseModel:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def predict(self, raw_affiliation, candidates, scores):
        self.calls.append((raw_affiliation, list(candidates), list(scores)))
        return self.output


def test_s2aff_returns_no_ror_when_single_candidate_score_is_low():
    ner = StubNerPredictor()
    ror_index = StubRorIndex(["https://ror.org/1"], [0.1])
    pairwise = StubPairwiseModel(output=(["https://ror.org/1"], [0.1]))

    model = S2AFF(
        ner_predictor=ner,
        ror_index=ror_index,
        pairwise_model=pairwise,
        look_for_extractable_ids=False,
        pairwise_model_threshold=0.3,
    )

    result = model.predict(["Alpha University"])[0]

    assert result["stage2_candidates"] == ["NO_ROR_FOUND"]
    assert result["stage2_scores"] == [0.0]
    assert pairwise.calls == []


def test_s2aff_threshold_applies_after_reranking():
    ner = StubNerPredictor()
    candidates = ["https://ror.org/1", "https://ror.org/2"]
    ror_index = StubRorIndex(candidates, [0.6, 0.5])
    pairwise = StubPairwiseModel(output=(candidates, [0.1, 0.05]))

    model = S2AFF(
        ner_predictor=ner,
        ror_index=ror_index,
        pairwise_model=pairwise,
        look_for_extractable_ids=False,
        pairwise_model_threshold=0.3,
        pairwise_model_delta_threshold=0.2,
    )

    result = model.predict(["Alpha University"])[0]

    assert result["stage2_candidates"] == ["NO_ROR_FOUND"]
    assert result["stage2_scores"] == [0.0]
    assert len(pairwise.calls) == 1
    called_raw, called_candidates, called_scores = pairwise.calls[0]
    assert called_raw == "Alpha University"
    assert called_candidates == candidates
    assert called_scores == [0.6, 0.5]


def _model_with_withdrawn(candidates, scores, rerank_output, extracted_id=None):
    ror_index = StubRorIndex(candidates, scores)
    ror_index.extract_ror = lambda raw_affiliation: extracted_id
    withdrawn = {"name": "Withdrawn org", "status": "withdrawn"}
    ror_index.ror_dict["https://ror.org/1"] = dict(withdrawn, relationships=[{"type": "Successor", "id": "https://ror.org/3"}])
    ror_index.ror_dict["https://ror.org/2"] = dict(
        withdrawn,
        relationships=[{"type": "Successor", "id": "https://ror.org/3"}, {"type": "Successor", "id": "https://ror.org/4"}],
    )
    ror_index.ror_dict["https://ror.org/3"] = {"name": "Successor org", "status": "active", "relationships": []}
    return S2AFF(
        ner_predictor=StubNerPredictor(),
        ror_index=ror_index,
        pairwise_model=StubPairwiseModel(output=rerank_output),
        look_for_extractable_ids=extracted_id is not None,
    )


def test_withdrawn_top_is_replaced_by_its_successor_and_deduplicated():
    candidates = ["https://ror.org/1", "https://ror.org/5", "https://ror.org/3"]
    model = _model_with_withdrawn(candidates, [0.9, 0.8, 0.7], (candidates, [0.9, 0.6, 0.5]))

    result = model.predict(["Alpha University"])[0]

    assert result["stage2_candidates"] == ["https://ror.org/3", "https://ror.org/5"]
    assert result["stage2_scores"] == [0.9, 0.6]
    assert result["top_candidate_display_name"] == "Successor org"


def test_withdrawn_with_several_successors_is_kept():
    candidates = ["https://ror.org/2", "https://ror.org/5"]
    model = _model_with_withdrawn(candidates, [0.9, 0.8], (candidates, [0.9, 0.1]))

    result = model.predict(["Alpha University"])[0]

    assert result["stage2_candidates"] == candidates


def test_single_withdrawn_candidate_is_replaced():
    model = _model_with_withdrawn(["https://ror.org/1"], [0.9], (["https://ror.org/1"], [0.9]))

    result = model.predict(["Alpha University"])[0]

    assert result["stage2_candidates"] == ["https://ror.org/3"]
    assert result["stage2_scores"] == [0.9]


def test_withdrawn_successor_chains_are_followed():
    from s2aff import _withdrawn_successors

    def withdrawn(successor):
        return {"status": "withdrawn", "relationships": [{"type": "Successor", "id": successor}]}

    chain = {"a": withdrawn("b"), "b": withdrawn("c"), "c": {"status": "active"}, "d": withdrawn("c")}
    assert _withdrawn_successors(chain) == {"a": "c", "b": "c", "d": "c"}


def _withdrawn(successor):
    return {"status": "withdrawn", "relationships": [{"type": "Successor", "id": successor}]}


def test_withdrawn_two_cycle_is_not_mapped():
    from s2aff import _withdrawn_successors

    assert _withdrawn_successors({"x": _withdrawn("y"), "y": _withdrawn("x")}) == {}


def test_withdrawn_tail_cycle_is_not_mapped():
    from s2aff import _withdrawn_successors

    ror_dict = {"a": _withdrawn("b"), "b": _withdrawn("c"), "c": _withdrawn("b"), "z": _withdrawn("z")}
    assert _withdrawn_successors(ror_dict) == {}


def test_withdrawn_chain_ending_at_unmapped_withdrawn_is_not_mapped():
    from s2aff import _withdrawn_successors

    ror_dict = {"a": _withdrawn("b"), "b": {"status": "withdrawn", "relationships": []}, "c": _withdrawn("d")}
    ror_dict["d"] = {"status": "inactive"}
    assert _withdrawn_successors(ror_dict) == {"c": "d"}


def test_withdrawn_successor_missing_from_ror_dict_is_not_mapped():
    from s2aff import _withdrawn_successors

    assert _withdrawn_successors({"a": _withdrawn("missing"), "b": _withdrawn("a")}) == {}


def test_extracted_withdrawn_id_is_replaced_by_its_successor():
    model = _model_with_withdrawn(["https://ror.org/5"], [0.9], (["https://ror.org/5"], [0.9]), extracted_id="https://ror.org/1")

    result = model.predict(["Alpha University https://ror.org/1"])[0]

    assert result["stage1_candidates"] == ["https://ror.org/1"]
    assert result["stage2_candidates"] == ["https://ror.org/3"]
    assert result["stage2_scores"] == [1.0]
    assert result["top_candidate_display_name"] == "Successor org"


def test_withdrawn_merge_does_not_change_abstention():
    candidates = ["https://ror.org/1", "https://ror.org/3", "https://ror.org/5"]
    model = _model_with_withdrawn(candidates, [0.9, 0.8, 0.7], (candidates, [0.25, 0.24, 0.01]))
    assert model.predict(["Alpha University"])[0]["stage2_candidates"] == ["NO_ROR_FOUND"]

    candidates = ["https://ror.org/1", "https://ror.org/3"]
    model = _model_with_withdrawn(candidates, [0.9, 0.8], (candidates, [0.25, 0.01]))
    result = model.predict(["Alpha University"])[0]
    assert result["stage2_candidates"] == ["https://ror.org/3"]
    assert result["stage2_scores"] == [0.25]


class StubBatchPairwiseModel:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, raw_affiliation, candidates, scores):
        raise AssertionError("per-string rerank used instead of the batch path")

    def batch_predict_with_rust_backend(self, raw_affiliations, candidates_list, scores_list):
        self.calls.append((list(raw_affiliations), [list(c) for c in candidates_list]))
        return [list(c) for c in candidates_list], [list(self.scores) for _ in candidates_list]


def test_withdrawn_top_is_replaced_on_the_batch_rerank_path():
    candidates = ["https://ror.org/1", "https://ror.org/5", "https://ror.org/3"]
    model = _model_with_withdrawn(candidates, [0.9, 0.8, 0.7], None)
    model.pairwise_model = StubBatchPairwiseModel([0.9, 0.6, 0.5])
    model.stage1_pipeline = "python"
    model.stage2_pipeline = "rust"

    results = model.predict(["Alpha University", "Beta University"])

    assert len(model.pairwise_model.calls) == 1
    assert model.pairwise_model.calls[0][0] == ["Alpha University", "Beta University"]
    for result in results:
        assert result["stage2_candidates"] == ["https://ror.org/3", "https://ror.org/5"]
        assert result["stage2_scores"] == [0.9, 0.6]
        assert result["top_candidate_display_name"] == "Successor org"

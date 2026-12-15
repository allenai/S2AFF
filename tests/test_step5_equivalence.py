from types import SimpleNamespace

import numpy as np
import pytest

from s2aff import S2AFF
from s2aff.rust_backend import RustBackend


class CountingLM:
    def __init__(self):
        self.calls = []

    def score(self, s, eos=False, bos=False):
        self.calls.append(s)
        return -float(len(s)) / 3.0


def _match(field_matches, split):
    return SimpleNamespace(
        field_matches=field_matches,
        field_matched_text_lens=[sum(len(m) for m in f) for f in field_matches],
        field_any_text_in_query=[bool(f) for f in field_matches],
        matched_split_set=split,
    )


def _backend(matches):
    backend = RustBackend.__new__(RustBackend)
    backend.match_query_context_batch = lambda queries, candidates_list: matches
    return backend


def test_lm_reuse_gives_same_features_with_fewer_calls():
    shared = [["university of x"], [], ["boston"], [], ["usa"]]
    matches = [[_match(shared, ["university", "boston"]) for _ in range(4)]]
    qc = [{"q": "dept university of x boston usa", "q_set_len": 30, "q_split_set": {"dept", "university", "boston", "usa"}}]
    candidates = [["a", "b", "c", "d"]]
    entry = {"works_count": 10}

    lm = CountingLM()
    X, split = _backend(matches).build_lightgbm_features_with_query_context_batch(lm, qc, candidates, lambda _: entry)

    expected_rows = []
    for _ in candidates[0]:
        row = [float(np.round(np.log1p(10)))]
        for f in shared:
            if f:
                p = [-len(m) / 3.0 for m in f]
                row += [sum(len(m) for m in f) / 30, float(np.mean(p)), float(np.sum(np.array(p) * [len(m.split()) for m in f])), True]
            else:
                row += [0.0, 0.0, 0.0, 0.0]
        matched = {"university", "boston"}
        row.append(len(" ".join(matched)) / 30)
        nonsense = -len("qwertyuiop") / 3.0
        row.append(float(np.nansum([v for v in [-len(w) / 3.0 for w in {"dept", "usa"}] if v > nonsense])))
        row += [np.nan] * 3
        expected_rows.append(row)

    np.testing.assert_allclose(X, np.array(expected_rows, dtype=float), rtol=0, atol=0)
    assert split == [0, 4]
    assert len(lm.calls) == len(set(lm.calls))


class _Index:
    def __init__(self, ids):
        self.ids = ids
        self.calls = []
        self.ror_dict = {"r1": {"name": "Org One"}, "r2": {}}

    def extract_ror(self, s):
        self.calls.append("ror")
        return self.ids.get("ror")

    def extract_grid_and_map_to_ror(self, s):
        self.calls.append("grid")
        return self.ids.get("grid")

    def extract_isni_and_map_to_ror(self, s):
        self.calls.append("isni")
        return self.ids.get("isni")


def _model(index):
    return S2AFF(None, index, None, pipeline="python", pairwise_model_threshold=0.3, pairwise_model_delta_threshold=0.2)


@pytest.mark.parametrize(
    "ids,expected,calls",
    [
        ({"ror": "r1", "grid": "r2"}, "r1", ["ror"]),
        ({"grid": "r2", "isni": "r3"}, "r2", ["ror", "grid"]),
        ({"isni": "r3"}, "r3", ["ror", "grid", "isni"]),
        ({}, None, ["ror", "grid", "isni"]),
    ],
)
def test_id_extraction_stops_at_first_hit(ids, expected, calls):
    index = _Index(ids)
    assert _model(index)._extract_id("x") == expected
    assert index.calls == calls


def test_display_name_for_known_unknown_and_nameless_ids():
    model = _model(_Index({}))
    assert model._display_name("r1") == "Org One"
    assert model._display_name("r2") == ""
    assert model._display_name("NO_ROR_FOUND") == ""


def _never():
    raise AssertionError("rerank must not run for fewer than 2 candidates")


@pytest.mark.parametrize(
    "candidates,scores,reranked,expected",
    [
        ([], [], None, (["NO_CANDIDATES_FOUND"], [0.0])),
        (["a"], [0.2], None, (["NO_ROR_FOUND"], [0.0])),
        (["a"], [0.3], None, (["a"], [0.3])),
        (["a", "b"], [0.9, 0.1], ([], []), (["NO_CANDIDATES_FOUND"], [0.0])),
        (["a", "b"], [0.9, 0.1], (["b"], [0.29]), (["NO_ROR_FOUND"], [0.0])),
        (["a", "b"], [0.9, 0.1], (["b", "a"], [0.29, 0.1]), (["NO_ROR_FOUND"], [0.0])),
        (["a", "b"], [0.9, 0.1], (["b", "a"], [0.29, 0.05]), (["b", "a"], [0.29, 0.05])),
        (["a", "b"], [0.9, 0.1], (["b", "a"], [0.3, 0.29]), (["b", "a"], [0.3, 0.29])),
    ],
)
def test_thresholds(candidates, scores, reranked, expected):
    rerank = _never if reranked is None else (lambda: reranked)
    assert _model(_Index({}))._apply_thresholds(candidates, scores, rerank) == expected


class _NER:
    def predict(self, texts):
        return [[{"text": t}] for t in texts]


class _PerItemIndex(_Index):
    def get_candidates_from_main_affiliation_python(self, main, address, early):
        n = int(main[0].split("_")[1])
        return [f"c{j}" for j in range(n)], [0.9 - j / 10 for j in range(n)]


class _Pairwise:
    def __init__(self):
        self.calls = []

    def predict_python(self, raw, candidates, scores):
        self.calls.append(list(candidates))
        return list(reversed(candidates)), [0.8 - j / 10 for j in range(len(candidates))]


def test_per_item_predict_end_to_end(monkeypatch):
    import s2aff

    monkeypatch.setattr(s2aff, "parse_ner_prediction", lambda pred, _: ([pred[0]["text"]], [], [], []))
    pairwise = _Pairwise()
    model = S2AFF(_NER(), _PerItemIndex({}), pairwise, pipeline="python", top_k_first_stage=2)
    outputs = model.predict(["a_0", "b_1", "c_3"])
    assert [o["stage2_candidates"] for o in outputs] == [["NO_CANDIDATES_FOUND"], ["c0"], ["c1", "c0"]]
    assert pairwise.calls == [["c0", "c1"]]


_STAGE1 = {
    "multi": (["a", "b", "c"], [0.9, 0.8, 0.7]),
    "single_ok": (["x"], [0.5]),
    "single_low": (["y"], [0.1]),
    "gap_low": (["p", "q"], [0.9, 0.8]),
    "gap_high_top": (["r", "s"], [0.9, 0.8]),
    "gap_low_kept": (["u", "v"], [0.9, 0.8]),
    "none": ([], []),
}
_RERANKED = {
    "multi": (["c", "a", "b"], [0.8, 0.4, 0.1]),
    "gap_low": (["q", "p"], [0.25, 0.2]),
    "gap_high_top": (["s", "r"], [0.5, 0.49]),
    "gap_low_kept": (["u", "v"], [0.29, 0.05]),
}


class _KeyedIndex(_Index):
    def get_candidates_from_main_affiliation_python(self, main, address, early):
        candidates, scores = _STAGE1[main[0]]
        return list(candidates), list(scores)


class _KeyedPairwise:
    def __init__(self):
        self.reranked = []

    def predict_python(self, raw, candidates, scores):
        self.reranked.append(raw)
        return _RERANKED[raw]

    def batch_predict_with_rust_backend(self, raws, candidates_list, scores_list):
        self.reranked.extend(raws)
        results = [_RERANKED[raw] for raw in raws]
        return [list(r[0]) for r in results], [list(r[1]) for r in results]


def test_batch_predict_matches_per_item_thresholds(monkeypatch):
    import s2aff

    monkeypatch.setattr(s2aff, "parse_ner_prediction", lambda pred, _: ([pred[0]["text"]], [], [], []))
    texts = list(_STAGE1)

    def run(stage2, chunk_size):
        pairwise = _KeyedPairwise()
        model = S2AFF(
            _NER(), _KeyedIndex({}), pairwise, pipeline="python", pairwise_model_threshold=0.3,
            pairwise_model_delta_threshold=0.2, stage_chunk_size=chunk_size,
        )
        model.stage1_pipeline = "python"
        model.stage2_pipeline = stage2
        return model.predict(texts), pairwise.reranked

    per_item, per_item_reranked = run("python", 100)
    expected = {
        "multi": (["c", "a", "b"], [0.8, 0.4, 0.1]),
        "single_ok": (["x"], [0.5]),
        "single_low": (["NO_ROR_FOUND"], [0.0]),
        "gap_low": (["NO_ROR_FOUND"], [0.0]),
        "gap_high_top": (["s", "r"], [0.5, 0.49]),
        "gap_low_kept": (["u", "v"], [0.29, 0.05]),
        "none": (["NO_CANDIDATES_FOUND"], [0.0]),
    }
    assert {o["raw_affiliation"]: (o["stage2_candidates"], o["stage2_scores"]) for o in per_item} == expected
    assert per_item_reranked == ["multi", "gap_low", "gap_high_top", "gap_low_kept"]

    for chunk_size in (100, 1, 2):
        batch, batch_reranked = run("rust", chunk_size)
        assert batch == per_item
        assert batch_reranked == per_item_reranked

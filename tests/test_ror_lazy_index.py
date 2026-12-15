import copy
import json
import pickle
import threading
import time

import pytest

import s2aff.rust_backend as rust_backend
from s2aff.features import parse_ror_entry_into_single_string_lightgbm
from s2aff.model import PairwiseRORLightGBMReranker
from s2aff import S2AFF
from s2aff.ror import RORIndex

LAZY_ATTRS = ["word_index", "ngram_index", "idf_weight", "idf_lookup", "idf_lookup_min", "_typed_keys", "_typed_key_to_int"]


def _record(suffix, name, aliases=(), acronyms=(), labels=(), city="Springfield"):
    return {
        "id": f"https://ror.org/0tiny{suffix}",
        "name": name,
        "aliases": list(aliases),
        "acronyms": list(acronyms),
        "labels": [{"label": label, "iso639": "fr"} for label in labels],
        "relationships": [],
        "addresses": [{"city": city, "state": None, "state_code": None, "country_geonames_id": 6252001}],
        "external_ids": {},
    }


RECORDS = [
    _record("0001", "Tiny University", acronyms=["TU"]),
    _record("0002", "Tiny Institute of Technology", aliases=["Tiny Tech", "TIT Springfield"], acronyms=["TIT"]),
    _record("0003", "University of Shelbyville", labels=["Université de Shelbyville"], city="Shelbyville"),
    _record("0004", "Shelbyville Medical Center", aliases=["Shelbyville Hospital"], city="Shelbyville"),
    _record("0005", "Tiny University", aliases=["Tiny University Capital City"], city="Capital City"),
]


@pytest.fixture
def ror_inputs(tmp_path):
    ror_path = tmp_path / "v0.0-2000-01-01-ror-data.json"
    ror_path.write_text(json.dumps(RECORDS))
    edits_path = tmp_path / "ror_edits.jsonl"
    edits_path.write_text("")
    country_path = tmp_path / "country_info.txt"
    country_path.write_text("geonameid\tCountry\tISO\tISO3\tfips\n6252001\tUnited States\tUS\tUSA\tUS\n")
    works_path = tmp_path / "works_counts.csv"
    works_path.write_text("ror,works_count\n" + "".join(f"{r['id']},{10 * i}\n" for i, r in enumerate(RECORDS)))
    return dict(
        ror_data_path=str(ror_path),
        ror_edits_path=str(edits_path),
        country_info_path=str(country_path),
        works_counts_path=str(works_path),
    )


def _built(index):
    return [name for name in LAZY_ATTRS if name in vars(index)]


@pytest.mark.parametrize("use_prob_weights", [True, False])
def test_lazy_index_equals_eager_index(ror_inputs, use_prob_weights):
    eager = RORIndex(**ror_inputs, use_prob_weights=use_prob_weights, lazy_python_index=False)
    lazy = RORIndex(**ror_inputs, use_prob_weights=use_prob_weights, lazy_python_index=True)

    assert _built(lazy) == []
    assert len(eager.word_index["inverted_index"]) > 5

    assert lazy.word_index == eager.word_index
    assert lazy.ngram_index == eager.ngram_index
    assert lazy._typed_keys == eager._typed_keys
    assert list(lazy._typed_key_to_int.items()) == list(eager._typed_key_to_int.items())
    assert list(lazy.word_index["lengths_index"]) == list(eager.word_index["lengths_index"])
    assert list(lazy.ngram_index["lengths_index"]) == list(eager.ngram_index["lengths_index"])

    if use_prob_weights:
        assert lazy.idf_lookup == eager.idf_lookup
        assert lazy.idf_lookup_min == eager.idf_lookup_min
        for token in list(eager.idf_lookup) + ["not-in-vocabulary"]:
            assert lazy.idf_weight(token) == eager.idf_weight(token)
    else:
        assert lazy.idf_weight is None and eager.idf_weight is None
        for index in (lazy, eager):
            assert not hasattr(index, "idf_lookup")
            assert not hasattr(index, "idf_lookup_min")

    query = ("tiny university", "springfield", [])
    assert lazy.get_candidates_from_main_affiliation_python(*query) == eager.get_candidates_from_main_affiliation_python(
        *query
    )


def test_lazy_index_leaves_eager_structures_alone(ror_inputs):
    eager = RORIndex(**ror_inputs, lazy_python_index=False)
    lazy = RORIndex(**ror_inputs, lazy_python_index=True)

    for name in ["ror_dict", "address_index", "ror_address_counter", "ror_name_direct_lookup", "inverse_dict_fixed"]:
        assert getattr(lazy, name) == getattr(eager, name)
    assert _built(lazy) == []


@pytest.mark.parametrize("attr", ["word_index", "ngram_index", "idf_weight", "idf_lookup", "_typed_key_to_int"])
def test_lazy_index_builds_on_first_read_of_any_attribute(ror_inputs, attr):
    index = RORIndex(**ror_inputs, lazy_python_index=True)
    assert _built(index) == []
    getattr(index, attr)
    assert _built(index) == LAZY_ATTRS


def test_lazy_index_builds_once_under_concurrent_reads(ror_inputs, monkeypatch):
    index = RORIndex(**ror_inputs, lazy_python_index=True)
    build = index._build_python_index
    builds = []

    def slow_build():
        builds.append(threading.get_ident())
        time.sleep(0.05)
        build()

    monkeypatch.setattr(index, "_build_python_index", slow_build)

    n_threads = 8
    barrier = threading.Barrier(n_threads)
    results = [None] * n_threads

    def read(i):
        barrier.wait()
        results[i] = index.word_index if i % 2 else index._typed_key_to_int

    threads = [threading.Thread(target=read, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(builds) == 1
    assert all(r is index.word_index for r in results[1::2])
    assert all(r is index._typed_key_to_int for r in results[0::2])


@pytest.mark.parametrize(
    "rust_module_available,pipeline,expect_lazy",
    [(True, None, True), (True, "rust", True), (True, "python", False), (False, None, False), (False, "rust", False)],
)
def test_default_is_lazy_only_when_rust_pipeline_is_available(
    ror_inputs, monkeypatch, rust_module_available, pipeline, expect_lazy
):
    monkeypatch.setattr(rust_backend, "_rust_module_available", lambda: rust_module_available)
    if pipeline is None:
        monkeypatch.delenv("S2AFF_PIPELINE", raising=False)
    else:
        monkeypatch.setenv("S2AFF_PIPELINE", pipeline)

    index = RORIndex(**ror_inputs)
    assert (_built(index) == []) == expect_lazy


def test_stub_without_build_inputs_raises_and_keeps_set_values():
    stub = RORIndex.__new__(RORIndex)
    for name in LAZY_ATTRS:
        with pytest.raises(AttributeError):
            getattr(stub, name)
    assert getattr(stub, "_typed_key_to_int", None) is None
    with pytest.raises(AttributeError):
        stub.not_an_attribute

    stub.word_index = {}
    stub.idf_weight = None
    assert stub.word_index == {}
    assert stub.idf_weight is None


def test_directly_set_values_win_over_lazy_build(ror_inputs):
    index = RORIndex(**ror_inputs, lazy_python_index=True)
    marker = {"inverted_index": {}, "lengths_index": {}}
    index.word_index = marker
    assert index.word_index is marker
    assert _built(index) == ["word_index"]


def test_reranker_memoizes_ror_entries_on_first_use(ror_inputs):
    index = RORIndex(**ror_inputs, lazy_python_index=True)
    reranker = PairwiseRORLightGBMReranker(index, booster=object(), language_model=object())
    assert reranker._cached_ror_entries == {}

    prebuilt = {ror_id: parse_ror_entry_into_single_string_lightgbm(ror_id, index) for ror_id in index.ror_dict}
    assert len(prebuilt) == len(RECORDS)
    for ror_id, expected in prebuilt.items():
        first = reranker._get_cached_ror_entry(ror_id)
        assert first == expected
        assert reranker._get_cached_ror_entry(ror_id) is first
    assert reranker._cached_ror_entries == prebuilt

    other = "some affiliation that is not a ror id"
    assert reranker._get_cached_ror_entry(other) == parse_ror_entry_into_single_string_lightgbm(other, index)
    assert set(reranker._cached_ror_entries) == set(prebuilt)
    assert _built(index) == []


@pytest.mark.parametrize("clone", [copy.deepcopy, lambda index: pickle.loads(pickle.dumps(index))])
def test_lazy_index_survives_deepcopy_and_pickle(ror_inputs, clone):
    eager = RORIndex(**ror_inputs, use_prob_weights=False, lazy_python_index=False)
    cloned = clone(RORIndex(**ror_inputs, use_prob_weights=False, lazy_python_index=True))
    assert "word_index" not in vars(cloned)
    assert cloned.word_index == eager.word_index
    assert cloned._typed_key_to_int == eager._typed_key_to_int


def test_python_stage1_builds_the_index_at_construction(ror_inputs):
    index = RORIndex(**ror_inputs, lazy_python_index=True)
    S2AFF(None, index, None, stage1_pipeline="python", stage2_pipeline="python")
    assert "word_index" in vars(index)

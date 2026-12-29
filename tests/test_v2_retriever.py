"""Unit and offline release tests for SPECTER3, the ROR graph and list construction."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import torch
import transformers
import update_ror
from s2aff.v2._batching import fixed_batches
from s2aff.v2.io import digest, rows
from s2aff.v2.retriever import (
    CARD_LIMIT,
    INSTRUCT,
    QUERY_LIMIT,
    Index,
    Retriever,
    merge_rr,
    row_fold,
    segments,
    tokenize,
)
from s2aff.v2.ror_rich import ancestors, build
from s2aff.v2.serving import cuda_graphs
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model


def tokenizer():
    vocab = {"[PAD]": 0, "[UNK]": 1, "North": 2, "South": 3, "West": 4, "East": 5}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")


def encoder():
    cfg = Qwen3Config(
        vocab_size=6,
        hidden_size=32,
        intermediate_size=64,
        head_dim=8,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        use_cache=False,
    )
    return Retriever(Qwen3Model(cfg), 0).eval()


def entry(rid, name, links=(), status="active"):
    return {
        "id": rid,
        "names": [{"types": ["ror_display"], "value": name}],
        "locations": [],
        "status": status,
        "relationships": [{"type": t, "id": x} for t, x in links],
    }


@pytest.mark.parametrize("sep", [";", "|", "；", "\n"])
def test_segments(sep):
    left, right = "North University Center", "South University Center"
    assert segments(f" {left}{sep} {right}{sep}{left}") == [left, right]
    assert segments(f"1. {left} (2) {right}") == [left, right]
    assert segments(left + sep + "too short") == []


def test_round_robin():
    full = torch.arange(12, 0, -1, dtype=torch.float)
    parts = torch.zeros(3, 12)
    parts[0, [0, 8, 6]] = torch.tensor([12.0, 10.0, 8.0])
    parts[1, [9, 11]] = torch.tensor([11.0, 9.0])
    parts[2, [9, 10]] = torch.tensor([10.0, 7.0])
    _, hits = merge_rr(full, parts, 10)
    assert hits == [0, 1, 2, 3, 9, 8, 11, 6, 10, 4]


def test_fixed_batch_shapes_ignore_neighbors():
    # An all-valid mask and a padded mask may use different attention kernels.
    inputs = [(64, 1), (63, 1), (32, 1), (64, 2), (31, 1), (63, 1), (63, 1)]
    groups = list(fixed_batches(inputs, multiple=32, budget=192, size=3, limit=64))
    assert groups == [
        ([0], 3, 64),
        ([1, 2, 5], 3, 64),
        ([6], 3, 64),
        ([3], 3, 64),
        ([4], 3, 32),
    ]
    assert list(fixed_batches([(512, 1)], multiple=32, budget=192, size=3)) == [([0], 1, 512)]


@torch.inference_mode()
def test_fixed_search_keeps_real_rows_and_order():
    torch.manual_seed(0)
    matrix = torch.nn.functional.normalize(torch.randn(73, 32), dim=1)
    index = Index(encoder(), tokenizer(), [str(i) for i in range(73)], matrix)
    index._fixed_shapes = True  # Exercise the GPU grouping on an offline CPU fixture.
    cases = ["North", "South " * 600, "North University City; South University City", "North " * 30]
    texts = [cases[0]] * 65 + cases[1:] + [cases[0]]
    queries = index._queries(texts)
    assert queries.shape == (len(texts), 32)
    assert torch.equal(queries[64:68], torch.cat([index._queries([s]) for s in cases]))
    assert index._top(queries, 12) == (queries @ matrix.T).topk(12, dim=1).indices.tolist()
    parts = segments(cases[2])
    assert torch.equal(index._queries(texts + parts), torch.cat([queries, index._queries(parts)]))
    for rr in (True, False):
        result = index.search(texts, rr=rr)
        singles = [index.search([s], rr=rr)[0] for s in cases]
        assert result == [singles[0]] * 65 + singles[1:] + [singles[0]]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("rr", [False, True])
@pytest.mark.parametrize("k", [8, 12])
def test_rr_encoding_matches_separate_search_and_singletons(fixed, rr, k):
    """Distinct vectors expose changes to the full-query prefix or flattened segment offsets."""
    rng = torch.Generator().manual_seed(0)
    matrix = torch.nn.functional.normalize(torch.randn(87, 32, generator=rng), dim=1)
    written = "https://ror.org/012345678"
    index = Index(encoder(), tokenizer(), [written, *map(str, range(86))], matrix)
    index._fixed_shapes = fixed
    a, b, c = "First University Toronto", "Second Institute Tokyo", "Third University Bonn"
    examples = [
        "plain",
        f"{a}; {b}; {a}",
        f"1. {b} (2) {a} 3. {c}",
        f"{b}；{c}",
        f"{a}|{c}",
        f"{b}\r\n{a} {written}",
        f"{a}; short",
    ]
    texts = tuple(examples * 37)  # A split row on each side of the 256-row boundary.
    lookup = {s: torch.randn(32, generator=rng) for text in examples for s in [text, *segments(text)]}
    calls = []

    def encode(strings):
        calls.append(list(strings))
        return torch.stack([lookup[s] for s in strings])

    # Independent reference with the original two encoder calls per block.
    expected, expected_calls = [], []
    for start in range(0, len(texts), 256):
        block = list(texts[start : start + 256])
        groups = [segments(text) if rr else [] for text in block]
        flat = [part for group in groups for part in group]
        full = encode(block)
        hits = index._top(full, 50)
        expected_calls.append(block)
        if flat:
            extra = encode(flat)
            if fixed:
                expected_calls[-1] = block + flat
            else:
                expected_calls.append(flat)
            for i, part in enumerate(extra.split(list(map(len, groups)))):
                if len(part):
                    _, hits[i] = merge_rr(full[i] @ matrix.T, part @ matrix.T, 50)
        for text, order in zip(block, hits, strict=True):
            prefix = [written] if written in text else []
            expected.append(list(dict.fromkeys(prefix + [index.ids[i] for i in order]))[:k])

    calls.clear()
    with patch.object(index, "_queries", side_effect=encode):
        assert index.search([], k, rr=rr) == []
        assert index.search(texts, k, rr=rr) == expected
        assert calls == expected_calls
        singles = {s: index.search([s], k, rr=rr)[0] for s in examples}
        assert [singles[s] for s in texts] == expected
        assert singles[examples[5]][0] == written


@pytest.mark.parametrize("size", [2, 32, 33])
def test_mixed_fixed_fallback_preserves_ties_and_block_boundaries(size):
    """A single fixed block can copy just the IDs without replaying tied scores."""
    matrix = torch.nn.functional.normalize(torch.ones(60, 32), dim=1)
    index = Index(encoder(), tokenizer(), list(map(str, range(60))), matrix)
    index._fixed_shapes = True
    texts = ["First University Toronto; Second Institute Tokyo", *(["plain"] * (size - 1))]
    full = torch.ones(size, 32)
    parts = torch.ones(2, 32)
    expected = index._top(full, 50)
    _, expected[0] = merge_rr(full[0] @ matrix.T, parts @ matrix.T, 50)
    with (
        patch.object(index, "_queries", return_value=torch.cat([full, parts])),
        patch.object(index, "_scores", wraps=index._scores) as scores,
    ):
        assert index.search(texts, 24) == [list(map(str, row[:24])) for row in expected]
    if size <= 32:
        assert scores.call_count == 1


def test_segmented_batch_keeps_round_robin_tie_order():
    """All rows need a segment merge, even when their full rankings tie."""
    matrix = torch.nn.functional.normalize(torch.ones(60, 32), dim=1)
    index = Index(encoder(), tokenizer(), list(map(str, range(60))), matrix)
    texts = ["First University Toronto; Second Institute Tokyo", "Another University Paris | Third Institute Vienna"]
    full = torch.ones(32)
    parts = torch.ones(2, 32)
    _, expected = merge_rr(full @ matrix.T, parts @ matrix.T, 50)
    with patch.object(index, "_queries", side_effect=lambda strings: torch.ones(len(strings), 32)):
        assert index.search(texts, 12) == [list(map(str, expected[:12]))] * 2


def test_limits_folds_and_fp32():
    tok = tokenizer()
    model = encoder()
    text = "North " * 600
    assert len(tokenize(tok, [text], INSTRUCT, QUERY_LIMIT)[0]) == 512
    assert len(tokenize(tok, [text], "", CARD_LIMIT)[0]) == 256
    row = {"_source": "train_public", "string": "A—Ｂ", "required": ["a"]}
    assert row_fold(row, 100) == row_fold(dict(row, string="ab"), 100)
    ror = dict(row, _source="ror_train")
    assert row_fold(ror, 100) == row_fold(dict(ror, string="different name"), 100)
    with patch("torch.autocast", wraps=torch.autocast) as amp:
        vectors = model.encode([[2, 3], [2], [5, 4, 3]], 4)
    amp.assert_any_call("cuda", dtype=torch.bfloat16, enabled=False)
    assert vectors.dtype == torch.float32
    assert torch.allclose(vectors.norm(dim=1), torch.ones(3))
    assert torch.allclose(vectors[1], model.encode([[2]], 4)[0], atol=1e-6)
    with pytest.raises(ValueError, match="fp32"):
        model.bfloat16().encode([[2]], 4)


def test_cuda_graphs_cpu_retrieval_stays_eager():
    index = Index(encoder(), tokenizer(), list(map(str, range(32))), torch.eye(32))
    texts = ["North University City; South University City", "North"]
    for fixed in (False, True):
        index._fixed_shapes = fixed
        expected = index.search(texts)
        with patch("torch.cuda.Stream", side_effect=AssertionError), cuda_graphs(index):
            assert index._graphs is None
            assert index.search(texts) == expected


@pytest.mark.skipif(not torch.cuda.is_available() or transformers.__version__ != "4.57.6", reason="CUDA graph stack")
@torch.inference_mode()
def test_cuda_query_replay_matches_separate_and_concurrent_requests():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 retrieval requires Ampere or newer")
    torch.manual_seed(0)
    matrix = torch.nn.functional.normalize(torch.randn(87, 32), dim=1)
    index = Index(encoder().cuda(), tokenizer(), list(map(str, range(87))), matrix)
    split = "North University Toronto; South University Paris"
    texts = ["North", split, "South " * 50, split, "West " * 475]
    parts = [s for text in texts for s in segments(text)]
    separate = torch.cat([index._queries(texts), index._queries(parts)])
    expected = index.search(texts)
    assert expected == [index.search([s])[0] for s in texts]
    full = ["North " * QUERY_LIMIT]
    full_expected = index.search(full)
    with patch("s2aff.v2.serving.transformers.__version__", "unsupported"), cuda_graphs(index):
        assert index._graphs is None
        assert index.search(texts) == expected

    with cuda_graphs(index):
        cache = index._graphs
        assert cache is not None
        assert index.search(full) == full_expected and not cache._cache
        with patch("torch.autocast", wraps=torch.autocast) as amp:
            assert torch.equal(index._queries(texts + parts), separate)
            amp.assert_any_call("cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False)
        assert cache._cache and all(entry is not None for entry in cache._cache.values())
        assert index.search(texts) == expected
        assert index.search(full) == full_expected
        with pytest.raises(RuntimeError, match="already enabled"), cuda_graphs(index):
            pytest.fail("Nested buffers should be rejected")

        @torch.inference_mode()
        def search_one(text):
            with torch.cuda.stream(torch.cuda.Stream()):
                return index.search([text])[0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(search_one, texts * 3)) == expected * 3
        index.model.load_state_dict(index.model.state_dict())
        assert cache._closed and not cache._cache
        assert index.search(texts) == expected and not cache._cache
    assert index._graphs is None

    with cuda_graphs(index):
        retry = index._graphs
        assert retry is not None
        with patch.object(retry, "_capture", side_effect=RuntimeError("capture unavailable")) as capture:
            assert index.search(texts[:1]) == expected[:1]
            assert index.search(texts[:1]) == expected[:1]
            capture.assert_called_once()
    assert retry._closed and not retry._cache


def test_graph_and_refresh_without_training(tmp_path, monkeypatch):
    active = "https://ror.org/012345678"
    old = "https://ror.org/098765432"
    raw = [
        entry(active, "North", [("parent", "b"), ("related", "c"), ("parent", old)]),
        entry("b", "South", [("parent", "c")]),
        entry("c", "West", status="inactive"),
        entry("d", "East"),
        entry(old, "Old", [("Successor", "w")], "withdrawn"),
        entry("w", "Old2", [("successor", active)], "withdrawn"),
        entry("cycle", "Cycle", [("successor", "cycle")], "withdrawn"),
        entry("fork", "Fork", [("successor", "b"), ("successor", "c")], "withdrawn"),
    ]
    raw[4]["external_ids"] = [{"type": "grid", "all": ["grid.1234.a"]}]
    dump = tmp_path / "v2.17-2026-12-14-ror-data.json"
    dump.write_text(json.dumps(raw))
    base = tmp_path / "snapshot"
    model = encoder()
    model.encoder.config.save_pretrained(base)
    tokenizer().save_pretrained(base)
    ckpt = tmp_path / "retriever.pt"
    torch.save(
        {
            "config": {
                "base": "specter3-base",
                "query_limit": 512,
                "card_limit": 256,
                "withdrawn": "drop",
                "amp": "bf16",
                "fold_key": "v2",
            },
            "model": model.state_dict(),
        },
        ckpt,
    )
    old_hash = digest(ckpt)
    out = tmp_path / "release"
    monkeypatch.setattr(update_ror, "_publish_latest", lambda: pytest.fail("Publication attempted"))
    args = ["v2", "--dump", str(dump), "--base", str(base), "--checkpoint", str(ckpt), "--out", str(out)]
    update_ror.main(args)
    assert old_hash == digest(ckpt)
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["ror_version"] == "v2.17-2026-12-14"
    assert [manifest[k] for k in ("indexed", "withdrawn", "resolved")] == [4, 4, 2]
    assert manifest["files"] == {name: digest(out / name) for name in manifest["files"]}
    table = {r["id"]: r for r in rows(out / "ror_rich.jsonl")}
    assert list(table) == [active, "b", "c", "d"]
    assert table["b"]["children"] == [active]
    assert table["c"]["related"] == [active]
    assert table[active]["parents"] == ["b"]
    assert next(rows(out / "ror_meta.jsonl"))["ancestors"] == ["b", "c"]
    assert ancestors("a", {"a": ["b"], "b": ["a", "z"]}) == ["b"]
    index = Index.load(base, ckpt, out, "cpu")
    assert index.ids == list(table)
    assert index.successors == {old: active, "w": active}
    texts = ["South", f"{old} North", "West grid.1234.a9"]
    for rr in (False, True):
        predictions = index.search(texts, k=4, rr=rr)
        assert predictions == [index.search([x], k=4, rr=rr)[0] for x in texts]
        assert predictions[1][0] == predictions[2][0] == active
        assert all(len(ids) == 4 and set(ids) == set(table) for ids in predictions)
    with pytest.raises(FileExistsError):
        update_ror.main(args)
    with (out / "ror_rich.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        Index.load(base, ckpt, out, "cpu")


def test_reject_duplicate_dump(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        build([entry("a", "North")] * 2, {}, tmp_path)
    assert not list(tmp_path.iterdir())


def test_withdrawn_status_required_for_unannotated_passages(tmp_path):
    from s2aff.v2.io import write_rows
    from s2aff.v2.retriever import registry_passages

    path = tmp_path / "passages.jsonl"
    meta = tmp_path / "ror_meta.jsonl"
    write_rows(path, [{"id": "a", "text": "North"}, {"id": "w", "text": "Withdrawn"}])
    write_rows(meta, [{"id": "a", "status": "inactive"}, {"id": "w", "status": "withdrawn"}])
    assert list(registry_passages(path)) == ["a"]
    write_rows(meta, [{"id": "a", "status": "active"}])
    with pytest.raises(ValueError, match="coverage"):
        registry_passages(path)

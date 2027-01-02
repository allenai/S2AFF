"""Unit and offline release tests for SPECTER3, the ROR graph and list construction."""

from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest
import torch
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


def test_limits_and_fp32():
    tok = tokenizer()
    model = encoder()
    text = "North " * 600
    assert len(tokenize(tok, [text], INSTRUCT, QUERY_LIMIT)[0]) == 512
    assert len(tokenize(tok, [text], "", CARD_LIMIT)[0]) == 256
    with patch("torch.autocast", wraps=torch.autocast) as amp:
        vectors = model.encode([[2, 3], [2], [5, 4, 3]], 4)
    amp.assert_any_call("cuda", dtype=torch.bfloat16, enabled=False)
    assert vectors.dtype == torch.float32
    assert torch.allclose(vectors.norm(dim=1), torch.ones(3))
    assert torch.allclose(vectors[1], model.encode([[2]], 4)[0], atol=1e-6)
    with pytest.raises(ValueError, match="fp32"):
        model.bfloat16().encode([[2]], 4)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_vectors_never_reach_ranking(bad):
    index = Index(encoder(), tokenizer(), list(map(str, range(32))), torch.eye(32))
    invalid = torch.full((1, 32), bad)
    with (
        patch.object(index, "_queries", return_value=invalid),
        pytest.raises(FloatingPointError, match="Nonfinite retrieval"),
    ):
        index.search(["North"])
    with (
        patch.object(index, "_queries", side_effect=[torch.eye(32)[:1], invalid.expand(2, -1)]),
        pytest.raises(FloatingPointError, match="Nonfinite retrieval"),
    ):
        index.search(["North University City; South University City"])
    index._packed = Mock()
    index._packed.encode.return_value = invalid
    with pytest.raises(FloatingPointError, match="Nonfinite retrieval"):
        index.search(["North"])
    index._packed.ranked.assert_not_called()


def test_cuda_graphs_cpu_retrieval_stays_eager():
    index = Index(encoder(), tokenizer(), list(map(str, range(32))), torch.eye(32))
    texts = ["North University City; South University City", "North"]
    for fixed in (False, True):
        index._fixed_shapes = fixed
        expected = index.search(texts)
        with patch("torch.cuda.Stream", side_effect=AssertionError), cuda_graphs(index):
            assert index._packed is None
            assert index.search(texts) == expected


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
    assert manifest["shared_name_guard"]["rule"] == "guard-v3/shared-amp"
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
    assert index.standalone(old) == index.standalone("grid.1234.a") == [active]
    assert index.standalone("grid.1234.a9") == []
    assert list(index.written("West grid.1234.a9, grid.1234.ax, 0123456789, x012345678")) == []
    assert list(index.written("North 098765432, GRID.1234.A and ror.org/012345678.")) == [active] * 3
    texts = ["South", f"{old} North", "West grid.1234.a", "The University (012345678)"]
    for rr in (False, True):
        predictions = index.search(texts, k=4, rr=rr)
        assert predictions == [index.search([x], k=4, rr=rr)[0] for x in texts]
        assert predictions[1][0] == predictions[2][0] == predictions[3][0] == active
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


def test_retriever_rejects_token_ids_beyond_its_embedding_matrix(bundle, tmp_path):
    import shutil

    from transformers import AutoTokenizer

    base = shutil.copytree(bundle / "models/specter3-base", tmp_path / "model")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.add_tokens(["Unseenword"])
    tok.save_pretrained(base)
    with pytest.raises(ValueError, match="token.*embedding"):
        Retriever.load(base, bundle / "retriever.pt")


@pytest.mark.parametrize("reverse", [True, False])
def test_grid_requires_one_distinct_resolved_target(tmp_path, reverse):
    first, second, old = entry("a", "Alpha"), entry("b", "Beta"), entry("c", "Old", [("Successor", "a")], "withdrawn")
    first["external_ids"] = [{"type": "grid", "all": ["grid.1234.a", "grid.2345.b"]}]
    second["external_ids"] = [{"type": "grid", "all": ["grid.1234.a"]}]
    old["external_ids"] = [{"type": "grid", "all": ["grid.2345.b"]}]
    records = [first, second, old]
    build(records[::-1] if reverse else records, {}, tmp_path)
    assert json.loads((tmp_path / "grid.json").read_bytes()) == {"grid.2345.b": "a"}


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

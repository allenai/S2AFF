# Serving the v2 pipeline

Load the local release and verified reader checkpoints from the [offline pipeline](V2_PIPELINE.md). The following example uses the balanced preset. The same context accepts an index and any number of scorers, including both Qwen seeds for the accurate preset.

```python
from s2aff.v2.cascade import Cascade
from s2aff.v2.predict import load_scorer
from s2aff.v2.qcards import Table
from s2aff.v2.reader import MMBERT, QWEN
from s2aff.v2.retriever import Index
from s2aff.v2.serving import cuda_graphs


def serve(requests, models, release, retriever, mm_checkpoint, qwen_checkpoint):
    """Yield predictions for batches of affiliation strings using local Path arguments."""
    index = Index.load(models / "specter3-base", retriever, release, "cuda")
    table = Table(release / "ror_rich.jsonl")
    mm = load_scorer(MMBERT, models / "mmBERT-base", table, mm_checkpoint, "cuda", live=True)
    qw = load_scorer(QWEN, models / "Qwen3-1.7B-Base", table, qwen_checkpoint, "cuda", live=True)
    pipeline = Cascade(index, mm, [qw], preset="balanced", rr=True)
    with cuda_graphs(index, mm, qw):
        for texts in requests:
            yield pipeline.predict(texts)
```

## Retrieval

With fixed CUDA shapes, `+rr` encodes the full strings and their segments together in each block of up to 256 queries. Segments can fill spare rows in a length bucket. The full strings stay first and the segment vectors retain their original order for round-robin merging. This also works in eager mode. Dynamic batches use separate calls.

## CUDA graphs

Graph replay is off by default. Enter the context once per serving lifetime and drain outstanding requests before exiting. Keep models in evaluation mode on one device with immutable weights. Exit and reopen the context when replacing a model. Loading a state dict retires that encoder's cached graphs. Exiting releases the graph buffers after pending copies finish.

Each encoder captures on first use of a supported padded shape. Two warm-up calls precede capture. The private stream serializes copies, replay and output cloning, so a later request cannot overwrite a returned result. Warm representative requests before measuring latency. Allow for extra GPU memory per captured shape.

- Graphs use the Transformers 4.57.6 SDPA mask contract. The retriever retains fp32 weights and disables the bf16 autocast cache during warm-up and capture. Readers use fp16 encoders and the existing fp32 head. Merge Qwen adapters before serving.
- Each encoder has at most 16 shapes. Query widths advance by 32 through 512 tokens. Reader widths advance by 64 through 1,024. Each width has one batch height from the existing token and batch limits.
- CPU, dynamic batches, unsupported configurations, unpadded causal inputs and longer sequences use eager inference. No extra truncation is applied. A failed capture logs a warning and uses eager inference for that shape for the rest of the context.

import logging
import os
from functools import partial
from typing import TYPE_CHECKING, cast

from s2aff.flags import _normalize_pipeline

if TYPE_CHECKING:
    from s2aff.v2 import S2AFFV2 as S2AFFV2


def __getattr__(name: str):
    """Expose the optional neural pipeline without importing it for legacy calls."""
    if name == "S2AFFV2":
        from s2aff.v2 import S2AFFV2

        return S2AFFV2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Keep importing s2aff.v2 independent of the legacy model stack and S3 discovery.
def parse_ner_prediction(ner_prediction, ror_index):
    """Parse a legacy NER prediction with the v0.300 model."""
    from s2aff.model import parse_ner_prediction as parse

    return parse(ner_prediction, ror_index)


def rust_available() -> bool:
    """Check for the optional legacy backend on first use."""
    from s2aff.rust_backend import rust_available as available

    return available()


logger = logging.getLogger("s2aff")
logger.setLevel(logging.WARNING)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch = logging.StreamHandler()
ch.setFormatter(formatter)
ch.setLevel(logging.WARNING)
logger.addHandler(ch)


def _withdrawn_successors(ror_dict):
    """Withdrawn ROR id -> its successor, for records with exactly one successor (ROR's replacement for that id).

    Chains are followed to the end; ids whose chain cycles, or ends at a missing or withdrawn record, are left out.
    """
    direct = {}
    for ror_id, entry in ror_dict.items():
        if not isinstance(entry, dict) or entry.get("status") != "withdrawn":
            continue
        successors = [r.get("id") for r in entry.get("relationships") or [] if (r.get("type") or "").lower() == "successor"]
        if len(successors) == 1 and successors[0]:
            direct[ror_id] = successors[0]
    out = {}
    for ror_id, target in direct.items():
        seen = {ror_id}
        while target in direct and target not in seen:
            seen.add(target)
            target = direct[target]
        final = ror_dict.get(target)
        if target not in seen and isinstance(final, dict) and final.get("status") != "withdrawn":
            out[ror_id] = target
    return out


class S2AFF:
    """
    The wrapper class that links a raw affiliation string to a ROR entry.

    :param ner_predictor: an instantiated NERPredictor object
    :param ror_index: an instantiated RORIndex object
    :param pairwise_model: an instantiated pairwise model with `predict` method that
        returns a list of reranked candidates and a list of reranked scores
        best we have is `PairwiseRORLightGBMReranker`
    :param top_k_first_stage: the number of top first stage RORINdex candidates to rerank
        default = 100
    :param pairwise_model_threshold: the threshold for the pairwise model,
        if the top score is below this threshold, and the difference between the top
        two scores is below the delta threshold, then there is no ROR match
        default = 0.3, found in `scripts/analyze_thresholds.ipynb`
    :param pairwise_model_delta_threshold: the delta threshold for the pairwise model
        if the difference between the top two scores is below this threshold and
        the top score is below the threshold (previous param) then there is no ROR match
        default = 0.2, found in `scripts/analyze_thresholds.ipynb`
    :param no_ror_output_text: the text to return if no ROR is found due to thereshold
        default = "NO_ROR_FOUND"
    :param no_candidates_output_text: the text to return if no candidates are found in the first stage
        default = "NO_CANDIDATES_FOUND"
    :param number_of_top_candidates_to_return: the number of top candidates to return in the second stage of the algorithm
        a convenience to reduce the total amount of data sent
        default = 5
    :param look_for_extractable_ids: whether to look for GRID and ISNI ids in the raw affiliation string
        ff found, just returns that candidate as the only one to the subsequent step
        default = True
    :param pipeline: selects the "python" or "rust" pipeline for both stages.
        default = Rust pipeline when available, otherwise Python (or S2AFF_PIPELINE if set)
    :param stage1_pipeline: optional per-stage override for stage 1 retrieval ("python" or "rust")
        default = pipeline (or auto); overrides pipeline when provided
    :param stage2_pipeline: optional per-stage override for stage 2 reranking ("python" or "rust")
        default = pipeline (or auto); overrides pipeline when provided
    :param stage_chunk_size: how many affiliations the batched stage 1 and stage 2 process at once.
        Bounds peak memory for large requests; outputs do not depend on it as long as the stage 2
        feature builder returns one row per candidate.
        default = 100
    """

    def __init__(
        self,
        ner_predictor,
        ror_index,
        pairwise_model,
        top_k_first_stage=100,
        pairwise_model_threshold=0.3,
        pairwise_model_delta_threshold=0.2,
        no_ror_output_text="NO_ROR_FOUND",
        no_candidates_output_text="NO_CANDIDATES_FOUND",
        number_of_top_candidates_to_return=5,
        look_for_extractable_ids=True,
        pipeline=None,
        stage1_pipeline=None,
        stage2_pipeline=None,
        stage_chunk_size=100,
    ):
        if stage_chunk_size < 1:
            raise ValueError("stage_chunk_size must be at least 1")
        self.ner_predictor = ner_predictor
        self.stage_chunk_size = stage_chunk_size
        self.ror_index = ror_index
        self.pairwise_model = pairwise_model
        self.top_k_first_stage = top_k_first_stage
        self.pairwise_model_threshold = pairwise_model_threshold
        self.pairwise_model_delta_threshold = pairwise_model_delta_threshold
        self.no_ror_output_text = no_ror_output_text
        self.no_candidates_output_text = no_candidates_output_text
        self.number_of_top_candidates_to_return = number_of_top_candidates_to_return
        self.look_for_extractable_ids = look_for_extractable_ids
        self.withdrawn_successor = _withdrawn_successors(getattr(ror_index, "ror_dict", None) or {})
        rust_ok = rust_available()
        env_pipeline = _normalize_pipeline(os.getenv("S2AFF_PIPELINE"))
        pipeline = _normalize_pipeline(pipeline)
        stage1_pipeline = _normalize_pipeline(stage1_pipeline)
        stage2_pipeline = _normalize_pipeline(stage2_pipeline)
        default_pipeline = pipeline or env_pipeline or ("rust" if rust_ok else "python")
        self.stage1_pipeline = stage1_pipeline or default_pipeline
        self.stage2_pipeline = stage2_pipeline or default_pipeline
        if (self.stage1_pipeline == "rust" or self.stage2_pipeline == "rust") and not rust_ok:
            logger.warning(
                "Rust backend unavailable (or disabled); falling back to Python pipeline."
            )
            if self.stage1_pipeline == "rust":
                self.stage1_pipeline = "python"
            if self.stage2_pipeline == "rust":
                self.stage2_pipeline = "python"
        if self.stage1_pipeline == "python":
            getattr(ror_index, "word_index", None)

    def _extract_id(self, raw_affiliation):
        return (
            self.ror_index.extract_ror(raw_affiliation)
            or self.ror_index.extract_grid_and_map_to_ror(raw_affiliation)
            or self.ror_index.extract_isni_and_map_to_ror(raw_affiliation)
        )

    def _display_name(self, ror_id):
        entry = self.ror_index.ror_dict.get(ror_id)
        return entry.get("name", "") if isinstance(entry, dict) else ""

    def _rerank_one(self, raw_affiliation, candidates, scores):
        candidates = candidates[: self.top_k_first_stage]
        scores = scores[: self.top_k_first_stage]
        if self.stage2_pipeline == "rust" and hasattr(self.pairwise_model, "predict_with_rust_backend"):
            return self.pairwise_model.predict_with_rust_backend(raw_affiliation, candidates, scores)
        if self.stage2_pipeline == "python" and hasattr(self.pairwise_model, "predict_python"):
            return self.pairwise_model.predict_python(raw_affiliation, candidates, scores)
        return self.pairwise_model.predict(raw_affiliation, candidates, scores)

    def _replace_withdrawn(self, candidates, scores):
        """Swap each withdrawn ROR id for its single successor, keep the best score per id, re-sort by score.

        Runs after the threshold checks, so it changes which id is returned, never whether one is.
        """
        if not any(c in self.withdrawn_successor for c in candidates):
            return candidates, scores
        best = {}
        for candidate, score in zip(candidates, scores):
            candidate = self.withdrawn_successor.get(candidate, candidate)
            if candidate not in best or score > best[candidate]:
                best[candidate] = score
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        return [c for c, _ in ranked], [s for _, s in ranked]

    def _apply_thresholds(self, candidates, scores, rerank):
        """Final (candidates, scores) for one affiliation; `rerank` is called only for 2+ candidates."""
        if len(candidates) == 0:
            return [self.no_candidates_output_text], [0.0]
        if len(candidates) == 1:
            if scores[0] < self.pairwise_model_threshold:
                return [self.no_ror_output_text], [0.0]
            return self._replace_withdrawn(candidates, scores)
        reranked_candidates, reranked_scores = rerank()
        if len(reranked_candidates) == 0:
            return [self.no_candidates_output_text], [0.0]
        if reranked_scores[0] < self.pairwise_model_threshold and (
            len(reranked_candidates) == 1
            or reranked_scores[0] - reranked_scores[1] < self.pairwise_model_delta_threshold
        ):
            return [self.no_ror_output_text], [0.0]
        return self._replace_withdrawn(reranked_candidates, reranked_scores)

    def predict(self, raw_affiliations):
        """Predict function for raw affiliation strings

        :param raw_affiliations: a list of raw affiliation strings

        :return: a list of dictionaries with the following keys:
            "raw_affiliation": raw affiliation string
            "ner_prediction": raw NER prediction
            "main_from_ner": main institute portion of the raw_affiliation extracted from NER prediction
            "child_from_ner": child institute (if any) portion of the raw_affiliation extracted from NER prediction
            "address_from_ner": address portion (if any) of the raw_affiliation extracted from NER prediction
            "stage1_candidates": top candidates from the RORIndex
            "stage1_scores": scores of the above candidates
            "stage2_candidates": top candidates from the pairwise model
            "stage2_scores": scores of the above candidates
        """
        # if we get a single string, we should make a list of out of it
        if isinstance(raw_affiliations, str):
            raw_affiliations = [raw_affiliations]

        logger.debug("Getting NER predictions in bulk...")
        ner_predictions = self.ner_predictor.predict(raw_affiliations)
        logger.debug("Done")

        batch_rerank = None
        if self.stage2_pipeline == "rust" and hasattr(
            self.pairwise_model, "batch_predict_with_rust_backend"
        ):
            batch_rerank = self.pairwise_model.batch_predict_with_rust_backend
        if batch_rerank is not None:
            stage1_candidates_list = [None] * len(raw_affiliations)
            stage1_scores_list = [None] * len(raw_affiliations)
            meta = []
            batch_mains = []
            batch_addresses = []
            batch_earlies = []
            batch_indices = []

            for counter, (raw_affiliation, ner_prediction) in enumerate(zip(raw_affiliations, ner_predictions)):
                logger.debug(
                    "Getting ROR candidates and reranking for: '%s' (%d/%d)",
                    raw_affiliation,
                    counter + 1,
                    len(raw_affiliations),
                )
                main, child, address, early_candidates = parse_ner_prediction(ner_prediction, self.ror_index)
                # sometimes the affiliation strings just contain GRID, ISNI, or ROR ids directly
                if self.look_for_extractable_ids:
                    ror_from_extracted_id = self._extract_id(raw_affiliation)
                    found_early = ror_from_extracted_id is not None
                    if found_early:
                        candidates, scores = [ror_from_extracted_id], [1.0]
                else:
                    found_early = False
                # we don't want to rerank if we found a GRID or ISNI id
                if not found_early:
                    batch_mains.append(main)
                    batch_addresses.append(address)
                    batch_earlies.append(early_candidates)
                    batch_indices.append(counter)
                else:
                    stage1_candidates_list[counter] = list(candidates)
                    stage1_scores_list[counter] = list(scores)
                meta.append(
                    {
                        "raw_affiliation": raw_affiliation,
                        "ner_prediction": ner_prediction,
                        "main": main,
                        "child": child,
                        "address": address,
                        "found_early": found_early,
                    }
            )

            if batch_indices:
                if self.stage1_pipeline == "rust" and hasattr(
                    self.ror_index, "get_candidates_from_main_affiliation_rust_batch"
                ):
                    batch_candidates = []
                    batch_scores = []
                    limits = (self.top_k_first_stage, self.number_of_top_candidates_to_return)
                    # None or a negative limit slices relative to the full list, so cutting early would change it.
                    keep = (
                        None
                        if any(k is None or k < 0 for k in limits)
                        else max(*limits, 2)
                    )
                    for start in range(0, len(batch_mains), self.stage_chunk_size):
                        chunk_mains = batch_mains[start : start + self.stage_chunk_size]
                        end = start + len(chunk_mains)
                        chunk_candidates, chunk_scores = (
                            self.ror_index.get_candidates_from_main_affiliation_rust_batch(
                                chunk_mains, batch_addresses[start:end], batch_earlies[start:end]
                            )
                        )
                        if len(chunk_candidates) != len(chunk_mains) or len(chunk_scores) != len(chunk_mains):
                            raise RuntimeError("stage 1 returned a different number of results than it was given")
                        batch_candidates.extend(list(c)[:keep] for c in chunk_candidates)
                        batch_scores.extend(list(sc)[:keep] for sc in chunk_scores)
                        del chunk_candidates, chunk_scores
                else:
                    batch_candidates = []
                    batch_scores = []
                    for main, address, early_candidates in zip(
                        batch_mains, batch_addresses, batch_earlies
                    ):
                        if self.stage1_pipeline == "rust" and hasattr(
                            self.ror_index, "get_candidates_from_main_affiliation_rust"
                        ):
                            candidates, scores = self.ror_index.get_candidates_from_main_affiliation_rust(
                                main, address, early_candidates
                            )
                        elif self.stage1_pipeline == "python" and hasattr(
                            self.ror_index, "get_candidates_from_main_affiliation_python"
                        ):
                            candidates, scores = self.ror_index.get_candidates_from_main_affiliation_python(
                                main, address, early_candidates
                            )
                        else:
                            candidates, scores = self.ror_index.get_candidates_from_main_affiliation(
                                main, address, early_candidates
                            )
                        batch_candidates.append(list(candidates))
                        batch_scores.append(list(scores))

                for idx, candidates, scores in zip(
                    batch_indices, batch_candidates, batch_scores
                ):
                    stage1_candidates_list[idx] = list(candidates)
                    stage1_scores_list[idx] = list(scores)

            for i in range(len(stage1_candidates_list)):
                if stage1_candidates_list[i] is None:
                    stage1_candidates_list[i] = []
                    stage1_scores_list[i] = []

            # Both lists are populated in pairs, including the empty rows above.
            stage1_candidates_list = cast(list[list[str]], stage1_candidates_list)
            stage1_scores_list = cast(list[list[float]], stage1_scores_list)
            indices_to_rerank = [
                i
                for i, m in enumerate(meta)
                if (not m["found_early"] and len(stage1_candidates_list[i]) > 1)
            ]

            reranked_candidates_map = {}
            reranked_scores_map = {}
            if indices_to_rerank:
                for start in range(0, len(indices_to_rerank), self.stage_chunk_size):
                    chunk = indices_to_rerank[start : start + self.stage_chunk_size]
                    reranked_candidates_list, reranked_scores_list = batch_rerank(
                        [raw_affiliations[i] for i in chunk],
                        [stage1_candidates_list[i][: self.top_k_first_stage] for i in chunk],
                        [stage1_scores_list[i][: self.top_k_first_stage] for i in chunk],
                    )
                    if len(reranked_candidates_list) != len(chunk) or len(reranked_scores_list) != len(chunk):
                        raise RuntimeError("batch rerank returned a different number of results than it was given")
                    for orig_idx, cands, scores in zip(chunk, reranked_candidates_list, reranked_scores_list):
                        reranked_candidates_map[orig_idx] = cands
                        reranked_scores_map[orig_idx] = scores

            outputs = []
            for i, m in enumerate(meta):
                candidates = stage1_candidates_list[i]
                scores = stage1_scores_list[i]

                output_scores_and_thresh = self._apply_thresholds(
                    candidates,
                    scores,
                    lambda i=i, candidates=candidates, scores=scores: (
                        reranked_candidates_map.get(i, candidates),
                        reranked_scores_map.get(i, scores),
                    ),
                )

                display_name = self._display_name(output_scores_and_thresh[0][0])

                output = {
                    "raw_affiliation": m["raw_affiliation"],
                    "ner_prediction": m["ner_prediction"],
                    "main_from_ner": m["main"],
                    "child_from_ner": m["child"],
                    "address_from_ner": m["address"],
                    "stage1_candidates": list(candidates[: self.number_of_top_candidates_to_return]),
                    "stage1_scores": list(scores[: self.number_of_top_candidates_to_return]),
                    "stage2_candidates": list(output_scores_and_thresh[0][: self.number_of_top_candidates_to_return]),
                    "stage2_scores": list(output_scores_and_thresh[1][: self.number_of_top_candidates_to_return]),
                    "top_candidate_display_name": display_name,
                    "ror_version": getattr(self.ror_index, "ror_version", None),
                }
                outputs.append(output)
            return outputs

        outputs = []
        for counter, (raw_affiliation, ner_prediction) in enumerate(zip(raw_affiliations, ner_predictions)):
            logger.debug(
                "Getting ROR candidates and reranking for: '%s' (%d/%d)",
                raw_affiliation,
                counter + 1,
                len(raw_affiliations),
            )
            main, child, address, early_candidates = parse_ner_prediction(ner_prediction, self.ror_index)
            # sometimes the affiliation strings just contain GRID, ISNI, or ROR ids directly
            if self.look_for_extractable_ids:
                ror_from_extracted_id = self._extract_id(raw_affiliation)
                found_early = ror_from_extracted_id is not None
                if found_early:
                    candidates, scores = [ror_from_extracted_id], [1.0]
            else:
                found_early = False
            # we don't want to rerank if we found a GRID or ISNI id
            if not found_early:
                if self.stage1_pipeline == "rust" and hasattr(
                    self.ror_index, "get_candidates_from_main_affiliation_rust"
                ):
                    candidates, scores = self.ror_index.get_candidates_from_main_affiliation_rust(
                        main, address, early_candidates
                    )
                elif self.stage1_pipeline == "python" and hasattr(
                    self.ror_index, "get_candidates_from_main_affiliation_python"
                ):
                    candidates, scores = self.ror_index.get_candidates_from_main_affiliation_python(
                        main, address, early_candidates
                    )
                else:
                    candidates, scores = self.ror_index.get_candidates_from_main_affiliation(
                        main, address, early_candidates
                    )

            output_scores_and_thresh = self._apply_thresholds(
                candidates, scores, partial(self._rerank_one, raw_affiliation, candidates, scores)
            )

            display_name = self._display_name(output_scores_and_thresh[0][0])

            # make a dict of outputs
            output = {
                "raw_affiliation": raw_affiliation,
                "ner_prediction": ner_prediction,
                "main_from_ner": main,
                "child_from_ner": child,
                "address_from_ner": address,
                "stage1_candidates": list(candidates[: self.number_of_top_candidates_to_return]),
                "stage1_scores": list(scores[: self.number_of_top_candidates_to_return]),
                "stage2_candidates": list(output_scores_and_thresh[0][: self.number_of_top_candidates_to_return]),
                "stage2_scores": list(output_scores_and_thresh[1][: self.number_of_top_candidates_to_return]),
                "top_candidate_display_name": display_name,
                "ror_version": getattr(self.ror_index, "ror_version", None),
            }

            outputs.append(output)
        return outputs

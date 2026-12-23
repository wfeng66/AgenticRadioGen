"""Compose a short foundation-model prompt from shared LUAD/LUSC/NSCLC fields."""

from __future__ import annotations

from agentic_radiogen.data.seg_prompt_collect import (
    SegPromptFacts,
    collect_seg_prompt_facts,
    compose_seg_prompt,
    prompts_for_cases,
)


class SegPromptAgent:
    """Summarize shared clinical fields and emit one short segmentation prompt."""

    def __init__(self, *, allow_download: bool = True, verbose: bool = True) -> None:
        self.allow_download = bool(allow_download)
        self.verbose = bool(verbose)

    def facts(self, case_id: str, *, disease: str | None = None) -> SegPromptFacts:
        return collect_seg_prompt_facts(
            case_id,
            disease=disease,
            allow_download=self.allow_download,
        )

    def prompt_for(self, case_id: str, *, disease: str | None = None) -> str:
        facts = self.facts(case_id, disease=disease)
        prompt = compose_seg_prompt(facts)
        if self.verbose:
            from agentic_radiogen.util.progress import log

            log(
                f"[seg-prompt] {case_id}: {prompt!r} "
                f"(histology={facts.histology or '-'} "
                f"t={facts.t_stage or '-'} lobe={facts.lobe or '-'})",
                enabled=True,
            )
        return prompt

    def prompts_for(
        self, case_ids: list[str], *, disease: str | None = None
    ) -> dict[str, str]:
        return prompts_for_cases(
            case_ids,
            disease=disease,
            allow_download=self.allow_download,
        )

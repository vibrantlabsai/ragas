from __future__ import annotations

import logging
import random
import typing as t
from collections import defaultdict
from dataclasses import dataclass

from ragas import SingleTurnSample
from ragas.prompt import PydanticPrompt
from ragas.testset.persona import Persona, PersonaList
from ragas.testset.synthesizers.base import (
    BaseScenario,
    BaseSynthesizer,
    QueryLength,
    QueryStyle,
    Scenario,
)
from ragas.testset.synthesizers.multi_hop.prompts import (
    QueryAnswerGenerationPrompt,
    QueryConditions,
)

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks

logger = logging.getLogger(__name__)


class MultiHopScenario(BaseScenario):
    """
    Scenario for multi-hop queries.

    Attributes
    ----------
    combinations: str
        The theme of the query.
    style: QueryStyle
        The style of the query.
    length: QueryLength
        The length of the query.
    """

    combinations: t.List[str]

    def __repr__(self) -> str:
        return f"MultiHopScenario(\nnodes={len(self.nodes)}\ncombinations={self.combinations}\nstyle={self.style}\nlength={self.length}\npersona={self.persona})"


@dataclass
class MultiHopQuerySynthesizer(BaseSynthesizer[Scenario]):
    generate_query_reference_prompt: PydanticPrompt = QueryAnswerGenerationPrompt()

    def prepare_combinations(
        self,
        nodes,
        combinations: t.List[t.List[str]],
        personas: t.List[Persona],
        persona_item_mapping: t.Dict[str, t.List[str]],
        property_name: str,
    ) -> t.List[t.Dict[str, t.Any]]:
        persona_list = PersonaList(personas=personas)
        possible_combinations = []
        for combination in combinations:
            dict = {"combination": combination}
            valid_personas = []
            for persona, concept_list in persona_item_mapping.items():
                concept_list = [c.lower() for c in concept_list]
                if (
                    any(concept.lower() in concept_list for concept in combination)
                    and persona_list[persona]
                ):
                    valid_personas.append(persona_list[persona])
            dict["personas"] = valid_personas
            valid_nodes = []
            for node in nodes:
                node_themes = [
                    theme.lower() for theme in node.properties.get(property_name, [])
                ]
                if node.get_property(property_name) and any(
                    concept.lower() in node_themes for concept in combination
                ):
                    valid_nodes.append(node)

            dict["nodes"] = valid_nodes
            dict["styles"] = list(QueryStyle)
            dict["lengths"] = list(QueryLength)

            possible_combinations.append(dict)
        return possible_combinations

    def sample_diverse_combinations(
        self, data: t.List[t.Dict[str, t.Any]], num_samples: int
    ) -> t.List[MultiHopScenario]:
        if num_samples < 1:
            raise ValueError("number of samples to generate should be greater than 0")

        # Shuffle within each group to break ties, then draw one scenario per
        # (combination, persona) per round before reusing any group.
        groups = defaultdict(list)
        for entry in data:
            combination = tuple(entry["combination"])
            for persona in entry["personas"]:
                for style in entry["styles"]:
                    for length in entry["lengths"]:
                        groups[combination, persona.name].append(
                            {
                                "combination": combination,
                                "persona": persona,
                                "nodes": entry["nodes"],
                                "style": style,
                                "length": length,
                            }
                        )

        active = list(groups.values())
        random.shuffle(active)
        for group in active:
            random.shuffle(group)

        selected = []
        style_count = defaultdict(int)
        length_count = defaultdict(int)

        def usage(sample):
            return style_count[sample["style"]] + length_count[sample["length"]]

        while active:
            remaining = []
            for group in active:
                sample = min(group, key=usage)
                group.remove(sample)
                style_count[sample["style"]] += 1
                length_count[sample["length"]] += 1
                selected.append(self.convert_to_scenario(sample))
                if len(selected) == num_samples:
                    return selected
                if group:
                    remaining.append(group)
            active = remaining
        return selected

    def convert_to_scenario(self, data: t.Dict[str, t.Any]) -> MultiHopScenario:
        return MultiHopScenario(
            nodes=data["nodes"],
            combinations=data["combination"],
            style=data["style"],
            length=data["length"],
            persona=data["persona"],
        )

    async def _generate_sample(
        self, scenario: Scenario, callbacks: Callbacks
    ) -> SingleTurnSample:
        if not isinstance(scenario, MultiHopScenario):
            raise TypeError("scenario type should be MultiHopScenario")
        reference_context = self.make_contexts(scenario)
        prompt_input = QueryConditions(
            persona=scenario.persona,
            themes=scenario.combinations,
            context=reference_context,
            query_length=scenario.length.value,
            query_style=scenario.style.value,
            llm_context=self.llm_context,
        )
        response = await self.generate_query_reference_prompt.generate(
            data=prompt_input, llm=self.llm, callbacks=callbacks
        )
        return SingleTurnSample(
            user_input=response.query,
            reference=response.answer,
            reference_contexts=reference_context,
            persona_name=getattr(scenario.persona, "name", None),
            query_style=getattr(scenario.style, "name", None),
            query_length=getattr(scenario.length, "name", None),
        )

    def make_contexts(self, scenario: MultiHopScenario) -> t.List[str]:
        contexts = []
        for i, node in enumerate(scenario.nodes):
            context = (
                f"<{i + 1}-hop>" + "\n\n" + node.properties.get("page_content", "")
            )
            contexts.append(context)

        return contexts

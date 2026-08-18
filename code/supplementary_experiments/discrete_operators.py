from __future__ import annotations

from typing import List, Sequence

from saes_abc import SAESArtificialBeeColony, SearchState, Vector

from .protocol import canonical_random_keys


class ProblemAwareDiscreteSAES(SAESArtificialBeeColony):
    """State-aware permutation operators with canonical random-key re-encoding.

    The operator acts on the decoded landing order rather than perturbing keys
    only. This preserves the existing decoder and objective interface while
    making neighborhood changes interpretable as swap, insertion, or block
    reversal moves in the scheduling space.
    """

    def _decode_permutation(self, keys: Sequence[float]) -> List[int]:
        return [idx for idx, _ in sorted(enumerate(keys), key=lambda item: (item[1], item[0]))]

    def _generate_candidate(self, index: int, state: SearchState, phase: str) -> Vector:
        if not self.random_key_mode or self.dimension < 2:
            return super()._generate_candidate(index, state, phase)

        permutation = self._decode_permutation(self.food_sources[index])
        candidate = permutation[:]

        if state == SearchState.EXPLORATION:
            if self.random.random() < 0.5 and self.dimension >= 4:
                candidate = self._block_relocate(candidate)
            else:
                candidate = self._segment_reverse(candidate)
        elif state == SearchState.BALANCE:
            candidate = self._insertion(candidate)
            if phase == "onlooker" and self.random.random() < 0.4:
                candidate = self._swap(candidate, adjacent=False)
        else:
            candidate = self._swap(candidate, adjacent=True)
            if phase == "onlooker" and self.random.random() < 0.35:
                candidate = self._insertion(candidate, local=True)

        return canonical_random_keys(candidate)

    def _swap(self, permutation: List[int], adjacent: bool) -> List[int]:
        result = permutation[:]
        left = self.random.randrange(len(result))
        if adjacent:
            right = min(len(result) - 1, left + 1)
            if right == left:
                right = max(0, left - 1)
        else:
            right = self.random.randrange(len(result))
            while right == left:
                right = self.random.randrange(len(result))
        result[left], result[right] = result[right], result[left]
        return result

    def _insertion(self, permutation: List[int], local: bool = False) -> List[int]:
        result = permutation[:]
        source = self.random.randrange(len(result))
        if local:
            radius = max(1, min(5, len(result) // 10))
            low = max(0, source - radius)
            high = min(len(result) - 1, source + radius)
            target = self.random.randint(low, high)
        else:
            target = self.random.randrange(len(result))
        item = result.pop(source)
        result.insert(target, item)
        return result

    def _segment_reverse(self, permutation: List[int]) -> List[int]:
        result = permutation[:]
        left, right = sorted(self.random.sample(range(len(result)), 2))
        result[left : right + 1] = reversed(result[left : right + 1])
        return result

    def _block_relocate(self, permutation: List[int]) -> List[int]:
        result = permutation[:]
        left, right = sorted(self.random.sample(range(len(result)), 2))
        if left == right:
            return result
        block = result[left : right + 1]
        del result[left : right + 1]
        target = self.random.randrange(len(result) + 1)
        result[target:target] = block
        return result


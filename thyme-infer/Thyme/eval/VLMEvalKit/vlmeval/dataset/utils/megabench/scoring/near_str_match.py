# Modified for ReVuE.
import rapidfuzz
import unidecode
from .common.transformations import remove_def_indef_articles


def approximate(text: str) -> str:
    return unidecode.unidecode(remove_def_indef_articles(text)).lower()


class NearStrMatch:
    @staticmethod
    def match(response, correct_answer: str, threshold=0.9) -> int:
        if not isinstance(response, str) or not isinstance(correct_answer, str):
            return 0
        response = approximate(response)
        correct_answer = approximate(correct_answer)
        return rapidfuzz.distance.DamerauLevenshtein.normalized_similarity(
            response, correct_answer, score_cutoff=threshold
        )

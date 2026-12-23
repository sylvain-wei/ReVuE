# Modified for ReVuE.
class UnsupportedScoring:
    @staticmethod
    def match(response: str, correct_answer: str) -> int:
        return -1

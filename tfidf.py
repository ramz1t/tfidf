import math
from pathlib import Path


ARTICLES_DIR = Path("./")
N_BEST = 3

file_tokens: list[list[str]] = []
unique_tokens: set[str] = set()
tf_idf = []
idf = {}


def get_tokens_from_files():
    for path in sorted(ARTICLES_DIR.glob("*.txt")):
        with path.open("r", encoding="utf-8") as f:
            tokens = [t.lower() for line in f for t in line.strip().split()]
            file_tokens.append(tokens)
            unique_tokens.update(tokens)


def calculate_idf():
    for token in unique_tokens:
        count = sum(token in file for file in file_tokens)
        idf[token] = math.log10(len(file_tokens) / count) if count else 0.0


def calculate_tfidf():
    for tokens in file_tokens:
        doc = {}
        total = len(tokens)
        for token in unique_tokens:
            tf = tokens.count(token) / total
            doc[token] = tf * idf[token]
        tf_idf.append(doc)


def get_tags(i: int):
    return sorted(tf_idf[i], key=tf_idf[i].get, reverse=True)[:N_BEST]


def get_most_common(i: int):
    tokens = file_tokens[i]
    counts = {t: tokens.count(t) for t in set(tokens)}
    return sorted(counts, key=counts.get, reverse=True)[:N_BEST]

    
def main():
    get_tokens_from_files()
    calculate_idf()
    calculate_tfidf()

    for i in range(len(file_tokens)):
        print(f"\n=== {i+1}.txt ===")
        print("Top TF-IDF tags:")
        print(*get_tags(i), sep="\n")
        print("\nMost common tokens:")
        print(*get_most_common(i), sep="\n")


if __name__ == "__main__":
    main()

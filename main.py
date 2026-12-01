import string
import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt


def ensure_nltk_resources() -> None:
    resources = [
        ("corpora/gutenberg", "gutenberg"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


def plot_top_words(
    top_words: list[tuple[str, int]],
    title: str,
    filename: str,
    color: str,
) -> None:
    words, counts = zip(*top_words)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(words, counts, color=color, edgecolor="black", alpha=0.85)
    plt.title(title, fontsize=13)
    plt.xlabel("Слова", fontsize=11)
    plt.ylabel("Кількість появ у тексті", fontsize=11)
    plt.xticks(rotation=30)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Діаграму збережено у '{filename}'.")


def main() -> None:
    ensure_nltk_resources()

    print("Доступні тексти Project Gutenberg:")
    print(gutenberg.fileids())

    file_name = "austen-persuasion.txt"
    raw_text = gutenberg.raw(file_name)
    tokens = word_tokenize(raw_text)

    words_only = [token for token in tokens if token.isalpha()]
    total_tokens = len(tokens)
    total_words = len(words_only)
    unique_words_case = len(set(words_only))
    unique_words_lower = len(set(word.lower() for word in words_only))

    lexical_diversity = (unique_words_lower / total_words) * 100
    avg_repeats = total_words / unique_words_lower

    print(f"\nАналіз тексту: {file_name}")
    print(f"Загальна кількість токенів (зі знаками пунктуації): {total_tokens:,}")
    print(f"Загальна кількість слів (без пунктуації): {total_words:,}")
    print(f"Кількість унікальних слів (з урахуванням регістру): {unique_words_case:,}")
    print(f"Кількість унікальних слів (без урахування регістру): {unique_words_lower:,}")
    print(
        f"Порівняння: унікальні слова складають {lexical_diversity:.2f}% від загальної кількості слів "
        f"(у середньому кожне унікальне слово повторюється {avg_repeats:.2f} раза)."
    )

    fdist_raw = FreqDist(word.lower() for word in words_only)
    top_10_raw = fdist_raw.most_common(10)

    print("\n10 найбільш уживаних слів у тексті (до видалення стоп-слів):")
    for word, count in top_10_raw:
        print(f" - {word}: {count}")

    plot_top_words(
        top_10_raw,
        title="10 найбільш уживаних слів у 'austen-persuasion.txt' (до очищення)",
        filename="top10_before_cleaning.png",
        color="#4c72b0",
    )

    stop_words = set(stopwords.words("english"))
    table = str.maketrans("", "", string.punctuation)

    cleaned_words = [word.translate(table).lower() for word in tokens]
    cleaned_words = [
        word
        for word in cleaned_words
        if word.isalpha() and word not in stop_words
    ]

    print(f"\nКількість слів після видалення стоп-слів та пунктуації: {len(cleaned_words):,}")
    print("Перші 20 слів після очищення:", cleaned_words[:20])

    fdist_cleaned = FreqDist(cleaned_words)
    top_10_cleaned = fdist_cleaned.most_common(10)

    print("\n10 найбільш уживаних слів після видалення стоп-слів і пунктуації:")
    for word, count in top_10_cleaned:
        print(f" - {word}: {count}")

    plot_top_words(
        top_10_cleaned,
        title="10 найбільш уживаних слів у 'austen-persuasion.txt' (після очищення)",
        filename="top10_after_cleaning.png",
        color="#55a868",
    )

    lemmatizer = WordNetLemmatizer()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in cleaned_words]

    fdist_lemmatized = FreqDist(lemmatized_words)
    top_10_lemmatized = fdist_lemmatized.most_common(10)

    print("\n10 найбільш уживаних слів після лематизації (WordNetLemmatizer):")
    for word, count in top_10_lemmatized:
        print(f" - {word}: {count}")

    plt.show()


if __name__ == "__main__":
    main()
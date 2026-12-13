from pathlib import Path
import pandas as pd

OUT = Path("outputs/final-divya")

df = pd.read_csv(OUT / "q4_nlp_example_titles.csv")

events = [
    (
        "2023-08-04",
        "Pokemon GO Cresselia raids",
        ["pokemongofriends", "pokemongoraids"],
        r"cresselia|creselia|cressila",
        "https://www.pokemon.com/us/features/cresselia-pokemon-go-raid-battle-tips"
    ),
    (
        "2023-08-06",
        "WWE SummerSlam",
        ["squaredcircle", "wwe"],
        r"summer\s?slam",
        "https://www.wwe.com/shows/summerslam/article/full-summerslam-2023-results"
    ),
    (
        "2023-08-11",
        "Moises Caicedo transfer negotiations",
        ["chelseafc", "liverpoolfc", "soccer"],
        r"caicedo|caceido",
        "https://www.skysports.com/transfer/news/12691/12937675/moises-caicedo-liverpool-agree-british-record-110m-fee-with-brighton-to-sign-midfielder"
    ),
    (
        "2023-08-31",
        "Starfield release and early access",
        ["games", "pcgaming", "starfield"],
        r"starfield|liftoff|release day|metacritic|one min left|15 minutes",
        "https://bethesda.net/en-US/news/starfield-launch-details-pc-specs-and-more"
    ),
    (
        "2024-07-14",
        "Pokemon GO Fest Necrozma raids",
        ["pokemongo", "pokemongofriends", "pokemongoraids"],
        r"necrozma|necromza|necro|dawn wings|dusk mane|dawn mane|dusm mane",
        "https://pokemongo.com/news/go-fest-2024-ultra-unlock-challenges"
    )
]

records = []

for date, event, communities, pattern, source in events:
    subset = df[
        (df["date"] == date)
        & df["subreddit"].isin(communities)
    ]

    hits = subset[
        subset["title"].str.contains(
            pattern, case=False, regex=True, na=False
        )
    ]

    for _, row in hits.iterrows():
        records.append({
            "date": date,
            "event": event,
            "subreddit": row["subreddit"],
            "title": row["title"],
            "source_url": source
        })

evidence = pd.DataFrame(records)

evidence["title"] = evidence["title"].str.replace(
    r"\b(?:\d{4}[\s-]*){3}\b",
    "[friend code removed]",
    regex=True
)

evidence.to_csv(
    OUT / "q4_event_evidence.csv",
    index=False
)

summary = evidence.groupby(
    ["date", "event"]
).agg(
    matching_titles=("title", "size"),
    communities=("subreddit", "nunique")
).reset_index()

summary.to_csv(
    OUT / "q4_event_summary.csv",
    index=False
)

print(summary.to_string(index=False))
print("Total matching title records:", len(evidence))

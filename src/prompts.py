PROMPTS = {
 "B0": {"type": "noul", "instructions": "Is this news article fake?",
        "criteria": {"true": "Fake news.", "false": "Real news."}},
 "P1": {"type": "noul",
        "instructions": "Decide whether the article is fake news, meaning fabricated or misleading content presented as genuine news reporting.",
        "criteria": {"true": "The article is fake news: it presents fabricated, misleading or unverifiable claims as if they were factual reporting.",
                     "false": "The article is genuine news: it reports events in a factual way, with attributable sources and verifiable details."}},
 "P2": {"type": "noul",
        "instructions": (
            "Decide whether the article is fake news. Judge only from the text. "
            "Signs of fake news: sensational or emotional language, claims without named or checkable sources, "
            "conspiracy or hoax framing, attacks on people or groups instead of reporting events, and satire or parody presented as news. "
            "Signs of genuine news: neutral tone, named people, organizations, dates and places, "
            "statements attributed to identifiable sources, and a focus on reporting events."),
        "criteria": {"true": "Fake news: shows several signs of fabrication or manipulation, such as sensational language, no checkable sources, conspiracy or hoax framing, or satire presented as news.",
                     "false": "Genuine news: neutral reporting with named people, organizations, dates and places, and statements attributed to identifiable sources."}},
}
PROMPTS["P3"] = {"type": "noul",
    "instructions": PROMPTS["P2"]["instructions"] + "\n" +
     "Examples of FAKE news: «SHOCKING: Secret elite plan to microchip every citizen leaked by insider, media silent!» · "
     "«Doctors hate this: common vegetable cures cancer in 24 hours and the government is hiding it.»\n"
     "Examples of GENUINE news: «The central bank kept interest rates unchanged on Wednesday and said inflation was slowing, "
     "according to a statement released after its policy meeting.» · "
     "«The city council voted 7-2 on Tuesday to approve a new transit budget, officials said.»",
    "criteria": dict(PROMPTS["P2"]["criteria"])}

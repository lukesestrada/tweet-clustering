"""The 60-tweet synthetic validation set from the original project.

Three hand-specified themes, 20 tweets each, written to vary in length, style and syntax while
keeping one theme per group. Every tweet mentions "politics" on purpose, so the topic filter
can't separate the groups for you. The tweets were LLM-generated, so this set is a best-case
sanity check, not evidence that the method works on real data.
"""

from __future__ import annotations

import pandas as pd

CRITICISM_OF_REPUBLICANS = [
    "The GOP's idea of 'family values' is banning books and ignoring healthcare. This isn’t politics—it’s regression.",  # noqa: E501
    "Politics under Republican leadership is like watching a train wreck in slow motion.",
    "Hard to believe we still have folks defending the GOP after everything. Politics is broken because of them.",  # noqa: E501
    "Republicans using fear and culture wars instead of facts—this is the politics they champion?",
    "Honestly, Republican politics today just feels like a bad joke with real-world consequences.",
    "If your politics revolve around removing rights instead of expanding them, maybe rethink your platform.",  # noqa: E501
    "Watching GOP politics is like stepping into a time machine set for 1950.",
    "It’s exhausting how Republican politics prioritizes party over people—always.",
    "Politics isn’t a game, but the GOP treats it like one. And we all lose.",
    "The politics of obstruction, fear, and denial—that’s the modern Republican brand.",
    "Republican politics thrives on outrage and division. That’s not leadership.",
    "Calling it: the GOP’s politics are about power, not policy.",
    "How is it 2025 and Republican politics is still denying climate change?",
    "The Republican stance on reproductive rights is not politics—it’s control.",
    "Can we stop pretending GOP politics cares about the working class?",
    "From book bans to anti-trans bills, Republican politics is a dystopian fever dream.",
    "Republicans use 'freedom' as a cover for bigotry. That’s not politics I can support.",
    "Every scandal gets buried because Republican politics rewards shamelessness.",
    "Conservative politics today seems allergic to nuance and allergic to truth.",
    "Republican politics: performative patriotism with zero accountability.",
]

CRITICISM_OF_DEMOCRATS = [
    "Democratic politics is like watching a hamster wheel—lots of motion, no distance covered.",
    "Tired of the Dems playing nice when the other side is playing dirty. Politics isn’t recess.",
    "Politics under the Democrats feels like compromise for the sake of headlines.",
    "It’s wild how progressive promises vanish post-election. Classic Democratic politics.",
    "The Democrats fumble every bag. Like clockwork. Politics shouldn't be this predictable.",
    "If the Dems spent less time tweeting and more time legislating, politics might work better.",
    "I voted blue. I didn’t vote for vibes. Where’s the follow-through in politics?",
    "Centrist politics has gutted any momentum the left had. Thanks, Democrats.",
    "Democrats talk a big game about climate, healthcare, rights... but politics is results, not talk.",  # noqa: E501
    "The way Dems try to appeal to everyone ends up pleasing no one. What even is this politics?",
    "Politics is supposed to be bold. The Democrats keep tiptoeing around the real issues.",
    "I can’t tell if Democratic politics is incompetence or cowardice at this point.",
    "The politics of delay and deferment: a Democratic specialty.",
    "Dems get a mandate and then govern like they lost. What kind of politics is that?",
    "Every political cycle: big promises, then 'we tried, sorry.' That’s Democratic politics.",
    "Honestly, if I hear 'we’re doing our best' one more time from a Dem politician, I’ll scream. This is politics?",  # noqa: E501
    "Politics is frustrating when even the ‘good guys’ lack urgency.",
    "The Democrats keep proving that politics isn’t about ideals—it’s about inertia.",
    "Politics shouldn’t be afraid of bold change. Dems seem terrified of rocking the boat.",
    "I want politics that moves us forward. Dems keep offering gentle nudges.",
]

ANXIETY_ABOUT_UKRAINE = [
    "I can’t focus on anything else—politics is playing chess while Ukrainians bury their dead.",
    "Watching the news from Ukraine is gutting. Politics seems so small next to this human cost.",
    "Politics is dragging its feet while Ukraine runs out of time and hope.",
    "No ceasefire. No end in sight. Just more political statements. This is politics?",
    "There’s something profoundly broken in our politics if war like this can drag on with no urgency.",  # noqa: E501
    "We send billions and still can’t offer a clear plan. What kind of politics is this?",
    "My feed is full of Ukraine devastation while politicians debate talking points. That’s politics now?",  # noqa: E501
    "All the politics in the world, and not one real roadmap for Ukrainian peace.",
    "Is anyone in power even listening? Politics feels like noise while people in Ukraine are dying.",  # noqa: E501
    "Every meeting, every summit, and still no safety. What does politics even solve anymore?",
    "Ukraine has shown resilience. Politics, meanwhile, has shown apathy.",
    "It’s painful how normalized this war has become. Politics moves on. Families don’t.",
    "I’m haunted by the gap between political rhetoric and actual help for Ukraine.",
    "Political theater doesn’t rebuild cities. It doesn’t replace lives.",
    "We act like we’ve done enough. But if politics had truly worked, the bombs wouldn’t still be falling.",  # noqa: E501
    "The world watches. Leaders talk. And still, Ukraine bleeds. Politics isn’t enough.",
    "Another day, another tragedy in Ukraine, and our politics keeps spinning its wheels.",
    "When did politics become so cold to human suffering?",
    "Ukrainians don’t need speeches. They need the kind of politics that acts.",
    "It’s terrifying to realize how little politics can do once the missiles start falling.",
]

GROUPS = {
    "criticism_of_republicans": CRITICISM_OF_REPUBLICANS,
    "criticism_of_democrats": CRITICISM_OF_DEMOCRATS,
    "anxiety_about_ukraine": ANXIETY_ABOUT_UKRAINE,
}


def load_synthetic() -> pd.DataFrame:
    """Columns: ``text``, ``label`` (the intended group)."""
    rows = [(text, label) for label, texts in GROUPS.items() for text in texts]
    return pd.DataFrame(rows, columns=["text", "label"])

---
title: "Using AI Playtesting to Design an Original Trading Card Game, Part 3: 2,000 Cards"
images: ["/images/tcg/tcg_part3_thumbnail.jpg"]
description: "The method from part 2 on a set of 2,000 generated cards: one deck search over the six play-style measures, prices learned from the set's own games and moved in small steps, pruning abilities that add nothing, and where a self-play balancing loop stops."
date: 2026-12-18
mathjax: false
tags: ["TCG", "Machine Learning", "ML", "AI", "Graph Neural Networks", "GNNs", "Game Theory", "Quality-Diversity", "MAP-Elites"]
draft: true
thumbnail: "/images/tcg/tcg_part3_thumbnail.jpg"
series: "Using AI Playtesting to Design an Original Trading Card Game"
repository: "https://github.com/mattdown/TCG-Project"
---

<!-- DRAFT. Part 3's set is p3w after the damped rounds (best table, 2026-12-18). Still to do: the card explorer
     build for it; the thumbnail. -->

[Part 2](/posts/tcg-part-2/) built a method on 1,000 cards: find the best decks, work out which ones a good player
would bring, and price the cards against those. This post runs it on a set twice the size, 200 cards for each of
the six classes and 800 neutrals, and on the way most of the method changed. The deck search became one search
instead of two, the prices came from the set's own games instead of a hand-written table, and some cards lost their
abilities altogether.

It ends with the question any balancing method has to face: how close is this to balanced, and how would we know?

## The set

The grammar grew before the set did. Part 2's cards mostly reacted to being played or defeated; the new batch adds
the genre's usual hooks:

- **Triggers:** when you draw a card, when this unit attacks and survives, when another of your units gets a lasting
  bonus, and at the end of each turn.
- **Counts:** units defeated this turn, cards drawn this turn, your grown units, and amounts taken from a unit's own
  stats, so effects can scale.
- **Drawbacks:** *decay*, a unit that shrinks each turn, priced below zero so it pays for a bigger body.
- **Two-effect actions:** "Deal 2 damage to the enemy hero. Summon two 1/3 Sprouts with Charge."

Part 2 also promised effects that reach the discard pile and the deck. They didn't make it: once the set grew, I
decided to run the method on the grammar as it was rather than keep adding mechanics. They're still on the list.

Neutrals are 40% of the set. A quarter of them are simple actions any class might play (damage, draw, buffs,
summons), made first so the classes don't remake them; half are plain units, vanilla or with keywords; and a quarter
are units with one style's ability. Each class leans to its two home jobs (tribes), shared one each with its
neighbours on the ring.

<!-- Optional: a few cards from the set via the card kit, e.g. a two-effect action, a count, a decay unit. -->

## A player for the new cards

The agent from part 2, v8, played the new cards well enough (74.5% against the scripted player), but fine-tuning it
on them made it worse. The reason was in what the graph neural network could see:

- **Units as printed.** A unit's features were its card's, so a 2/2 buffed to 5/5 still looked like a 2/2. In the
  agent's own games, 22% of units in play differed from their card.
- **No counting.** Attention averages what it receives, so one matching unit and five send the same message. Every
  "for each" in the grammar was invisible.

v10 adds each unit's current stats and the counts the abilities use; it beat v8 56.5% of the time. v11 is v10
fine-tuned for an hour on the 2,000-card set, half its games with decks from the deck search: 76% against the
scripted player and 55.8% against v10 on strong decks. v11 plays every game below.

Two smaller changes mattered too:

- **Going first.** The first player won 55.8% of games. The second player now starts with six cards instead of
  five, which brings it to 50.6%.
- **Speed.** The agent now evaluates every game in a batch at once, five times faster in the deck search. A
  12-hour run became about three.

## One search, not two

Part 2's search ran twice: first against random decks, then against the metagame, each on the **ring**. The ring
is a good picture: six style measures summed as arrows 60 degrees apart, so a deck's angle is its style and its
length how strongly it leans. But a picture is all it is. When I made the switch, the six measures spanned almost five
independent dimensions, and the ring kept only 30–46% of what they say. The measures have been refined since and
agree with each other more, but even in a search against the metagame no flat view keeps more than about two
thirds. Two decks at the same point on the ring can play very differently, and a map on the ring keeps only one of
them.

So the search now works on the six measures themselves. The map is a **centroidal Voronoi tessellation**
(CVT; [Vassiliades, Chatzilygeroudis and Mouret, 2017](https://arxiv.org/abs/1610.05729)): 200 points spread
through the six-dimensional style space by k-means over the decks seen so far, each owning the region of decks
nearest to it. The classes share the regions, and MAP-Elites keeps each class's best deck in each one, exactly as
before. Like part 2's sliding bands, the
points move as the search learns where decks actually land, so the map doesn't waste cells on styles nobody plays.

The two stages also became one loop. Round 0 is the search against random decks, since random decks are the
metagame before there is one. Every round after that searches against the current mix, with the measures centred
on how the metagame's own decks play against it, and each class adds its best deck plus up to two from other
regions within 2 points of its best: the strongest deck of a different kind, not just a copy of the best one.

{{< demo src="/demos/tcg/cvt_map_elites.html" title="MAP-Elites on six measures: a map that follows the decks" >}}

On part 2's set, with part 2's agent, the single loop reached part 2's final balance (a best deck of 63.9% against
62.1%, four classes in the mix either way) and got there sooner: by round 2 the best deck was at 66.3%, where part
2's run was still at 77.7%.

## Prices from the set's own games

Part 2 ended with a **cost model**, a network that reads one card and learns its value from matchups, and promised
it would give a new set its starting prices. That came true, with one condition.

On the 2,000-card set, a cost model trained on the set's own games (and on copies of the set with stats and costs
nudged at random) moved 1,779 of the 2,000 prices. Before a single round of the loop, the difference was large:

| Round 0 | Effective decks | Effective classes | Top class | Best deck vs the field |
|---|---|---|---|---|
| Hand-written prices | 3.6 | 1.9 | 69% | 81.1% |
| The set's own cost model | **13.0** | **5.0** | **22%** | **61.1%** |

*Effective decks* is how many decks the equilibrium mix really plays (the exponent of its entropy); *effective
classes* the same for classes.

The condition: the model has to have seen the set. A model trained on one 1,000-card set and used on another,
generated from a new seed, made things far worse: one deck took 90% of the mix. So every set now gets a model trained
on its own games.

### Small steps

A cost model is only right near the prices it was trained on. *Murk Whim* ("Deal 2 damage to a chosen enemy unit.
If it's defeated, draw 2 cards") was hand-priced at 1, read as 7 by the first model and pushed to 8 by the loop.
Retrained on games where it cost 8, the model said 3: just as far off, in the other direction. Every reading
changes the games the next reading depends on.

So pricing now moves in small steps, like the clipped updates of PPO in reinforcement learning:

1. Four cost models, each trained on a different resample of the games, value every card.
2. A card moves by what they agree on (their average, less their disagreement), and by at most a mana or two stat
   points.
3. Fresh games at the new prices, and the models fine-tune on them.

*Murk Whim* went 8, 7, 6, 5 and stopped at 5. Across the actions, the average gap between price and value fell
from about a mana to under half of one in four steps.

<!-- Optional: a small chart of Murk Whim's price per step, or of the mean surplus per step. -->

## Abilities that add nothing

Playing the set, I noticed some cards were wordier than they were worth. An ability that starts "whenever another of your
units gets a lasting bonus" reads like a card, but how often does it actually do anything?

Two measures answer that. **Worth** is what the cost model says the card is worth, less what it says the same card
without its ability is worth. **Firing** is how often the ability does something once the card is played, over
6,000 of the agent's games. The two agree (a correlation of 0.51), and 97 cards were low on both: under half a
stat point of worth, and doing something less than a quarter of the times they were played. Most had long,
narrowed triggers: that one fires 12% of the time.

Two plain units with the same stats are better design than one with those stats and an ability that never matters,
so the 97 lost their abilities and were priced as plain units. That set, p3t, gave the best final table so far.

Stripping abilities exposed a gap at the cheap end: with almost no vanilla 1-drops in the set, the cost model had
nothing to compare cheap abilities with. A floor now puts every plain unit at or above the hand-written line for
its cost, shaped by its class (aggro classes get power, fortress and control classes health), so a 1-mana vanilla
is a 2/1 or a 1/2 rather than a 1/1, and each mana buys more stats. The loop's own nerfs are left alone.

## The loop

Each set below is one change to the one before, then rounds of the price loop played by v11. The numbers are the
final table, after the last round's prices:

| Set | What changed | Rounds | Effective decks | Effective classes | Top class | Best deck vs the field |
|---|---|---|---|---|---|---|
| p3m | priced by its own cost model | 10 | 14.8 | 5.1 | 28% | 57.5% |
| p3h | units retagged to their class's home jobs | 4 | 17.0 | 3.5 | 41% | 58.3% |
| p3c | the cheap end of the curve filled | 4 | 17.4 | 5.5 | 26% | 59.4% |
| p3s | priced in small steps | 4 | 8.9 | 5.6 | 28% | 63.2% |
| p3t | 97 abilities stripped | 4 | 20.8 | 5.3 | 32% | 56.7% |
| p3v | 25 more stripped, a floor for cheap vanillas | 6 | 14.8 | 5.3 | 26% | 60.4% |
| p3w | the floor at every cost | 6 | 18.6 | 4.1 | 50% | 59.7% |
| **p3w, damped** | **six more rounds with damped steps** | 6 | **22.2** | 4.2 | 49% | **55.6%** |

For comparison, part 2 ended at about 12 effective decks, four classes and a best deck of 62%. Meadow, the class
part 2 left out because "prices alone can't give a class better cards", is in every part-3 mix and sometimes
leads it. Learned prices, it turns out, could do what hand-written ones couldn't.

**Does the table hide a better deck?** The loop's best responses are short searches, so after two of the runs a
much longer search started from scratch against the final mix: 10,000 decks, 320,000 games. After p3h, it found a
Bog deck winning 62.9% against the table, about ten points better than anything the loop had found, so that run's
numbers flattered the set. After p3c, with those decks added, the best of 60 fresh decks reached 59.0% against the
table's own 59.4%. The loop held.

**Does it settle?** At first, no. After p3w's second, fourth and sixth rounds the final tables stayed in a band
(16 to 19 effective decks, a best deck of 58 to 60%), but the leading class rotated: Frost, then Ember, then
Meadow. Each round repriced over 200 cards, and the prices chased whichever class had led the round before.

Two things caused it. With 36 decks, a group's correlation with winning is noisy: about ±0.16 by chance alone,
and the threshold meant to filter noise out was 0.15, so noise went through as signal. And the step never
shrank, so the prices never stopped moving. The fix is three small dampers, the kind any iterative method with
a noisy gradient uses:

- **A noise threshold that scales with the table.** A group's price moves only if its correlation clears two
  standard errors for the number of decks in that round's table (about 0.31 for 44 decks).
- **Shrinking steps.** Each round's step and cap are three quarters of the last round's.
- **Averaged prices.** The final prices are the average of the last three rounds'. When iterates circle a fixed
  point, their average is nearer to it than any one of them.

Six damped rounds from p3w's prices did settle. The cards repriced each round went 200, then 3, 36, 0, 42 and 5,
and after the third round no group's price changed direction. The final table is the best of the part:

| | Effective decks | Effective classes | Top class | Best deck vs the field | Class win rates |
|---|---|---|---|---|---|
| p3w, before | 18.6 | 4.1 | 50% | 59.7% | 45 to 55% |
| **p3w, damped** | **22.2** | 4.2 | 49% | **55.6%** | **48 to 53%** |

The classes' win rates against the metagame now sit within five points of each other, half the spread of any
earlier set. One number still looks off: Moss is half the mix. That share doesn't mean much on its own. The
mix leans hard on the few best decks, and Moss's best is only slightly ahead. Moss wins 53% against the
metagame, three points above the average. Which class tops the mix still changes from round to round, even when
a round reprices no cards at all, because each round adds the new counters the search happened to find. The
prices have settled; the measurement of them still wobbles a little.

<!-- TODO once the set is chosen: "How the metagame plays" (metagame_styles on the final table) and the card
     explorer for this set. -->
{{< demo src="/demos/tcg/card_explorer_p3.html" title="Card explorer: the 2,000 cards, by class, with the metagame's decks" height="85vh" >}}

## How close is this to balanced?

Every number above is measured against the decks the search found: 1,500 decks a round for all six classes,
about 250 each, in a space of 30-card decks from 2,000 cards. The search is good at finding the best deck of every *kind*. It's not built
to find a narrow combo of three cards that only work together, because a half-built combo scores badly and the
search drops it before it's finished. Each round's decks play only about a tenth of the set (9 to 13%). Some
synergies in the other nine tenths have probably never been tried.

That's exactly what a human deckbuilder looks for first. So the real test of this set isn't another round of the
loop: it's a person building a deck around a few cards that work together and playing it against the metagame's
decks. If a hand-built deck wins 60% or more, that's a finding in itself: self-play balanced what self-play could
find.

<!-- Optional: if I try this before publishing, the hand-built deck and its result go here. -->

There's also a question of what balance should mean. This loop pushes every card towards a fair price, so the best
decks end up as good selections from the whole pool. Real card games don't aim for that. They price a few cards,
legendaries and chase rares, a little above the curve on purpose, so decks form around them and the metagame
narrows to a handful of distinct archetypes. That's a design choice, not a balance failure, and it's a different
target for the loop: balance the decks built around chosen cards, rather than flattening every card.

## What's next

Parts 1 to 3 have been the proof of concept: a generator, an agent that plays cards it has never seen, and a
loop that prices a set against the decks a good player would bring. Part 4 uses these tools to make a game of its
own, keeping the usual card game DNA but adding a twist, and deliberate build-arounds are a strong candidate for it.

The [repository](https://github.com/mattdown/TCG-Project) has the rest: every measurement, the design, and how to
run the demos and the game yourself.

*AI was used to help build this project, write this post and generate the game's assets.*

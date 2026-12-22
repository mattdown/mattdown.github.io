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

<!-- DRAFT. Part 3's set is set_2000_p3wd. Still to do: the thumbnail. -->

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

Part 2 ran its deck search twice, against random decks and then against the metagame, and mapped the decks on the
**ring** of play styles. The two searches are now one loop: round 0 plays random decks, and every round after that
plays the current mix. On part 2's set it reached about the same balance, and was well ahead by the second round.

The map changed too. The ring squeezes six style measures into two numbers, so decks that play differently can land
on the same spot. The six measures overlap, but they still carry about 3.4 independent dimensions, and the ring
keeps only 64% of their variation. The search now uses all six, split into 200 regions that follow where decks
actually land ([CVT-MAP-Elites](https://arxiv.org/abs/1610.05729)), and still keeps each class's best deck in each
region.

Six measures also tell a designer more than a point on a ring. Here is how each class's decks play in the final
metagame:

{{< lightbox src="/images/tcg/class_styles.png" alt="Six radar charts, one per class, showing how its decks in the final metagame score on aggro, swarm, growth, fortress, control and spells, against the metagame's average" >}}

Bog and Glow play the way they were built to. Ember doesn't: it was built for aggro and spells, but its best decks
are control decks with spells. Frost leans on growth, which was never one of its styles, more than on control.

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
so the 97 lost their abilities and were priced as plain units.

Stripping abilities exposed a gap at the cheap end: with almost no vanilla 1-drops in the set, the cost model had
nothing to compare cheap abilities with. A floor now puts every plain unit at or above the hand-written line for
its cost, shaped by its class (aggro classes get power, fortress and control classes health), so a 1-mana vanilla
is a 2/1 or a 1/2 rather than a 1/1, and each mana buys more stats. The loop's own nerfs are left alone.

## The loop

Getting to a balanced set took several passes. Each one changed something about the cards, then ran the price loop
again:

- **Prices:** first from the set's own cost model, then in small steps.
- **Jobs:** each class's units moved to its two home jobs, so its synergies have more to work with.
- **Curve:** rarely used expensive cards redrawn as 1- and 2-mana cards.
- **Abilities:** the ones that add nothing removed, and plain units given better stats.
- **The loop itself:** smaller price changes each round, a stricter test for what counts as signal, and final prices
  averaged over the last three rounds.

With those in place the prices settled, and the final metagame is the most balanced so far:

| | Part 2 | Part 3 |
|---|---|---|
| Effective decks | 12.4 | **22.2** |
| Effective classes | 4.0 | 4.2 |
| Best deck against the metagame | 62.1% | **55.6%** |

Every class now wins between 48% and 53% against the metagame, including Meadow, which part 2 left out. Moss is the
most played, at about half the mix, but that comes from a small edge: it wins 53%. You can browse the full set and
the metagame's decks here:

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

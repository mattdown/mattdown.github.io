---
title: "Using AI Playtesting to Design an Original Trading Card Game, Part 2: Balancing Against the Best Decks"
description: "Pricing a generated card set against the decks players would actually build: MAP-Elites deck search with a deck surrogate, the metagame's equilibrium, double oracle, and price changes by card group and card by card."
date: 2026-11-26
mathjax: false
tags: ["TCG", "Machine Learning", "ML", "AI", "Graph Neural Networks", "GNNs", "Game Theory", "Quality-Diversity", "MAP-Elites"]
draft: true
series: "Using AI Playtesting to Design an Original Trading Card Game"
repository: "https://github.com/mattdown/TCG-Project"
---

<!-- TODO before publishing: thumbnail and images (front matter), the llms.txt entry. -->

[Part 1](/posts/tcg-part-1/) ended on a problem. Most generated cards were ones a designer might write, but a few
were much too cheap: *Mire Gossip* drew 4 cards for 1 mana. Each effect was priced by what it's worth in an
average deck, and nobody plays an average deck. Players find the strongest decks, and a set is only as balanced
as the strongest decks allow.

This post is about the method for fixing that: find the best decks, work out which ones a good player would
actually bring, and price the cards against those. It runs on a set of 1,000 cards. The series now has four
parts:

- **Part 1:** a card generator, and an agent that can play cards it has never seen.
- **Part 2** (this post): balancing against the best decks, as a method.
- **Part 3:** the method on the full set of about 3,000 cards, with the genre's usual mechanics.
- **Part 4:** using the tools to make an original game that stands on its own.

As before, the post is mostly interactive demos, and each one stands alone. The details are in the
[GitHub repository](https://github.com/mattdown/TCG-Project).

## A stronger player

Balancing against the best decks only works if the agent plays them well. A weak player makes strong cards look
weak. Three changes since part 1:

- **A longer run.** Part 1's agent was fine-tuned in short steps. Trained from scratch for 3,000 iterations
  (about a day on a laptop CPU), the new one wins 79% against the scripted player on cards it has never seen,
  up from 62%.
- **Searching its turn.** Before it commits, the agent tries a few lines of play for the rest of its turn and
  keeps the one its value head likes best. That adds 6 to 9 points, for about 90 ms a decision. It never sees
  the opponent's hand: it guesses the hidden cards from the set. The game client uses it; the experiments below
  use the raw policy, which is a hundred times cheaper.
- **Fine-tuned on classes.** The current agent, v8, was fine-tuned on a set with classes (below). On 200
  held-out cards it wins 78.5%. All these cards come from the same generator, so this is generalisation to new
  cards from the same grammar, not to new kinds of effect.

<!-- TODO: a figure? the agent-over-time table from results.md, or leave it to the repo. -->

## Classes and play styles

Part 1's decks drew from the whole set. Now the set has six classes, as in Hearthstone, and a deck is one class
plus neutral cards. Each class takes two neighbouring play styles from a ring of six (aggro, swarm, growth,
fortress, control and spells), so classes next to each other overlap and classes across the ring want opposite
things.

The classes are built from the bottom up. A designer would usually write a class's cards to fit its style. Here
nobody writes them: a class is a set of weights on the card generator, saying what to make more of and what never
to make. Its cards come out of those weights and the prices, the decks come out of its cards, and only then does
play show what the class is really like. There are five spaces:

- **Generation space:** the generator's weights, one for each option it can choose: 101 of them. A class is a
  point in this space, and this is where a designer's idea of the class goes in.
- **Pricing space:** what each ability costs: a hand-written value for each effect, times its group's scale (23
  groups). The generator turns a price into a card's mana cost, or into fewer stats on a unit.
- **Card space:** the cards the generator makes from the weights and the prices.
- **Deck space:** every 30-card deck that can be built from a class's cards and the neutrals. Almost all of them
  are decks nobody would play.
- **Play-style space:** where a deck lands on the ring once it has been played. Six measures from its games
  (how much of its damage hits the enemy hero, how wide its board is, and so on) add up to one point. The angle
  is its style, and the length is how strongly it leans that way.

{{< demo src="/demos/tcg/spaces_diagram.html" title="Five spaces: from generator weights and prices to how a class plays" bar="0px" >}}

The step from deck space to play-style space is where it matters which decks we measure. A class plays the way its
good decks play, so play-style space only means something for the decks a good player would actually bring: the
**Nash equilibrium** of the metagame, which the rest of this post builds up to. A deck search finds the best decks
of every style, a matchup table plays them against each other, and the equilibrium says how often each is brought.

What the metagame shows feeds back three ways. Group prices move (pricing space), and the cards that carry a
dominant deck get dearer one at a time (card space, directly). In time the generator's weights can move too, so a
class that plays against its design is pulled back. That last one isn't done yet. The same ring is used at both
ends: it sets the generator's weights, and it measures the decks that result. Even
measured against random opponents, before any equilibrium, the styles already separate: five of the six classes'
strongest decks lean their own way, and only Moss's lean elsewhere, to swarm. It's a proof of concept, and both
the generator's weights and the prices can still move these. Prices are the same for every class: a style
changes what gets made, never what it costs.

{{< demo src="/demos/tcg/playstyles_explainer.html" title="Play styles: the ring, what each style makes, and how it's measured" >}}

## Finding the best decks

A deck is 30 cards from a few hundred, so there are far too many to try. The search for the best decks happens in
two stages, and both look for the best deck. What changes is the opponent: first random decks, then the decks a
good player would actually bring. Between the rounds of the second stage the cards are repriced, so the search,
the metagame and the prices form one loop.

The deck search and the pricing build on five papers:

- Mouret and Clune, [*Illuminating search spaces by mapping elites*](https://arxiv.org/abs/1504.04909)
  (2015): MAP-Elites, the best solution of each kind rather than the single best.
- Fontaine et al., [*Mapping Hearthstone Deck Spaces through MAP-Elites with Sliding
  Boundaries*](https://arxiv.org/abs/1904.10656) (GECCO 2019): MAP-Elites over Hearthstone decks, played by a
  scripted agent, with a map whose boundaries follow the decks it finds.
- Zhang, Fontaine, Hoover and Nikolaidis, [*Deep Surrogate Assisted MAP-Elites for Automated Hearthstone
  Deckbuilding*](https://arxiv.org/abs/2112.03534) (GECCO 2022): a network that predicts how a deck will do
  steers the search, so fewer decks need playing.
- de Mesentier Silva et al., [*Evolving the Hearthstone Meta*](https://arxiv.org/abs/1907.01623) (IEEE CoG
  2019): changes to real Hearthstone cards, evolved so that a simulated metagame's decks are evenly matched.
- Hernandez et al., [*Metagame Autobalancing for Competitive Multiplayer Games*](https://arxiv.org/abs/2006.04419)
  (IEEE CoG 2020): a game's parameters tuned until a target metagame emerges.

The difference here is that the cards are generated rather than taken from an existing game, and the deck search,
the metagame and the prices run as one loop.

### Against random decks: MAP-Elites

The first stage plays every candidate against a fixed field of random decks. That finds the decks that beat
almost anything. So far that mostly means the most efficient cards rather than synergies, which this set doesn't
have many of yet.

A search for the single best deck would miss most of the game. Ember's 20 fittest decks all sit in four
neighbouring style sectors around spells, yet the metagame needs Ember's best aggro deck too, to know whether
it's too strong. MAP-Elites, a Quality-Diversity algorithm, searches for the
best deck of each *kind*. It uses the ring as its map: each class gets 12 style sectors by 8 bands of length, and
keeps the best deck found in each cell. The loop is short: pick an elite, swap a few cards, play the new deck, and
keep it if its cell is empty or it beats the elite there. Weak decks are often the parents of strong ones in
another cell.

{{< demo src="/demos/tcg/map_elites_visualiser.html" title="MAP-Elites: the real search, one map per class on the ring of play styles" >}}

Scoring a deck takes 32 games, two against each of its 16 opponents. So the search uses a second graph neural
network, the **deck surrogate**, to predict each matchup before it's played. It reads both decks as one graph
(cards, their abilities, and which cards each ability can affect) and predicts how often the first one wins. Before
each batch it breeds candidate decks on its own predictions, and only the most promising are played. It keeps
learning from the real games. With a third of the games, the surrogate-assisted search found decks that beat a
plain search with the full budget about two games in three, after pretraining on that search's games. A deck only
becomes an elite on real games, so the surrogate's mistakes cost time, not correctness.

### Against the metagame: Nash equilibrium and double oracle

Beating random decks isn't the real test. The second stage takes each class's strongest decks and plays them
against each other, which makes a matchup table. A table needs more than an average: a deck that beats
everything except the deck everyone plays isn't the best deck. The answer is game theory. The **Nash
equilibrium** is how often to play each deck so that nobody can do better by switching: the mix a good player
would bring. Win rates from 20 games a pair are noisy (about ±11 points a pair), and on a replay of every pair the
exact Nash mix moves half its weight. So the loop uses a smoothed version, a logit quantal response equilibrium
(McKelvey and Palfrey, 1995): each deck is played more the better it does
against the mix, never all or nothing. Its temperature (0.02) was set by hand, low enough to follow real edges.
Class shares are steadier than single decks' shares.

The table only holds decks we've found, and a deck nobody has tried could beat the whole mix. A loop in the style
of **double oracle** (McMahan, Gordon and Blum, 2003) and PSRO
([Lanctot et al., 2017](https://arxiv.org/abs/1711.00832)) grows it, round by round:

1. Solve the table for the mix.
2. Search each class for its best response to the mix: the same deck search, now playing against the mix
   instead of random decks.
3. Add those decks to the table.
4. Reprice the cards against the mix (next section), and replay the table on the new prices.

Unlike the textbook version it comes with no guarantee of converging: the best response is a search with a fixed
budget, and the game itself changes every round as prices move. Each round's best new deck beat the mix it
answered by between 51% and 75%, and that gap didn't close steadily.

{{< demo src="/demos/tcg/nash_explainer.html" title="The metagame: the matchup table, Nash equilibrium and double oracle" >}}

## Pricing against the mix

This is step 4 of each round above. Each card starts with a hand-written price, and after every round of double
oracle two things change it:

- **By group.** Cards are grouped by type and main effect (damage actions, draw units, and so on). A group whose
  cards go with winning against the mix gets dearer; one that goes with losing gets cheaper. That tunes 23
  numbers rather than 1,000 prices, so it needs few games. It's only a correlation over a few dozen decks, and
  groups overlap with classes, so it partly rebalances classes by proxy.
- **Card by card.** If one deck still wins more than 60% against the rest (a target set by hand), each of its
  cards is made a mana dearer in turn and the deck replayed on the same deals. This is the causal step: the cards
  whose nerf costs the deck most get dearer.

The next round then plays on the new prices: a deck that dominated may fall back, and new best responses appear.

{{< demo src="/demos/tcg/pricing_explainer.html" title="How cards get their prices: the first guess, group tuning and per-card fixes" >}}

The hand-written values are only a first guess. A **cost model** learns a value for every card from the loop's
matchups: a network reads the card alone and is trained so that the deck with more total value tends to win.
Trained on copies of the set with stats and costs nudged at random, it values a plain unit at about 2.09 stat
points a mana plus 1.5, close to the hand-written 2 a mana plus 1: a check that the rule is fair for this
agent's play. In part 3 it gives a new set its starting prices, and the loop corrects what one card alone can't
show: combos and build-around payoffs.

## The result

Five rounds took the strongest deck's average against the table from 77% to 62% (77.0, 77.7, 71.7, 74.9 and
63.6% in the rounds, 62.1% in the final table). That's the number the per-card fixes aim at, and the table
changes every round, so it's a measure of progress rather than proof of balance. At the start one class, Ember,
had the whole mix; at the end four classes share it, with about 12 decks in regular play. Nine cards were fixed
one at a time and 165 changed price in all. The prices are tuned to this agent's play: a stronger player could
find more.

<!-- TODO: a chart of the five rounds (best deck vs field, effective classes), from results.md, 2026-11-26. -->

### How the metagame plays

Back to the five spaces: play styles matter for the decks a good player brings. So each of the final table's 36
decks played 32 games against decks drawn from the equilibrium mix, and its play style was measured in those
games. Against strong decks every deck heals, absorbs and removes more, so the whole metagame shifts towards
fortress and control. The ring below is centred on the metagame's average deck instead, so it shows how the decks
people bring differ from each other.

{{< demo src="/demos/tcg/metagame_styles.html" title="How the metagame plays: the final table's decks, measured against the equilibrium" bar="0px" >}}

Of the four classes the mix really plays, two lean their own way: Bog and Glow. Moss's decks lean to control, and
Frost's between control and spells, both away from fortress. Against random decks
Moss leaned to swarm; against the metagame it plays control. That's the kind of thing this loop is for: the
metagame pulls these classes away from their design, and part 3 can push back through the generator's weights.

It isn't finished:

- **One class is left out.** Meadow's best deck wins 45%. Its pool has the fewest strong cards, and lowering
  prices across the board doesn't give a class better cards. The full set needs more for it.
- **The target isn't reached yet.** The best deck is still just over 60%, and each round the game changes
  under the search, because prices move.
- **Not every class plays as designed.** In the metagame, Moss and Frost lean away from fortress, one of their
  own styles. Their weights or their cards need another look in the full set.

Browse every card of the final set, filtered by class, with what repricing changed and the decks of the final
mix:

{{< demo src="/demos/tcg/card_explorer.html" title="Card explorer: the 1,000 cards, by class, with the metagame's decks" height="85vh" >}}

## What's next

Part 3 runs the method on the full set:

- **A bigger grammar.** The genre's usual mechanics: more triggers, more things to count, and effects that
  reach the discard pile and the deck.
- **About 3,000 cards,** priced by the learned cost model and balanced by the loop.
- **Decks that hold together.** Each class leans to two jobs (tribes), but the search's best decks drift away
  from them: building around a job doesn't pay yet.
- **The final balance,** once, on the full set, with the agent fine-tuned on it.

These first two parts have been about getting the tools together to build the game. The focus has been on
proving the approach works, not on fine-tuning the design. Looking at the generated cards, the decks are missing
the standout build-around cards that really tie a deck together. Right now the set is a simple mix of vanilla and
ability cards. With the extended grammar, I think it will need a deeper hierarchy of complexity, with cards that
drive synergy, to give the decks that extra depth and richness. We already have a strong backbone of cards and
solid tools; now it's time to pull everything together.

<!-- TODO: link to the game, if the client is playable by then. -->

The [repository](https://github.com/mattdown/TCG-Project) has the rest: every measurement, the design, and how to
run the demos and the game yourself.

*AI was used to help build this project, write this post and generate the game's assets.*

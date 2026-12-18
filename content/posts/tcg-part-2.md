---
title: "Using AI Playtesting to Design an Original Trading Card Game, Part 2: Balancing Against the Best Decks"
images: ["/images/tcg/tcg_part2_thumbnail.jpg"]
description: "Pricing a generated card set against the decks players would actually build: MAP-Elites deck search with a deck surrogate, the metagame's equilibrium, double oracle, and price changes by card group and card by card."
date: 2026-12-01
mathjax: false
tags: ["TCG", "Machine Learning", "ML", "AI", "Graph Neural Networks", "GNNs", "Game Theory", "Quality-Diversity", "MAP-Elites"]
draft: false
thumbnail: "/images/tcg/tcg_part2_thumbnail.jpg"
series: "Using AI Playtesting to Design an Original Trading Card Game"
repository: "https://github.com/mattdown/TCG-Project"
---

[Part 1](/posts/tcg-part-1/) ended on a problem. Most generated cards were ones a designer might write, but a few
were much too cheap: *Mire Gossip* drew 4 cards for 1 mana. Each effect was priced by what it's worth in an
average deck, and nobody plays an average deck. Players find the strongest decks, and a set is only as balanced
as the strongest decks allow.

This post is the method for fixing that, on a set of 1,000 cards: find the best decks, work out which ones a good
player would actually bring, and price the cards against those. Part 3 runs it on a bigger set of 2,000 cards
(200 for each class and 800 neutrals), and part 4 uses the tools to make an original game. As before, the post is mostly interactive demos, and
the details are in the [GitHub repository](https://github.com/mattdown/TCG-Project).

## A stronger player

Balancing against the best decks only works if the agent plays them well. A weak player makes strong cards look
weak. Three changes since part 1:

- **A longer run.** Trained from scratch for 3,000 iterations (about a day on a laptop CPU), the agent wins 79%
  against the scripted player on held-out cards, up from 62%.
- **Searching its turn.** It tries a few lines of play before committing, guessing the opponent's hidden cards
  from the set. That adds 6 to 9 points. The game client uses it; the experiments below use the raw policy,
  which is a hundred times cheaper.
- **Fine-tuned on classes.** The current agent, v8, wins 78.5% on held-out cards of the class set. Held-out
  cards still come from the same grammar, so this is generalisation to new cards, not new kinds of effect.

## Classes and play styles

Part 1's decks drew from the whole set. Now the set has six classes, as in Hearthstone, and a deck is one class
plus neutral cards. Each class takes two neighbouring play styles from a ring of six (aggro, swarm, growth,
fortress, control and spells), so classes next to each other overlap and classes across the ring want opposite
things.

The classes are built from the bottom up. Nobody writes a class's cards: a class is a set of weights on the card
generator, saying what to make more of and what never to make. Five spaces lead from there to how it plays:

- **Generation space:** the generator's weights, 101 of them. A class is a point here.
- **Pricing space:** what each ability costs: a hand-written value for each effect, times its group's scale.
- **Card space:** the cards the generator makes from the weights and the prices.
- **Deck space:** every 30-card deck of a class's cards and neutrals, almost all of them decks nobody would play.
- **Play-style space:** where a deck lands on the ring once played. Six measures from its games add up to one
  point: the angle is its style, the length how strongly it leans that way. The ring is a picture: a point on it
  keeps less than half of what the six measures say.

{{< demo src="/demos/tcg/spaces_diagram.html" title="Five spaces: from generator weights and prices to how a class plays" bar="0px" >}}

A class plays the way its good decks play, so play-style space only means something for the decks a good player
would actually bring: the **Nash equilibrium** of the metagame, which the rest of this post builds up to. What the
metagame shows then feeds back into group prices, into single cards and, not yet, into the generator's weights.

Even against random opponents, before any equilibrium, the styles already separate: five of the six classes'
strongest decks lean their own way, and only Moss's lean elsewhere, to swarm. Prices are the same for every class:
a style changes what gets made, never what it costs.

{{< demo src="/demos/tcg/playstyles_explainer.html" title="Play styles: the ring, what each style makes, and how it's measured" >}}

## Finding the best decks

A deck is 30 cards from a few hundred, far too many to try. The search runs in two stages that differ only in the
opponent: first random decks, then the decks a good player would bring. The first is really the second's round
zero, since random decks are the metagame before there is one. The method builds on five papers:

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

Here the cards are generated rather than taken from an existing game, and the deck search, the metagame and the
prices run as one loop.

### Against random decks: MAP-Elites

The first stage plays every candidate against a fixed field of random decks, which finds the decks that beat
almost anything: so far mostly the most efficient cards, as this set has few synergies yet. A search for the single
best deck would miss most of the game: Ember's 20 fittest decks all play around spells, yet the metagame needs
Ember's best aggro deck too. MAP-Elites, a Quality-Diversity algorithm, searches for the best deck of each *kind*. It uses the ring as its map: each class gets 12 style sectors by 8 bands of length, and
keeps the best deck found in each cell. The loop is short: pick an elite, swap a few cards, play the new deck, and
keep it if its cell is empty or it beats the elite there. Weak decks are often the parents of strong ones in
another cell.

{{< demo src="/demos/tcg/map_elites_visualiser.html" title="MAP-Elites: the real search, one map per class on the ring of play styles" >}}

Scoring a deck takes 32 games, two against each of its 16 opponents. So the search uses a second graph neural
network, the **deck surrogate**, to predict each matchup before it's played. It reads both decks as one graph
(cards, their abilities, and which cards each ability can affect) and predicts how often the first one wins. Before
each batch it breeds candidate decks on its own predictions, and only the most promising are played. With a third
of the games, the surrogate-assisted search found decks that beat a
plain search with the full budget about two games in three, after pretraining on that search's games. A deck only
becomes an elite on real games, so the surrogate's mistakes cost time, not correctness.

### Against the metagame: Nash equilibrium and double oracle

The second stage plays each class's strongest decks against each other, which makes a matchup table. A deck that
beats everything except the deck everyone plays isn't the best deck, so the table needs game theory: the **Nash
equilibrium** is how often to play each deck so that nobody can do better by switching. Win rates from 20 games a
pair are noisy (about ±11 points), and replaying the pairs moves the exact Nash mix by half its weight. So the loop
uses a smoothed version, a logit quantal response equilibrium ([McKelvey and Palfrey, 1995](https://econweb.ucsd.edu/~jandreoni/Econ264/papers/McKelvey%20Palfrey%20GEB%201995.pdf)): each deck is played
more the better it does against the mix, at a temperature (0.02) set by hand.

The table only holds decks we've found, and a deck nobody has tried could beat the whole mix. A loop in the style
of **double oracle** (McMahan, Gordon and Blum, 2003) and PSRO
([Lanctot et al., 2017](https://arxiv.org/abs/1711.00832)) grows it, round by round:

1. Solve the table for the mix.
2. Search each class for its best response to the mix: the same deck search, now playing against the mix
   instead of random decks.
3. Add those decks to the table.
4. Reprice the cards against the mix (next section), and replay the table on the new prices.

Unlike the textbook version, the game isn't fixed: the prices change it every round, on purpose, and the best
response is a budgeted search rather than an exact one, so nothing guarantees it converges. Each round's best new
deck won 51–75% of its games against the mix it answered; after the repricing in round 1 the gap opened up, then
narrowed to 53% by round 5.

{{< demo src="/demos/tcg/nash_explainer.html" title="The metagame: the matchup table, Nash equilibrium and double oracle" >}}

## Pricing against the mix

This is step 4 of each round above. Each card starts with a hand-written price, and two things change it:

- **By group.** Cards are grouped by type and main effect (damage actions, draw units, and so on). A group whose
  cards go with winning against the mix gets dearer, one that goes with losing cheaper: 23 numbers rather than
  1,000 prices. It's only a correlation over a few dozen decks, and groups overlap with classes.
- **Card by card.** If one deck still wins more than 60% against the rest (a target set by hand), each of its
  cards is made a mana dearer in turn and the deck replayed on the same deals. This is the causal step: the cards
  whose nerf costs the deck most get dearer.

{{< demo src="/demos/tcg/pricing_explainer.html" title="How cards get their prices: the first guess, group tuning and per-card fixes" >}}

The hand-written values are only a first guess. A **cost model**, a network that reads one card, learns each
card's value from the loop's matchups. Trained on copies of the set with stats and costs nudged at random, it
values a plain unit at about 2.09 stat points a mana plus 1.5, close to the hand-written 2 a mana plus 1. In part
3 it gives a new set its starting prices, and the loop corrects what one card alone can't show: combos and
build-around payoffs.

## The result

Five rounds took the strongest deck's average against the table from 77% to 62% (77.0, 77.7, 71.7, 74.9 and
63.6% in the rounds, 62.1% in the final table). That's the number the per-card fixes aim at, and the table changes
every round, so it measures progress rather than proving balance. One class, Ember, had the whole mix at the start;
four share it at the end, with about 12 decks in regular play. Nine cards were fixed one at a time and 165 changed
price in all, tuned to this agent's play.

### How the metagame plays

Back to the five spaces: each of the final table's 36 decks played 32 games against decks drawn from the
equilibrium mix, and its play style was measured in those games. Against strong decks every deck heals, absorbs
and removes more, so the ring is centred on the metagame's average deck: it shows how the decks people bring
differ from each other.

{{< demo src="/demos/tcg/metagame_styles.html" title="How the metagame plays: the final table's decks, measured against the equilibrium" bar="0px" >}}

Of the four classes the mix really plays, two lean their own way: Bog and Glow. Moss's decks lean to control, and
Frost's between control and spells, both away from fortress. That's the kind of thing this loop is for: the
metagame pulls these classes away from their design, and part 3 can push back through the generator's weights.
Meadow is left out altogether (its best deck wins 45%): its pool has the fewest strong cards, and prices alone
can't give a class better cards.

Browse every card of the final set, filtered by class, with what repricing changed and the decks of the final
mix:

{{< demo src="/demos/tcg/card_explorer.html" title="Card explorer: the 1,000 cards, by class, with the metagame's decks" height="85vh" >}}

## What's next

Part 3 runs the method on the full set:

- **A bigger grammar.** The genre's usual mechanics: more triggers, more things to count, and effects that
  reach the discard pile and the deck.
- **2,000 cards,** 200 for each class and 800 neutrals, priced by the learned cost model and balanced by the loop.
- **Decks that hold together.** Each class leans to two jobs (tribes), but the search's best decks drift away
  from them: building around a job doesn't pay yet.
- **One search, not two.** The search against random decks becomes the loop's first round, and a deck's play
  style becomes the six measures themselves, taken against the metagame, with the ring as the picture.
- **The balance on the full set,** with the agent fine-tuned on it, and how close a loop like this can get.

These first two parts have been about getting the tools together to build the game. The focus has been on
proving the approach works, not on fine-tuning the design. Looking at the generated cards, the decks are missing
the standout build-around cards that really tie a deck together. Right now the set is a simple mix of vanilla and
ability cards. With the extended grammar, I think it will need a deeper hierarchy of complexity, with cards that
drive synergy, to give the decks that extra depth and richness. We already have a strong backbone of cards and
solid tools; now it's time to pull everything together.

The [repository](https://github.com/mattdown/TCG-Project) has the rest: every measurement, the design, and how to
run the demos and the game yourself.

*AI was used to help build this project, write this post and generate the game's assets.*

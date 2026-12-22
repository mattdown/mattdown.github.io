---
title: "Building AI Playtesting Tools for Trading Card Game Design, Part 2: Balancing Against the Best Decks"
images: ["/images/tcg/tcg_part2_thumbnail.jpg"]
description: "Pricing a generated card set against the decks players would actually build: MAP-Elites deck search with a deck surrogate, the metagame's equilibrium, double oracle, and price changes by card group and card by card."
date: 2026-12-01
mathjax: false
tags: ["TCG", "Machine Learning", "ML", "AI", "Graph Neural Networks", "GNNs", "Game Theory", "Quality-Diversity", "MAP-Elites"]
draft: false
thumbnail: "/images/tcg/tcg_part2_thumbnail.jpg"
series: "Building AI Playtesting Tools for Trading Card Game Design"
repository: "https://github.com/mattdown/TCG-Project"
---

[Part 1](/posts/tcg-part-1/) ended on a problem: a few cards were much too cheap, like *Mire Gossip*, which drew 4
cards for 1 mana. Each effect was priced by what it's worth in an average deck, but players don't bring average decks.
They find the strongest ones.

This post is the method for fixing that, on a set of 1,000 cards: find the best decks, work out which ones a good
player would bring, and price the cards against those. The demos carry most of it, and the details are in the
[GitHub repository](https://github.com/mattdown/TCG-Project).

## A stronger player

A weak player makes strong cards look weak, so the agent had to improve first. Longer training took it from 62% to
79% of games won against the scripted player, on cards it had never seen. The version used here, v8, was then
fine-tuned on decks built from classes.

## Classes and play styles

The set now has six classes, as in Hearthstone, and a deck is one class plus neutral cards. Each class takes two
neighbouring styles from a ring of six: aggro, swarm, growth, fortress, control and spells.

Nobody writes a class's cards. A class is a set of weights on the card generator, saying what to make more of and
what never to make. How it plays then emerges from the cards, their prices and the decks people build:

{{< demo src="/demos/tcg/spaces_diagram.html" title="Five spaces: from generator weights and prices to how a class plays" bar="0px" >}}

A deck's own style is measured from its games, and placed on the ring:

{{< demo src="/demos/tcg/playstyles_explainer.html" title="Play styles: the ring, what each style makes, and how it's measured" >}}

## Finding the best decks

A search for the single best deck would miss most of the game: Ember's strongest decks all play around spells, but
its best aggro deck matters too. **MAP-Elites** ([Mouret and Clune, 2015](https://arxiv.org/abs/1504.04909)) looks for
the best deck of each *kind* instead. It divides the ring into cells and keeps each class's best deck in each one. It
picks one of those decks, swaps a few cards, plays the result, and keeps it if it beats the deck in its cell.

{{< demo src="/demos/tcg/map_elites_visualiser.html" title="MAP-Elites: the real search, one map per class on the ring of play styles" >}}

Playing every deck is slow, so a second network, the **deck surrogate**, predicts how each one will do and only the
most promising are played. Both ideas have been used on Hearthstone decks before
([Fontaine et al., 2019](https://arxiv.org/abs/1904.10656);
[Zhang et al., 2022](https://arxiv.org/abs/2112.03534)). There, the surrogate saw a deck as a count of each card. Ours
is a graph neural network that reads what the cards do and which ones affect each other, so it isn't tied to a fixed
set of cards.

## What a good player would bring

The best deck depends on what everyone else is playing. So the strongest decks play each other, and the results
give the **Nash equilibrium**: how often to bring each deck so that nobody can do better by switching. The loop uses a
smoothed version, because win rates from a few games are noisy.

That only covers decks we've already found. So each round searches again for decks that beat the current mix, adds
them, and solves it again, an idea called **double oracle**
([Lanctot et al., 2017](https://arxiv.org/abs/1711.00832)).

{{< demo src="/demos/tcg/nash_explainer.html" title="The metagame: the matchup table, Nash equilibrium and double oracle" >}}

## Pricing the cards

At the end of each round, the cards are repriced against that mix in two ways:

- **By group.** Cards are grouped by what they do, such as damage actions or draw units. Groups that go with winning
  get dearer, and groups that go with losing get cheaper.
- **Card by card.** If one deck still wins more than 60% of its games, each of its cards is made dearer in turn to see
  which ones carry it. Those cards get the nerf.

{{< demo src="/demos/tcg/pricing_explainer.html" title="How cards get their prices: the first guess, group tuning and per-card fixes" >}}

The starting prices are still written by hand. A **cost model**, a network that reads one card and learns its value
from these games, can replace them, and part 3 puts it to work.

## The result

After five rounds, the strongest deck's win rate against the others fell from 77% to 62%. At the start one class,
Ember, made up the whole mix; at the end four classes share it, with about 12 decks in regular play.

{{< demo src="/demos/tcg/metagame_styles.html" title="How the metagame plays: the final table's decks, measured against the equilibrium" bar="0px" >}}

It also shows a designer where the classes drift from their design. Bog and Glow play the way they were built to, but
Moss and Frost lean towards control instead of fortress. Meadow is left out altogether, because its pool has the
fewest strong cards.

You can browse the final set here, with what repricing changed and the metagame's decks:

{{< demo src="/demos/tcg/card_explorer.html" title="Card explorer: the 1,000 cards, by class, with the metagame's decks" height="85vh" >}}

## What's next

Part 3 runs the method on a bigger set: 2,000 cards from a richer grammar, with starting prices from the cost
model instead of by hand. It also asks how close to balanced a loop like this can get.

The [repository](https://github.com/mattdown/TCG-Project) has the rest: every measurement, the design, more related
work, and how to run the demos and the game yourself.

*AI was used to help build this project, write this post and generate the game's assets.*

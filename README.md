# Safe planning

Planning and learning when mistakes are costly, in two small worlds I built with NumPy.

**1. Treasure ship.** A ship collects treasure and reaches a fort while two pirates move around and wind pushes it off course.
**2. Highway.** A car learns to drive fast in traffic without crashing.

## Results

**Setting a risk limit.** You choose the largest acceptable chance of being caught, and the ship plans within it. On this map, going from 4.4% risk to 0.5% costs about one of the two treasures.

![Two routes](results/routes.png)

**Fog.** If the ship sees only the cells next to it, keeping track of where the pirates *could* be beats ignoring unseen pirates. With no risk limit, the chance of being caught was:

| Map | Sees everything | Tracks chances | Best guess | Ignores unseen pirates |
|---|---|---|---|---|
| bay | 3.8% | 7.6% | 10.1% | 14.8% |
| strait | 4.4% | 8.7% | 5.3% | 22.3% |
| channel | 5.5% | 16.5% | 17.3% | 18.8% |

**Safety shield.** The car also learns how risky each action is, and the shield blocks the risky ones. This cut crashes while learning by 52-61%, and crashes after learning by 25-57%, across four learning methods (5 seeds each).

![Shield on and off](results/shield.png)

All numbers are in [results/results.md](results/results.md).

## Run it

```
pip install -r requirements.txt
python experiments.py                     # about 90 seconds on 8 cores
python -m unittest discover -s tests
```

## How it works

- **Ship:** value iteration works out the best move for every position of the ship, both pirates and the remaining treasure.
- **Risk limit:** being caught gets an extra price. A halving search finds the lowest price that keeps the risk under the limit.
- **Fog:** the ship stores a probability for every cell each pirate could be in, and updates it every turn.
- **Highway:** Q-learning, Double Q-learning, Expected SARSA and Dyna-Q share the same road, and each runs with and without the shield.

## What did not work

- A ship that hides forever is never caught, so an early version "solved" strict limits by hiding. Plans must now reach the fort at least 90% of the time.
- Tracking chances is not always best: on the strait map the simple best guess did better. The method assumes the fog will clear after the next move, so it never goes looking for information.
- On the channel map, combining the careful plan with fog fails: the ship waits and never reaches the fort.
- A very strict shield (0.02) makes the car slower and no safer after learning.
- The shield lowers the number of crashes but does not guarantee there are none, because it has to learn the risks by crashing.

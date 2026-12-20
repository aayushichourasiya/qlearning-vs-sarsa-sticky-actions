# Q-learning vs SARSA under Sticky Actuators

Tabular Q-learning and SARSA on Gymnasium's MountainCar-v0, compared on the original environment and on a version where the actuator sometimes ignores a new command.

## Problem

Real actuators don't always respond right away. A motor controller can keep applying the previous command because of latency, a stuck relay or a slow control loop. This project tests how Q-learning (off-policy) and SARSA (on-policy) cope when actions "stick".

MountainCar-v0 is wrapped with a `gym.Wrapper` that changes three things:

- **Sticky actuator:** when the agent tries to change its action, there is a 20% chance the previous action runs instead. The agent is never told.
- **Energy penalty:** every push (left or right) the agent selects costs 0.2, even if the actuator was stuck.
- **Gentle-arrival bonus:** +20 for reaching the flag at a velocity of 0.04 or less.

Everything else (observations, actions, physics, episode limits) is unchanged. The question is which method learns a more reliable, lower-energy policy under this noise.

## Approach

- 36 x 28 position-velocity grid, chosen so the flag (0.5) and the gentle speed (0.04) fall exactly on bin edges
- One shared agent and training loop. Q-learning and SARSA differ only in the bootstrap term
- α = 0.1, γ = 0.99, ε decaying linearly from 1.0 to 0.05 over 10,000 episodes, 15,000 episodes per agent
- Four agents: {Q-learning, SARSA} x {original, sticky}, all with the same seed
- The wrapper is checked before training: 100,000 random-policy steps confirm the 20% stick rate (observed 0.1992), no replacements on repeated actions, and the exact reward formula

## Results

Greedy policy (ε = 0) on 100 fixed test episodes:

| Agent | Mean reward | Success | Gentle arrivals | Pushes / episode |
|---|---|---|---|---|
| Q-learning, original | -161.76 | 0.96 | 0.96 | 135.0 |
| SARSA, original | -157.43 | 1.00 | 1.00 | 132.7 |
| Q-learning, sticky | -160.86 | 0.93 | 0.93 | 99.6 |
| SARSA, sticky | -148.31 | 0.99 | 0.99 | 102.5 |

![Reward curves](images/reward_curves.png)

![Greedy policy maps](images/policy_maps.png)

What came out of it:

- **Fewer pushes, slower arrivals.** Agents trained with the penalty and bonus select 13 to 25% fewer pushes, coast more (the policy maps show "None" in 32-33% of states against 20-22%), and learn to brake before the flag. None of their arrivals in the last 1,000 training episodes went over 0.04.
- **Bigger value gap under noise.** Q-learning's value estimates sit above SARSA's in both environments, and the gap grows with sticky actuators (final gap +2.10 vs +1.35). This held for all three seeds tested.
- **No clear winner.** SARSA wins the greedy test on seed 42, but Q-learning wins on seeds 1 and 7. Three seeds aren't enough to call it.
- **Hidden state.** Since the agent can't see the last executed action, the environment is no longer Markov from its point of view. Selecting Right executes Right 100% of the time after a Right, but only about 80% after Left or None.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook qlearning_vs_sarsa.ipynb
```

A full run trains 12 agents (4 main + 8 for the seed check) and takes roughly 15 to 70 minutes on a laptop CPU. Set `RUN_MULTI_SEED = False` in the config cell to skip the seed check.

## Credits

Built with Parekh Ketan Ashwinkumar, Dhamodarasamy M and Ashwin Gudepu.

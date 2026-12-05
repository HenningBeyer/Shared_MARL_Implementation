# Shared MARL Implementation

> **Status:** Work-in-progress research prototype shared with colleagues to document the design and early implementation of a JAX-based multi-agent reinforcement learning (MARL) swimmer environment and baseline algorithms.

This repository sketches a JAX-native MARL framework combining [JAXMARL](https://github.com/FLAIROx/JaxMARL)-style algorithm baselines with [Jumanji](https://github.com/instadeepai/jumanji)-style modular physics environments for microswimmer / active-particle control.

## Repository Structure

```text
Shared_MARL_Implementation/
├── baselines/
│   ├── PPO/
│   │   └── ippo_ff_mpe.py                  # Feed-forward IPPO baseline
│   └── TODO later/                         # Draft / planned MARL baselines
│       ├── Q-Learning/                     # CPQN / IPQN / PQN + VDN (FF & RNN variants)
│       ├── cppo_ff.py, cppo_rnn.py         # Centralized PPO drafts
│       ├── ippo_rnn.py                     # Recurrent IPPO draft
│       └── mappo_ff.py, mappo_rnn.py       # MAPPO drafts
├── physics_environments/
│   ├── development_notes.py                # JAX pytree / NamedTuple / chex design notes
│   └── envs/SwimmerEnvs/
│       ├── env_config.yaml                 # Physical & simulation episode parameters
│       ├── physics/                        # Modular swimmer physics (flow, laser, particle,
│       │   │                               # interactions, potential, target, thermostat)
│       │   └── types/                      # Typed JAX dataclasses for physical components
│       └── env_setups/
│           └── SphereSwimmerSimpleTargetNoFlow2D/  # 2D target-reaching swimmer env setup
└── requirements.txt                        # Core Python dependencies
```

## Dependencies

Install the core libraries listed in [`requirements.txt`](requirements.txt) (configure JAX for CPU/GPU according to your platform):

```bash
pip install -r requirements.txt
```

## Attribution & Related Frameworks

- Algorithm baseline structures are inspired by [JAXMARL](https://github.com/FLAIROx/JaxMARL).
- Environment modularity and typed state/observation structures follow [Jumanji](https://github.com/instadeepai/jumanji) conventions.

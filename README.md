# Shared MARL Implementation

[![Smoke Tests](https://github.com/HenningBeyer/Shared_MARL_Implementation/actions/workflows/smoke.yml/badge.svg)](https://github.com/HenningBeyer/Shared_MARL_Implementation/actions/workflows/smoke.yml)
![Status: WIP Prototype](https://img.shields.io/badge/status-WIP%20prototype-D97706?style=flat)
[![License: MIT](https://img.shields.io/github/license/HenningBeyer/Shared_MARL_Implementation?style=flat)](LICENSE)
![JAX / MARL](https://img.shields.io/badge/JAX-MARL-00A67E?style=flat)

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

## License & Third-Party Attribution

- Original environment code under `physics_environments/` is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- Files under `baselines/` are adapted from [JaxMARL](https://github.com/bold-lab-ai/JaxMARL) (formerly `FLAIROx/JaxMARL`) and [PureJaxRL](https://github.com/luchris429/purejaxrl), both licensed under the **Apache License 2.0**. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`THIRD_PARTY_LICENSES/Apache-2.0.txt`](THIRD_PARTY_LICENSES/Apache-2.0.txt) for full license terms and modification notices.
- Environment modularity and typed state/observation structures follow [Jumanji](https://github.com/instadeepai/jumanji) conventions (Apache-2.0).

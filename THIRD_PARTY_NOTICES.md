# Third-Party Notices

This repository includes code adapted from third-party open-source projects. In accordance with Section 4 of the Apache License, Version 2.0, upstream license texts and modification notices are recorded below.

## 1. JaxMARL

- **Upstream Repository:** [bold-lab-ai/JaxMARL](https://github.com/bold-lab-ai/JaxMARL) (formerly `FLAIROx/JaxMARL`)
- **Copyright:** Copyright 2023 FLAIR
- **License:** Apache License, Version 2.0 (see [`THIRD_PARTY_LICENSES/Apache-2.0.txt`](THIRD_PARTY_LICENSES/Apache-2.0.txt))
- **Affected / Modified Files:**
  - `baselines/PPO/ippo_ff_mpe.py`
  - `baselines/TODO later/cppo_ff.py`
  - `baselines/TODO later/cppo_rnn.py`
  - `baselines/TODO later/ippo_rnn.py`
  - `baselines/TODO later/mappo_ff.py`
  - `baselines/TODO later/mappo_rnn.py`
  - `baselines/TODO later/Q-Learning/cpqn_vdn_ff.py`
  - `baselines/TODO later/Q-Learning/cpqn_vdn_rnn.py`
  - `baselines/TODO later/Q-Learning/ipqn_vdn_ff.py`
  - `baselines/TODO later/Q-Learning/ipqn_vdn_rnn.py`
  - `baselines/TODO later/Q-Learning/pqn_vdn_ff.py`
  - `baselines/TODO later/Q-Learning/pqn_vdn_rnn.py`
- **Summary of Modifications:** Files under `baselines/` were copied and adapted for experimental prototyping with custom microswimmer physics environments.

## 2. PureJaxRL

- **Upstream Repository:** [luchris429/purejaxrl](https://github.com/luchris429/purejaxrl)
- **Copyright:** Copyright 2023 Chris Lu
- **License:** Apache License, Version 2.0 (see [`THIRD_PARTY_LICENSES/Apache-2.0.txt`](THIRD_PARTY_LICENSES/Apache-2.0.txt))
- **Affected / Modified Files:** The PPO/IPPO/CPPO/MAPPO baselines under `baselines/` build on the PureJaxRL PPO implementation (via JaxMARL).

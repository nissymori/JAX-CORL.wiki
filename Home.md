# Validity of the reported results and the details on hyperparameters.

As well known, deep offline RL algorithms are highly sensitive to hyperparameters and small details of implementations. You feel that by skimming through some papers and comparing results. Surprisingly it is known that even different DNN libraries produce different results with the code logics identical [1].

In such situation, it is difficult to ensure the same performance between different codebases. In other words, there is no such thing as the performance of CQL as a unified value. What exists is, or rather, the performance of CQL with xxx hyperparameters written in xxx. 
Considering this situation, **we did our best to choose single reliable existing codebase** for each algorithm and tried to transfer that codebase into single file with **the same hyperparameters**.

Here for each algorithm, we report
- **The codebase we referred to (Also in README)**
- **Published paper using the codebase for baseline experiment (If exists)**
- **The performance report by the paper**, (If there is not, accepted report with different codebase.)

We can run the codebase we refer by ourselves, but it takes time. Furthermore, for those who would like to use jax-corl as baselines in your own research, results from published papers would be more reliable certification to use.

### AWAC
- Codebase: [jaxrl](https://github.com/ikostrikov/jaxrl)
- Paper using the codebase: [Cal-QL](https://arxiv.org/abs/2303.05479) [2]
- Results

|ver|halfcheetah-m|halfcheetah-me|hopper-m|hopper-me|walker2d-med.|walker2d-me|
|---|---|---|---|---|---|---|
|-|-|-|-|-|-|-|
|-|-|-|-|-|-|-|

### CQL
- Codebase: [JaxCQL](https://github.com/young-geng/JaxCQL)
- Paper using the codebase: [Cal-QL](https://arxiv.org/abs/2303.05479) [2]
- Results

|ver|halfcheetah-m|halfcheetah-me|hopper-m|hopper-me|walker2d-med.|walker2d-me|
|---|---|---|---|---|---|---|
|-|-|-|-|-|-|-|
|-|-|-|-|-|-|-|


### IQL
- Codebase: [Original](https://github.com/ikostrikov/implicit_q_learning)
- Paper using the codebase: [TD7](https://arxiv.org/abs/2306.02451) [3]
- Results

|ver|halfcheetah-m|halfcheetah-me|hopper-m|hopper-me|walker2d-med.|walker2d-me|
|---|---|---|---|---|---|---|
|-|-|-|-|-|-|-|
|-|-|-|-|-|-|-|

### TD3+BC
- Codebase: [Original](https://github.com/sfujim/TD3_BC)
- Paper using the codebase: [TD7](https://arxiv.org/abs/2306.02451) [3]
- Results

|ver|halfcheetah-m|halfcheetah-me|hopper-m|hopper-me|walker2d-med.|walker2d-me|
|---|---|---|---|---|---|---|
|-|-|-|-|-|-|-|
|-|-|-|-|-|-|-|

### DT
- Codebase: [min-decision-trainsformer](https://github.com/nikhilbarhate99/min-decision-transformer/blob/master/scripts/test.py)
- Paper using the codebase: None
- Results

|ver|halfcheetah-m|halfcheetah-me|hopper-m|hopper-me|walker2d-med.|walker2d-me|
|---|---|---|---|---|---|---|
|-|-|-|-|-|-|-|
|-|-|-|-|-|-|-|
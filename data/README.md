# Numerical data underlying Figure 1

Jun Kobayashi, “The State Dimension Required to Approximate Selective Forgetting with Fixed Recurrent Dynamics.”

Each CSV row gives one plotted point. The data were extracted from the plotting calls in the public [Figure 1 code, commit dd404c0](https://github.com/jkoba0512/selective-forgetting-figure1/tree/dd404c03cf7c1b1b28e6aec1787dfcc7273f3ff7). The inputs are synthetic. The repository includes the environment lockfile and reproduction instructions.

- Panel (a) plots worst_tested_readout_error against normalized_rate_budget (rate_budget / kappa), separately for each time constant ratio kappa. The error is the maximum over the tested selector sequences for the specified eight-state model, with payload magnitude bound one. The horizon is measured in steps.
- Panel (b) plots maximum_tested_effective_rank against kappa. For each selector sequence the code counts singular values of the target Hankel matrix above the indicated threshold after normalization by the square root of its smaller dimension. The reported rank is the maximum over the tested sequences at a fixed horizon of 128 steps.

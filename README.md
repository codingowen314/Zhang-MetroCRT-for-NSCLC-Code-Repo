# NSCLC-MetroCRT-Model-Code-Repo-
Code repository for the scripts used in the paper "DEVELOPMENT OF A TWO-DRUG PHARMACOKINETIC-PHARMACODYNAMIC AND RADIOTHERAPY MODEL FOR METRONOMIC CHEMORADIOTHERAPY IN NSCLC" by Owen Zhang.

note that 04 is an old, obsolete benchmarking script that I deleted from the repo. don't worry abt it.

STRUCTURE:

metroCRT_model_actual is the full 18-ODE model.


expansion_analyses includes some updates including re-integrating trajectories, OAT sensitivity, nested ablation/null model testing, external validations, and more.


plot_figures generates figures.


results_summary.json is the report of simulations results when run metroCRT_model_actual.


revision_results.json is the report of simulation results when run expansion_analyses.


01 thru 03 details the internal benchmarking of each subcomponent of the base 14-ODE vinorelbine only model.


phase4 cisplatin details the internal benchmarking of the metroCRT model.

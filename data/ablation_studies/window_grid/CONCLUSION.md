# Tower-combination grid: first run (13 of 15 combinations)

Exact-match micro-F1 on 40 development genomes (eval_v3), same training budget for every combination (4M candidates,
8 epochs, focal loss, EMA); decoding: keep-best-per-stop, WIS (budget 30), length thresholds. Producer:
`code/ablation_studies/window_grid/run_grid.py`. The other two combinations and the up+start replicate are in
`missing_results.json`; all 15 are in `data/species_out/window_grid.json`.

| tier | permutations | micro-F1 |
|---|---|---|
| up and start | up+start 0.8634 ; up+start+end 0.8635 ; up+start+down 0.8639 | ~0.864 |
| up, no start | up+end 0.8094 ; up 0.8074 ; up+down 0.8072 ; up+end+down 0.8105 | ~0.81 |
| start, no up | start+down 0.6026 ; start+end 0.6022 ; start 0.5959 | ~0.60 |
| neither | end+down 0.4234 ; down 0.4212 ; end 0.4084 | ~0.42 |

*(13 of 15 combinations measured in this run.)*

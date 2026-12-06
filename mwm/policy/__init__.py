"""CALVIN action policy on WAN features: a transformer action head reading the DiT's last block.

`backbone.WanFeatures` runs the (LoRA-tuned) DiT once on the observed frame and returns block features,
`head.ActionHead` turns them into a 17-step chunk of relative actions, `train` tunes both jointly, and
`agent`/`evaluate` run the closed-loop CALVIN benchmark.
"""

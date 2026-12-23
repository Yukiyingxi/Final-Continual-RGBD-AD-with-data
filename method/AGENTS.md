# RGB-D continual experiments

When planning a new comparison or modifying training, remind the researcher to
check classifier row restoration, including after resume. Only the current
classes may update. Compare every other row with its stage-start weight after
the optimizer step. Boolean indexing followed by `copy_()` modifies a temporary
tensor. Use indexed assignment or `index_copy_` on the parameter itself.

Keep the classifier restoration version consistent across baselines and pruning
variants. Record older runs separately if that check cannot be verified.

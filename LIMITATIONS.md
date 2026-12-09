# Limitations

* Milestone 1 only. Most of the directive (transfer, regulation, biology, connectomes, memory, plasticity, runtimes, dashboard) is planned, not built. See docs/STATUS.md.
* All task results so far are screening results on one GridWorld task, on the `dev` split, with one factorisation seed.
* The Grassmann mixer has not been trained on any task. Its only measured property is operator latency on one CPU.
* The joint-ITQ rotation is our reading of LittleBit-2; the published algorithm was not available to check against.
* Hugging Face models are listed, not inspected or evaluated.
* Hardware: one 4-core Linux container (no GPU). Windows execution has not been tested for GEOMETRIA itself, although the vendored ASCENT code was tested on Windows by its authors.
* Peak RSS in evidence records is the whole Python process, not the model.
* Nothing here is a biological, clinical or neuroscientific claim.

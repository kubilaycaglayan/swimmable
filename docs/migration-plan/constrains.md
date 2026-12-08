# Migration constraints

- Support both inference targets: on-device in the installed iOS PWA and a native C++ backend worker using ncnn. Neither target replaces the other. Rewriting the PWA inference code is allowed.
- Aim for 100 MiB peak RAM for the inference path on each target and get as close as practical. This is a moving optimization target, not a hard acceptance cutoff; document measured reductions, remaining costs and tradeoffs.
- Preserve prediction behavior, including image orientation, segmentation, crop selection, model input, score, and errors.
- Avoid unnecessary simultaneous full-resolution image copies. Definitely forbidden.
- Measure peak RAM and output parity separately on each target before accepting its rewrite.

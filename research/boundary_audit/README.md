# Independent action-chunk boundary audit

2026-12-13. AI-assisted CPU validation supporting existing PR
https://github.com/NVIDIA/Isaac-GR00T/pull/786.
Base: 51d4c89f72fda44cbf77285c6a8114b52676b8a1.
PR head: 5c5918b113b98dd04653c200e015eadbfd9b889b.
The two archived step() methods are exact excerpts of
gr00t/eval/sim/wrapper/multistep_wrapper.py at those commits.
Original code copyright 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0 (see repository LICENSE).

Run python study.py (NumPy 2.3.5).
The harness executes the extracted methods in a minimal deterministic
environment shim, with independent expected-event positions.
This is NOT the actual Gymnasium/Isaac/GR00T integration suite.
The real reset, constructor, observation conversion and other helpers
are replaced or simplified. No simulator, VLA weights or robot used.

For chunk size n=1..4, independently enumerate terminated, truncated,
wrapper time limit and success event positions (absent or 1..2n),
with terminate_on_success enabled/disabled. This gives
2*sum((2*n+1)^4)=19,336 scenarios. Compare at most two chunks,
stop count, flags, done-vector alignment, reward observations, and
post-boundary exception plus reset in the shim. Assume success info
is supplied when the success contract is enabled. No intermediate
signal histories, shape variation or physical dynamics covered.

Results (first failure category per scenario):
- base pass 28; done mismatch 1,725; flags 6,958;
  post-end UnboundLocalError 6,348; step-count mismatch 4,277.
- PR head pass 19,336; failure 0.
This intentionally boundary-heavy factorial grid is not a sample of
production traffic, not a physical safety assurance, and not 19,336
independent robot episodes. Current PR's fixes are being checked,
not newly implemented by this audit. No change to active PR branch.
Native dependency installation, CI permission and review remain.

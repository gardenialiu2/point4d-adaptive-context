December 1 Point4D diagnostics

See execution_report.json for instances, hours, estimated cost, all four
check.json results, and the exact policies block of each group summary.
All 148 diagnostic runs and four checks are complete. All task instances
were deleted after local SHA-256 and metrics/decisions/passes verification.

G1/G2/G5 ran on separate A6000s. G3/G4 ran on one A100 80 GB.
The extra two A6000s were explicitly approved to reduce elapsed time;
the $5 cap remained unchanged. A later proposed expansion was declined.
Policies, configurations and lambda stayed frozen. No refitting occurred.

Raw runner summaries include ani2 in the policies means for G1-G4.
Those summaries are preserved without alteration. The separate file
sensitivity_without_ani2.json provides both clip- and scene-weighted
error means excluding ani2. G5 uses its five prespecified switch clips.
ani12_new_f failed initial 2-pixel registration in G1-G4 as expected.

Do not compare A100 runtime directly with A6000 runtime. Separate A6000
instances can also differ in timing. Memory values are allocated CUDA
pass peaks; the recorded mean field averages runtime-weighted pass peaks.
These are post-hoc diagnostics on test clips, not policy selection or
an untouched independent evaluation. Clip-difficulty correlations are
descriptive and include correlated views.

The original A6000 check is under check/. Other checks are under
checks/instance-ID/. Logs and per-instance transfer/local-verification
receipts are under logs/ and verification/. Prepared inputs, datasets,
checkpoints and credentials are excluded. Inputs can be rebuilt with
scripts/remote_diagnostics_setup.sh at the pinned source revision.

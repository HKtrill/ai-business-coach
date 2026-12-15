"""
corrected_stage4
================
PR 47 Commit 4: the corrected Stage 4 decision stages, trained on the sealed Step 3B streams
(``corrected_cascade.streams``). Step 4A (``step4a``) fits and locks the decision stages and their policies.

This is its own package on purpose: the accepted Step 3B authentication (``corrected_cascade.design.
code_reconciliation``) hashes every file under ``corrected_cascade`` and ``feature_research``, so a new file there
would break the sealed Step 3B code identity. Nothing here changes a Step 3B, recovery or PR 45/46 file.
"""

"""
PR 47 Step 3B: the canonical SHA-256 of ``research_logs/pr47/step3b_execution_v1.json``.

Kept apart so that the registration can pin the LF SHA-256 of every other Step 3B file (its
``identities.executed.files``) without a circular hash. This file's content is fixed by the digest it holds:
it must equal ``corrected_cascade.step3b.pin_text(SHA256)``.
"""
SHA256 = "119beaf921c8884642aa9d837d4293ecce2c446af90e666a26ff81aa11eb6c97"

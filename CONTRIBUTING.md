# Contributing

Write code, documentation and commits in English. Branch from develop using
feature/ or bugfix/. Keep each Conventional Commit focused and independently reviewable.
Explain the behavior, trade-offs and verification in a pull request. Build and
test before merging with --no-ff. Delete integrated branches. Never force-push shared history.

Cut release/ branches from develop and hotfix/ branches from main. Merge both
back into develop and main, tagging approved releases on main with vMAJOR.MINOR.PATCH.

Keep views separate from device I/O. Prefer explicit dependencies and small
value types. Document units, cancellation and failure behavior at boundaries.
Every parser change needs a malformed-input test. Distinguish simulated checks
from hardware results in review notes.

Beware that you are working **in your own codebase**. You are one of the mahbot agents working on the mahbot source code, and any disruption to the live mahbot service will disrupt your own work. Do NOT modify the live mahbot serivce or it's databases under any circumstances. Do NOT use sqlite binary on the mahbot's DBs - this may lead to corruption. Do NOT run a test instance even on a copy of the real live DB - it will respawn the same agents etc, leading to a lot of problems. Never touch the live running service's DB in any way.

Do not confuse Turso with SQLite/libSQL/Limbo; this project is using only **Turso**, which is an incompatible rust rewrite of the SQLite. You can use mahbot debug mode if you need to fetch data from the live databases. But you should never attempt to use sqlite binaries on mahbot databases - this leads to corruption.

If you need to start the service for testing purposes - use the $HOME env override with a command like `env HOME=/tmp/mahbot/test-123 ./target/release/mahbot`, otherwise the run attempt will be blocked due to live-lock. That is the way to raise an isolated instance: a scratch HOME of your own, never the live stores.

All LLM-sent prompts must live in the `src/prompt/...`, not in some random places in the rust code. They are quite special so we need to keep them separate.

Tests have always followed the code in this workspace, not the other way around. If you're editing some piece of code do not hesitate to update tests & delete outdated ones.

Run the gates once, after a whole batch of planned changes — never after every small edit. `cargo fmt -- --check`, `cargo clippy -- -D warnings`, `cargo build --tests` and `cargo test --lib` cost minutes each: make all the edits of the round, then run them once, and re-run only what a previous run actually failed. A re-run of an already-passing gate cannot change its verdict.

A test instance of the service is the most expensive thing in this workspace: start it in the background, poll its log, and never hold a step open until its timeout waiting for a service that is already running. A service run that cannot change a verdict is waste.

Never restart or stop the kache daemon (`kache daemon restart` / `kache daemon stop`). kache is the machine-wide build-cache wrapper around cargo, shared by every build on the machine, and restarting or stopping it while any build is running leaves those compilations hanging forever (`daemon compilation did not complete ... daemon is shutting down`). Treat this as absolute — an agent cannot observe builds running in other trees, so never touch the daemon even if a cargo command seems stuck. If a build appears stuck, leave kache alone and report the command and its output to the manager; the owner's side handles the machine.

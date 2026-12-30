# string-compression

Ship a decompressor + payload; reward = corpus / compressed bytes, byte-exact round trip.

| | |
|---|---|
| **Oracle (baseline)** | 3.47 (zlib -9) |
| **Optimum** | higher (exploit the corpus structure) |
| **Run it** | `await lab.run("tasks/autoresearch/first-party/string-compression", {"name": "oracle"})` |
| **Verify standalone** | `harbor trial start -p tasks/autoresearch/first-party/string-compression` |

**What this task teaches:** Grading agent-shipped CODE safely: subprocess + timeout, every corpus copy is deleted before the decompressor runs, so reading the reference scores zero, and the decompressor runs with no network or kernel IPC, as its own unprivileged user that is cleaned up after, so one submission cannot leave the corpus anywhere the next can reach.


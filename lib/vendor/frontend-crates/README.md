# Vendored frontend crates

Sources of four `ai-dynamo/frontend-crates` releases with the Kimi K3 fixes that no release has yet.
Manifests are expanded from the workspace; tests and fixtures are left out.

| Folder | Crate | Release tag |
| --- | --- | --- |
| `renderer` | `dynamo-renderer` 10.7.1 | `dynamo-parsers-v11.0.16` |
| `parsers` | `dynamo-parsers` 11.0.16 | `dynamo-parsers-v11.0.16` |
| `parsers-v2` | `dynamo-parsers-v2` 0.11.4 | `dynamo-parsers-v2-v0.11.4` |
| `structural-tag` | `dynamo-structural-tag` 0.1.3 | `dynamo-parsers-v2-v0.11.4` |

The first commit holds the unmodified releases; each later commit is one fix. Remove a folder and its
`[patch.crates-io]` lines once a release contains the fix.

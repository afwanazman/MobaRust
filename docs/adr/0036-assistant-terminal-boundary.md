# ADR 0036: Keep the terminal assistant behind operator approval

## Status

Experimental. Implemented on a fork branch; not reviewed upstream.

## Decision

An optional assistant panel sits beside the terminal. It reads text the
operator chooses to share from the focused tab and proposes commands. It has
no connection of its own to any server and installs nothing remotely.

- **Reading.** The renderer exports the tab's xterm buffer with the existing
  `terminalBufferText` and keeps the last N lines (200 by default, 10 to
  2,000). Sharing is a checkbox on each message, with a preview.
- **Masking.** Before text leaves the app, `mobarust-core::mask_secrets`
  replaces private-key blocks, secret-named assignments and flags, bearer
  tokens, JWTs, cloud and provider keys, and long high-entropy strings with
  `[masked]`, then keeps the newest 32 KiB. The native command masks again
  before sending. Masking is best effort.
- **Provider calls.** A native Tauri command calls the Anthropic Messages API
  or an OpenAI-compatible chat API (which also covers local Ollama and LM
  Studio). Provider, address and model come from the settings store, and the
  API key comes from the OS vault under `mobarust.assistant.api-key`; the
  renderer never receives the key. Plain HTTP is accepted only for loopback.
  Requests are cancellable, time out after 90 seconds, and replies are capped
  at 256 KiB. No prompt, context or reply is logged.
- **Untrusted output.** Shared terminal text is sent inside
  `<terminal_output>` tags with instructions to treat it as data. A reply is
  only text: nothing in it can trigger an action.
- **Typing commands.** Suggest-only is the default: a command card offers
  Copy and Insert (typed without Enter). Running from the panel is a setting.
  Each run shows the exact command and destination tab in a confirmation;
  commands matching a destructive pattern also require typing RUN. Commands
  must be one line with no control characters. Input goes through the
  existing `writeTerminalInput` queue and lifecycle pin, so no new execute
  IPC exists. Running is refused while broadcast is on, in a full-screen
  program, or at a password prompt.
- **History.** Each tab keeps an in-memory list of what was run, inserted,
  copied or declined, cleared with the conversation. It is never written to
  the audit file, which by design holds no commands.

## Agent mode (added)

The operator can switch the panel to agent mode for SSH tabs. The model then
replies with one command in a `run` block per turn, or DONE or ASK. For each
command the panel validates it, checks it against the operator's rules and
the destructive-pattern labels, types it through the same `writeTerminalInput`
path with a printf marker carrying a per-run nonce and `$?`, and watches the
xterm buffer until the marker appears. The exit code and the masked output
are sent back as the next turn. The loop stops on DONE or ASK, a step limit
(1 to 200, default 25), a timeout (default 300 seconds), a password or yes/no
prompt, a full-screen program, a tab change, or Stop, which also sends Ctrl+C.
Destructive commands still need a confirmation unless the operator turns that
off.

Operator rules are plain text kept per tab. They are added to the system
prompt, and `mobarust-core::check_rules` blocks commands that name a protected
path with anything other than a read-only program, write into it, or run a
quoted program. These checks see only what the command names.

## Claude Code provider (added)

A third provider hands each request to the Claude Code CLI already installed
and signed in on the operator's computer, so replies use their own Claude
subscription and no key is stored. MobaRust finds `claude` from the configured
path, PATH or the usual install folders, and runs
`claude -p --output-format json --tools "" --strict-mcp-config
--no-session-persistence --disable-slash-commands` in an empty temporary
folder. The instructions, rules and conversation go in on standard input, never
on the command line. Older CLIs that reject those flags are retried with
`--max-turns 1` and every built-in tool denied by name. Replies are capped at
256 KiB and 240 seconds, and Stop or a cancelled request kills the process.
The CLI never touches a terminal; agent mode, rules and the destructive-command
pause work exactly as with the other providers.

## Consequences

Operators can get help with what is on screen without installing an agent on
servers. Shared output, after masking, goes to the configured provider; with a
loopback provider it stays on the machine. Hosted providers add rustls through
reqwest's `rustls` feature, using the aws-lc-rs backend and the OS trust store.

## Verification

Core unit tests cover masking patterns, truncation, settings validation, URL
rules and the destructive-command labels. Native tests use a loopback fake
HTTP server for both API formats, provider errors, missing keys, oversized and
malformed replies, and cancellation. Frontend tests cover context windowing,
reply parsing, command extraction limits and the run-blocking rules. GUI and
real-provider behavior were not verified in automated tests.

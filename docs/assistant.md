# Terminal assistant (experimental)

The assistant panel helps with what is on screen in a terminal tab. It proposes
commands; you decide whether each one is typed into the tab. Nothing is
installed on your servers.

## Set up

1. Click **Assistant** in the terminal toolbar.
2. Open the settings (gear icon) and choose a provider:
   - **Claude (Anthropic API):** paste an Anthropic API key.
   - **OpenAI-compatible:** paste an OpenAI key, or set the API address to a
     local server such as `http://localhost:11434/v1` (Ollama) and leave the
     key empty.
3. Optionally set a model name and turn on **Allow running commands**.

The key is stored in your system keychain and is never shown again.

## Use

- Type a question and press Enter. **Share last N lines** sends that much of
  the tab's text with your message; **Preview** shows exactly what will be
  sent, with masked values.
- Command cards offer **Insert** (types the command without Enter), **Copy**,
  and, when running is allowed, **Run**, which asks you to confirm the exact
  command and tab. Commands that delete, wipe, restart or change permissions
  also ask you to type RUN.
- The history button lists what was run, inserted, copied or declined in this
  tab until you close MobaRust.

## Limits

- Masking of passwords, keys and tokens is best effort. Avoid sharing output
  that shows secrets.
- Shared text goes to the provider you chose. Check your organization's rules
  before sharing output from work systems with a hosted provider.
- The assistant cannot see full-screen programs such as vim or top, and
  running is blocked while one is open, at a password prompt, or while
  broadcast input is on.

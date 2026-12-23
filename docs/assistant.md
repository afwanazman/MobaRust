# Terminal assistant (experimental)

The assistant panel helps with what is on screen in a terminal tab. It proposes
commands; you decide whether each one is typed into the tab. Nothing is
installed on your servers.

## Set up

1. Click **Assistant** in the terminal toolbar.
2. Open the settings (gear icon) and choose a provider:
   - **Claude Code (your Claude subscription):** uses the `claude` command
     already installed on this computer, signed in with your own Claude
     account, so no API key is needed. Sign in once by running `claude` in a
     terminal. Press **Check** to confirm MobaRust can find it; if it is not on
     PATH, enter its full path. MobaRust runs it with all of its tools turned
     off, in an empty temporary folder, and only reads its text reply.
     Replies count toward your plan's usage.
   - **Claude (Anthropic API):** paste an Anthropic API key.
   - **OpenAI-compatible:** paste an OpenAI key, or set the API address to a
     local server such as `http://localhost:11434/v1` (Ollama) and leave the
     key empty.
3. Optionally set a model name, the agent step limit and how long to wait
   for each command.

The key is stored in your system keychain and is never shown again.

## Modes

- **Suggest** (default): the assistant proposes commands as cards you copy,
  insert, or run with one confirmation each.
- **Agent** (SSH tabs): give it a goal, such as "install nginx and serve this
  folder" or "fix the failed checks in this CSV". It explores first, then runs
  one command at a time, reads the exit code and output, and continues until
  it says DONE, asks you something, reaches the step limit (25 by default), or
  you press **Stop**. Stop cancels the request and sends Ctrl+C to the tab.
  Commands that delete, wipe, restart or change permissions still ask you
  first unless you turn that off in settings.

To report each command's exit code without anything installed on the server,
agent mode appends `; printf '\n[mobarust:<id>:%s]\n' "$?"` to the command it
types, so you will see that marker in the terminal and in shell history. It
needs a POSIX shell such as bash or zsh.

## Rules

Type a rule in the chat, such as "please do not touch anything in the root
folder" or "rule: never run 'reboot'", or add one in the Rules drawer. Rules
last for the tab's conversation. Each rule is sent to the AI with every
request, and it is also checked before every command:

- Paths the rule names (and "root folder", read as `/root`) may be read with
  ordinary read-only programs such as `ls`, `cat` and `grep`, but any other
  command naming the path, or writing into it with `>`, is blocked.
- Programs written in quotes or backticks are blocked.

A blocked command is not run; the AI is told why and must find another way
or ask you. The checks only see paths and programs written in the command, so
a command that changes the current directory's files without naming it can
still get through. The rule text sent to the AI covers that case.

## Attach a file

**Attach** adds a text file of up to 96 KiB, such as a CIS hardening CSV, to
your next message. It is masked like terminal text before it is sent.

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

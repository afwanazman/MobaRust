import assert from "node:assert/strict";
import {
  assistantRequestId,
  assistantRunBlockedReason,
  commandsFromBlock,
  lastTerminalLines,
  looksLikeSecretPrompt,
  MAX_ASSISTANT_COMMANDS_PER_REPLY,
  splitAssistantReply,
} from "../src/assistant-context.ts";

// Context keeps only the newest lines and drops trailing blank rows.
assert.equal(lastTerminalLines("a\nb\nc\nd\n\n\n", 2), "c\nd");
assert.equal(lastTerminalLines("", 10), "");
assert.equal(lastTerminalLines("one", 0), "one");

// Replies split into prose and code; only shell blocks offer commands.
const parts = splitAssistantReply("Check disk space:\n\n```sh\ndf -h\n$ du -sh /var/log\n# comment\n```\n\nThen config:\n\n```nginx\nserver { listen 80; }\n```\nDone.");
assert.deepEqual(parts.map((part) => part.kind), ["text", "code", "text", "code", "text"]);
assert.deepEqual(parts[1].commands, ["df -h", "du -sh /var/log"]);
assert.deepEqual(parts[3].commands, [], "non-shell blocks are shown but not runnable");
assert.equal(parts[0].text, "Check disk space:");

// An unlabelled fence is treated as shell, an unterminated fence stays text.
assert.deepEqual(splitAssistantReply("```\nuptime\n```")[0].commands, ["uptime"]);
assert.deepEqual(splitAssistantReply("```sh\nuptime").map((part) => part.kind), ["text"]);

// Multi-line constructs are never offered as separate runnable lines.
assert.deepEqual(commandsFromBlock("tar czf a.tgz \\\n  /etc"), []);
assert.deepEqual(commandsFromBlock("cat <<EOF > x\nhi\nEOF"), []);

// A reply cannot flood the panel with runnable commands.
const many = "```sh\n" + Array.from({ length: 50 }, (_, index) => `echo ${index}`).join("\n") + "\n```";
assert.equal(splitAssistantReply(many)[0].commands.length, MAX_ASSISTANT_COMMANDS_PER_REPLY);

// Typing is blocked while the tab is not a plain ready shell.
const ready = { bufferType: "normal", cursorLine: "admin@web:~$ ", connected: true, broadcasting: false };
assert.equal(assistantRunBlockedReason(ready), null);
assert.match(assistantRunBlockedReason({ ...ready, connected: false }), /not connected/);
assert.match(assistantRunBlockedReason({ ...ready, broadcasting: true }), /broadcast/);
assert.match(assistantRunBlockedReason({ ...ready, bufferType: "alternate" }), /full-screen/);
assert.match(assistantRunBlockedReason({ ...ready, cursorLine: "[sudo] password for admin: " }), /password/);
assert.equal(looksLikeSecretPrompt("Enter passphrase for key '/home/u/.ssh/id': "), true);
assert.equal(looksLikeSecretPrompt("Verification code:"), true);
assert.equal(looksLikeSecretPrompt("admin@web:~/passwords$ "), false);

// Request ids match the native validation rule.
for (let index = 0; index < 20; index += 1) assert.match(assistantRequestId(), /^[A-Za-z0-9-]{1,64}$/);

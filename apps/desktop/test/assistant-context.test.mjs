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

// ----- Markdown rendering is data, not HTML -----
import { agentCommandProblem, findCommandResult, inlineTokens, looksLikeInputPrompt, markdownBlocks, markedCommand, parseAgentReply, ruleFromMessage, trimTurns } from "../src/assistant-context.ts";

assert.deepEqual(inlineTokens("**1. List all containers** with `docker ps` and *care*"), [
  { kind: "bold", text: "1. List all containers" },
  { kind: "text", text: " with " },
  { kind: "code", text: "docker ps" },
  { kind: "text", text: " and " },
  { kind: "em", text: "care" },
]);
assert.deepEqual(inlineTokens("a ** b <script>"), [{ kind: "text", text: "a ** b <script>" }]);
assert.deepEqual(inlineTokens("snake_case_name stays"), [{ kind: "text", text: "snake_case_name stays" }]);
assert.deepEqual(markdownBlocks("## Steps\n1. one\n2. two\n\nThen:\n- a\n- b"), [
  { kind: "heading", text: "Steps" },
  { kind: "list", ordered: true, items: ["one", "two"] },
  { kind: "paragraph", text: "Then:" },
  { kind: "list", ordered: false, items: ["a", "b"] },
]);

// ----- Agent replies -----
assert.deepEqual(parseAgentReply("Check the OS first.\n```run\ncat /etc/os-release\n```"), { kind: "run", text: "Check the OS first.", command: "cat /etc/os-release" });
assert.deepEqual(parseAgentReply("DONE: nginx is installed."), { kind: "done", text: "nginx is installed." });
assert.deepEqual(parseAgentReply("ASK: Which port?"), { kind: "ask", text: "Which port?" });
assert.equal(parseAgentReply("```sh\nls\n```").kind, "text", "only run blocks are executed in agent mode");

assert.equal(agentCommandProblem("apt-get install -y nginx"), null);
assert.equal(agentCommandProblem("grep '#' /etc/hosts"), null);
assert.match(agentCommandProblem("ls # list"), /comment/);
assert.match(agentCommandProblem("sleep 100 &"), /background/);
assert.match(agentCommandProblem("ls;"), /operator/);

// ----- Completion marker -----
const nonce = "a1b2c3d4e5";
const typed = markedCommand("df -h", nonce);
assert.equal(typed, "df -h; printf '\\n[mobarust:%s:%s]\\n' a1b2c3d4e5 \"$?\"");
const screen = ["old output", `[root@web ~]# ${typed}`, "Filesystem Size", "/dev/sda1 50G", "", `[mobarust:${nonce}:0]`, "[root@web ~]# "];
assert.deepEqual(findCommandResult(screen, nonce), { done: true, exitCode: 0, output: "Filesystem Size\n/dev/sda1 50G" });
assert.deepEqual(findCommandResult(screen.slice(0, 4), nonce), { done: false, exitCode: null, output: "Filesystem Size\n/dev/sda1 50G" });
assert.equal(findCommandResult([`$ ${typed}`], nonce).done, false, "the typed line never counts as finished");
assert.equal(findCommandResult(["[mobarust:zzzz:0]"], nonce).done, false, "another run's marker is ignored");

assert.equal(looksLikeInputPrompt("Do you want to continue? [Y/n] "), true);
assert.equal(looksLikeInputPrompt("[root@web ~]# "), false);

// ----- Rules from chat -----
assert.equal(ruleFromMessage("please do not touch anything in the root folder"), "please do not touch anything in the root folder");
assert.equal(ruleFromMessage("rule: never restart docker"), "never restart docker");
assert.equal(ruleFromMessage("install nginx and set it up"), null);

// ----- Long agent runs keep the goal -----
const turns = [{ role: "user", sendable: true, id: "goal" }, ...Array.from({ length: 60 }, (_, index) => ({ role: index % 2 ? "user" : "assistant", sendable: true, id: String(index) }))];
const trimmed = trimTurns(turns, 10);
assert.equal(trimmed[0].id, "goal");
assert.ok(trimmed.length <= 10);
assert.equal(trimmed[1].role, "user");

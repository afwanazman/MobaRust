/**
 * Pure helpers for the terminal assistant panel: choosing which terminal text
 * to offer, finding proposed commands in a reply, and deciding when typing a
 * command into a tab would be unsafe. Nothing here sends input or calls IPC.
 */

export type AssistantProvider = "anthropic" | "openAiCompatible" | "claudeCode";

export type AssistantSettings = {
  provider: AssistantProvider;
  baseUrl: string;
  model: string;
  contextLines: number;
  allowRun: boolean;
  agentMaxSteps: number;
  commandTimeoutSeconds: number;
  pauseOnRisky: boolean;
  cliPath: string;
};

export const defaultAssistantSettings: AssistantSettings = {
  provider: "anthropic",
  baseUrl: "",
  model: "",
  contextLines: 200,
  allowRun: false,
  agentMaxSteps: 25,
  commandTimeoutSeconds: 300,
  pauseOnRisky: true,
  cliPath: "",
};

export const MAX_ASSISTANT_COMMANDS_PER_REPLY = 20;
const MAX_CONTEXT_CHARACTERS = 512 * 1024;
const COMMAND_LANGUAGES = new Set(["", "sh", "bash", "shell", "zsh", "console", "terminal", "powershell", "ps", "cmd"]);

export type AssistantReplyPart =
  | { kind: "text"; text: string }
  | { kind: "code"; language: string; text: string; commands: string[] };

/** Keep the last `lines` logical lines of exported terminal text. */
export function lastTerminalLines(text: string, lines: number): string {
  const trimmed = text.replace(/\s+$/u, "");
  if (!trimmed) return "";
  const all = trimmed.split("\n");
  const kept = all.slice(Math.max(0, all.length - Math.max(1, Math.floor(lines)))).join("\n");
  return kept.length > MAX_CONTEXT_CHARACTERS ? kept.slice(kept.length - MAX_CONTEXT_CHARACTERS) : kept;
}

/** Split a reply into prose and fenced code blocks. Text stays plain text. */
export function splitAssistantReply(reply: string): AssistantReplyPart[] {
  const parts: AssistantReplyPart[] = [];
  const fence = /^```([\w+-]*)[^\n]*\n([\s\S]*?)^```[ \t]*$/gmu;
  let last = 0;
  let commandCount = 0;
  for (const match of reply.matchAll(fence)) {
    const start = match.index ?? 0;
    if (start > last) pushText(parts, reply.slice(last, start));
    const language = match[1].toLowerCase();
    const body = match[2].replace(/\n$/u, "");
    let commands = COMMAND_LANGUAGES.has(language) ? commandsFromBlock(body) : [];
    commands = commands.slice(0, Math.max(0, MAX_ASSISTANT_COMMANDS_PER_REPLY - commandCount));
    commandCount += commands.length;
    parts.push({ kind: "code", language, text: body, commands });
    last = start + match[0].length;
  }
  if (last < reply.length) pushText(parts, reply.slice(last));
  return parts;
}

function pushText(parts: AssistantReplyPart[], text: string) {
  const cleaned = text.replace(/^\n+|\n+$/gu, "");
  if (cleaned) parts.push({ kind: "text", text: cleaned });
}

/**
 * Each non-empty, non-comment line of a shell block is one command. A leading
 * "$ " prompt is dropped and lines starting with "#" are comments. Lines that continue with a trailing
 * backslash are not offered, because they cannot be reviewed as one line.
 */
export function commandsFromBlock(body: string): string[] {
  const lines = body.split("\n");
  if (lines.some((line) => /\\\s*$/u.test(line)) || /<<-?\s*['"]?\w+/u.test(body)) return [];
  const commands: string[] = [];
  for (const raw of lines) {
    let line = raw.trim();
    if (!line) continue;
    if (line.startsWith("#")) continue;
    if (line.startsWith("$ ")) line = line.slice(2).trim();
    if (line) commands.push(line);
  }
  return commands;
}

export type AssistantTerminalState = {
  /** xterm buffer type: "alternate" while vim, less, top and similar run. */
  bufferType: "normal" | "alternate";
  /** The cursor line as plain text. */
  cursorLine: string;
  connected: boolean;
  broadcasting: boolean;
};

/** A reason the panel must not type into the tab now, or null when it may. */
export function assistantRunBlockedReason(state: AssistantTerminalState): string | null {
  if (!state.connected) return "This tab is not connected.";
  if (state.broadcasting) return "Turn off broadcast input before running assistant commands.";
  if (state.bufferType === "alternate") return "A full-screen program is open in this tab. Exit it first.";
  if (looksLikeSecretPrompt(state.cursorLine)) return "This tab is waiting for a password or passphrase.";
  return null;
}

export function looksLikeSecretPrompt(line: string): boolean {
  const text = line.trim().toLowerCase();
  if (!text) return false;
  return /(password|passphrase|passcode|pin|otp|verification code|token)[^:]{0,40}:\s*$/u.test(text)
    || /^\[sudo\] password for /u.test(text);
}

/** Stable short id for one assistant request; accepted by the native side. */
export function assistantRequestId(): string {
  const random = typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return random.replace(/[^a-zA-Z0-9-]/gu, "").slice(0, 64) || `r-${Date.now()}`;
}

/* ---------- Plain-text rendering of model replies ---------- */

export type InlineToken = { kind: "text" | "bold" | "code" | "em"; text: string };
export type MarkdownBlock =
  | { kind: "paragraph"; text: string }
  | { kind: "heading"; text: string }
  | { kind: "list"; ordered: boolean; items: string[] };

/** Split prose into paragraphs, headings and lists. Output is data for React, never HTML. */
export function markdownBlocks(text: string): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = [];
  let paragraph: string[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (paragraph.length) blocks.push({ kind: "paragraph", text: paragraph.join("\n") });
    paragraph = [];
    if (list) blocks.push({ kind: "list", ...list });
    list = null;
  };
  for (const line of text.split("\n")) {
    const heading = /^#{1,6}\s+(.*)$/u.exec(line);
    const bullet = /^\s*[-*+]\s+(.*)$/u.exec(line);
    const numbered = /^\s*\d+[.)]\s+(.*)$/u.exec(line);
    if (!line.trim()) { flush(); continue; }
    if (heading) { flush(); blocks.push({ kind: "heading", text: heading[1] }); continue; }
    if (bullet || numbered) {
      const ordered = Boolean(numbered);
      if (paragraph.length) { blocks.push({ kind: "paragraph", text: paragraph.join("\n") }); paragraph = []; }
      if (!list || list.ordered !== ordered) { if (list) blocks.push({ kind: "list", ...list }); list = { ordered, items: [] }; }
      list.items.push((bullet ?? numbered)![1]);
      continue;
    }
    if (list) { blocks.push({ kind: "list", ...list }); list = null; }
    paragraph.push(line);
  }
  flush();
  return blocks;
}

/** **bold**, __bold__, *em*, _em_ and `code`, left as text when unbalanced. */
export function inlineTokens(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\s][^*\n]*\*|(?<![\w])_[^_\s][^_\n]*_(?![\w]))/gu;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    const start = match.index ?? 0;
    if (start > last) tokens.push({ kind: "text", text: text.slice(last, start) });
    const raw = match[0];
    if (raw.startsWith("`")) tokens.push({ kind: "code", text: raw.slice(1, -1) });
    else if (raw.startsWith("**") || raw.startsWith("__")) tokens.push({ kind: "bold", text: raw.slice(2, -2) });
    else tokens.push({ kind: "em", text: raw.slice(1, -1) });
    last = start + raw.length;
  }
  if (last < text.length) tokens.push({ kind: "text", text: text.slice(last) });
  return tokens;
}

/* ---------- Agent mode ---------- */

export type AgentReply =
  | { kind: "run"; text: string; command: string }
  | { kind: "done" | "ask" | "text"; text: string };

/** Find the one command an agent reply asks to run, or how it ended. */
export function parseAgentReply(reply: string): AgentReply {
  const run = /^```run[ \t]*\n([\s\S]*?)\n?^```[ \t]*$/mu.exec(reply);
  const trimmed = reply.trim();
  if (run) {
    const command = run[1].trim();
    const text = (reply.slice(0, run.index) + reply.slice(run.index + run[0].length)).trim();
    return { kind: "run", text, command };
  }
  if (/^DONE:/iu.test(trimmed)) return { kind: "done", text: trimmed.replace(/^DONE:\s*/iu, "") };
  if (/^ASK:/iu.test(trimmed)) return { kind: "ask", text: trimmed.replace(/^ASK:\s*/iu, "") };
  return { kind: "text", text: trimmed };
}

/**
 * Reasons a command cannot be wrapped with a completion marker. A trailing
 * comment or background job would hide the marker, and the run would never
 * report back.
 */
export function agentCommandProblem(command: string): string | null {
  const unquoted = command.replace(/'[^']*'|"(?:[^"\\]|\\.)*"/gu, "''");
  if (/(^|\s)#/u.test(unquoted)) return "it contains a comment";
  if (/&\s*$/u.test(unquoted) && !/&&\s*$/u.test(unquoted)) return "it ends with a background job";
  if (/[;|&]\s*$/u.test(unquoted)) return "it ends with an operator";
  return null;
}

/** Append a printf that reports the exit code with a per-run nonce. */
export function markedCommand(command: string, nonce: string): string {
  return `${command.trim()}; printf '\\n[mobarust:%s:%s]\\n' ${nonce} "$?"`;
}

export type CommandResult = { done: boolean; exitCode: number | null; output: string };

/**
 * Look for the expanded marker in the newest terminal lines. The typed
 * command line shows "%s:%s" rather than digits, so it never matches.
 */
export function findCommandResult(lines: readonly string[], nonce: string): CommandResult {
  const marker = new RegExp(`\\[mobarust:${nonce}:(\\d{1,3})\\]`, "u");
  let markerIndex = -1;
  let exitCode: number | null = null;
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const match = marker.exec(lines[index]);
    if (match) { markerIndex = index; exitCode = Number(match[1]); break; }
  }
  let echoIndex = -1;
  for (let index = (markerIndex < 0 ? lines.length : markerIndex) - 1; index >= 0; index -= 1) {
    if (lines[index].includes(nonce) && lines[index].includes("[mobarust:%s:%s]")) { echoIndex = index; break; }
  }
  const end = markerIndex < 0 ? lines.length : markerIndex;
  const output = lines.slice(echoIndex + 1, end).join("\n").replace(/\n+$/u, "");
  return { done: markerIndex >= 0, exitCode, output };
}

export function looksLikeInputPrompt(line: string): boolean {
  const text = line.trim();
  return /\[(y\/n|yes\/no)\]\s*\??\s*:?\s*$/iu.test(text) || /\(y\/n\)\s*\??\s*:?\s*$/iu.test(text) || /press (enter|return|any key)/iu.test(text);
}

/** A chat message that sets a rule: "rule: ..." or a plain "do not / never ..." instruction. */
export function ruleFromMessage(message: string): string | null {
  const text = message.trim();
  const explicit = /^(?:\/rule|rule)\s*:?\s+(.+)$/isu.exec(text);
  if (explicit) return explicit[1].trim().slice(0, 300) || null;
  if (/^(please\s+)?(do not|don't|never|avoid|stay out of)\b/iu.test(text) && text.length <= 300 && !text.includes("\n")) return text;
  return null;
}

export type SendableTurn = { role: "user" | "assistant"; sendable: boolean };

/** Keep the goal (first operator turn) and the newest turns, ending on the operator. */
export function trimTurns<T extends SendableTurn>(turns: readonly T[], keep = 40): T[] {
  const sendable = turns.filter((turn) => turn.sendable);
  if (sendable.length <= keep) return sendable;
  const first = sendable.find((turn) => turn.role === "user");
  let tail = sendable.slice(sendable.length - (keep - 1));
  while (tail.length && tail[0].role !== "user") tail = tail.slice(1);
  return first && !tail.includes(first) ? [first, ...tail] : tail;
}

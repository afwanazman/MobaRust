/**
 * Pure helpers for the terminal assistant panel: choosing which terminal text
 * to offer, finding proposed commands in a reply, and deciding when typing a
 * command into a tab would be unsafe. Nothing here sends input or calls IPC.
 */

export type AssistantProvider = "anthropic" | "openAiCompatible";

export type AssistantSettings = {
  provider: AssistantProvider;
  baseUrl: string;
  model: string;
  contextLines: number;
  allowRun: boolean;
};

export const defaultAssistantSettings: AssistantSettings = {
  provider: "anthropic",
  baseUrl: "",
  model: "",
  contextLines: 200,
  allowRun: false,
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

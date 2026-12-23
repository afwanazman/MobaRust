import { useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent, type KeyboardEvent as ReactKeyboardEvent, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { AlertTriangle, Bot, CheckCircle2, Copy, CornerDownLeft, KeyRound, ListChecks, LoaderCircle, Paperclip, Play, Send, Settings2, ShieldBan, Square, Trash2, X } from "lucide-react";
import {
  agentCommandProblem,
  assistantRequestId,
  inlineTokens,
  markdownBlocks,
  parseAgentReply,
  ruleFromMessage,
  splitAssistantReply,
  trimTurns,
  type AssistantProvider,
  type AssistantSettings,
} from "./assistant-context";
import { confirmAction, confirmAssistantCommand, promptText } from "./text-prompt";

/** Must match ASSISTANT_API_KEY_CREDENTIAL in mobarust-core. */
const API_KEY_CREDENTIAL = "mobarust.assistant.api-key";
const MAX_MESSAGE_CHARACTERS = 16 * 1024;
const MAX_ATTACHMENT_BYTES = 96 * 1024;
const MAX_SENT_TURNS = 40;
const MAX_HISTORY = 200;
const MAX_RULES = 20;
const MODE_PREF = "mobarust.assistant.mode";

export type AssistantTarget = { workspaceId: string; label: string };
export type AssistantMode = "suggest" | "agent";

/** How one agent command ended, reported by the app after watching the tab. */
export type AgentCommandOutcome = {
  status: "done" | "timeout" | "input" | "interactive" | "closed" | "stopped";
  exitCode: number | null;
  output: string;
};

type MaskedText = { text: string; masked: number; truncated: boolean };
type CommandReview = { command: string; risk: string | null; blocked: string | null };
type RuleChecks = { protectedPaths: string[]; blockedPrograms: string[] };
type AssistantReply = { text: string; model: string };
type ClaudeCodeStatus = { found: boolean; path: string | null; version: string | null; message: string };

const providerLabels: Record<AssistantProvider, string> = {
  anthropic: "Claude API",
  openAiCompatible: "OpenAI-compatible",
  claudeCode: "Claude Code",
};

type RunStatus = "checking" | "running" | "done" | "failed" | "blocked" | "declined" | "paused" | "timeout" | "stopped";
type RunState = { command: string; status: RunStatus; exitCode?: number | null; note?: string };

type ChatTurn = {
  id: string;
  role: "user" | "assistant";
  kind: "message" | "observation" | "note";
  content: string;
  context?: string;
  contextLabel?: string;
  masked?: number;
  attachment?: string;
  attachmentName?: string;
  model?: string;
  run?: RunState;
};

type HistoryEntry = { id: string; at: number; command: string; outcome: "ran" | "inserted" | "copied" | "declined" | "failed" | "blocked"; agent: boolean };
type Rule = { text: string; checks: RuleChecks | null };
type Conversation = { turns: ChatTurn[]; history: HistoryEntry[]; rules: Rule[] };
type AgentState = { workspaceId: string; step: number; max: number; phase: "thinking" | "running" | "waiting" };

const emptyConversation = (): Conversation => ({ turns: [], history: [], rules: [] });

function readMode(): AssistantMode {
  try {
    return window.localStorage.getItem(MODE_PREF) === "agent" ? "agent" : "suggest";
  } catch {
    return "suggest";
  }
}

export function AssistantPanel({
  target,
  settings,
  onSaveSettings,
  captureContext,
  runBlockedReason,
  agentSupported,
  onRun,
  onInsert,
  onRunAndWait,
  onInterrupt,
  onClose,
}: {
  target: AssistantTarget | null;
  settings: AssistantSettings;
  onSaveSettings: (next: AssistantSettings) => Promise<void>;
  /** Raw text of the last lines of the target tab, or null when unavailable. */
  captureContext: (workspaceId: string, lines: number) => string | null;
  runBlockedReason: (workspaceId: string) => string | null;
  /** Null when agent mode may drive this tab, otherwise why not. */
  agentSupported: (workspaceId: string) => string | null;
  /** Type the command and press Enter in that tab. */
  onRun: (workspaceId: string, command: string) => Promise<void>;
  /** Type the command without Enter. */
  onInsert: (workspaceId: string, command: string) => Promise<void>;
  /** Run a command in the tab and wait until it reports its exit code. */
  onRunAndWait: (workspaceId: string, command: string, timeoutMs: number, signal: AbortSignal) => Promise<AgentCommandOutcome>;
  /** Send Ctrl+C to the tab. */
  onInterrupt: (workspaceId: string) => Promise<void>;
  onClose: () => void;
}) {
  const [conversations, setConversations] = useState<Record<string, Conversation>>({});
  const conversationsRef = useRef<Record<string, Conversation>>({});
  const [mode, setModeState] = useState<AssistantMode>(readMode);
  const [draft, setDraft] = useState("");
  const [shareContext, setShareContext] = useState(true);
  const [attachment, setAttachment] = useState<{ name: string; text: string } | null>(null);
  const [preview, setPreview] = useState<MaskedText | null>(null);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [pending, setPending] = useState<string | null>(null);
  const pendingRef = useRef<string | null>(null);
  const [agent, setAgent] = useState<AgentState | null>(null);
  const stopRef = useRef(false);
  const commandAbortRef = useRef<AbortController | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [panel, setPanel] = useState<"settings" | "history" | "rules" | null>(null);
  const [ruleDraft, setRuleDraft] = useState("");
  const [keyStored, setKeyStored] = useState<boolean | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const targetId = target?.workspaceId ?? null;
  const conversation = (targetId && conversations[targetId]) || emptyConversation();
  const agentHere = agent !== null && agent.workspaceId === targetId;
  const busy = Boolean(pending) || agent !== null;

  useEffect(() => {
    void invoke<boolean>("assistant_key_status").then(setKeyStored).catch(() => setKeyStored(false));
  }, []);

  const lastRunStatus = conversation.turns.at(-1)?.run?.status;
  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight });
  }, [conversation.turns.length, lastRunStatus, pending]);

  useEffect(() => {
    setPreview(null);
    setPreviewOpen(false);
  }, [targetId]);

  const keyOptional = settings.provider === "claudeCode" || (settings.provider === "openAiCompatible" && settings.baseUrl.startsWith("http://"));
  const needsSetup = keyStored === false && !keyOptional;

  const setMode = async (next: AssistantMode) => {
    if (next === mode) return;
    if (next === "agent" && !await confirmAction(
      `In agent mode the assistant runs commands in the selected tab one after another until it finishes, reaches ${settings.agentMaxSteps} commands, or you press Stop. Your rules and the destructive-command check are applied before every command.`,
      "Turn on agent mode",
      "Turn on",
    )) return;
    setModeState(next);
    try { window.localStorage.setItem(MODE_PREF, next); } catch { /* preference only */ }
  };

  const update = (workspaceId: string, change: (current: Conversation) => Conversation) => {
    const next = { ...conversationsRef.current, [workspaceId]: change(conversationsRef.current[workspaceId] ?? emptyConversation()) };
    conversationsRef.current = next;
    setConversations(next);
  };

  const appendTurn = (workspaceId: string, turn: ChatTurn) => update(workspaceId, (current) => ({ ...current, turns: [...current.turns, turn].slice(-400) }));

  const updateRun = (workspaceId: string, turnId: string, run: Partial<RunState>) => update(workspaceId, (current) => ({
    ...current,
    turns: current.turns.map((turn) => (turn.id === turnId && turn.run ? { ...turn, run: { ...turn.run, ...run } } : turn)),
  }));

  const record = (workspaceId: string, command: string, outcome: HistoryEntry["outcome"], agentRun = false) => {
    update(workspaceId, (current) => ({
      ...current,
      history: [...current.history, { id: assistantRequestId(), at: Date.now(), command, outcome, agent: agentRun }].slice(-MAX_HISTORY),
    }));
  };

  const ruleTexts = (workspaceId: string) => (conversationsRef.current[workspaceId]?.rules ?? []).map((rule) => rule.text);

  const addRule = async (workspaceId: string, text: string) => {
    const rule = text.trim().slice(0, 300);
    if (!rule) return;
    const existing = conversationsRef.current[workspaceId]?.rules ?? [];
    if (existing.length >= MAX_RULES) {
      setError("This tab already has 20 rules. Remove one first.");
      return;
    }
    if (existing.some((item) => item.text === rule)) return;
    let checks: RuleChecks | null = null;
    try {
      checks = await invoke<RuleChecks>("assistant_rule_checks", { rule });
    } catch (reason) {
      setError(String(reason));
      return;
    }
    update(workspaceId, (current) => ({ ...current, rules: [...current.rules, { text: rule, checks }] }));
    appendTurn(workspaceId, { id: assistantRequestId(), role: "user", kind: "note", content: rule });
  };

  const removeRule = (workspaceId: string, text: string) => update(workspaceId, (current) => ({ ...current, rules: current.rules.filter((rule) => rule.text !== text) }));

  const prepareContext = async (workspaceId: string): Promise<MaskedText | null> => {
    const raw = captureContext(workspaceId, settings.contextLines);
    if (!raw) return null;
    return invoke<MaskedText>("assistant_prepare_context", { text: raw });
  };

  const refreshPreview = async () => {
    if (!target) return;
    const masked = await prepareContext(target.workspaceId);
    setPreview(masked);
    setPreviewOpen(true);
    if (!masked) setError("This tab has no text to share yet.");
  };

  /** Ask the provider for the next reply in this tab's conversation. */
  const requestReply = async (workspaceId: string, requestMode: AssistantMode): Promise<AssistantReply | null> => {
    const turns = trimTurns(
      (conversationsRef.current[workspaceId]?.turns ?? []).map((turn) => ({ ...turn, sendable: turn.kind !== "note" })),
      MAX_SENT_TURNS,
    );
    const requestId = assistantRequestId();
    pendingRef.current = requestId;
    setPending(requestId);
    try {
      return await invoke<AssistantReply>("assistant_chat", {
        request: {
          requestId,
          mode: requestMode,
          rules: ruleTexts(workspaceId),
          turns: turns.map((turn) => ({
            role: turn.role,
            content: turn.content,
            context: turn.context ?? null,
            contextLabel: turn.contextLabel ?? null,
            attachment: turn.attachment ?? null,
            attachmentName: turn.attachmentName ?? null,
          })),
        },
      });
    } catch (reason) {
      const message = String(reason);
      if (!/cancelled/u.test(message)) setError(message);
      return null;
    } finally {
      if (pendingRef.current === requestId) pendingRef.current = null;
      setPending((current) => (current === requestId ? null : current));
    }
  };

  const send = async (event?: FormEvent) => {
    event?.preventDefault();
    if (!target || busy) return;
    const content = draft.trim();
    if (!content) return;
    const workspaceId = target.workspaceId;
    const rule = ruleFromMessage(content);
    if (rule) {
      setDraft("");
      await addRule(workspaceId, rule);
      return;
    }
    if (content.length > MAX_MESSAGE_CHARACTERS) {
      setError("That message is longer than 16 KiB. Attach the text as a file instead.");
      return;
    }
    if (mode === "agent") {
      const unsupported = agentSupported(workspaceId);
      if (unsupported) {
        setError(unsupported);
        return;
      }
    }
    setError(null);
    let context: MaskedText | null = null;
    try {
      if (shareContext) context = await prepareContext(workspaceId);
    } catch (reason) {
      setError(`Terminal text could not be prepared: ${String(reason)}`);
      return;
    }
    appendTurn(workspaceId, {
      id: assistantRequestId(),
      role: "user",
      kind: "message",
      content,
      context: context?.text || undefined,
      contextLabel: context?.text ? target.label : undefined,
      masked: context?.masked,
      attachment: attachment?.text,
      attachmentName: attachment?.name,
    });
    setDraft("");
    setAttachment(null);
    if (mode === "agent") {
      await runAgent(workspaceId, target.label);
      return;
    }
    const reply = await requestReply(workspaceId, "suggest");
    if (reply) appendTurn(workspaceId, { id: assistantRequestId(), role: "assistant", kind: "message", content: reply.text, model: reply.model });
  };

  /** The agent loop: ask, check, run, report, repeat. */
  const runAgent = async (workspaceId: string, label: string) => {
    stopRef.current = false;
    const max = settings.agentMaxSteps;
    const timeoutMs = settings.commandTimeoutSeconds * 1000;
    let step = 0;
    let note: string | null = null;
    const observe = (content: string, output?: string) => appendTurn(workspaceId, {
      id: assistantRequestId(), role: "user", kind: "observation", content, context: output || undefined, contextLabel: output ? label : undefined,
    });
    setAgent({ workspaceId, step, max, phase: "thinking" });
    try {
      while (!stopRef.current) {
        setAgent({ workspaceId, step, max, phase: "thinking" });
        const reply = await requestReply(workspaceId, "agent");
        if (!reply || stopRef.current) break;
        const parsed = parseAgentReply(reply.text);
        if (parsed.kind !== "run") {
          appendTurn(workspaceId, { id: assistantRequestId(), role: "assistant", kind: "message", content: reply.text, model: reply.model });
          break;
        }
        if (step >= max) {
          note = `Stopped after ${max} commands, the limit in settings. Send a message to let it continue.`;
          break;
        }
        step += 1;
        const turnId = assistantRequestId();
        appendTurn(workspaceId, { id: turnId, role: "assistant", kind: "message", content: reply.text, model: reply.model, run: { command: parsed.command, status: "checking" } });

        let checked: CommandReview;
        try {
          checked = await invoke<CommandReview>("assistant_review_command", { command: parsed.command, rules: ruleTexts(workspaceId) });
        } catch (reason) {
          updateRun(workspaceId, turnId, { status: "blocked", note: String(reason) });
          observe(`The command was not run: ${String(reason)}. Reply with one valid single-line command.`);
          continue;
        }
        const problem = agentCommandProblem(checked.command);
        if (problem) {
          updateRun(workspaceId, turnId, { status: "blocked", note: `Not run because ${problem}.` });
          observe(`The command was not run because ${problem}. Rewrite it without that.`);
          continue;
        }
        if (checked.blocked) {
          updateRun(workspaceId, turnId, { status: "blocked", note: `Blocked: ${checked.blocked}.` });
          record(workspaceId, checked.command, "blocked", true);
          observe(`BLOCKED by an operator rule (${checked.blocked}). Do not retry this in another form. Find another way that follows the rules, or ASK the operator.`);
          continue;
        }
        if (checked.risk && settings.pauseOnRisky) {
          setAgent({ workspaceId, step, max, phase: "waiting" });
          const approved = await confirmAssistantCommand(label, checked.command, checked.risk);
          if (!approved || stopRef.current) {
            updateRun(workspaceId, turnId, { status: "declined" });
            record(workspaceId, checked.command, "declined", true);
            observe("The operator declined this command. Stop and summarise, or ASK what to do instead.");
            note = "Paused because you declined a command. Send a message to continue.";
            break;
          }
        }
        const blocked = runBlockedReason(workspaceId);
        if (blocked) {
          updateRun(workspaceId, turnId, { status: "paused", note: blocked });
          note = `Paused: ${blocked}`;
          break;
        }
        setAgent({ workspaceId, step, max, phase: "running" });
        updateRun(workspaceId, turnId, { status: "running" });
        const controller = new AbortController();
        commandAbortRef.current = controller;
        let outcome: AgentCommandOutcome;
        try {
          outcome = await onRunAndWait(workspaceId, checked.command, timeoutMs, controller.signal);
        } catch (reason) {
          updateRun(workspaceId, turnId, { status: "failed", note: String(reason) });
          record(workspaceId, checked.command, "failed", true);
          note = `Stopped: the command could not be sent (${String(reason)}).`;
          break;
        } finally {
          commandAbortRef.current = null;
        }
        record(workspaceId, checked.command, "ran", true);
        if (outcome.status === "done") {
          updateRun(workspaceId, turnId, { status: outcome.exitCode === 0 ? "done" : "failed", exitCode: outcome.exitCode });
          observe(`Exit code ${outcome.exitCode}.${outcome.output ? "" : " No output."}`, outcome.output);
          continue;
        }
        const reason = {
          timeout: `no result after ${settings.commandTimeoutSeconds} seconds; it may still be running`,
          input: "it is waiting for input in the terminal",
          interactive: "it opened a full-screen program",
          closed: "the tab closed or reconnected",
          stopped: "you pressed Stop",
        }[outcome.status];
        updateRun(workspaceId, turnId, { status: outcome.status === "stopped" ? "stopped" : outcome.status === "timeout" ? "timeout" : "paused", note: reason });
        observe(`The command did not finish: ${reason}. Output so far is attached.`, outcome.output);
        note = `Paused: ${reason}. Check the terminal, then send a message to continue.`;
        break;
      }
    } finally {
      if (stopRef.current && !note) note = "Stopped.";
      if (note) appendTurn(workspaceId, { id: assistantRequestId(), role: "assistant", kind: "note", content: note });
      setAgent(null);
      stopRef.current = false;
    }
  };

  const stop = () => {
    stopRef.current = true;
    if (pendingRef.current) void invoke<boolean>("assistant_cancel", { requestId: pendingRef.current });
    const running = commandAbortRef.current;
    if (running && agent) {
      running.abort();
      void onInterrupt(agent.workspaceId).catch(() => undefined);
    }
    setPending(null);
  };

  const review = async (workspaceId: string, command: string): Promise<CommandReview | null> => {
    try {
      return await invoke<CommandReview>("assistant_review_command", { command, rules: ruleTexts(workspaceId) });
    } catch (reason) {
      setError(String(reason));
      return null;
    }
  };

  const copy = async (command: string) => {
    if (!target) return;
    try {
      await navigator.clipboard.writeText(command);
      record(target.workspaceId, command, "copied");
    } catch {
      setError("The command could not be copied.");
    }
  };

  const insert = async (command: string) => {
    if (!target) return;
    const workspaceId = target.workspaceId;
    const checked = await review(workspaceId, command);
    if (!checked) return;
    const blocked = runBlockedReason(workspaceId);
    if (blocked) return setError(blocked);
    try {
      await onInsert(workspaceId, checked.command);
      record(workspaceId, checked.command, "inserted");
    } catch (reason) {
      record(workspaceId, checked.command, "failed");
      setError(`The command was not typed: ${String(reason)}`);
    }
  };

  const run = async (command: string) => {
    if (!target || !settings.allowRun) return;
    const { workspaceId, label } = target;
    const checked = await review(workspaceId, command);
    if (!checked) return;
    if (checked.blocked) {
      record(workspaceId, checked.command, "blocked");
      return setError(`Blocked: ${checked.blocked}.`);
    }
    const blocked = runBlockedReason(workspaceId);
    if (blocked) return setError(blocked);
    if (!await confirmAssistantCommand(label, checked.command, checked.risk)) {
      record(workspaceId, checked.command, "declined");
      return;
    }
    if (checked.risk) {
      const typed = await promptText(`This command ${checked.risk}. Type RUN to send it to “${label}”.`);
      if (typed?.trim() !== "RUN") {
        record(workspaceId, checked.command, "declined");
        return;
      }
    }
    const stillBlocked = runBlockedReason(workspaceId);
    if (stillBlocked) return setError(stillBlocked);
    try {
      await onRun(workspaceId, checked.command);
      record(workspaceId, checked.command, "ran");
    } catch (reason) {
      record(workspaceId, checked.command, "failed");
      setError(`The command was not sent: ${String(reason)}`);
    }
  };

  const clearChat = async () => {
    if (!targetId || agentHere) return;
    if (conversation.turns.length && !await confirmAction("Clear this tab's assistant conversation, history and rules?", "Clear conversation", "Clear")) return;
    const next = { ...conversationsRef.current };
    delete next[targetId];
    conversationsRef.current = next;
    setConversations(next);
    setError(null);
  };

  const attach = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (file.size > MAX_ATTACHMENT_BYTES) return setError("Attach a text file of 96 KiB or less.");
    const text = await file.text();
    if (text.includes(String.fromCharCode(0))) return setError("Only text files such as CSV, logs or configuration can be attached.");
    setAttachment({ name: file.name.slice(0, 80), text });
  };

  const onDraftKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send();
    }
  };

  const togglePanel = (next: "settings" | "history" | "rules") => setPanel((current) => (current === next ? null : next));

  return (
    <aside className="assistant-panel" aria-label="Assistant">
      <header className="assistant-header">
        <div className="assistant-title">
          <strong>Assistant</strong>
          <small title={target?.label}>{target ? target.label : "No terminal selected"}</small>
        </div>
        <div className="assistant-header-actions">
          <button type="button" className="assistant-icon-button" aria-label="Rules" title="Rules for this tab" aria-pressed={panel === "rules"} onClick={() => togglePanel("rules")}><ShieldBan size={14} />{conversation.rules.length ? <span>{conversation.rules.length}</span> : null}</button>
          <button type="button" className="assistant-icon-button" aria-label="History" title="What was run, inserted or declined" aria-pressed={panel === "history"} onClick={() => togglePanel("history")}><ListChecks size={14} />{conversation.history.length ? <span>{conversation.history.length}</span> : null}</button>
          <button type="button" className="assistant-icon-button" aria-label="Assistant settings" title="Assistant settings" aria-pressed={panel === "settings"} onClick={() => togglePanel("settings")}><Settings2 size={14} /></button>
          <button type="button" className="assistant-icon-button" aria-label="Clear conversation" title="Clear conversation" disabled={agentHere || (!conversation.turns.length && !conversation.history.length)} onClick={() => void clearChat()}><Trash2 size={14} /></button>
          <button type="button" className="assistant-icon-button" aria-label="Close assistant" title="Close assistant" onClick={onClose}><X size={14} /></button>
        </div>
      </header>

      <div className="assistant-mode" role="radiogroup" aria-label="Assistant mode">
        <button type="button" role="radio" aria-checked={mode === "suggest"} disabled={busy} onClick={() => void setMode("suggest")}>Suggest</button>
        <button type="button" role="radio" aria-checked={mode === "agent"} disabled={busy} onClick={() => void setMode("agent")}><Bot size={12} /> Agent</button>
        <small>{mode === "agent" ? `Runs commands until done · max ${settings.agentMaxSteps}` : settings.allowRun ? "Proposes commands; Run asks first" : "Proposes commands to copy or insert"}</small>
      </div>

      {panel === "settings" && <AssistantSettingsForm settings={settings} keyStored={keyStored} onKeyChanged={setKeyStored} onSave={async (next, close) => { await onSaveSettings(next); if (close) setPanel(null); }} />}

      {panel === "rules" && <div className="assistant-drawer" role="region" aria-label="Rules">
        <p>Rules apply to this tab until you clear the conversation. Each one is sent to the AI, and paths or quoted programs it names are also blocked before any command runs. You can also type a rule in the chat, such as “please do not touch anything in the root folder”.</p>
        {conversation.rules.length > 0 && <ul className="assistant-rules">{conversation.rules.map((rule) => <li key={rule.text}>
          <div><span>{rule.text}</span>{rule.checks && (rule.checks.protectedPaths.length || rule.checks.blockedPrograms.length)
            ? <small>Blocks {[...rule.checks.protectedPaths.map((path) => `changes in ${path}`), ...rule.checks.blockedPrograms.map((program) => `running ${program}`)].join(", ")}</small>
            : <small>Sent to the AI only; nothing to check mechanically.</small>}</div>
          <button type="button" className="assistant-icon-button" aria-label={`Remove rule ${rule.text}`} onClick={() => targetId && removeRule(targetId, rule.text)}><X size={12} /></button>
        </li>)}</ul>}
        <form className="assistant-rule-form" onSubmit={(event) => { event.preventDefault(); if (targetId) void addRule(targetId, ruleDraft).then(() => setRuleDraft("")); }}>
          <input value={ruleDraft} maxLength={300} placeholder="Never touch /etc/ssh, don't run 'reboot'" disabled={!target} onChange={(event) => setRuleDraft(event.target.value)} aria-label="New rule" />
          <button type="submit" className="outline-button" disabled={!target || !ruleDraft.trim()}>Add</button>
        </form>
      </div>}

      {panel === "history" && <div className="assistant-drawer" role="region" aria-label="Assistant history">
        {conversation.history.length === 0 ? <p>Nothing run, inserted or declined in this tab yet. This list is kept only until you close MobaRust.</p> : <ol className="assistant-history">{[...conversation.history].reverse().map((entry) => <li key={entry.id}><span className={`assistant-outcome assistant-outcome-${entry.outcome}`}>{entry.agent ? `agent ${entry.outcome}` : entry.outcome}</span><code>{entry.command}</code><time>{new Date(entry.at).toLocaleTimeString()}</time></li>)}</ol>}
      </div>}

      <div className="assistant-messages" ref={listRef} aria-live="polite">
        {needsSetup && <div className="assistant-note"><KeyRound size={14} /><span>Add your API key in settings to start, or choose Claude Code to use your Claude subscription instead. A key is kept in your system keychain and never shown again.</span></div>}
        {!needsSetup && conversation.turns.length === 0 && <div className="assistant-note"><span>{mode === "agent"
          ? "Give a goal, such as “install nginx and serve this folder” or “fix the failed checks in this CSV”. The assistant explores first, then runs one command at a time and reads each result."
          : "Ask about what is on screen. Proposed commands appear as cards you can copy or insert."}</span></div>}
        {conversation.turns.map((turn) => <TurnView key={turn.id} turn={turn} allowRun={settings.allowRun && mode === "suggest"} disabled={!target || busy} onRun={run} onInsert={insert} onCopy={copy} />)}
        {agentHere && agent && <div className="assistant-agent-status"><LoaderCircle size={13} className="spin" /> {agent.phase === "running" ? `Running command ${agent.step} of up to ${agent.max}` : agent.phase === "waiting" ? "Waiting for your confirmation" : "Thinking…"}</div>}
        {pending && !agent && <div className="assistant-agent-status"><LoaderCircle size={13} className="spin" /> Thinking…</div>}
      </div>

      {error && <div className="assistant-error" role="alert"><AlertTriangle size={14} /><span>{error}</span><button type="button" className="assistant-icon-button" aria-label="Dismiss" onClick={() => setError(null)}><X size={12} /></button></div>}

      <form className="assistant-compose" onSubmit={(event) => void send(event)}>
        <div className="assistant-share">
          <label><input type="checkbox" checked={shareContext} onChange={(event) => setShareContext(event.target.checked)} /> Share last {settings.contextLines} lines</label>
          <span>
            <button type="button" className="assistant-link" disabled={!target} onClick={() => void refreshPreview().catch((reason) => setError(String(reason)))}>Preview</button>
            <button type="button" className="assistant-link" disabled={!target || busy} onClick={() => fileRef.current?.click()}><Paperclip size={11} /> Attach</button>
          </span>
          <input ref={fileRef} type="file" hidden accept=".csv,.txt,.log,.json,.conf,.cfg,.yaml,.yml,.md,.ini,.xml,.tsv" onChange={(event) => void attach(event)} />
        </div>
        {attachment && <div className="assistant-attachment"><Paperclip size={12} /><span>{attachment.name}</span><small>{Math.ceil(attachment.text.length / 1024)} KiB</small><button type="button" className="assistant-icon-button" aria-label="Remove attachment" onClick={() => setAttachment(null)}><X size={12} /></button></div>}
        {previewOpen && preview && <div className="assistant-preview">
          <div><small>{preview.masked ? `${preview.masked} values masked` : "Nothing masked"}{preview.truncated ? ", oldest lines cut to 32 KiB" : ""}</small><button type="button" className="assistant-icon-button" aria-label="Close preview" onClick={() => setPreviewOpen(false)}><X size={12} /></button></div>
          <pre>{preview.text}</pre>
        </div>}
        <textarea value={draft} rows={3} maxLength={MAX_MESSAGE_CHARACTERS} placeholder={!target ? "Select a terminal tab first" : mode === "agent" ? "Give the assistant a goal…" : "Ask about this terminal…"} disabled={!target} onChange={(event) => setDraft(event.target.value)} onKeyDown={onDraftKeyDown} aria-label="Message to the assistant" />
        <div className="assistant-compose-footer">
          <small>{providerLabels[settings.provider]} · Enter to send</small>
          {busy
            ? <button type="button" className="assistant-stop" onClick={stop}><Square size={12} /> Stop</button>
            : <button type="submit" className="primary-button" disabled={!target || !draft.trim() || needsSetup}>{mode === "agent" ? <Play size={13} /> : <Send size={13} />} {mode === "agent" ? "Start" : "Send"}</button>}
        </div>
      </form>
    </aside>
  );
}

function Inline({ text }: { text: string }) {
  return <>{inlineTokens(text).map((token, index) => token.kind === "bold" ? <strong key={index}>{token.text}</strong>
    : token.kind === "code" ? <code key={index} className="assistant-inline-code">{token.text}</code>
      : token.kind === "em" ? <em key={index}>{token.text}</em>
        : <span key={index}>{token.text}</span>)}</>;
}

function Prose({ text }: { text: string }) {
  const blocks = useMemo(() => markdownBlocks(text), [text]);
  return <>{blocks.map((block, index) => block.kind === "heading" ? <p key={index} className="assistant-heading"><Inline text={block.text} /></p>
    : block.kind === "list" ? (block.ordered
      ? <ol key={index}>{block.items.map((item, itemIndex) => <li key={itemIndex}><Inline text={item} /></li>)}</ol>
      : <ul key={index}>{block.items.map((item, itemIndex) => <li key={itemIndex}><Inline text={item} /></li>)}</ul>)
      : <p key={index}><Inline text={block.text} /></p>)}</>;
}

const runLabels: Record<RunStatus, string> = {
  checking: "Checking",
  running: "Running",
  done: "Exit 0",
  failed: "Failed",
  blocked: "Blocked",
  declined: "Declined",
  paused: "Paused",
  timeout: "No result",
  stopped: "Stopped",
};

function TurnView({ turn, allowRun, disabled, onRun, onInsert, onCopy }: {
  turn: ChatTurn;
  allowRun: boolean;
  disabled: boolean;
  onRun: (command: string) => Promise<void>;
  onInsert: (command: string) => Promise<void>;
  onCopy: (command: string) => Promise<void>;
}) {
  if (turn.kind === "note") {
    return turn.role === "user"
      ? <div className="assistant-rule-note"><ShieldBan size={12} /> Rule added: {turn.content}</div>
      : <div className="assistant-system-note">{turn.content}</div>;
  }
  if (turn.kind === "observation") {
    const lines = turn.context ? turn.context.split("\n").length : 0;
    return <details className="assistant-observation">
      <summary>{turn.content}{lines ? ` · ${lines} lines of output` : ""}</summary>
      {turn.context && <pre>{turn.context}</pre>}
    </details>;
  }
  if (turn.role === "user") {
    return <div className="assistant-turn assistant-turn-user">
      {(turn.context || turn.attachmentName) && <span className="assistant-context-chip">
        {turn.context ? `Shared ${turn.context.split("\n").length} lines from ${turn.contextLabel}${turn.masked ? `, ${turn.masked} masked` : ""}` : null}
        {turn.context && turn.attachmentName ? " · " : null}
        {turn.attachmentName ? `Attached ${turn.attachmentName}` : null}
      </span>}
      <p>{turn.content}</p>
    </div>;
  }
  if (turn.run) {
    const text = parseAgentReply(turn.content).text;
    return <div className="assistant-turn assistant-turn-assistant">
      {text && <Prose text={text} />}
      <div className={`assistant-command assistant-run assistant-run-${turn.run.status}`}>
        <code>{turn.run.command}</code>
        <div className="assistant-run-status">
          {turn.run.status === "running" || turn.run.status === "checking" ? <LoaderCircle size={11} className="spin" /> : turn.run.status === "done" ? <CheckCircle2 size={11} /> : <AlertTriangle size={11} />}
          <span>{turn.run.status === "failed" && turn.run.exitCode != null ? `Exit ${turn.run.exitCode}` : runLabels[turn.run.status]}</span>
          {turn.run.note && <small>{turn.run.note}</small>}
        </div>
      </div>
    </div>;
  }
  return <div className="assistant-turn assistant-turn-assistant">
    <ReplyView text={turn.content} allowRun={allowRun} disabled={disabled} onRun={onRun} onInsert={onInsert} onCopy={onCopy} />
    {turn.model && <small className="assistant-model">{turn.model}</small>}
  </div>;
}

function ReplyView({ text, allowRun, disabled, onRun, onInsert, onCopy }: {
  text: string;
  allowRun: boolean;
  disabled: boolean;
  onRun: (command: string) => Promise<void>;
  onInsert: (command: string) => Promise<void>;
  onCopy: (command: string) => Promise<void>;
}) {
  const parts = useMemo(() => splitAssistantReply(text), [text]);
  const nodes: ReactNode[] = parts.map((part, index) => part.kind === "text"
    ? <Prose key={index} text={part.text} />
    : part.commands.length === 0
      ? <pre key={index} className="assistant-code">{part.text}</pre>
      : <div key={index} className="assistant-commands">{part.commands.map((command, commandIndex) => <div key={commandIndex} className="assistant-command">
        <code>{command}</code>
        <div className="assistant-command-actions">
          {allowRun && <button type="button" className="assistant-run-button" disabled={disabled} title="Review and run in this tab" onClick={() => void onRun(command)}><Play size={11} /> Run</button>}
          <button type="button" className="assistant-small-button" disabled={disabled} title="Type at the prompt without pressing Enter" onClick={() => void onInsert(command)}><CornerDownLeft size={11} /> Insert</button>
          <button type="button" className="assistant-small-button" disabled={disabled} title="Copy" aria-label="Copy command" onClick={() => void onCopy(command)}><Copy size={11} /></button>
        </div>
      </div>)}</div>);
  return <>{nodes}</>;
}

function AssistantSettingsForm({ settings, keyStored, onKeyChanged, onSave }: {
  settings: AssistantSettings;
  keyStored: boolean | null;
  onKeyChanged: (stored: boolean) => void;
  onSave: (next: AssistantSettings, close: boolean) => Promise<void>;
}) {
  const [draft, setDraft] = useState(settings);
  const [apiKey, setApiKey] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [cliStatus, setCliStatus] = useState<ClaudeCodeStatus | null>(null);
  const [checking, setChecking] = useState(false);
  const claudeCode = draft.provider === "claudeCode";

  const checkClaudeCode = async (next: AssistantSettings) => {
    setChecking(true);
    try {
      // The status reads saved settings, so save a changed path first.
      if (next.cliPath.trim() !== settings.cliPath || next.provider !== settings.provider) await onSave({ ...next, cliPath: next.cliPath.trim() }, false);
      setCliStatus(await invoke<ClaudeCodeStatus>("assistant_claude_code_status"));
    } catch (reason) {
      setCliStatus({ found: false, path: null, version: null, message: String(reason) });
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    if (settings.provider === "claudeCode") void invoke<ClaudeCodeStatus>("assistant_claude_code_status").then(setCliStatus).catch(() => undefined);
  }, [settings.provider]);

  const save = async (event: FormEvent) => {
    event.preventDefault();
    setSaving(true);
    setStatus(null);
    try {
      if (apiKey.trim()) {
        await invoke<string>("vault_put", { payload: { credentialId: API_KEY_CREDENTIAL, secret: apiKey.trim() } });
        setApiKey("");
        onKeyChanged(true);
      }
      await onSave({ ...draft, baseUrl: draft.baseUrl.trim(), model: draft.model.trim(), cliPath: draft.cliPath.trim() }, true);
    } catch (reason) {
      setStatus(String(reason));
    } finally {
      setSaving(false);
    }
  };

  const removeKey = async () => {
    if (!await confirmAction("Remove the assistant API key from the system keychain?", "Remove API key", "Remove")) return;
    try {
      await invoke<string>("vault_delete", { payload: { credentialId: API_KEY_CREDENTIAL } });
      onKeyChanged(false);
      setStatus("API key removed.");
    } catch (reason) {
      setStatus(String(reason));
    }
  };

  return <form className="assistant-drawer assistant-settings" onSubmit={(event) => void save(event)}>
    <label>Provider
      <select value={draft.provider} onChange={(event) => setDraft({ ...draft, provider: event.target.value as AssistantProvider })}>
        <option value="anthropic">Claude (Anthropic API)</option>
        <option value="openAiCompatible">OpenAI-compatible (OpenAI, Ollama, LM Studio)</option>
        <option value="claudeCode">Claude Code (your Claude subscription, no API key)</option>
      </select>
    </label>
    <label>Model
      <input value={draft.model} placeholder={draft.provider === "anthropic" ? "claude-sonnet-4-5" : claudeCode ? "Leave empty for Claude Code's default, or e.g. sonnet" : "gpt-4o-mini or llama3.1"} onChange={(event) => setDraft({ ...draft, model: event.target.value })} />
    </label>
    {claudeCode ? <>
      <label>Claude Code path
        <input value={draft.cliPath} placeholder="Leave empty to find claude automatically" onChange={(event) => setDraft({ ...draft, cliPath: event.target.value })} />
      </label>
      <div className={`assistant-cli-status ${cliStatus?.found ? "assistant-cli-found" : cliStatus ? "assistant-cli-missing" : ""}`}>
        <span>{checking ? "Checking…" : cliStatus ? cliStatus.message : "Not checked yet."}{cliStatus?.path && !checking ? ` (${cliStatus.path})` : ""}</span>
        <button type="button" className="assistant-small-button" disabled={checking} onClick={() => void checkClaudeCode(draft)}>Check</button>
      </div>
      <p className="assistant-settings-note">MobaRust runs the claude command on this computer with all of its tools turned off and passes it the conversation. Replies use the Claude account that Claude Code is signed in to and count toward that plan's usage. To sign in, run claude once in a terminal.</p>
    </> : <>
      <label>API address
        <input value={draft.baseUrl} placeholder={draft.provider === "anthropic" ? "https://api.anthropic.com/v1" : "https://api.openai.com/v1 or http://localhost:11434/v1"} onChange={(event) => setDraft({ ...draft, baseUrl: event.target.value })} />
      </label>
      <label>API key {keyStored ? <em>stored</em> : null}
        <input type="password" autoComplete="off" value={apiKey} placeholder={keyStored ? "Leave empty to keep the stored key" : "Paste your API key"} onChange={(event) => setApiKey(event.target.value)} />
      </label>
    </>}
    <div className="assistant-settings-row">
      <label>Lines to share
        <input type="number" min={10} max={2000} value={draft.contextLines} onChange={(event) => setDraft({ ...draft, contextLines: Number(event.target.value) })} />
      </label>
      <label>Agent step limit
        <input type="number" min={1} max={200} value={draft.agentMaxSteps} onChange={(event) => setDraft({ ...draft, agentMaxSteps: Number(event.target.value) })} />
      </label>
      <label>Wait per command (s)
        <input type="number" min={10} max={3600} value={draft.commandTimeoutSeconds} onChange={(event) => setDraft({ ...draft, commandTimeoutSeconds: Number(event.target.value) })} />
      </label>
    </div>
    <label className="assistant-checkbox"><input type="checkbox" checked={draft.pauseOnRisky} onChange={(event) => setDraft({ ...draft, pauseOnRisky: event.target.checked })} /> In agent mode, ask before commands that delete, wipe, restart or change permissions</label>
    <label className="assistant-checkbox"><input type="checkbox" checked={draft.allowRun} onChange={(event) => setDraft({ ...draft, allowRun: event.target.checked })} /> In suggest mode, show a Run button (one confirmation each)</label>
    <p className="assistant-settings-note">Shared terminal text and attached files go to {claudeCode ? "Claude through Claude Code" : "the provider above"} after likely secrets are masked. Masking is best effort.</p>
    {status && <p className="assistant-settings-status">{status}</p>}
    <div className="assistant-settings-actions">
      {keyStored && <button type="button" className="outline-button" onClick={() => void removeKey()}>Remove key</button>}
      <button type="submit" className="primary-button" disabled={saving}>{saving ? <LoaderCircle size={12} className="spin" /> : null} Save</button>
    </div>
  </form>;
}

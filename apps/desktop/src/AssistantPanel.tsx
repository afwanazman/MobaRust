import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { invoke } from "@tauri-apps/api/core";
import { AlertTriangle, Copy, CornerDownLeft, KeyRound, LoaderCircle, Play, Send, Settings2, Square, Trash2, X } from "lucide-react";
import { assistantRequestId, splitAssistantReply, type AssistantProvider, type AssistantSettings } from "./assistant-context";
import { confirmAction, confirmAssistantCommand, promptText } from "./text-prompt";

/** Must match ASSISTANT_API_KEY_CREDENTIAL in mobarust-core. */
const API_KEY_CREDENTIAL = "mobarust.assistant.api-key";
const MAX_MESSAGE_CHARACTERS = 16 * 1024;
const MAX_TURNS = 40;
const MAX_HISTORY = 200;

export type AssistantTarget = {
  workspaceId: string;
  label: string;
};

type MaskedText = { text: string; masked: number; truncated: boolean };
type CommandReview = { command: string; risk: string | null };
type AssistantReply = { text: string; model: string };

type ChatTurn = {
  id: string;
  role: "user" | "assistant";
  content: string;
  context?: string;
  contextLabel?: string;
  masked?: number;
  model?: string;
};

type HistoryEntry = { id: string; at: number; command: string; outcome: "ran" | "inserted" | "copied" | "declined" | "failed"; label: string };

type Conversation = { turns: ChatTurn[]; history: HistoryEntry[] };

export function AssistantPanel({
  target,
  settings,
  onSaveSettings,
  captureContext,
  runBlockedReason,
  onRun,
  onInsert,
  onClose,
}: {
  target: AssistantTarget | null;
  settings: AssistantSettings;
  onSaveSettings: (next: AssistantSettings) => Promise<void>;
  /** Raw text of the last lines of the target tab, or null when unavailable. */
  captureContext: (workspaceId: string, lines: number) => string | null;
  runBlockedReason: (workspaceId: string) => string | null;
  /** Type the command and press Enter in that tab. */
  onRun: (workspaceId: string, command: string) => Promise<void>;
  /** Type the command without Enter. */
  onInsert: (workspaceId: string, command: string) => Promise<void>;
  onClose: () => void;
}) {
  const [conversations, setConversations] = useState<Record<string, Conversation>>({});
  const [draft, setDraft] = useState("");
  const [shareContext, setShareContext] = useState(true);
  const [preview, setPreview] = useState<MaskedText | null>(null);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [keyStored, setKeyStored] = useState<boolean | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const targetId = target?.workspaceId ?? null;
  const conversation = (targetId && conversations[targetId]) || { turns: [], history: [] };

  useEffect(() => {
    void invoke<boolean>("assistant_key_status").then(setKeyStored).catch(() => setKeyStored(false));
  }, []);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight });
  }, [conversation.turns.length, pending]);

  // A preview belongs to the tab it was taken from.
  useEffect(() => {
    setPreview(null);
    setPreviewOpen(false);
  }, [targetId]);

  const keyOptional = settings.provider === "openAiCompatible" && settings.baseUrl.startsWith("http://");
  const needsSetup = keyStored === false && !keyOptional;

  const update = (workspaceId: string, change: (current: Conversation) => Conversation) => {
    setConversations((all) => ({ ...all, [workspaceId]: change(all[workspaceId] ?? { turns: [], history: [] }) }));
  };

  const record = (workspaceId: string, label: string, command: string, outcome: HistoryEntry["outcome"]) => {
    update(workspaceId, (current) => ({
      ...current,
      history: [...current.history, { id: assistantRequestId(), at: Date.now(), command, outcome, label }].slice(-MAX_HISTORY),
    }));
  };

  const refreshPreview = async (): Promise<MaskedText | null> => {
    if (!target) return null;
    const raw = captureContext(target.workspaceId, settings.contextLines);
    if (!raw) {
      setPreview(null);
      return null;
    }
    const masked = await invoke<MaskedText>("assistant_prepare_context", { text: raw });
    setPreview(masked);
    return masked;
  };

  const send = async (event?: FormEvent) => {
    event?.preventDefault();
    if (!target || pending) return;
    const content = draft.trim();
    if (!content) return;
    if (content.length > MAX_MESSAGE_CHARACTERS) {
      setError("That message is longer than 16 KiB. Shorten it or share terminal text instead.");
      return;
    }
    setError(null);
    const workspaceId = target.workspaceId;
    let context: MaskedText | null = null;
    try {
      if (shareContext) context = await refreshPreview();
    } catch (reason) {
      setError(`Terminal text could not be prepared: ${String(reason)}`);
      return;
    }
    const turn: ChatTurn = {
      id: assistantRequestId(),
      role: "user",
      content,
      context: context?.text || undefined,
      contextLabel: context?.text ? target.label : undefined,
      masked: context?.masked,
    };
    const turns = [...conversation.turns, turn].slice(-MAX_TURNS);
    update(workspaceId, (current) => ({ ...current, turns }));
    setDraft("");
    const requestId = assistantRequestId();
    setPending(requestId);
    try {
      const reply = await invoke<AssistantReply>("assistant_chat", {
        request: {
          requestId,
          turns: turns.map(({ role, content: text, context: shared, contextLabel }) => ({ role, content: text, context: shared ?? null, contextLabel: contextLabel ?? null })),
        },
      });
      update(workspaceId, (current) => ({ ...current, turns: [...current.turns, { id: requestId, role: "assistant" as const, content: reply.text, model: reply.model }].slice(-MAX_TURNS) }));
    } catch (reason) {
      const message = String(reason);
      if (!/cancelled/u.test(message)) setError(message);
    } finally {
      setPending((current) => (current === requestId ? null : current));
    }
  };

  const cancel = () => {
    if (!pending) return;
    void invoke<boolean>("assistant_cancel", { requestId: pending });
    setPending(null);
  };

  const review = async (command: string): Promise<CommandReview | null> => {
    try {
      return await invoke<CommandReview>("assistant_review_command", { command });
    } catch (reason) {
      setError(String(reason));
      return null;
    }
  };

  const copy = async (command: string) => {
    if (!target) return;
    try {
      await navigator.clipboard.writeText(command);
      record(target.workspaceId, target.label, command, "copied");
    } catch {
      setError("The command could not be copied.");
    }
  };

  const insert = async (command: string) => {
    if (!target) return;
    const workspaceId = target.workspaceId;
    const checked = await review(command);
    if (!checked) return;
    const blocked = runBlockedReason(workspaceId);
    if (blocked) {
      setError(blocked);
      return;
    }
    try {
      await onInsert(workspaceId, checked.command);
      record(workspaceId, target.label, checked.command, "inserted");
    } catch (reason) {
      record(workspaceId, target.label, checked.command, "failed");
      setError(`The command was not typed: ${String(reason)}`);
    }
  };

  const run = async (command: string) => {
    if (!target || !settings.allowRun) return;
    const { workspaceId, label } = target;
    const checked = await review(command);
    if (!checked) return;
    const blocked = runBlockedReason(workspaceId);
    if (blocked) {
      setError(blocked);
      return;
    }
    const approved = await confirmAssistantCommand(label, checked.command, checked.risk);
    if (!approved) {
      record(workspaceId, label, checked.command, "declined");
      return;
    }
    if (checked.risk) {
      const typed = await promptText(`This command ${checked.risk}. Type RUN to send it to “${label}”.`);
      if (typed?.trim() !== "RUN") {
        record(workspaceId, label, checked.command, "declined");
        return;
      }
    }
    // The tab may have changed while the dialogue was open.
    const stillBlocked = runBlockedReason(workspaceId);
    if (stillBlocked) {
      setError(stillBlocked);
      return;
    }
    try {
      await onRun(workspaceId, checked.command);
      record(workspaceId, label, checked.command, "ran");
    } catch (reason) {
      record(workspaceId, label, checked.command, "failed");
      setError(`The command was not sent: ${String(reason)}`);
    }
  };

  const clearChat = async () => {
    if (!targetId) return;
    if (conversation.turns.length && !await confirmAction("Clear this tab's assistant conversation and history?", "Clear conversation", "Clear")) return;
    setConversations((all) => {
      const next = { ...all };
      delete next[targetId];
      return next;
    });
    setError(null);
  };

  const onDraftKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send();
    }
  };

  return (
    <aside className="assistant-panel" aria-label="Assistant">
      <header className="assistant-header">
        <div>
          <strong>Assistant</strong>
          <small title={target?.label}>{target ? target.label : "No terminal selected"}</small>
        </div>
        <div className="assistant-header-actions">
          <button type="button" aria-label="Assistant history" title="What was run, inserted or declined" aria-pressed={historyOpen} onClick={() => setHistoryOpen((open) => !open)}>{conversation.history.length || ""}<CornerDownLeft size={13} /></button>
          <button type="button" aria-label="Assistant settings" title="Assistant settings" aria-pressed={settingsOpen} onClick={() => setSettingsOpen((open) => !open)}><Settings2 size={14} /></button>
          <button type="button" aria-label="Clear conversation" title="Clear conversation" disabled={!conversation.turns.length && !conversation.history.length} onClick={() => void clearChat()}><Trash2 size={14} /></button>
          <button type="button" aria-label="Close assistant" title="Close assistant" onClick={onClose}><X size={14} /></button>
        </div>
      </header>

      {settingsOpen && <AssistantSettingsForm settings={settings} keyStored={keyStored} onKeyChanged={setKeyStored} onSave={async (next) => { await onSaveSettings(next); setSettingsOpen(false); }} />}

      {historyOpen && <div className="assistant-history" role="region" aria-label="Assistant history">
        {conversation.history.length === 0 ? <p>Nothing run, inserted or declined in this tab yet. This list is kept only until you close MobaRust.</p> : <ol>{[...conversation.history].reverse().map((entry) => <li key={entry.id}><span className={`assistant-outcome assistant-outcome-${entry.outcome}`}>{entry.outcome}</span><code>{entry.command}</code><time>{new Date(entry.at).toLocaleTimeString()}</time></li>)}</ol>}
      </div>}

      <div className="assistant-messages" ref={listRef} aria-live="polite">
        {needsSetup && <div className="assistant-note"><KeyRound size={14} /><span>Add your API key in settings to start. It is kept in your system keychain and never shown again.</span></div>}
        {!needsSetup && conversation.turns.length === 0 && <div className="assistant-note"><span>Ask about what is on screen. Proposed commands appear as cards; {settings.allowRun ? "each one runs only after you confirm it." : "copy or insert them, then press Enter yourself. Turn on running in settings to run them from here."}</span></div>}
        {conversation.turns.map((turn) => turn.role === "user"
          ? <div key={turn.id} className="assistant-turn assistant-turn-user">
            {turn.context && <span className="assistant-context-chip">Shared {turn.context.split("\n").length} lines from {turn.contextLabel}{turn.masked ? `, ${turn.masked} masked` : ""}</span>}
            <p>{turn.content}</p>
          </div>
          : <div key={turn.id} className="assistant-turn assistant-turn-assistant">
            <AssistantReplyView text={turn.content} allowRun={settings.allowRun} disabled={!target} onRun={run} onInsert={insert} onCopy={copy} />
            {turn.model && <small className="assistant-model">{turn.model}</small>}
          </div>)}
        {pending && <div className="assistant-turn assistant-turn-assistant assistant-pending"><LoaderCircle size={14} className="spin" /> Thinking… <button type="button" className="outline-button" onClick={cancel}><Square size={11} /> Stop</button></div>}
      </div>

      {error && <div className="assistant-error" role="alert"><AlertTriangle size={14} /><span>{error}</span><button type="button" aria-label="Dismiss" onClick={() => setError(null)}><X size={12} /></button></div>}

      <form className="assistant-compose" onSubmit={(event) => void send(event)}>
        <div className="assistant-share">
          <label><input type="checkbox" checked={shareContext} onChange={(event) => setShareContext(event.target.checked)} /> Share last {settings.contextLines} lines</label>
          <button type="button" className="link-button" disabled={!target} onClick={() => void refreshPreview().then((masked) => { setPreviewOpen(true); if (!masked) setError("This tab has no text to share yet."); }).catch((reason) => setError(String(reason)))}>Preview</button>
        </div>
        {previewOpen && preview && <div className="assistant-preview">
          <div><small>{preview.masked ? `${preview.masked} values masked` : "Nothing masked"}{preview.truncated ? ", oldest lines cut to 32 KiB" : ""}</small><button type="button" aria-label="Close preview" onClick={() => setPreviewOpen(false)}><X size={12} /></button></div>
          <pre>{preview.text}</pre>
        </div>}
        <textarea value={draft} rows={3} maxLength={MAX_MESSAGE_CHARACTERS} placeholder={target ? "Ask about this terminal…" : "Select a terminal tab first"} disabled={!target} onChange={(event) => setDraft(event.target.value)} onKeyDown={onDraftKeyDown} aria-label="Message to the assistant" />
        <div className="assistant-compose-footer">
          <small>{settings.provider === "anthropic" ? "Claude" : "OpenAI-compatible"} · Enter to send</small>
          <button type="submit" className="primary-button" disabled={!target || !draft.trim() || Boolean(pending) || needsSetup}><Send size={13} /> Send</button>
        </div>
      </form>
    </aside>
  );
}

function AssistantReplyView({ text, allowRun, disabled, onRun, onInsert, onCopy }: {
  text: string;
  allowRun: boolean;
  disabled: boolean;
  onRun: (command: string) => Promise<void>;
  onInsert: (command: string) => Promise<void>;
  onCopy: (command: string) => Promise<void>;
}) {
  const parts = useMemo(() => splitAssistantReply(text), [text]);
  return <>{parts.map((part, index) => part.kind === "text"
    ? <p key={index}>{part.text}</p>
    : part.commands.length === 0
      ? <pre key={index} className="assistant-code">{part.text}</pre>
      : <div key={index} className="assistant-commands">{part.commands.map((command, commandIndex) => <div key={commandIndex} className="assistant-command">
        <code>{command}</code>
        <div>
          {allowRun && <button type="button" className="primary-button" disabled={disabled} title="Review and run in this tab" onClick={() => void onRun(command)}><Play size={11} /> Run</button>}
          <button type="button" className="outline-button" disabled={disabled} title="Type at the prompt without pressing Enter" onClick={() => void onInsert(command)}><CornerDownLeft size={11} /> Insert</button>
          <button type="button" className="outline-button" disabled={disabled} title="Copy" aria-label="Copy command" onClick={() => void onCopy(command)}><Copy size={11} /></button>
        </div>
      </div>)}</div>)}</>;
}

function AssistantSettingsForm({ settings, keyStored, onKeyChanged, onSave }: {
  settings: AssistantSettings;
  keyStored: boolean | null;
  onKeyChanged: (stored: boolean) => void;
  onSave: (next: AssistantSettings) => Promise<void>;
}) {
  const [draft, setDraft] = useState(settings);
  const [apiKey, setApiKey] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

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
      await onSave({ ...draft, baseUrl: draft.baseUrl.trim(), model: draft.model.trim() });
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

  return <form className="assistant-settings" onSubmit={(event) => void save(event)}>
    <label>Provider
      <select value={draft.provider} onChange={(event) => setDraft({ ...draft, provider: event.target.value as AssistantProvider })}>
        <option value="anthropic">Claude (Anthropic API)</option>
        <option value="openAiCompatible">OpenAI-compatible (OpenAI, Ollama, LM Studio)</option>
      </select>
    </label>
    <label>Model
      <input value={draft.model} placeholder={draft.provider === "anthropic" ? "claude-sonnet-4-5" : "gpt-4o-mini or llama3.1"} onChange={(event) => setDraft({ ...draft, model: event.target.value })} />
    </label>
    <label>API address
      <input value={draft.baseUrl} placeholder={draft.provider === "anthropic" ? "https://api.anthropic.com/v1" : "https://api.openai.com/v1 or http://localhost:11434/v1"} onChange={(event) => setDraft({ ...draft, baseUrl: event.target.value })} />
    </label>
    <label>API key {keyStored ? <em>stored</em> : null}
      <input type="password" autoComplete="off" value={apiKey} placeholder={keyStored ? "Leave empty to keep the stored key" : "Paste your API key"} onChange={(event) => setApiKey(event.target.value)} />
    </label>
    <label>Lines to share
      <input type="number" min={10} max={2000} value={draft.contextLines} onChange={(event) => setDraft({ ...draft, contextLines: Number(event.target.value) })} />
    </label>
    <label className="assistant-checkbox"><input type="checkbox" checked={draft.allowRun} onChange={(event) => setDraft({ ...draft, allowRun: event.target.checked })} /> Allow running commands from the panel, one confirmation each</label>
    <p className="assistant-settings-note">Shared terminal text goes to the provider above after likely secrets are masked. Masking is best effort.</p>
    {status && <p className="assistant-settings-status">{status}</p>}
    <div className="assistant-settings-actions">
      {keyStored && <button type="button" className="outline-button" onClick={() => void removeKey()}>Remove key</button>}
      <button type="submit" className="primary-button" disabled={saving}>{saving ? <LoaderCircle size={12} className="spin" /> : null} Save</button>
    </div>
  </form>;
}

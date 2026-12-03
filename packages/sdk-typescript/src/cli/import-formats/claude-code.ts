import {
  canonicalJson,
  ConversionError,
  conversionFailure,
  isObject,
  sha256Hex,
  unixNano,
  validateSource,
  type ConvertedTrace,
  type JsonValue,
  type Refusal,
} from "../traces-import-convert.js";
import type { ConvertContext, ImportAdapter, TraceCollector } from "./adapter.js";
import type { IdentityKeys } from "./identity.js";
import { RowTraceCollector, rowTraceId, type EventRow, type SpanRow } from "./rows.js";
import { MAX_REPEATED_BYTES, responseUsage } from "./transcripts.js";

/**
 * Claude Code sessions, in the two forms Claude Code writes them (CLI.md describes the mapping):
 *
 * - Session transcripts, `~/.claude/projects/<project>/<session>.jsonl`, each subagent's lines in
 *   `<session>/subagents/agent-<id>.jsonl`: `{type, uuid, parentUuid, sessionId, timestamp,
 *   message, isSidechain, agentId?, …}` per line, Agent SDK sessions included. Claude Code calls
 *   the format internal and changing; only its long-standing fields are read.
 * - Claude Agent SDK message streams as the TypeScript `query()` yields them or `claude -p
 *   --output-format stream-json` prints them: `{type, session_id, uuid, message?,
 *   parent_tool_use_id, …}`, a `result` closing each run.
 *
 * A trace is one request (a prompt and what follows up to the next, or a stream run up to its
 * `result`) under the session id as the conversation. The lines of one API response (one per
 * content block, sharing `message.id`) are one model span holding the request's conversation
 * before it, under transcripts.ts's repeat bound; each `tool_use` is a tool span with the
 * `tool_result` answering it; a subagent nests beneath the call that started it; a compaction is a
 * span; other system records are events. A stream message's `output_tokens` is a placeholder, so
 * a run's output tokens come from its `result`, and `total_cost_usd` is Claude Code's running
 * estimate for the whole call, kept as such. Records without a `uuid` are named by a digest of
 * their content, so a session read twice adds nothing.
 */

type JsonObject = { [key: string]: JsonValue };
type Usage = NonNullable<SpanRow["usage"]>;

const FORMAT = "claude_code";

const object = (value: JsonValue | undefined): JsonObject | undefined =>
  isObject(value) ? (value as JsonObject) : undefined;
const text = (value: JsonValue | undefined): string | undefined =>
  typeof value === "string" && value ? value : undefined;
const blocks = (value: JsonValue | undefined): JsonObject[] =>
  Array.isArray(value) ? value.flatMap((item) => (isObject(item) ? [item as JsonObject] : [])) : [];

// --- Detection -------------------------------------------------------------------------------

const TRANSCRIPT_TYPES = new Set(["user", "assistant", "system"]);
const STREAM_TYPES = new Set(["user", "assistant", "system", "result"]);

/** A transcript line of the conversation: `uuid`, `parentUuid` (null at a root) and `sessionId`
 * beside a `user` or `assistant` message, or a `system` record's `subtype`. */
function isTranscriptRecord(value: unknown): value is JsonObject {
  if (!isObject(value) || typeof value.type !== "string" || !TRANSCRIPT_TYPES.has(value.type))
    return false;
  if (typeof value.sessionId !== "string" || typeof value.uuid !== "string") return false;
  if (!("parentUuid" in value)) return false;
  return value.type === "system" ? typeof value.subtype === "string" : isObject(value.message);
}

/** A Claude Agent SDK message: `session_id` beside a `user` or `assistant` message with
 * `parent_tool_use_id`, a `system` message's `subtype` and `uuid` (an older stream's `init` has
 * none), or a `result`. */
function isStreamMessage(value: unknown): value is JsonObject {
  if (!isObject(value) || typeof value.type !== "string" || !STREAM_TYPES.has(value.type))
    return false;
  if (typeof value.session_id !== "string" || "sessionId" in value) return false;
  switch (value.type) {
    case "system":
      return (
        typeof value.subtype === "string" &&
        (typeof value.uuid === "string" ||
          (value.subtype === "init" && Array.isArray(value.tools) && "model" in value))
      );
    case "result":
      return typeof value.subtype === "string" && ("num_turns" in value || "duration_ms" in value);
    default:
      return isObject(value.message) && "parent_tool_use_id" in value;
  }
}

const CLAUDE_CODE_FIELDS = ["parentUuid", "cwd", "version", "isSidechain"];

/** Why no format reads a record Claude Code writes beside the conversation; undefined when the
 * value is no such record. The report lists the record with this reason. */
export function claudeCodeSkipReason(value: Record<string, unknown>): string | undefined {
  const type = typeof value.type === "string" ? value.type : undefined;
  if (type === "summary" && typeof value.leafUuid === "string")
    return "a Claude Code session summary, which holds no span";
  if (typeof value.agentType === "string" && typeof value.toolUseId === "string")
    return "a Claude Code subagent's metadata; its lines are read from the .jsonl beside it";
  if (!type || !/^[a-z]+(?:[-_][a-z]+)*$/.test(type)) return undefined;
  const uuid = typeof value.uuid === "string";
  const stream = typeof value.session_id === "string" && uuid;
  if (stream && type === "stream_event")
    return "a Claude Agent SDK partial message; the complete messages are read";
  // Only records carrying fields Claude Code writes: its line fields beside a `uuid`, a stream
  // message's `parent_tool_use_id`, or a kebab-case bookkeeping type beside `sessionId`.
  const claudeCode =
    (uuid && CLAUDE_CODE_FIELDS.some((field) => field in value)) ||
    (stream && ("parent_tool_use_id" in value || type.includes("_"))) ||
    (typeof value.sessionId === "string" && type.includes("-")) ||
    (type.startsWith("file-history-") && typeof value.messageId === "string");
  if (!claudeCode) return undefined;
  if (type === "attachment")
    return "a Claude Code attachment (context added to the next request), which holds no span";
  if (STREAM_TYPES.has(type))
    return `a Claude Code ${JSON.stringify(type)} record without the fields of a conversation record`;
  return `a Claude Code ${JSON.stringify(type)} record, which holds no span`;
}

// --- Records, as both forms are read -----------------------------------------------------------

interface Rec {
  type: "user" | "assistant" | "system" | "result";
  sessionId: string;
  uuid?: string;
  /** The record's id: its `uuid`, else a digest of its content. */
  key: string;
  /** The subagent thread the record belongs to, undefined for the main conversation. */
  thread?: string;
  agentId?: string;
  time?: bigint;
  message?: JsonObject;
  subtype?: string;
  record: JsonObject;
  /** The value's line (or array position) in its file, for the order of an untimed trace. */
  position: number;
  /** Arrival order across every file, for the order of a thread. */
  seq: number;
  digest: string;
  stream: boolean;
  /** Why the record could not be read: it refuses the trace it falls in. */
  broken?: string;
}

/** The fields of a record read whatever else is malformed in it. */
function recFields(value: JsonObject, base: Pick<Rec, "position" | "seq" | "digest">): Rec {
  const stream = !("sessionId" in value);
  const uuid = text(value.uuid);
  const agentId = text(value.agentId);
  const parentToolUseId = stream ? text(value.parent_tool_use_id) : undefined;
  const message = object(value.message);
  const thread =
    parentToolUseId !== undefined
      ? `tool:${parentToolUseId}`
      : !stream && value.isSidechain === true
        ? agentId !== undefined
          ? `agent:${agentId}`
          : "sidechain"
        : undefined;
  return {
    type: value.type as Rec["type"],
    sessionId: String((stream ? value.session_id : value.sessionId) ?? ""),
    key: uuid ?? `#${sha256Hex(canonicalJson(value)).slice(0, 16)}`,
    ...(uuid !== undefined ? { uuid } : {}),
    ...(agentId !== undefined ? { agentId } : {}),
    ...(thread !== undefined ? { thread } : {}),
    ...(message ? { message } : {}),
    ...(typeof value.subtype === "string" ? { subtype: value.subtype } : {}),
    record: value,
    stream,
    ...base,
  };
}

/** Reads one record, or throws a ConversionError naming what is malformed. */
function readRec(rec: Rec): Rec {
  if (!rec.sessionId) throw new ConversionError("a record without a session id");
  if (rec.type === "user" || rec.type === "assistant") {
    const content = rec.message?.content;
    if (typeof content !== "string" && !Array.isArray(content))
      throw new ConversionError(`a ${rec.type} message without content`);
    if (rec.type === "assistant" && !Array.isArray(content))
      throw new ConversionError("an assistant message whose content is not a list of blocks");
  }
  const at = rec.record.timestamp;
  if (at !== undefined && at !== null) rec.time = BigInt(unixNano(at));
  return rec;
}

// --- What a record is ----------------------------------------------------------------------

const INTERRUPTED = /^\[Request interrupted by user/;
/** Output of a local slash command, which Claude Code adds to the conversation after it. */
const LOCAL_OUTPUT = /^\s*<local-command-(?:stdout|stderr|caveat)>/;
const COMPACT_SUMMARY = /^This session is being continued from a previous conversation/;

function contentText(content: JsonValue | undefined): string | undefined {
  if (typeof content === "string") return content;
  const texts = blocks(content).flatMap((block) =>
    block.type === "text" && typeof block.text === "string" ? [block.text] : [],
  );
  return texts.length ? texts.join("\n") : undefined;
}

const hasToolResult = (rec: Rec) =>
  blocks(rec.message?.content).some((block) => block.type === "tool_result");
const isInterruption = (rec: Rec) =>
  rec.type === "user" && INTERRUPTED.test(contentText(rec.message?.content) ?? "");
const isCompaction = (rec: Rec) => rec.type === "system" && rec.subtype === "compact_boundary";
const compactMetadata = (rec: Rec) =>
  object(rec.record.compactMetadata) ?? object(rec.record.compact_metadata);
const isCompactSummary = (rec: Rec) =>
  rec.type === "user" &&
  (rec.record.isCompactSummary === true ||
    (rec.stream &&
      rec.record.isSynthetic === true &&
      COMPACT_SUMMARY.test(contentText(rec.message?.content) ?? "")));

/** A message that starts a request, or a subagent's invocation. */
function isPrompt(rec: Rec): boolean {
  if (rec.type !== "user" || !rec.message || hasToolResult(rec)) return false;
  if (rec.record.isMeta === true || rec.record.isSynthetic === true || isCompactSummary(rec))
    return false;
  const said = contentText(rec.message.content);
  return !(said !== undefined && (INTERRUPTED.test(said) || LOCAL_OUTPUT.test(said)));
}

/** Who wrote a prompt, when Claude Code did rather than a person. */
function promptSource(rec: Rec): string | undefined {
  const said = contentText(rec.message?.content) ?? "";
  if (/^\s*<task-notification>/.test(said)) return "task_notification";
  if (/<command-name>/.test(said)) return "slash_command";
  return undefined;
}

// --- Requests ------------------------------------------------------------------------------

/** One request (or subagent invocation): its prompt, when one was recorded, and its records in
 * order. */
interface Turn {
  id: string;
  sessionId: string;
  prompt?: Rec;
  records: Rec[];
}

/** A thread's records split into requests. Each prompt starts one, unless it was typed while a
 * tool call of the current one ran, or the current one holds no response or prompt yet (the
 * records before a session's first prompt, a stream run's `init`). A stream's `result` ends one
 * and its `init` starts one. A compaction followed by a prompt before any response belongs to
 * that prompt's request. */
function turnsOf(records: Rec[]): Turn[] {
  const turns: Turn[] = [];
  let current: Turn | undefined;
  let held: Rec[] = [];
  /** Tool calls of the current request still waiting for their result, and where each call's
   * result comes: a prompt typed before it was queued into the running request. */
  const running = new Set<string>();
  const answeredAt = new Map<string, number>();
  for (const [index, rec] of records.entries())
    for (const block of blocks(rec.message?.content)) {
      const id = block.type === "tool_result" ? text(block.tool_use_id) : undefined;
      if (id && !answeredAt.has(id)) answeredAt.set(id, index);
    }
  const open = (first: Rec): Turn => {
    const turn: Turn = { id: first.key, sessionId: first.sessionId, records: [] };
    turns.push(turn);
    running.clear();
    return turn;
  };
  const add = (rec: Rec) => {
    current ??= open(rec);
    current.records.push(rec);
    for (const block of blocks(rec.message?.content)) {
      const id = text(block.id) ?? text(block.tool_use_id);
      if (!id) continue;
      if (block.type === "tool_use" && rec.type === "assistant") running.add(id);
      else if (block.type === "tool_result") running.delete(id);
    }
    if (isInterruption(rec)) running.clear();
  };
  const release = () => {
    for (const rec of held) add(rec);
    held = [];
  };
  for (const [index, rec] of records.entries()) {
    const queued = [...running].some((id) => (answeredAt.get(id) ?? -1) > index);
    if (isPrompt(rec) && !queued) {
      const unanswered = current && !current.prompt && !current.records.some(responded);
      if (unanswered) {
        current!.prompt = rec;
        current!.id = rec.key;
      } else current = open(rec);
      current!.prompt ??= rec;
      add(rec);
      release();
      continue;
    }
    if (isCompaction(rec)) {
      release();
      held = [rec];
      continue;
    }
    if (held.length && (isCompactSummary(rec) || rec.record.isMeta === true)) {
      held.push(rec);
      continue;
    }
    release();
    // A stream's `init` starts a run, unless the run so far holds only status messages.
    if (
      rec.stream &&
      rec.type === "system" &&
      rec.subtype === "init" &&
      current?.records.some((earlier) => earlier.type !== "system")
    )
      current = undefined;
    add(rec);
    if (rec.type === "result") current = undefined;
  }
  release();
  return turns;
}

const responded = (rec: Rec) => rec.type === "assistant" || rec.type === "result";

// --- Rows ----------------------------------------------------------------------------------

interface ToolCall {
  block: JsonObject;
  turn: Turn;
}
interface ToolResult {
  block: JsonObject;
  rec: Rec;
}

/** Session-wide lookups: results by call id, calls by id, and calls that started subagents. */
interface Session {
  results: Map<string, ToolResult>;
  calls: Map<string, ToolCall>;
  /** Subagent invocations, by the tool call that started each. */
  children: Map<string, Turn[]>;
}

interface Emit {
  row(row: SpanRow, rec: Rec): void;
  event(event: EventRow, rec: Rec): void;
  /** Bytes of conversation the trace's model spans repeat so far. */
  repeated: number;
}

/** A content block as a span shows it: redacted thinking without its encrypted data. */
const shown = (block: JsonObject): JsonObject =>
  block.type === "redacted_thinking" ? { type: "redacted_thinking" } : block;

/** The MCP server a Claude Code tool name names, `mcp__<server>__<tool>`: up to the first `__`
 * after the prefix, so a server whose own name holds `__` is read short. */
const mcpServer = (name: string): string | undefined => /^mcp__(.+?)__(.+)$/.exec(name)?.[1];

/** The provider a response came from: Bedrock and Vertex AI mark their message ids. */
const provider = (id: string): string =>
  id.startsWith("msg_bdrk_")
    ? "aws.bedrock"
    : id.startsWith("msg_vrtx_")
      ? "gcp.vertex_ai"
      : "anthropic";

/** Of the lines of one response, the one carrying its final usage: Claude Code repeats a
 * response's usage on each of its lines, an earlier one sometimes with fewer output tokens. */
function finalUsage(lines: Rec[]): JsonValue | undefined {
  let best: JsonObject | undefined;
  for (const rec of lines) {
    const usage = object(rec.message?.usage);
    if (!usage) continue;
    const output = typeof usage.output_tokens === "number" ? usage.output_tokens : -1;
    const held = typeof best?.output_tokens === "number" ? best.output_tokens : -1;
    if (!best || output >= held) best = usage;
  }
  return best;
}

const userMessage = (rec: Rec): JsonValue => ({
  role: "user",
  content: rec.message?.content ?? null,
});

function timeOf(records: readonly Rec[], latest: boolean): bigint | undefined {
  let found: bigint | undefined;
  for (const { time } of records)
    if (time !== undefined && (found === undefined || (latest ? found < time : time < found)))
      found = time;
  return found;
}
const maxTime = (records: readonly Rec[]) => timeOf(records, true);

/** Records that are a request's work, which its root span ends with. */
const isWork = (rec: Rec) =>
  responded(rec) ||
  hasToolResult(rec) ||
  isInterruption(rec) ||
  isCompaction(rec) ||
  isCompactSummary(rec);

/** The rows and events of one request, and of the subagents its tool calls started, under
 * `traceKey`; `parent` is the tool call a subagent's agent span sits beneath. */
function turnRows(
  turn: Turn,
  traceKey: string,
  session: Session,
  emit: Emit,
  parent?: { key: string; call?: ToolCall; callId: string },
  depth = 0,
): void {
  if (depth > 64) throw new ConversionError("subagents nested more than 64 levels deep");
  const agentKey = `agent:${turn.id}`;
  const result = turn.records.find((rec) => rec.type === "result");
  const init = turn.records.find((rec) => rec.type === "system" && rec.subtype === "init");
  const first = turn.prompt ?? init ?? turn.records[0]!;
  const rows: SpanRow[] = [];
  const events: [EventRow, Rec][] = [];
  const event = (rec: Rec, name: string, attributes?: Record<string, JsonValue>) =>
    events.push([
      {
        traceKey,
        spanKey: agentKey,
        name,
        ...(rec.time !== undefined ? { time: rec.time } : {}),
        ...(attributes ? { attributes } : {}),
        record: rec.record,
      },
      rec,
    ]);
  const attributes: Record<string, JsonValue> = {};
  const version = text(first.record.version) ?? text(init?.record.claude_code_version);
  if (version) attributes["claude_code.version"] = version;
  const source = turn.prompt && promptSource(turn.prompt);
  if (source) attributes["claude_code.prompt_source"] = source;

  // The conversation as each response received it, and each response's lines.
  const history: (Rec | string)[] = [];
  const responses = new Map<string, { lines: Rec[]; at: number; before?: Rec }>();
  let pending: Rec[] = [];
  /** The latest record with a time, which a response cannot have started before. */
  let previous: Rec | undefined;
  let lastText: JsonObject[] | undefined;
  for (const rec of turn.records) {
    if (rec.type === "assistant") {
      const id = text(rec.message?.id) ?? `assistant:${rec.key}`;
      let response = responses.get(id);
      if (!response) {
        response = { lines: [], at: history.length, ...(previous ? { before: previous } : {}) };
        responses.set(id, response);
        history.push(id);
        pending = [];
      }
      response.lines.push(rec);
      const said = blocks(rec.message?.content).filter((block) => block.type === "text");
      if (said.length) lastText = said;
    } else if (rec.type === "user") {
      history.push(rec);
      if (rec !== turn.prompt) pending.push(rec);
      if (isInterruption(rec)) attributes["claude_code.interrupted"] = true;
    } else if (rec.type === "system" && !isCompaction(rec) && rec !== init) {
      event(
        rec,
        `claude_code.${rec.subtype ?? "system"}`,
        typeof rec.record.level === "string" ? { "claude_code.level": rec.record.level } : {},
      );
    }
    if (rec.time !== undefined) previous = rec;
  }
  // Messages after the last response reach no model call: events, so none is lost.
  for (const rec of pending)
    if (!hasToolResult(rec) && !isCompactSummary(rec))
      event(rec, isInterruption(rec) ? "claude_code.interrupted" : "claude_code.message");

  // The messages, measured before any span repeats them.
  const messages = history.map((item) => {
    if (typeof item !== "string") return userMessage(item);
    const content = responses
      .get(item)!
      .lines.flatMap((rec) => blocks(rec.message?.content).map(shown));
    return { role: "assistant", content } as JsonValue;
  });
  const before = [0];
  for (const message of messages)
    before.push(before.at(-1)! + Buffer.byteLength(JSON.stringify(message)));
  for (const { at } of responses.values()) emit.repeated += before[at]!;
  if (emit.repeated > MAX_REPEATED_BYTES)
    throw new ConversionError(
      `a request whose model calls together repeat more than ${MAX_REPEATED_BYTES} bytes of conversation`,
    );

  const reply = text(result?.record.result);
  const subtype = text(result?.record.subtype);
  const cost = result?.record.total_cost_usd;
  if (typeof cost === "number" && Number.isFinite(cost))
    attributes["claude_code.total_cost_usd"] = cost;
  if (typeof result?.record.num_turns === "number")
    attributes["claude_code.num_turns"] = result.record.num_turns;
  if (typeof result?.record.duration_ms === "number")
    attributes["claude_code.duration_ms"] = result.record.duration_ms;
  // The run's output tokens: its messages carry a placeholder.
  const output = responseUsage(result?.record.usage)?.output;
  const failed = result && (result.record.is_error === true || subtype?.startsWith("error_"));
  const status = result?.record.api_error_status;
  const errors = Array.isArray(result?.record.errors)
    ? result.record.errors.filter((item): item is string => typeof item === "string")
    : [];
  const message = errors.length ? errors.join("\n") : reply;
  // A subagent's type: the call's `subagent_type`, or its result's `agentType`.
  const agentName = parent
    ? (text(object(parent.call?.block.input)?.subagent_type) ??
      text(object(session.results.get(parent.callId)?.rec.record.toolUseResult)?.agentType))
    : undefined;
  const work = turn.records.filter(isWork);
  const start =
    timeOf([first, ...work], false) ?? turn.records.find((rec) => rec.time !== undefined)?.time;
  const end = maxTime(work) ?? maxTime(turn.records);
  rows.push({
    traceKey,
    spanKey: agentKey,
    ...(parent ? { parentKey: parent.key } : {}),
    name: agentName ? `invoke_agent ${agentName}` : "invoke_agent",
    kind: "agent",
    ...(agentName ? { agentName } : {}),
    ...(turn.prompt ? { input: [userMessage(turn.prompt)] } : {}),
    ...(reply !== undefined
      ? { output: reply }
      : lastText
        ? { output: [{ role: "assistant", content: lastText }] }
        : {}),
    ...(parent ? {} : { session: turn.sessionId }),
    ...(start !== undefined ? { start } : {}),
    ...(end !== undefined && start !== undefined && end >= start ? { end } : {}),
    ...(output !== undefined ? { usage: { output } } : {}),
    ...(failed
      ? {
          error: {
            type:
              typeof status === "number"
                ? String(status)
                : subtype?.startsWith("error_")
                  ? subtype
                  : "api_error",
            ...(message !== undefined ? { message } : {}),
          },
        }
      : {}),
    attributes,
    record: first.record,
    sequence: first.position,
  });
  if (result) event(result, "claude_code.result");

  for (const [id, { lines, at, before: previousRec }] of responses) {
    const last = lines.at(-1)!;
    const model = text(last.message?.model);
    const synthetic = model === "<synthetic>";
    const stop = text(last.message?.stop_reason);
    const apiError = lines.find(
      (rec) =>
        rec.record.isApiErrorMessage === true ||
        (rec.stream && typeof rec.record.error === "string"),
    );
    const content = (object(messages[at]) as { content: JsonObject[] }).content;
    const firstAt = lines.find((rec) => rec.time !== undefined)?.time;
    const startAt = previousRec?.time ?? firstAt;
    const endAt = maxTime(lines);
    const usage: Usage | undefined = synthetic ? undefined : responseUsage(finalUsage(lines));
    if (usage && last.stream) delete usage.output;
    const callCost = lines
      .map((rec) => rec.record.costUSD)
      .find((value) => typeof value === "number");
    const said = contentText(content);
    rows.push({
      traceKey,
      spanKey: id,
      parentKey: agentKey,
      name: model && !synthetic ? `chat ${model}` : "chat",
      kind: "llm",
      ...(model && !synthetic ? { model } : {}),
      provider: provider(id),
      ...(at ? { input: messages.slice(0, at) } : {}),
      output: [{ role: "assistant", content, ...(stop ? { stop_reason: stop } : {}) }],
      ...(startAt !== undefined && endAt !== undefined && startAt <= endAt
        ? {
            start: startAt,
            timing: previousRec ? "start_from_previous_record" : "start_from_first_block",
          }
        : {}),
      ...(endAt !== undefined ? { end: endAt } : {}),
      ...(usage ? { usage } : {}),
      ...(apiError
        ? {
            error: {
              type: text(apiError.record.error) ?? "api_error",
              ...(said ? { message: said } : {}),
            },
          }
        : {}),
      attributes: {
        ...(id.startsWith("assistant:") ? {} : { "gen_ai.response.id": id }),
        ...(typeof callCost === "number" ? { "claude_code.cost_usd": callCost } : {}),
      },
      record: lines.length === 1 ? last.record : lines.map((rec) => rec.record),
      sequence: lines[0]!.position,
    });
    for (const rec of lines)
      for (const block of blocks(rec.message?.content)) {
        if (block.type !== "tool_use") continue;
        const callId = text(block.id);
        const name = text(block.name) ?? "tool";
        const answer = callId ? session.results.get(callId) : undefined;
        const server = mcpServer(name);
        const toolKey = callId ? `tool:${callId}` : `tool:${rec.key}:${name}`;
        const resultAt = answer?.rec.time;
        rows.push({
          traceKey,
          spanKey: toolKey,
          parentKey: agentKey,
          name: `execute_tool ${name}`,
          kind: "tool",
          tool: {
            name,
            ...(callId ? { callId } : {}),
            arguments: block.input ?? null,
            ...(answer ? { result: answer.block.content ?? null } : {}),
          },
          ...(answer?.block.is_error === true ? { error: {} } : {}),
          ...(rec.time !== undefined ? { start: rec.time } : {}),
          ...(resultAt !== undefined && (rec.time === undefined || resultAt >= rec.time)
            ? { end: resultAt }
            : {}),
          attributes: server ? { "mcp.server.name": server } : {},
          record: answer?.rec.record ?? rec.record,
          sequence: rec.position,
        });
        if (!callId) continue;
        for (const child of session.children.get(callId) ?? [])
          turnRows(
            child,
            traceKey,
            session,
            emit,
            { key: toolKey, call: session.calls.get(callId), callId },
            depth + 1,
          );
      }
  }

  // Compaction: the boundary, and the summary that replaced the conversation.
  for (const [index, rec] of turn.records.entries()) {
    if (!isCompaction(rec)) continue;
    const summary = turn.records.slice(index + 1).find(isCompactSummary);
    const metadata = compactMetadata(rec);
    const trigger = text(metadata?.trigger);
    const tokens = metadata?.preTokens ?? metadata?.pre_tokens;
    const times = [rec.time, summary?.time].filter((time): time is bigint => time !== undefined);
    const said = summary ? contentText(summary.message?.content) : undefined;
    rows.push({
      traceKey,
      spanKey: `compaction:${rec.key}`,
      parentKey: agentKey,
      name: "compaction",
      ...(said !== undefined ? { output: said } : {}),
      ...(times.length ? { start: times.reduce((a, b) => (a < b ? a : b)) } : {}),
      ...(times.length ? { end: times.reduce((a, b) => (a > b ? a : b)) } : {}),
      attributes: {
        ...(trigger ? { "claude_code.compaction.trigger": trigger } : {}),
        ...(typeof tokens === "number" ? { "claude_code.compaction.pre_tokens": tokens } : {}),
      },
      record: summary ? [rec.record, summary.record] : rec.record,
      sequence: rec.position,
    });
  }

  for (const row of rows) emit.row(row, first);
  for (const [item, rec] of events) emit.event(item, rec);
}

// --- The collector ---------------------------------------------------------------------------

/** Gathers every session's records across files and lines, then splits them into requests and
 * emits each as rows through the shared emitter. */
class ClaudeCodeCollector implements TraceCollector {
  readonly appliesKeys = true;
  private readonly sessions = new Map<string, Map<string, Rec>>();
  private readonly conflicts = new Map<string, string>();
  private seq = 0;

  constructor(private readonly keys: IdentityKeys) {}

  add(value: JsonObject, source: ConvertContext["source"]): void {
    const rec = recFields(value, {
      position: source.line ?? (source.index !== undefined ? source.index + 1 : 0),
      seq: this.seq++,
      digest: source.digest,
    });
    try {
      readRec(rec);
    } catch (error) {
      const failure = conversionFailure(error);
      if (!failure) throw error;
      // Kept in place so the request it falls in is refused, with the reason.
      rec.broken = failure.message;
    }
    // A session's transcript and its stream are read apart: each is the whole session.
    const session = `${rec.stream ? "stream" : "transcript"}:${rec.sessionId}`;
    let held = this.sessions.get(session);
    if (!held) this.sessions.set(session, (held = new Map()));
    const earlier = held.get(rec.key);
    if (!earlier) held.set(rec.key, rec);
    else if (canonicalJson(earlier.record) !== canonicalJson(rec.record))
      this.conflicts.set(rec.key, `record ${rec.key} appears with different content`);
  }

  finish(): { traces: ConvertedTrace[]; refused: Refusal[] } {
    const rows = new RowTraceCollector(FORMAT, this.keys);
    const refused: Refusal[] = [];
    for (const [session, held] of this.sessions) {
      const records = [...held.values()].sort((a, b) => a.seq - b.seq);
      this.sessions.delete(session);
      try {
        this.emitSession(records, held, rows, refused);
      } catch (error) {
        const failure = conversionFailure(error);
        if (!failure) throw error;
        refused.push({ reason: `session ${session.split(":")[1]}: ${failure.message}` });
      }
    }
    const finished = rows.finish();
    return { traces: finished.traces, refused: [...refused, ...finished.refused] };
  }

  private emitSession(
    records: Rec[],
    byKey: ReadonlyMap<string, Rec>,
    rows: RowTraceCollector,
    refused: Refusal[],
  ): void {
    // Threads: the main conversation, and each subagent's. A sidechain line without `agentId`
    // (Claude Code before subagent files) belongs to the subagent whose prompt its `parentUuid`
    // chain leads back to, since parallel subagents' lines interleave in one file.
    const roots = new Map<Rec, string>();
    const rootOf = (rec: Rec): string => {
      const path: Rec[] = [];
      let at: Rec | undefined = rec;
      let root = rec.key;
      while (at && path.length <= byKey.size) {
        const known = roots.get(at);
        if (known !== undefined) {
          root = known;
          break;
        }
        path.push(at);
        root = at.key;
        const parentUuid = text(at.record.parentUuid);
        const parent: Rec | undefined = parentUuid ? byKey.get(parentUuid) : undefined;
        at = parent?.thread === "sidechain" ? parent : undefined;
      }
      for (const visited of path) roots.set(visited, root);
      return root;
    };
    const threads = new Map<string, Rec[]>();
    for (const rec of records) {
      const thread = rec.thread === "sidechain" ? `chain:${rootOf(rec)}` : (rec.thread ?? "");
      const list = threads.get(thread) ?? [];
      list.push(rec);
      threads.set(thread, list);
    }
    const session: Session = { results: new Map(), calls: new Map(), children: new Map() };
    const turnsByThread = new Map<string, Turn[]>();
    for (const [thread, list] of threads) {
      const turns = turnsOf(list);
      turnsByThread.set(thread, turns);
      for (const turn of turns)
        for (const rec of turn.records)
          for (const block of blocks(rec.message?.content)) {
            const id = text(block.id) ?? text(block.tool_use_id);
            if (!id) continue;
            if (block.type === "tool_use" && rec.type === "assistant")
              session.calls.set(id, { block, turn });
            else if (
              block.type === "tool_result" &&
              rec.type === "user" &&
              !session.results.has(id)
            )
              session.results.set(id, { block, rec });
          }
    }
    // Subagent invocations, each under the call that started it.
    const linked = new Map<Turn, Turn>();
    const link = (callId: string, turn: Turn) => {
      const call = session.calls.get(callId);
      if (!call || linked.has(turn)) return;
      // Never beneath itself: a call inside the subagent, or inside one it started.
      for (let at: Turn | undefined = call.turn; at; at = linked.get(at)) if (at === turn) return;
      const list = session.children.get(callId) ?? [];
      list.push(turn);
      session.children.set(callId, list);
      linked.set(turn, call.turn);
    };
    const byAgent = new Map<string, string[]>();
    for (const [callId, result] of session.results) {
      const agentId = text(object(result.rec.record.toolUseResult)?.agentId);
      if (!agentId) continue;
      const list = byAgent.get(agentId) ?? [];
      list.push(callId);
      byAgent.set(agentId, list);
    }
    const promptCalls = new Map<string, string[]>();
    for (const [callId, call] of session.calls) {
      const input = object(call.block.input);
      for (const field of ["prompt", "message"]) {
        const said = text(input?.[field]);
        if (!said) continue;
        const list = promptCalls.get(said) ?? [];
        list.push(callId);
        promptCalls.set(said, list);
      }
    }
    for (const [thread, turns] of turnsByThread) {
      if (!thread) continue;
      if (thread.startsWith("tool:")) {
        for (const turn of turns) link(thread.slice(5), turn);
        continue;
      }
      const calls = thread.startsWith("agent:") ? (byAgent.get(thread.slice(6)) ?? []) : [];
      turns.forEach((turn, index) => {
        if (calls[index]) return link(calls[index], turn);
        const said = turn.prompt ? contentText(turn.prompt.message?.content) : undefined;
        const match = said
          ? promptCalls.get(said)?.find((id) => !session.children.has(id))
          : undefined;
        if (match) link(match, turn);
      });
    }
    // Each request with no parent is a trace, its subagents inside it.
    for (const turns of turnsByThread.values())
      for (const turn of turns) {
        if (linked.has(turn)) continue;
        const traceKey = `${turn.sessionId}:${turn.id}`;
        const problem = problemIn(
          turn,
          session,
          (rec) =>
            (rec.broken && `record ${rec.key}: ${rec.broken}`) || this.conflicts.get(rec.key),
        );
        // A trace's rows are checked whole before any is added, so a refused trace leaves none.
        const spans: [SpanRow, Rec][] = [];
        const events: [EventRow, Rec][] = [];
        try {
          if (problem) throw new ConversionError(problem);
          turnRows(turn, traceKey, session, {
            row: (row, rec) => spans.push([row, rec]),
            event: (event, rec) => events.push([event, rec]),
            repeated: 0,
          });
          for (const [item] of [...spans, ...events]) validateSource(item.record);
        } catch (error) {
          const failure = conversionFailure(error);
          if (!failure) throw error;
          refused.push({ traceId: rowTraceId(FORMAT, traceKey), reason: failure.message });
          continue;
        }
        for (const [row, rec] of spans) rows.add(row, rec.digest);
        for (const [event, rec] of events) rows.addEvent(event, rec.digest);
      }
  }
}

/** The first problem `check` finds in a request's records or in a subagent inside it. */
function problemIn(
  turn: Turn,
  session: Session,
  check: (rec: Rec) => string | undefined,
  depth = 0,
): string | undefined {
  if (depth > 64) return undefined;
  for (const rec of turn.records) {
    const found = check(rec);
    if (found) return found;
    for (const block of blocks(rec.message?.content)) {
      const id = block.type === "tool_use" ? text(block.id) : undefined;
      for (const child of (id ? session.children.get(id) : undefined) ?? []) {
        const inner = problemIn(child, session, check, depth + 1);
        if (inner) return inner;
      }
    }
  }
  return undefined;
}

export const claudeCode: ImportAdapter = {
  id: FORMAT,
  manifestFormat: "otlp_json",
  detect: (value) => isTranscriptRecord(value) || isStreamMessage(value),
  convert(value, context) {
    if (!isTranscriptRecord(value) && !isStreamMessage(value))
      throw new ConversionError("a record that is not a Claude Code session record");
    context.collector(() => new ClaudeCodeCollector(context.keys)).add(value, context.source);
  },
};

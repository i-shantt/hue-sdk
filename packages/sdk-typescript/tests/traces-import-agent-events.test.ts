import { afterEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Writable } from "node:stream";
import * as zlib from "node:zlib";
import { runTracesCommand } from "../src/cli/traces-import.js";
import type { TraceImportManifest } from "../src/cli/traces-import-convert.js";
import { importAdapters } from "../src/cli/import-formats/registry.js";

// Synthetic exports only (see fixtures/import-agent-events/README.md): invented ids, users and
// content in the shapes each vendor's SDK or API writes. Nothing leaves the machine.

const FIXTURES = join(import.meta.dir, "fixtures", "import-agent-events");
const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");
const derived = (format: string, key: string) => sha256(`${format}.trace:${key}`).slice(0, 32);

const directories: string[] = [];
afterEach(async () => {
  for (const directory of directories.splice(0))
    await rm(directory, { recursive: true, force: true });
});

async function scratch(files: Record<string, string> = {}): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), "hue-agent-events-"));
  directories.push(directory);
  for (const [name, text] of Object.entries(files)) {
    await mkdir(join(directory, name, ".."), { recursive: true });
    await writeFile(join(directory, name), text);
  }
  return directory;
}

const fixture = (name: string) => readFile(join(FIXTURES, name), "utf8");
const lines = (text: string) =>
  text
    .split("\n")
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line) as Record<string, any>);

/** Runs prepare, writing the bundle to a scratch directory unless `--out` names one. */
async function prepare(input: string, ...flags: string[]) {
  let stdout = "";
  let stderr = "";
  const sink = (append: (text: string) => void) =>
    new Writable({ write: (chunk, _encoding, done) => (append(String(chunk)), done()) });
  if (!flags.includes("--out")) flags.push("--out", join(await scratch(), "bundle"));
  const code = await runTracesCommand(["import", "prepare", input, "--json", ...flags], {
    stdout: sink((text) => (stdout += text)),
    stderr: sink((text) => (stderr += text)),
  });
  if (code !== 0) throw new Error(`prepare exited ${code}: ${stderr}`);
  return JSON.parse(stdout) as Record<string, any>;
}

interface Span {
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  name: string;
  startTimeUnixNano: string;
  endTimeUnixNano: string;
  attributes: { key: string; value: Record<string, any> }[];
  status: { code: number; message?: string };
}

async function bundle(report: Record<string, any>) {
  const directory = report.output_directory as string;
  const manifest = JSON.parse(
    await readFile(join(directory, "manifest.json"), "utf8"),
  ) as TraceImportManifest;
  const trace = (traceId: string) => {
    const found = manifest.traces.find((item) => item.trace_id === traceId);
    if (!found) throw new Error(`no trace ${traceId}`);
    return found;
  };
  const spans = async (traceId: string) => {
    const found: Span[] = [];
    for (const batch of trace(traceId).batches) {
      const body = await readFile(join(directory, `${traceId}.${batch.sha256}.json.gz`));
      const decoded = JSON.parse(zlib.gunzipSync(body).toString("utf8")) as {
        resourceSpans: { scopeSpans: { spans: Span[] }[] }[];
      };
      for (const group of decoded.resourceSpans)
        for (const scope of group.scopeSpans) found.push(...scope.spans);
    }
    return found;
  };
  return { manifest, trace, spans };
}

const attr = (span: Span, key: string) => span.attributes.find((item) => item.key === key)?.value;
const str = (span: Span, key: string) => attr(span, key)?.stringValue as string | undefined;
const json = (span: Span, key: string) => JSON.parse(str(span, key)!) as unknown;
const byName = (spans: Span[], name: string) => {
  const found = spans.find((span) => span.name === name);
  if (!found) throw new Error(`no span ${name} in ${spans.map((span) => span.name).join(", ")}`);
  return found;
};
const claims = (value: unknown) =>
  importAdapters.filter((adapter) => adapter.detect(value)).map((adapter) => adapter.id);

describe("format detection", () => {
  test("lets exactly one format claim each record of every agent-event fixture", async () => {
    const expected: Record<string, string> = {
      "openai-agents.jsonl": "openai_agents",
      "helicone-export.jsonl": "helicone",
      "openai-chat.jsonl": "openai_chat",
      "openai-responses.jsonl": "openai_responses",
      "anthropic-messages.jsonl": "anthropic_messages",
    };
    for (const [file, id] of Object.entries(expected))
      for (const record of lines(await fixture(file)))
        expect([file, claims(record)]).toEqual([file, [id]]);
    // A track payload is an array of events, each claimed on its own; a Query API page whole.
    const track = JSON.parse(await fixture("raindrop-track.json")) as unknown[];
    expect(claims(track)).toEqual([]);
    for (const event of track) expect(claims(event)).toEqual(["raindrop"]);
    const query = JSON.parse(await fixture("raindrop-query.json")) as Record<string, any>;
    expect(claims(query)).toEqual(["raindrop"]);
    // A traces answer whole, and each of its span rows alone.
    const traces = JSON.parse(await fixture("raindrop-traces.json")) as Record<string, any>;
    expect(claims(traces)).toEqual(["raindrop_spans"]);
    for (const row of traces.data) expect(claims(row)).toEqual(["raindrop_spans"]);
    expect(claims({ data: query.data[0] })).toEqual(["raindrop"]);
    // The ingest body an OpenAI Agents exporter posts, and a Helicone API answer.
    const agents = lines(await fixture("openai-agents.jsonl"));
    expect(claims({ data: agents })).toEqual(["openai_agents"]);
    const requests = lines(await fixture("helicone-export.jsonl"));
    expect(claims({ data: requests, error: null })).toEqual(["helicone"]);
    // A bare list of Responses items is one transcript; a list of Anthropic responses is not.
    const pair = lines(await fixture("openai-responses.jsonl"))[1]!;
    expect(claims(pair.input)).toEqual(["openai_responses"]);
    const anthropicResponse = lines(await fixture("anthropic-messages.jsonl"))[1]!;
    expect(claims([anthropicResponse, anthropicResponse])).toEqual([]);
    // Claude Code: conversation records are claude_code's; the lines beside them no format's.
    const claudeCode = [
      "claude-code-session/6f1c2b9e-3d4a-4e8b-9a1f-2c7d5e0b8a14.jsonl",
      "claude-code-session/6f1c2b9e-3d4a-4e8b-9a1f-2c7d5e0b8a14/subagents/agent-a1b2c3d4e5f60718.jsonl",
      "claude-agent-sdk-stream.jsonl",
    ];
    const conversation = new Set(["user", "assistant", "system", "result"]);
    for (const file of claudeCode)
      for (const record of lines(await fixture(file)))
        expect([file, record.uuid, claims(record)]).toEqual([
          file,
          record.uuid,
          conversation.has(record.type) ? ["claude_code"] : [],
        ]);
    // A transcript line's message is an Anthropic response; without `parentUuid` it is nothing.
    const line = lines(await fixture(claudeCode[0]!)).find((record) => record.uuid === "a-0010")!;
    expect(claims(line.message)).toEqual(["anthropic_messages"]);
    const { parentUuid: _parent, ...noParent } = line;
    expect(claims(noParent)).toEqual([]);
  });

  test("reads a conversation with nothing vendor-specific as OpenAI chat, and never claims another format's record", () => {
    const plain = {
      messages: [
        { role: "user", content: "Hi" },
        { role: "assistant", content: "Hello" },
      ],
    };
    expect(claims(plain)).toEqual(["openai_chat"]);
    expect(claims({ ...plain, system: "Be brief." })).toEqual(["anthropic_messages"]);
    expect(claims({ ...plain, max_tokens: 64 })).toEqual(["openai_chat"]);
    // Other formats' records: OTLP, a Langfuse page, ATIF, Braintrust rows, a Langfuse
    // observation whose input and output are Responses items.
    const responsesItems = [{ type: "message", role: "user", content: "Hi" }];
    for (const [value, id] of [
      [{ resourceSpans: [] }, "otlp_json"],
      [
        {
          data: [{ id: "o", traceId: "t", type: "GENERATION", startTime: "2026-01-01T00:00:00Z" }],
        },
        "langfuse_observations",
      ],
      [{ schema_version: "ATIF-v1.7", session_id: "s", steps: [] }, "atif"],
      [
        { span_id: "a", root_span_id: "b", input: responsesItems, output: responsesItems },
        "braintrust",
      ],
    ] as const)
      expect(claims(value)).toEqual([id]);
    expect(
      claims({
        id: "o",
        traceId: "t",
        type: "GENERATION",
        input: responsesItems,
        output: responsesItems,
      }),
    ).toEqual([]);
    // Another tool's trace object with Responses items as its input and output.
    const traceObject = { id: "t", timestamp: "2026-01-01T00:00:00Z" };
    expect(claims({ ...traceObject, input: responsesItems, output: responsesItems })).toEqual([]);
    expect(claims({ model: "gpt-5", input: responsesItems })).toEqual(["openai_responses"]);
  });
});

describe("OpenAI Agents SDK", () => {
  const TRACE = "trace_0f3c5a8e9b1d4c7aa2e6f8b0c4d2e1a9";
  const traceId = derived("openai_agents", TRACE);

  test("reads a processor's trace and span records as one trace under the GenAI conventions", async () => {
    const text = await fixture("openai-agents.jsonl");
    const root = await scratch({
      "spans.jsonl": text,
      // The ingest body the SDK's exporter posts holds the same records.
      "ingest/body.json": JSON.stringify({ data: lines(text) }),
    });
    const report = await prepare(join(root, "spans.jsonl"), "--out", join(root, "a"));
    const ingest = await prepare(join(root, "ingest", "body.json"), "--out", join(root, "b"));
    expect(report.formats).toEqual({ openai_agents: 1 });
    expect(report.source.formats).toEqual(["otlp_json"]);
    expect(report.totals).toMatchObject({ traces: 1, spans: 7 });
    expect(report.traces.timing).toEqual({ end_from_children: 1, start_from_trace: 1 });
    const { trace, spans } = await bundle(report);
    const copy = await bundle(ingest);
    expect(copy.trace(traceId).batches).toEqual(trace(traceId).batches);

    // The trace record is the root, the end user and conversation on it.
    expect(trace(traceId).identity).toEqual({ user: "customer-3307", session: "thread_5d1e8a" });
    const all = await spans(traceId);
    const workflow = all.find((span) => span.parentSpanId === undefined)!;
    expect(workflow.name).toBe("Order support");
    expect(str(workflow, "user.id")).toBe("customer-3307");
    expect(str(workflow, "gen_ai.conversation.id")).toBe("thread_5d1e8a");
    expect(str(workflow, "hue.import.original_trace_id")).toBe(TRACE);
    expect(str(workflow, "hue.import.timing")).toBe("start_from_trace; end_from_children");
    expect(workflow.startTimeUnixNano).toBe("1792504991401220000");
    expect(workflow.endTimeUnixNano).toBe("1792504994120774000");

    const agent = all.find((span) => str(span, "gen_ai.operation.name") === "invoke_agent")!;
    expect(agent.parentSpanId).toBe(workflow.spanId);
    expect(str(agent, "gen_ai.agent.name")).toBe("Order support");
    expect(str(agent, "hue.import.original_span_id")).toBe("span_5b2e9c1d7a4f8e3b6c0d2a1f");
    expect(attr(agent, "user.id")).toBeUndefined();

    // The model call: messages, model and usage; its microsecond instants kept exactly.
    const generation = byName(all, "generation");
    expect(generation.parentSpanId).toBe(agent.spanId);
    expect(generation.startTimeUnixNano).toBe("1792504991512330000");
    expect(str(generation, "gen_ai.operation.name")).toBe("chat");
    expect(str(generation, "gen_ai.request.model")).toBe("gpt-4.1-mini");
    expect(json(generation, "gen_ai.input.messages")).toEqual([
      { role: "system", parts: [{ type: "text", content: "You answer questions about orders." }] },
      { role: "user", parts: [{ type: "text", content: "Where is order 12?" }] },
    ]);
    expect(json(generation, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [
          { type: "tool_call", id: "call_order_12", name: "lookup_order", arguments: { id: 12 } },
        ],
      },
    ]);
    expect(attr(generation, "gen_ai.usage.input_tokens")).toEqual({ intValue: "182" });
    expect(attr(generation, "gen_ai.usage.output_tokens")).toEqual({ intValue: "21" });
    expect(attr(generation, "gen_ai.usage.cache_read.input_tokens")).toEqual({ intValue: "64" });

    // The tool call, its arguments parsed and its result as the SDK wrote it.
    const tool = byName(all, "lookup_order");
    expect(str(tool, "gen_ai.operation.name")).toBe("execute_tool");
    expect(str(tool, "gen_ai.tool.name")).toBe("lookup_order");
    expect(json(tool, "gen_ai.tool.call.arguments")).toEqual({ id: 12 });
    expect(json(tool, "gen_ai.tool.call.result")).toBe("{'status': 'shipped', 'eta': 'tomorrow'}");

    // A Responses call exports only its id and usage; a failed handoff is an error.
    const response = byName(all, "response");
    expect(str(response, "gen_ai.response.id")).toBe("resp_68f6c1d2e3a4b5c6");
    expect(attr(response, "gen_ai.usage.input_tokens")).toEqual({ intValue: "240" });
    const handoff = byName(all, "handoff");
    expect(handoff.status).toEqual({ code: 2, message: "Handoff target is unavailable" });
    expect(attr(handoff, "gen_ai.operation.name")).toBeUndefined();
    expect(str(handoff, "openai_agents.handoff.to_agent")).toBe("Billing");
    expect(json(byName(all, "no_payment_details"), "hue.import.source_record")).toEqual(
      lines(text)[1],
    );
  });

  test("leaves top-level spans as roots without their trace record, reads a span's ended copy, and refuses only a malformed span's trace", async () => {
    const records = lines(await fixture("openai-agents.jsonl")).slice(1);
    const other = "trace_" + "ab".repeat(16);
    // A processor that also writes each span when it starts: the copy without `ended_at` loses.
    const started = { ...records[1], ended_at: null, span_data: { type: "generation" } };
    const root = await scratch({
      "spans.jsonl": [
        started,
        ...records,
        { ...records[0], id: "span_broken", trace_id: other, span_data: "generation" },
        { ...records[1], id: "span_sibling", trace_id: other },
      ]
        .map((record) => JSON.stringify(record))
        .join("\n"),
    });
    const report = await prepare(join(root, "spans.jsonl"));
    expect(report.totals.traces).toBe(1);
    expect(report.traces.refused).toEqual([
      {
        file: "spans.jsonl",
        line: 8,
        trace_id: derived("openai_agents", other),
        reason: "span_data has no type",
      },
    ]);
    const { trace, spans } = await bundle(report);
    // No trace record: no workflow span, no user; the agent span is a root naming the trace.
    expect(trace(traceId).identity).toBeUndefined();
    const roots = (await spans(traceId)).filter((span) => span.parentSpanId === undefined);
    expect(roots.map((span) => span.name).sort()).toEqual(["Order support", "no_payment_details"]);
    for (const span of roots) expect(str(span, "hue.import.original_parent_span_id")).toBe(TRACE);
    expect(report.traces.without_identity).toBe(1);
    const generation = byName(await spans(traceId), "generation");
    expect(generation.endTimeUnixNano).toBe("1792504992904518000");
    expect(str(generation, "gen_ai.request.model")).toBe("gpt-4.1-mini");
  });
});

describe("Raindrop", () => {
  test("reads a track payload as one trace per event, its user and conversation on the root", async () => {
    const report = await prepare(join(FIXTURES, "raindrop-track.json"));
    expect(report.formats).toEqual({ raindrop: 1 });
    // The analytics event is reported on its own; the agent turn imports.
    expect(report.traces.refused).toEqual([
      {
        file: "raindrop-track.json",
        record: 2,
        reason: "a Raindrop event without ai_data records no agent turn",
      },
    ]);
    const traceId = derived("raindrop", "turn_7731");
    const { trace, spans } = await bundle(report);
    expect(trace(traceId).identity).toEqual({ user: "customer-3307", session: "thread_5d1e8a" });
    const all = await spans(traceId);
    const event = byName(all, "order_question");
    expect(event.parentSpanId).toBeUndefined();
    expect(event.startTimeUnixNano).toBe("1792509604118000000");
    expect(str(event, "gen_ai.operation.name")).toBe("invoke_agent");
    expect(str(event, "gen_ai.request.model")).toBe("gpt-4.1-mini");
    expect(str(event, "user.id")).toBe("customer-3307");
    expect(json(event, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "Where is order 12?" }] },
    ]);
    expect(json(event, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [{ type: "text", content: "Order 12 shipped and arrives tomorrow." }],
      },
    ]);
    expect(json(event, "raindrop.properties")).toEqual({
      agent: "order-support",
      release: "2026.10.2",
    });

    const lookup = byName(all, "lookup_order");
    expect(lookup.parentSpanId).toBe(event.spanId);
    expect(str(lookup, "gen_ai.tool.call.id")).toBe("call_1");
    expect(json(lookup, "gen_ai.tool.call.arguments")).toEqual({ id: 12 });
    expect(json(lookup, "gen_ai.tool.call.result")).toEqual({ status: "shipped", eta: "tomorrow" });
    expect(attr(lookup, "user.id")).toBeUndefined();
    // A tool call records no instant: it starts with its event, and says so.
    expect(str(lookup, "hue.import.timing")).toBe("start_from_parent; end_at_start");
    const notify = byName(all, "notify_customer");
    expect(notify.status).toEqual({ code: 2, message: "mail service timed out after 5s" });
  });

  test("reads a Query API page with tool call timing, and refuses only a malformed event's trace", async () => {
    const page = JSON.parse(await fixture("raindrop-query.json")) as Record<string, any>;
    const broken = { ...page.data[0], id: "evt_broken", tool_calls: { tool_name: "x" } };
    const untimed = {
      event_id: "evt_untimed",
      user_id: 41,
      event: "chat",
      ai_data: { input: "Hi", output: "Hello" },
    };
    const root = await scratch({
      "page.json": JSON.stringify({ ...page, data: [...page.data, broken] }),
      // The same turn sent while pending, then finished: the finished copy is read.
      "untimed.jsonl": [
        { ...untimed, is_pending: true, ai_data: { input: "Hi" } },
        untimed,
        { ...untimed, event_id: "evt_untimed_2" },
      ]
        .map((event) => JSON.stringify(event))
        .join("\n"),
    });
    const report = await prepare(root);
    expect(report.totals.traces).toBe(3);
    expect(report.traces.refused).toEqual([
      {
        file: "page.json",
        trace_id: derived("raindrop", "evt_broken"),
        reason: "record 2: tool_calls is not a list",
      },
    ]);
    const { trace, spans } = await bundle(report);
    const traceId = derived("raindrop", "evt_q_4410");
    expect(trace(traceId).identity).toEqual({ user: "customer-5120", session: "conv_91c2" });
    const [event, refund] = await spans(traceId);
    expect(event!.name).toBe("refund_request");
    expect(refund!.name).toBe("refund_charge");
    // Raindrop's own span id is an OpenTelemetry id and is kept.
    expect(refund!.spanId).toBe("8a3f1c9e2b7d4a60");
    expect(refund!.startTimeUnixNano).toBe("1792401175900000000");
    expect(refund!.endTimeUnixNano).toBe("1792401176312500000");
    expect(json(event!, "raindrop.topics")).toEqual(["billing"]);
    // An event with no timestamp is placed by the untimed rule; a numeric user id is read.
    const quiet = await spans(derived("raindrop", "evt_untimed"));
    expect(quiet[0]!.startTimeUnixNano).toBe("946684800000000000");
    expect(json(quiet[0]!, "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "text", content: "Hello" }] },
    ]);
    expect(trace(derived("raindrop", "evt_untimed")).identity).toEqual({ user: "41" });
    expect(report.traces.timing).toMatchObject({ untimed_trace: 2 });
  });
});

describe("Raindrop span rows", () => {
  test("reads a traces answer as one trace of spans: content, tool calls, tokens and the user", async () => {
    const report = await prepare(join(FIXTURES, "raindrop-traces.json"));
    expect(report.formats).toEqual({ raindrop_spans: 1 });
    expect(report.traces.timing).toEqual({ end_from_duration: 1 });
    const traceId = "4bf92f3577b34da6a3ce929d0e0e4736";
    const { trace, spans } = await bundle(report);
    expect(trace(traceId).identity).toEqual({ user: "customer-3307", session: "convo-2c7e91" });
    const emitted = await spans(traceId);
    const root = byName(emitted, "support.reply");
    expect(root.spanId).toBe("00f067aa0ba902b7");
    expect(str(root, "user.id")).toBe("customer-3307");
    expect(str(root, "traceloop.association.properties.event_id")).toBe("turn_1842");
    const llm = byName(emitted, "ai.generateText");
    expect(llm.startTimeUnixNano).toBe("1792317601200000000");
    expect(str(llm, "gen_ai.operation.name")).toBe("chat");
    expect(str(llm, "gen_ai.request.model")).toBe("gpt-4.1-mini");
    expect(str(llm, "gen_ai.provider.name")).toBe("openai");
    expect(attr(llm, "gen_ai.usage.input_tokens")).toEqual({ intValue: "96" });
    expect(json(llm, "gen_ai.input.messages")).toEqual([
      { role: "system", parts: [{ type: "text", content: "You answer questions about orders." }] },
      { role: "user", parts: [{ type: "text", content: "Where is order 12?" }] },
    ]);
    const tool = byName(emitted, "lookup_order");
    expect(str(tool, "gen_ai.operation.name")).toBe("execute_tool");
    expect(json(tool, "gen_ai.tool.call.arguments")).toEqual({
      id: 12,
      account: "account-acted-on",
    });
    expect(json(tool, "gen_ai.tool.call.result")).toEqual({ status: "shipped" });
    expect(tool.status.code).toBe(2);
    expect(tool.endTimeUnixNano).toBe("1792317601620000000");
    expect(attr(tool, "user.id")).toBeUndefined();
  });

  test("--user-key decides the user over one the spans record, a user or none", async () => {
    const answer = JSON.parse(await fixture("raindrop-traces.json")) as Record<string, any>;
    const [root, llm, tool] = answer.data as Record<string, any>[];
    const recorded = {
      "user.id": "old-user",
      "traceloop.association.properties.user_id": "old-user",
    };
    const rows = (customers: string[]) => [
      ...customers.map((customer, index) => ({
        ...root,
        span_id: `00f067aa0ba902b${index}`,
        attributes: { ...root!.attributes, ...recorded, "app.customer_id": customer },
      })),
      {
        ...llm,
        parent_span_id: "00f067aa0ba902b0",
        attributes: { ...llm!.attributes, ...recorded },
      },
      { ...tool, attributes: { ...tool!.attributes, ...recorded } },
    ];
    const traceId = "4bf92f3577b34da6a3ce929d0e0e4736";
    const userIds = (spans: Span[]) =>
      spans.flatMap((span) =>
        span.attributes
          .filter((item) => item.key === "user.id" || item.key.endsWith(".user_id"))
          .map((item) => `${span.name}:${item.key}=${item.value.stringValue}`),
      );

    const one = await prepare(
      await scratch({ "traces.json": JSON.stringify({ data: rows(["new-user"]) }) }),
      "--user-key",
      "app.customer_id",
    );
    const named = await bundle(one);
    expect(named.trace(traceId).identity).toEqual({ user: "new-user", session: "convo-2c7e91" });
    expect(userIds(await named.spans(traceId))).toEqual(["support.reply:user.id=new-user"]);

    // Two roots that name different customers name nobody, whatever the spans record.
    const two = await prepare(
      await scratch({ "traces.json": JSON.stringify({ data: rows(["new-user", "other-user"]) }) }),
      "--user-key",
      "app.customer_id",
    );
    const unnamed = await bundle(two);
    expect(unnamed.trace(traceId).identity).toEqual({ session: "convo-2c7e91" });
    expect(userIds(await unnamed.spans(traceId))).toEqual([]);

    // Hue passes over `user.id` beside Claude Code's `user.account_uuid`: the key's user is
    // written where Hue reads it.
    const installation = rows(["new-user"]);
    installation[0]!.attributes["user.account_uuid"] = "account-1";
    const claude = await bundle(
      await prepare(
        await scratch({ "traces.json": JSON.stringify({ data: installation }) }),
        "--user-key",
        "app.customer_id",
      ),
    );
    expect(claude.trace(traceId).identity).toEqual({ user: "new-user", session: "convo-2c7e91" });
    const reply = byName(await claude.spans(traceId), "support.reply");
    expect(str(reply, "enduser.id")).toBe("new-user");
    expect(str(reply, "user.account_uuid")).toBe("account-1");
  });
});

describe("Helicone", () => {
  test("groups a session's requests into one trace of model calls and reads the user", async () => {
    const report = await prepare(join(FIXTURES, "helicone-export.jsonl"));
    expect(report.formats).toEqual({ helicone: 2 });
    expect(report.traces.timing).toEqual({ end_from_latency: 1 });
    const { trace, spans } = await bundle(report);
    const session = derived("helicone", "sess-2c7e91");
    expect(trace(session).identity).toEqual({ user: "customer-3307", session: "sess-2c7e91" });
    const [lookup, answer] = await spans(session);
    for (const span of [lookup!, answer!]) {
      expect(span.parentSpanId).toBeUndefined();
      expect(str(span, "user.id")).toBe("customer-3307");
      expect(str(span, "gen_ai.provider.name")).toBe("openai");
    }
    expect(lookup!.startTimeUnixNano).toBe("1792317601120000000");
    expect(lookup!.endTimeUnixNano).toBe("1792317602044000000");
    expect(str(lookup!, "gen_ai.operation.name")).toBe("chat");
    expect(str(lookup!, "gen_ai.request.model")).toBe("gpt-4.1-mini");
    expect(str(lookup!, "helicone.session.path")).toBe("/support/lookup");
    expect(json(lookup!, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [{ type: "tool_call", id: "call_1", name: "lookup_order", arguments: { id: 12 } }],
        finish_reason: "tool_calls",
      },
    ]);
    expect(attr(lookup!, "gen_ai.usage.input_tokens")).toEqual({ intValue: "96" });
    expect(attr(lookup!, "gen_ai.usage.cache_read.input_tokens")).toEqual({ intValue: "32" });
    expect(str(lookup!, "hue.import.original_span_id")).toBe(
      "6c1f2a9e-3b7d-4e8a-9f0c-1d2e3f4a5b6c",
    );

    // A request with no session is a trace of its own; with no response time it ends after its
    // recorded latency.
    const single = derived("helicone", "8e3b4c1a-5d9f-4a0c-9b2e-3f4a5b6c7d8e");
    expect(trace(single).identity).toEqual({ user: "customer-5120" });
    const [draft] = await spans(single);
    expect(draft!.endTimeUnixNano).toBe("1792323001200000000");
    expect(str(draft!, "hue.import.timing")).toBe("end_from_latency");
    expect(json(draft!, "gen_ai.system_instructions")).toEqual([
      { type: "text", content: "You draft short replies." },
    ]);
    // `helicone_user` is the Helicone account, never the end user.
    expect(str(draft!, "user.id")).toBe("customer-5120");
  });

  test("counts tokens as the GenAI conventions do, finds embeddings by target_url and marks experiments", async () => {
    const [, , anthropic] = lines(await fixture("helicone-export.jsonl"));
    const cached = {
      ...anthropic!,
      request_id: "b16e7f4d-8a2c-4d3f-9e5b-6c7d8e9f0a1b",
      // Helicone stores Anthropic's input without the cache reads and writes beside it.
      prompt_tokens: 10,
      prompt_cache_read_tokens: 1000,
      prompt_cache_write_tokens: 200,
      completion_tokens: 30,
      reasoning_tokens: 12,
    };
    const embedding = {
      ...anthropic!,
      request_id: "c27f8a5e-9b3d-4e4a-8f6c-7d8e9f0a1b2c",
      target_url: "https://api.example.test/v1/embeddings",
      request_body: { model: "text-embedding-3-small", input: "order 12" },
      response_body: { object: "list", data: [] },
    };
    const experiment = {
      ...anthropic!,
      request_id: "d3809b6f-0c4e-4f5b-9a7d-8e9f0a1b2c3d",
      request_properties: { "helicone-experiment-id": "exp-1" },
    };
    const judged = {
      ...anthropic!,
      request_id: "e491ac70-1d5f-4a6c-8b8e-9f0a1b2c3d4e",
      request_properties: { "Helicone-Evaluator": "helpfulness" },
    };
    const root = await scratch({
      "requests.jsonl": [cached, embedding, experiment, judged]
        .map((record) => JSON.stringify(record))
        .join("\n"),
    });
    const report = await prepare(root);
    const { trace, spans } = await bundle(report);
    const [counted] = await spans(derived("helicone", cached.request_id));
    expect(attr(counted!, "gen_ai.usage.input_tokens")).toEqual({ intValue: "1210" });
    expect(attr(counted!, "gen_ai.usage.output_tokens")).toEqual({ intValue: "42" });
    expect(attr(counted!, "gen_ai.usage.cache_read.input_tokens")).toEqual({ intValue: "1000" });
    expect(attr(counted!, "gen_ai.usage.reasoning.output_tokens")).toEqual({ intValue: "12" });
    const [embedded] = await spans(derived("helicone", embedding.request_id));
    expect(str(embedded!, "gen_ai.operation.name")).toBe("embeddings");
    expect(str(embedded!, "helicone.request.path")).toBe("/v1/embeddings");
    expect(attr(embedded!, "gen_ai.input.messages")).toBeUndefined();
    // Helicone's experiments and evaluators, whatever the case of the property, never feed a
    // user's World.
    for (const record of [experiment, judged])
      expect(trace(derived("helicone", record.request_id)).origin).toBe("evaluation");
    expect(trace(derived("helicone", cached.request_id)).origin).toBe("unknown");
  });

  test("keeps a request's latest export, marks a failed one, and refuses only a malformed request's trace", async () => {
    const [first, second, third] = lines(await fixture("helicone-export.jsonl"));
    const failed = {
      ...third!,
      request_id: "9f4c5d2b-6e0a-4b1d-8c3f-4a5b6c7d8e9f",
      response_status: 429,
      response_body: { error: { message: "Rate limit reached", type: "rate_limit_error" } },
    };
    const broken = {
      ...third!,
      request_id: "a05d6e3c-7f1b-4c2e-9d4a-5b6c7d8e9f0a",
      request_created_at: "yesterday",
    };
    const root = await scratch({
      "old.jsonl": [first, second].map((record) => JSON.stringify(record)).join("\n"),
      "new.jsonl": [
        { ...second!, response_body: { choices: [] }, updated_at: "2026-10-18T10:05:00.000Z" },
        failed,
        broken,
      ]
        .map((record) => JSON.stringify(record))
        .join("\n"),
    });
    const report = await prepare(root);
    expect(report.traces.refused).toEqual([
      {
        file: "new.jsonl",
        line: 3,
        trace_id: derived("helicone", broken.request_id),
        reason: "Invalid source timestamp",
      },
    ]);
    const { spans } = await bundle(report);
    const [, latest] = await spans(derived("helicone", "sess-2c7e91"));
    expect(json(latest!, "hue.import.source_record")).toMatchObject({
      updated_at: "2026-10-18T10:05:00.000Z",
    });
    const [limited] = await spans(derived("helicone", failed.request_id));
    expect(limited!.status).toEqual({ code: 2, message: "Rate limit reached" });
    expect(str(limited!, "error.type")).toBe("429");
  });
});

describe("chat transcripts", () => {
  test("reads an OpenAI chat line as an agent, a model span per turn and paired tool calls", async () => {
    const report = await prepare(join(FIXTURES, "openai-chat.jsonl"));
    expect(report.formats).toEqual({ openai_chat: 2 });
    expect(report.traces.without_identity).toBe(1);
    expect(report.traces.timing).toEqual({
      end_at_start: 2,
      end_from_children: 2,
      untimed_trace: 2,
    });
    const [line] = lines(await fixture("openai-chat.jsonl"));
    const content = sha256(canonical(line));
    const traceId = derived("openai_chat", content);
    const { trace, spans } = await bundle(report);
    expect(trace(traceId).identity).toEqual({ user: "customer-3307" });
    const all = await spans(traceId);
    expect(all.map((span) => [span.name, str(span, "hue.import.original_span_id")])).toEqual([
      ["invoke_agent", "agent"],
      ["chat gpt-4.1-mini", "turn-1"],
      ["execute_tool lookup_order", "turn-1.tool-1"],
      ["chat gpt-4.1-mini", "turn-2"],
      ["chat gpt-4.1-mini", "turn-3"],
    ]);
    const [agent, first, tool, second] = all;
    expect(str(agent!, "hue.import.original_trace_id")).toBe(content);
    expect(json(agent!, "hue.import.source_record")).toEqual(line);
    expect(str(agent!, "user.id")).toBe("customer-3307");
    expect(json(agent!, "gen_ai.tool.definitions")).toEqual(line!.tools);
    // No instants: 2000-01-01, a millisecond per span in conversation order.
    expect(all.map((span) => span.startTimeUnixNano)).toEqual(
      [0, 1, 2, 3, 4].map((ms) => String(946_684_800_000_000_000n + BigInt(ms) * 1_000_000n)),
    );
    expect(str(first!, "hue.import.timing")).toBe("untimed_trace; end_at_start");
    expect(json(first!, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [{ type: "tool_call", id: "call_1", name: "lookup_order", arguments: { id: 12 } }],
      },
    ]);
    expect(str(tool!, "gen_ai.tool.call.id")).toBe("call_1");
    expect(json(tool!, "gen_ai.tool.call.result")).toBe('{"status":"shipped","eta":"tomorrow"}');
    expect(tool!.parentSpanId).toBe(agent!.spanId);
    // The second turn's input is the conversation so far, the tool's answer included.
    expect((json(second!, "gen_ai.input.messages") as unknown[]).length).toBe(4);
  });

  test("reads Anthropic requests and responses: system, failed tool results, cache usage", async () => {
    const report = await prepare(join(FIXTURES, "anthropic-messages.jsonl"));
    expect(report.formats).toEqual({ anthropic_messages: 2 });
    const [request, response] = lines(await fixture("anthropic-messages.jsonl"));
    const { trace, spans } = await bundle(report);
    const requestId = derived("anthropic_messages", sha256(canonical(request)));
    expect(trace(requestId).identity).toEqual({ user: "customer-5120" });
    const [agent, turn, found, missing, answer] = await spans(requestId);
    expect(json(agent!, "gen_ai.system_instructions")).toEqual([
      { type: "text", content: "You help with orders." },
    ]);
    expect(json(turn!, "gen_ai.output.messages")).toMatchObject([
      {
        role: "assistant",
        parts: [{ type: "text" }, { type: "tool_call" }, { type: "tool_call" }],
      },
    ]);
    expect(found!.status).toEqual({ code: 0 });
    expect(json(found!, "gen_ai.tool.call.result")).toBe("shipped");
    expect(missing!.status).toEqual({ code: 2 });
    expect(str(missing!, "gen_ai.tool.call.id")).toBe("toolu_41");
    expect(answer!.name).toBe("chat claude-sonnet-4-5");

    // A response names its own trace; Anthropic's input count gains its cached tokens back.
    const responseId = derived("anthropic_messages", response!.id as string);
    expect(trace(responseId).identity).toBeUndefined();
    const [, reply] = await spans(responseId);
    expect(str(reply!, "gen_ai.response.model")).toBe("claude-sonnet-4-5-20250929");
    expect(attr(reply!, "gen_ai.usage.input_tokens")).toEqual({ intValue: "252" });
    expect(attr(reply!, "gen_ai.usage.cache_read.input_tokens")).toEqual({ intValue: "200" });
    expect(attr(reply!, "gen_ai.usage.cache_write.input_tokens")).toEqual({ intValue: "40" });
    expect(json(reply!, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [
          { type: "reasoning", content: "The customer wants a summary." },
          { type: "text", content: "Your refund was issued." },
        ],
        finish_reason: "end_turn",
      },
    ]);
  });

  test("reads Responses objects and requests: created_at, conversation, hosted tools, usage", async () => {
    const report = await prepare(join(FIXTURES, "openai-responses.jsonl"));
    expect(report.formats).toEqual({ openai_responses: 2 });
    const [object, pair] = lines(await fixture("openai-responses.jsonl"));
    const { trace, spans } = await bundle(report);
    const objectId = derived("openai_responses", object!.id as string);
    expect(trace(objectId).identity).toEqual({
      user: "customer-3307",
      session: "conv_68f6a0b1c2d3",
    });
    const reply = (await spans(objectId)).find((span) => span.name.startsWith("chat"))!;
    expect(reply.startTimeUnixNano).toBe("1760973791000000000");
    expect(attr(reply, "gen_ai.usage.cache_read.input_tokens")).toEqual({ intValue: "128" });
    expect(attr(reply, "gen_ai.usage.reasoning.output_tokens")).toEqual({ intValue: "24" });
    expect(json(reply, "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "reasoning", content: "The order lookup succeeded." }] },
      { role: "assistant", parts: [object!.output[1]] },
      { role: "assistant", parts: [{ type: "text", content: "Order 12 has shipped." }] },
    ]);

    const pairId = derived("openai_responses", sha256(canonical(pair)));
    const [, turn, cancel, answer] = await spans(pairId);
    expect(str(turn!, "gen_ai.request.model")).toBe("gpt-4.1-mini");
    expect(json(cancel!, "gen_ai.tool.call.arguments")).toEqual({ id: 40 });
    expect(json(cancel!, "gen_ai.tool.call.result")).toBe('{"cancelled":true}');
    expect(attr(answer!, "gen_ai.usage.input_tokens")).toEqual({ intValue: "90" });
    expect(attr(answer!, "gen_ai.response.model")).toBeUndefined();
  });

  test("reads a Responses request logged alone, and one whose input is untyped messages", async () => {
    const alone = { model: "gpt-4.1-mini", input: "Hello" };
    const untyped = {
      model: "gpt-4.1-mini",
      input: [{ role: "user", content: "Where is order 12?" }],
      output: [
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "It has shipped." }],
        },
      ],
    };
    expect(claims(alone)).toEqual(["openai_responses"]);
    expect(claims(untyped)).toEqual(["openai_responses"]);
    const report = await prepare(
      await scratch({ "requests.jsonl": `${JSON.stringify(alone)}\n${JSON.stringify(untyped)}` }),
    );
    expect(report.formats).toEqual({ openai_responses: 2 });
    const { spans } = await bundle(report);
    // The request without its response: what it sent, and no model call.
    const sent = await spans(derived("openai_responses", sha256(canonical(alone))));
    expect(sent.map((span) => span.name)).toEqual(["invoke_agent"]);
    expect(json(sent[0]!, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "Hello" }] },
    ]);
    expect(attr(sent[0]!, "gen_ai.output.messages")).toBeUndefined();
    const [, reply] = await spans(derived("openai_responses", sha256(canonical(untyped))));
    expect(reply!.name).toBe("chat gpt-4.1-mini");
    expect(json(reply!, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "Where is order 12?" }] },
    ]);
    expect(json(reply!, "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "text", content: "It has shipped." }] },
    ]);
  });

  test("refuses only a malformed transcript, reads one copy of a repeated one, and takes --user-key", async () => {
    const [line] = lines(await fixture("openai-chat.jsonl"));
    const anonymous = {
      ...line,
      safety_identifier: undefined,
      metadata: { customer: "customer-9" },
    };
    const broken = { messages: [{ role: "user", content: "Hi" }, { content: "no role" }] };
    const root = await scratch({
      "a.jsonl": [anonymous, broken].map((record) => JSON.stringify(record)).join("\n"),
      "copy/a.jsonl": JSON.stringify(anonymous),
    });
    const report = await prepare(root, "--user-key", "$.metadata.customer");
    expect(report.totals.traces).toBe(1);
    expect(report.files.supported).toEqual([
      { file: "a.jsonl", format: "openai_chat", traces: 1 },
      { file: "copy/a.jsonl", format: "openai_chat", traces: 1 },
    ]);
    expect(report.traces.refused).toEqual([
      {
        file: "a.jsonl",
        line: 2,
        trace_id: derived("openai_chat", sha256(canonical(broken))),
        reason: "message 2 is not a chat message",
      },
    ]);
    const traceId = derived(
      "openai_chat",
      sha256(canonical(JSON.parse(JSON.stringify(anonymous)))),
    );
    const { trace, spans } = await bundle(report);
    expect(trace(traceId).identity).toEqual({ user: "customer-9" });
    const [agent] = await spans(traceId);
    expect(str(agent!, "user.id")).toBe("customer-9");
  });

  test("refuses a transcript whose turns together repeat more than 64 MiB of conversation", async () => {
    const conversation = (turns: number, text: string) => ({
      messages: Array.from({ length: turns }, (_, turn) => [
        { role: "user", content: `${turn} ${text}` },
        { role: "assistant", content: `${turn} ${text}` },
      ]).flat(),
    });
    // 300 turns of 1,000 characters: each turn's span holds the conversation before it, about
    // 90 MB together from a file of 600 KB.
    const long = conversation(300, "x".repeat(1000));
    const short = conversation(2, "hello");
    // 10,000 short turns: refused from their sizes alone, before a hundred million copies.
    const many = conversation(10_000, "hi");
    const root = await scratch({
      "chats.jsonl": [long, short, many].map((record) => JSON.stringify(record)).join("\n"),
    });
    const started = performance.now();
    const report = await prepare(root);
    expect(performance.now() - started).toBeLessThan(10_000);
    const reason =
      "a transcript whose turns together repeat more than 67108864 bytes of conversation";
    expect(report.traces.refused).toEqual([
      {
        file: "chats.jsonl",
        line: 1,
        trace_id: derived("openai_chat", sha256(canonical(long))),
        reason,
      },
      {
        file: "chats.jsonl",
        line: 3,
        trace_id: derived("openai_chat", sha256(canonical(many))),
        reason,
      },
    ]);
    expect(report.totals.traces).toBe(1);
  });

  test("keeps each tool call's own block and gives each result to one call", async () => {
    const calls = 300;
    // Parallel calls in one message, their results in the next.
    const parallel: Record<string, any> = {
      messages: [
        { role: "user", content: "Look up every order." },
        {
          role: "assistant",
          content: Array.from({ length: calls }, (_, call) => ({
            type: "tool_use",
            id: `toolu_${call}`,
            name: "lookup_order",
            input: { id: call },
          })),
        },
        {
          role: "user",
          content: Array.from({ length: calls }, (_, call) => ({
            type: "tool_result",
            tool_use_id: `toolu_${call}`,
            content: `order ${call} shipped`,
          })),
        },
      ],
    };
    // Calls sharing an id: the first takes the one result, and the id used again takes the next.
    const call = { id: "call_1", type: "function", function: { name: "lookup", arguments: "{}" } };
    const sameId: Record<string, any> = {
      messages: [
        { role: "user", content: "Look it up." },
        { role: "assistant", content: null, tool_calls: Array.from({ length: calls }, () => call) },
        { role: "tool", tool_call_id: "call_1", content: "r".repeat(10_000) },
        { role: "assistant", content: null, tool_calls: [call] },
        { role: "tool", tool_call_id: "call_1", content: "again" },
      ],
    };
    const report = await prepare(
      await scratch({ "tools.jsonl": `${JSON.stringify(parallel)}\n${JSON.stringify(sameId)}` }),
    );
    expect(report.traces.refused).toEqual([]);
    const { spans } = await bundle(report);
    const toolSpans = async (format: string, transcript: unknown) =>
      (await spans(derived(format, sha256(canonical(transcript))))).filter(
        (span) => str(span, "gen_ai.operation.name") === "execute_tool",
      );

    const fanned = await toolSpans("anthropic_messages", parallel);
    expect(fanned).toHaveLength(calls);
    for (const [index, span] of fanned.entries()) {
      expect(json(span, "hue.import.source_record")).toEqual(parallel.messages[2].content[index]);
      expect(json(span, "gen_ai.tool.call.result")).toBe(`order ${index} shipped`);
    }
    const kept = fanned.reduce(
      (sum, span) => sum + str(span, "hue.import.source_record")!.length,
      0,
    );
    expect(kept).toBeLessThan(JSON.stringify(parallel).length);

    const shared = await toolSpans("openai_chat", sameId);
    expect(shared).toHaveLength(calls + 1);
    expect(
      shared.flatMap((span) =>
        attr(span, "gen_ai.tool.call.result") ? [json(span, "gen_ai.tool.call.result")] : [],
      ),
    ).toEqual(["r".repeat(10_000), "again"]);
    expect(json(shared[0]!, "hue.import.source_record")).toEqual(sameId.messages[2]);
    expect(json(shared[1]!, "hue.import.source_record")).toEqual(call);
    expect(json(shared[calls]!, "hue.import.source_record")).toEqual(sameId.messages[4]);
  });

  test("reads a request logged without its reply as all it sent, with no reply", async () => {
    const asked = [
      { role: "user", content: "Where is order 12?" },
      { role: "assistant", content: "It has shipped." },
      { role: "user", content: "When will it arrive?" },
    ];
    const responses = { model: "gpt-4.1-mini", input: asked };
    const empty = { model: "gpt-4.1-mini", input: "Hello", output: [] };
    // Logged with an empty output, whatever its input ends with: an assistant message there is a
    // turn of the conversation sent, never the reply.
    const unanswered = { model: "gpt-4.1-mini", input: asked.slice(0, 2), output: [] };
    const chat = { model: "gpt-4.1-mini", messages: asked };
    expect(claims(empty)).toEqual(["openai_responses"]);
    const report = await prepare(
      await scratch({
        "requests.jsonl": [responses, empty, unanswered, chat]
          .map((line) => JSON.stringify(line))
          .join("\n"),
      }),
    );
    expect(report.formats).toEqual({ openai_responses: 3, openai_chat: 1 });
    const { spans } = await bundle(report);
    const sent = asked.map(({ role, content }) => ({ role, parts: [{ type: "text", content }] }));
    for (const [format, request] of [
      ["openai_responses", responses],
      ["openai_chat", chat],
    ] as const) {
      // The request is the latest message the agent took; the earlier turn is a model call of
      // the conversation, never its reply.
      const [agent, turn, ...rest] = await spans(derived(format, sha256(canonical(request))));
      expect(json(agent!, "gen_ai.input.messages")).toEqual(sent);
      expect(attr(agent!, "gen_ai.output.messages")).toBeUndefined();
      expect(json(turn!, "gen_ai.output.messages")).toEqual([sent[1]]);
      expect(rest).toEqual([]);
    }
    const alone = await spans(derived("openai_responses", sha256(canonical(empty))));
    expect(alone.map((span) => span.name)).toEqual(["invoke_agent"]);
    expect(attr(alone[0]!, "gen_ai.output.messages")).toBeUndefined();
    const [agent, turn, ...rest] = await spans(
      derived("openai_responses", sha256(canonical(unanswered))),
    );
    expect(json(agent!, "gen_ai.input.messages")).toEqual(sent.slice(0, 2));
    expect(attr(agent!, "gen_ai.output.messages")).toBeUndefined();
    expect(json(turn!, "gen_ai.output.messages")).toEqual([sent[1]]);
    expect(rest).toEqual([]);
  });

  test("stores a span's largest values apart when no batch holds it, its source record last", async () => {
    // A request logged without its reply whose last message holds an image: the agent's input and
    // its source record each carry the 800,000-character data URL, each within the 1 MiB inline
    // limit, together past the 900 KiB a batch takes on the wire.
    // 600,000 bytes that do not compress, as an image's do not.
    const pixels = Buffer.concat(
      Array.from({ length: 9_375 }, (_, index) =>
        createHash("sha512").update(`pixels ${index}`).digest(),
      ),
    ).toString("base64");
    expect(pixels).toHaveLength(800_000);
    const url = `data:image/png;base64,${pixels}`;
    const chat = {
      model: "gpt-4.1-mini",
      messages: [
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello" },
        {
          role: "user",
          content: [
            { type: "text", text: "What is in this image?" },
            { type: "image_url", image_url: { url } },
          ],
        },
      ],
    };
    // A tool's large result likewise: the result of its span, and the block it keeps.
    const fetched = {
      model: "gpt-4.1-mini",
      messages: [
        { role: "user", content: "fetch it" },
        {
          role: "assistant",
          content: null,
          tool_calls: [
            { id: "call_1", type: "function", function: { name: "fetch", arguments: "{}" } },
          ],
        },
        { role: "tool", tool_call_id: "call_1", content: pixels },
      ],
    };
    const report = await prepare(
      await scratch({
        "requests.jsonl": [chat, fetched].map((line) => JSON.stringify(line)).join("\n"),
      }),
    );
    expect(report.traces.refused).toEqual([]);
    expect(report.formats).toEqual({ openai_chat: 2 });
    const { trace, spans } = await bundle(report);
    /** The values a span stores apart, by key: each read back whole from the bundle. */
    const stored = async (span: Span) => {
      const listed = (attr(span, "hue.blobs")?.arrayValue?.values ?? []) as {
        stringValue: string;
      }[];
      const values: Record<string, unknown> = {};
      for (const { stringValue } of listed) {
        const entry = JSON.parse(stringValue) as { key: string; sha256: string };
        const bytes = await readFile(join(report.output_directory, `${entry.sha256}.blob`));
        expect(sha256(bytes.toString("utf8"))).toBe(entry.sha256);
        values[entry.key] = JSON.parse(bytes.toString("utf8"));
      }
      return values;
    };
    const chatId = derived("openai_chat", sha256(canonical(chat)));
    const [agent] = await spans(chatId);
    // The agent's input is stored apart and its first 16 KiB kept; its source record stays whole.
    expect(attr(agent!, "hue.truncated")).toEqual({
      arrayValue: { values: [{ stringValue: "gen_ai.input.messages" }] },
    });
    const { "gen_ai.input.messages": input } = await stored(agent!);
    expect(input).toEqual([
      { role: "user", parts: [{ type: "text", content: "hi" }] },
      { role: "assistant", parts: [{ type: "text", content: "hello" }] },
      expect.objectContaining({ role: "user" }),
    ]);
    expect(JSON.stringify(input)).toContain(pixels);
    expect(str(agent!, "gen_ai.input.messages")).toHaveLength(16 * 1024);
    expect(json(agent!, "hue.import.source_record")).toEqual(chat);
    expect(trace(chatId).blobs).toHaveLength(1);
    const tool = byName(
      await spans(derived("openai_chat", sha256(canonical(fetched)))),
      "execute_tool fetch",
    );
    expect(await stored(tool)).toEqual({ "gen_ai.tool.call.result": pixels });
    expect(json(tool, "hue.import.source_record")).toEqual(fetched.messages[2]);
  });

  test("reads a Helicone request body whose Responses input is untyped messages", async () => {
    const record = {
      request_id: "9a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d",
      request_created_at: "2026-10-18T10:00:01.120Z",
      response_created_at: "2026-10-18T10:00:02.044Z",
      response_status: 200,
      request_body: {
        model: "gpt-4.1-mini",
        input: [{ role: "user", content: "Where is order 12?" }],
      },
      response_body: {
        object: "response",
        model: "gpt-4.1-mini",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: "It has shipped." }],
          },
        ],
      },
      provider: "OPENAI",
    };
    expect(claims(record)).toEqual(["helicone"]);
    const report = await prepare(await scratch({ "helicone.json": JSON.stringify(record) }));
    const { spans } = await bundle(report);
    const [call] = await spans(derived("helicone", record.request_id));
    expect(json(call!, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "Where is order 12?" }] },
    ]);
    expect(attr(call!, "input.value")).toBeUndefined();
  });

  test("pairs results with the calls of their turn, each result failing only its own call", async () => {
    // Parallel Responses calls are items of their own, one turn; both share an id.
    const call = (id: number) => ({
      type: "function_call",
      call_id: "call_X",
      name: "lookup_order",
      arguments: JSON.stringify({ id }),
    });
    const result = (output: string) => ({
      type: "function_call_output",
      call_id: "call_X",
      output,
    });
    const parallel = {
      model: "gpt-4.1-mini",
      input: [
        { role: "user", content: "Look up orders 1 and 2." },
        call(1),
        call(2),
        result("order 1 shipped"),
        result("order 2 pending"),
      ],
      output: [
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "One shipped, one pending." }],
        },
      ],
    };
    // One tool use id in three turns: a failed result, a good one, and a call with none.
    const use = { type: "tool_use", id: "toolu_1", name: "lookup_order", input: { id: 1 } };
    const answer = (content: string, failed = false) => ({
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: "toolu_1",
          content,
          ...(failed ? { is_error: true } : {}),
        },
      ],
    });
    const retried = {
      model: "claude-sonnet-4-5",
      system: "You help with orders.",
      messages: [
        { role: "user", content: "Where is order 1?" },
        { role: "assistant", content: [use] },
        answer("timeout", true),
        { role: "assistant", content: [use] },
        answer("order 1 shipped"),
        { role: "assistant", content: [use] },
      ],
    };
    const report = await prepare(
      await scratch({
        "calls.jsonl": `${JSON.stringify(parallel)}\n${JSON.stringify(retried)}`,
      }),
    );
    const { spans } = await bundle(report);
    const tools = async (format: string, transcript: unknown) =>
      (await spans(derived(format, sha256(canonical(transcript))))).filter(
        (span) => str(span, "gen_ai.operation.name") === "execute_tool",
      );
    const results = (found: Span[]) =>
      found.map((span) =>
        attr(span, "gen_ai.tool.call.result") ? json(span, "gen_ai.tool.call.result") : undefined,
      );
    const lookups = await tools("openai_responses", parallel);
    expect(lookups.map((span) => json(span, "gen_ai.tool.call.arguments"))).toEqual([
      { id: 1 },
      { id: 2 },
    ]);
    expect(results(lookups)).toEqual(["order 1 shipped", "order 2 pending"]);
    const attempts = await tools("anthropic_messages", retried);
    expect(results(attempts)).toEqual(["timeout", "order 1 shipped", undefined]);
    expect(attempts.map((span) => span.status.code)).toEqual([2, 0, 0]);
  });
});

describe("Claude Code sessions", () => {
  const SESSION = "6f1c2b9e-3d4a-4e8b-9a1f-2c7d5e0b8a14";
  const STREAM_SESSION = "0c9e7d1a-5b2f-4e6a-8d3c-7f1e9a2b4c60";
  const TRANSCRIPT = join(FIXTURES, "claude-code-session");
  const MAIN = join(TRANSCRIPT, `${SESSION}.jsonl`);
  const SUBAGENT = join(TRANSCRIPT, SESSION, "subagents", "agent-a1b2c3d4e5f60718.jsonl");
  const traceOf = (prompt: string, session = SESSION) =>
    derived("claude_code", `${session}:${prompt}`);
  const operation = (span: Span) => str(span, "gen_ai.operation.name");
  const childrenOf = (all: Span[], parent: Span) =>
    all.filter((span) => span.parentSpanId === parent.spanId);
  const toolByCall = (all: Span[], id: string) => {
    const found = all.find((span) => str(span, "gen_ai.tool.call.id") === id);
    if (!found) throw new Error(`no tool call ${id}`);
    return found;
  };
  const chatById = (all: Span[], id: string) => {
    const found = all.find((span) => str(span, "gen_ai.response.id") === id);
    if (!found) throw new Error(`no response ${id}`);
    return found;
  };
  const int = (span: Span, key: string) => Number(attr(span, key)?.intValue);
  /** Every span of every trace in a bundle. */
  async function allSpans(report: Record<string, any>) {
    const { manifest, spans } = await bundle(report);
    return (await Promise.all(manifest.traces.map((item) => spans(item.trace_id)))).flat();
  }

  test("reads a session transcript as one trace per request, with model calls, tool calls and a subagent", async () => {
    const report = await prepare(TRANSCRIPT);
    expect(report.formats).toEqual({ claude_code: 4 });
    expect(report.source.formats).toEqual(["otlp_json"]);
    expect(report.totals).toMatchObject({ traces: 4, spans: 23 });
    expect(report.traces.refused).toEqual([]);
    const { trace, spans } = await bundle(report);
    const first = trace(traceOf("u-0001"));
    expect(first.identity).toEqual({ session: SESSION });
    const all = await spans(traceOf("u-0001"));
    const agent = all.find((span) => span.parentSpanId === undefined)!;
    expect(agent.name).toBe("invoke_agent");
    expect(str(agent, "gen_ai.conversation.id")).toBe(SESSION);
    expect(json(agent, "gen_ai.input.messages")).toEqual([
      {
        role: "user",
        parts: [
          {
            type: "text",
            content:
              "Check orders 40 and 41 against notes/orders.txt and file a Linear issue for any order that is missing.",
          },
        ],
      },
    ]);
    expect(json(agent, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [
          {
            type: "text",
            content: "Order 40 has shipped. Order 41 was not found, so I filed OPS-12.",
          },
        ],
      },
    ]);
    expect(str(agent, "claude_code.version")).toBe("2.0.30");
    expect(agent.startTimeUnixNano).toBe("1795168800000000000");
    expect(agent.endTimeUnixNano).toBe("1795168818666000000");
    // The turn_duration record is an event on the request, at its time.
    expect(
      (agent as Span & { events?: { name: string }[] }).events?.map((event) => event.name),
    ).toEqual(["claude_code.turn_duration"]);

    // Five lines of one response are one model span: thinking, text and three parallel calls.
    const chat = chatById(all, "msg_01A");
    expect(chat.parentSpanId).toBe(agent.spanId);
    expect(chat.name).toBe("chat claude-sonnet-4-5-20250929");
    expect(str(chat, "gen_ai.provider.name")).toBe("anthropic");
    expect(json(chat, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [
          { type: "reasoning", content: "I need the notes and both orders." },
          { type: "text", content: "I'll read the notes and look up both orders." },
          {
            type: "tool_call",
            id: "toolu_01Read",
            name: "Read",
            arguments: { file_path: "/work/demo/notes/orders.txt" },
          },
          {
            type: "tool_call",
            id: "toolu_01Order40",
            name: "mcp__orders__lookup_order",
            arguments: { id: 40 },
          },
          {
            type: "tool_call",
            id: "toolu_01Order41",
            name: "mcp__orders__lookup_order",
            arguments: { id: 41 },
          },
        ],
        finish_reason: "tool_use",
      },
    ]);
    // The final usage of the response (its first line streamed only 8 output tokens), cache
    // reads and writes counted into input.
    expect(int(chat, "gen_ai.usage.input_tokens")).toBe(3 + 9000 + 1200);
    expect(int(chat, "gen_ai.usage.output_tokens")).toBe(96);
    expect(int(chat, "gen_ai.usage.cache_read.input_tokens")).toBe(9000);
    expect(int(chat, "gen_ai.usage.cache_write.input_tokens")).toBe(1200);
    expect(chat.startTimeUnixNano).toBe(agent.startTimeUnixNano);
    expect(str(chat, "hue.import.timing")).toBe("start_from_previous_record");
    expect((json(chat, "hue.import.source_record") as unknown[]).length).toBe(5);

    // Parallel calls are tool spans of their own, each with its result; a failed one is an error.
    const notes = toolByCall(all, "toolu_01Read");
    expect(notes.name).toBe("execute_tool Read");
    expect(notes.parentSpanId).toBe(agent.spanId);
    expect(json(notes, "gen_ai.tool.call.result")).toBe("1\t40 shipped\n2\t41 pending\n");
    expect(notes.status).toEqual({ code: 0 });
    const found = toolByCall(all, "toolu_01Order40");
    expect(str(found, "mcp.server.name")).toBe("orders");
    expect(json(found, "gen_ai.tool.call.result")).toEqual([
      { type: "text", text: '{"id":40,"status":"shipped"}' },
    ]);
    const missing = toolByCall(all, "toolu_01Order41");
    expect(missing.status).toEqual({ code: 2 });
    expect(json(missing, "gen_ai.tool.call.result")).toBe("order 41 not found");
    // Each tool span runs from its call to its result and keeps the result's line whole.
    expect(missing.startTimeUnixNano).toBe("1795168803111000000");
    expect(missing.endTimeUnixNano).toBe("1795168805185000000");
    expect((json(missing, "hue.import.source_record") as Record<string, unknown>).uuid).toBe(
      "u-0004",
    );

    // Redacted thinking is a part without its encrypted data; an image result is kept.
    const next = chatById(all, "msg_01B");
    const parts = (json(next, "gen_ai.output.messages") as { parts: unknown[] }[])[0]!.parts;
    expect(parts[0]).toEqual({ type: "redacted_thinking" });
    // Each model call holds the request's conversation before it: the prompt, the first
    // response whole (its five lines as one message), and the three results that answered it.
    const history = json(next, "gen_ai.input.messages") as { role: string; parts: any[] }[];
    expect(history.map((message) => message.role)).toEqual([
      "user",
      "assistant",
      "user",
      "user",
      "user",
    ]);
    expect(history[1]!.parts.map((part) => part.type)).toEqual([
      "reasoning",
      "text",
      "tool_call",
      "tool_call",
      "tool_call",
    ]);
    expect(history.slice(2).map((message) => message.parts[0].id)).toEqual([
      "toolu_01Read",
      "toolu_01Order40",
      "toolu_01Order41",
    ]);
    expect(str(toolByCall(all, "toolu_01Issue"), "mcp.server.name")).toBe("linear");
    expect(json(toolByCall(all, "toolu_01Label"), "gen_ai.tool.call.result")).toEqual([
      {
        type: "image",
        source: { type: "base64", media_type: "image/png", data: expect.any(String) },
      },
    ]);

    // The subagent sits beneath the call that started it, with its own model and tool spans.
    const task = toolByCall(all, "toolu_01Agent");
    const [subagent] = childrenOf(all, task);
    expect(subagent!.name).toBe("invoke_agent general-purpose");
    expect(str(subagent!, "gen_ai.agent.name")).toBe("general-purpose");
    expect(attr(subagent!, "gen_ai.conversation.id")).toBeUndefined();
    expect(childrenOf(all, subagent!).map((span) => span.name)).toEqual([
      "chat claude-haiku-4-5-20251001",
      "execute_tool Read",
      "chat claude-haiku-4-5-20251001",
    ]);
    expect(json(toolByCall(all, "toolu_01SubRead"), "gen_ai.tool.call.result")).toBe(
      "1\t40 shipped\n2\t41 pending\n",
    );
    expect(all).toHaveLength(15);
  });

  test("reads an interrupted request, an API error message, a per-message cost and a manual compaction", async () => {
    const report = await prepare(TRANSCRIPT);
    const { spans } = await bundle(report);
    // Interrupted while a call waited: the call has no result and no error status.
    const interrupted = await spans(traceOf("u-0008"));
    const root = interrupted.find((span) => span.parentSpanId === undefined)!;
    expect(attr(root, "claude_code.interrupted")).toEqual({ boolValue: true });
    expect(
      (root as Span & { events?: { name: string }[] }).events?.map((event) => event.name),
    ).toEqual(["claude_code.interrupted"]);
    const close = toolByCall(interrupted, "toolu_02Close");
    expect(attr(close, "gen_ai.tool.call.result")).toBeUndefined();
    expect(close.status).toEqual({ code: 0 });
    expect(close.endTimeUnixNano).toBe(close.startTimeUnixNano);
    expect(str(close, "hue.import.timing")).toBe("end_at_start");

    // Claude Code's own API error message fails its model span, with no model and no usage.
    const retried = await spans(traceOf("u-0010"));
    const failed = retried.find((span) => span.status.code === 2)!;
    expect(failed.name).toBe("chat");
    expect(failed.status.message).toBe("API Error: 529 Overloaded");
    expect(str(failed, "error.type")).toBe("overloaded");
    expect(attr(failed, "gen_ai.request.model")).toBeUndefined();
    expect(attr(failed, "gen_ai.usage.input_tokens")).toBeUndefined();
    const answer = chatById(retried, "msg_03A");
    expect(attr(answer, "claude_code.cost_usd")).toEqual({ doubleValue: 0.0042 });
    const rootEvents = (
      retried.find((span) => span.parentSpanId === undefined) as Span & {
        events?: { name: string; attributes: { key: string; value: unknown }[] }[];
      }
    ).events!;
    expect(rootEvents.map((event) => event.name)).toEqual(["claude_code.api_error"]);
    expect(rootEvents[0]!.attributes[0]).toEqual({
      key: "claude_code.level",
      value: { stringValue: "error" },
    });

    // A manual /compact: the compaction is a span of the command's request, the summary its output.
    const compacted = await spans(traceOf("u-0013"));
    const command = compacted.find((span) => span.parentSpanId === undefined)!;
    expect(json(command, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: expect.stringContaining("/compact") }] },
    ]);
    const compaction = byName(compacted, "compaction");
    expect(compaction.parentSpanId).toBe(command.spanId);
    expect(operation(compaction)).toBeUndefined();
    expect(str(compaction, "claude_code.compaction.trigger")).toBe("manual");
    expect(attr(compaction, "claude_code.compaction.pre_tokens")).toEqual({ intValue: "18450" });
    expect(str(compaction, "output.value")).toStartWith("This session is being continued");
    expect(
      (json(compaction, "hue.import.source_record") as Record<string, unknown>[]).map(
        (record) => record.uuid,
      ),
    ).toEqual(["s-0003", "u-0011"]);
  });

  test("names the records it does not read, and refuses only the request a malformed line falls in", async () => {
    const report = await prepare(TRANSCRIPT);
    expect(report.files.skipped).toEqual([
      {
        file: `${SESSION}.jsonl`,
        line: 1,
        reason: 'a Claude Code "file-history-snapshot" record, which holds no span',
      },
      {
        file: `${SESSION}.jsonl`,
        line: 3,
        reason: "a Claude Code attachment (context added to the next request), which holds no span",
      },
      {
        file: `${SESSION}.jsonl`,
        line: 33,
        reason: "a Claude Code session summary, which holds no span",
      },
      {
        file: `${SESSION}.jsonl`,
        line: 34,
        reason: 'a Claude Code "future-record" record, which holds no span',
      },
    ]);
    expect(report.files.unsupported).toEqual([
      {
        file: `${SESSION}/subagents/agent-a1b2c3d4e5f60718.meta.json`,
        reason: "a Claude Code subagent's metadata; its lines are read from the .jsonl beside it",
      },
    ]);

    // A bad timestamp in request 2 refuses that request alone; a line that is not JSON is named.
    const text = await readFile(MAIN, "utf8");
    const broken = text
      .replace(
        '"uuid":"a-0011","timestamp":"2026-11-20T10:01:02.294Z"',
        '"uuid":"a-0011","timestamp":"yesterday"',
      )
      .replace('{"type":"summary"', '{"type":"summary" BROKEN');
    expect(broken).not.toBe(text);
    const damaged = await prepare(await scratch({ "session.jsonl": broken }));
    expect(damaged.totals.traces).toBe(3);
    expect(damaged.traces.refused).toEqual([
      { trace_id: traceOf("u-0008"), reason: "record a-0011: Invalid source timestamp" },
    ]);
    expect(damaged.files.skipped).toContainEqual({
      file: "session.jsonl",
      line: 33,
      reason: "not JSON",
    });
  });

  test("reads a transcript twice as once, and the same session's spans the same way from any copy", async () => {
    const text = await readFile(MAIN, "utf8");
    const side = await readFile(SUBAGENT, "utf8");
    const once = await prepare(TRANSCRIPT);
    const twice = await prepare(
      await scratch({
        "a/session.jsonl": text,
        "a/side.jsonl": side,
        "b/session.jsonl": text,
        // Lines in another order, subagent first: requests come from each thread's own order.
        "c/all.jsonl": [...side.trim().split("\n"), ...text.trim().split("\n")].join("\n"),
      }),
    );
    expect(twice.totals).toEqual(once.totals);
    expect(twice.manifest_digest).toBe(once.manifest_digest);
    expect(twice.traces.refused).toEqual([]);
  });

  test("reads a Claude Agent SDK stream: one trace per run, its result's totals, subagents by parent_tool_use_id", async () => {
    const report = await prepare(join(FIXTURES, "claude-agent-sdk-stream.jsonl"));
    expect(report.formats).toEqual({ claude_code: 2 });
    expect(report.totals).toMatchObject({ traces: 2, spans: 14 });
    expect(report.traces.refused).toEqual([]);
    expect(report.files.skipped).toEqual([
      {
        file: "claude-agent-sdk-stream.jsonl",
        line: 14,
        reason: "a Claude Agent SDK partial message; the complete messages are read",
      },
    ]);
    const { trace, spans } = await bundle(report);
    const run = trace(traceOf("e-0001", STREAM_SESSION));
    expect(run.identity).toEqual({ session: STREAM_SESSION });
    const all = await spans(run.trace_id);
    const agent = all.find((span) => span.parentSpanId === undefined)!;
    expect(str(agent, "claude_code.version")).toBe("2.0.30");
    expect(json(agent, "gen_ai.output.messages")).toEqual([
      {
        role: "assistant",
        parts: [{ type: "text", content: "Order 40 shipped; order 41 is pending." }],
      },
    ]);
    // Claude Code's estimate, a running total of the call; not this run's own cost.
    expect(attr(agent, "claude_code.total_cost_usd")).toEqual({ doubleValue: 0.0123 });
    expect(attr(agent, "claude_code.cost_usd")).toBeUndefined();
    expect(attr(agent, "claude_code.num_turns")).toEqual({ intValue: "4" });
    // A stream message's output count is a placeholder: the run's comes from its result, and
    // each model span keeps its input and cache tokens.
    expect(int(agent, "gen_ai.usage.output_tokens")).toBe(350);
    expect(attr(agent, "gen_ai.usage.input_tokens")).toBeUndefined();
    const chats = all.filter((span) => operation(span) === "chat");
    expect(chats).toHaveLength(5);
    for (const chat of chats) {
      expect(attr(chat, "gen_ai.usage.output_tokens")).toBeUndefined();
      expect(int(chat, "gen_ai.usage.input_tokens")).toBe(3 + 8000);
      expect(int(chat, "gen_ai.usage.cache_read.input_tokens")).toBe(8000);
    }
    // Times come from assistant messages, when each finished; user messages carry none.
    const first = chatById(all, "msg_s01");
    expect(json(first, "gen_ai.output.messages")).toMatchObject([
      { parts: [{ name: "Read" }, { name: "Grep" }] },
    ]);
    expect(first.startTimeUnixNano).toBe(String(Date.parse("2026-11-21T09:00:01.200Z") * 1e6));
    expect(first.endTimeUnixNano).toBe(String(Date.parse("2026-11-21T09:00:01.900Z") * 1e6));
    expect(str(first, "hue.import.timing")).toBe("start_from_first_block");
    expect(agent.startTimeUnixNano).toBe(first.startTimeUnixNano);
    expect(toolByCall(all, "toolu_s1Grep").status).toEqual({ code: 2 });
    const task = toolByCall(all, "toolu_s1Task");
    const [explore] = childrenOf(all, task);
    expect(explore!.name).toBe("invoke_agent Explore");
    expect(json(explore!, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "List the files about orders." }] },
    ]);
    expect(childrenOf(all, explore!).map(operation).sort()).toEqual([
      "chat",
      "chat",
      "execute_tool",
    ]);

    // The next run echoes its prompt after `init` (--replay-user-messages): one trace, named by
    // the prompt. Cut off by --max-turns, it is an error named by the result's subtype, with the
    // result's errors as the message; its total includes the earlier run's spend.
    const cut = await spans(traceOf("e-0019", STREAM_SESSION));
    const root = cut.find((span) => span.parentSpanId === undefined)!;
    expect(json(root, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "Read the notes again." }] },
    ]);
    expect(root.status).toEqual({ code: 2, message: "Reached the maximum number of turns (1)" });
    expect(str(root, "error.type")).toBe("error_max_turns");
    expect(attr(root, "claude_code.total_cost_usd")).toEqual({ doubleValue: 0.0144 });
  });
  test("keeps every tool call and every token of the source, and each line as recorded", async () => {
    const records = [
      ...lines(await readFile(MAIN, "utf8")),
      ...lines(await readFile(SUBAGENT, "utf8")),
    ];
    const calls = new Set<string>();
    // A response's tokens as its last line records them, the one Claude Code wrote at its end.
    const usage = new Map<string, Record<string, number>>();
    for (const record of records) {
      if (record.type !== "assistant") continue;
      for (const block of record.message.content)
        if (block.type === "tool_use") calls.add(block.id);
      if (record.message.model !== "<synthetic>")
        usage.set(record.message.id, record.message.usage);
    }
    const all = await allSpans(await prepare(TRANSCRIPT));
    const tools = all.filter((span) => operation(span) === "execute_tool");
    expect(new Set(tools.map((span) => str(span, "gen_ai.tool.call.id")))).toEqual(calls);
    expect(tools).toHaveLength(calls.size);
    const sum = (key: string) =>
      all.reduce((total, span) => total + (attr(span, key) ? int(span, key) : 0), 0);
    const source = (field: string) =>
      [...usage.values()].reduce((total, tokens) => total + (tokens[field] ?? 0), 0);
    const read = source("cache_read_input_tokens");
    const written = source("cache_creation_input_tokens");
    expect(sum("gen_ai.usage.cache_read.input_tokens")).toBe(read);
    expect(sum("gen_ai.usage.cache_write.input_tokens")).toBe(written);
    expect(sum("gen_ai.usage.input_tokens")).toBe(source("input_tokens") + read + written);
    expect(sum("gen_ai.usage.output_tokens")).toBe(source("output_tokens"));
    // Every conversation line is kept whole in some span's source record or event.
    const kept = new Set<string>();
    const collect = (value: unknown) => {
      for (const item of Array.isArray(value) ? value : [value])
        if (item && typeof item === "object" && "uuid" in item) kept.add(String(item.uuid));
    };
    type Event = { attributes: { key: string; value: Record<string, any> }[] };
    for (const span of all) {
      collect(json(span, "hue.import.source_record"));
      for (const event of (span as Span & { events?: Event[] }).events ?? [])
        collect(
          JSON.parse(
            event.attributes.find((item) => item.key === "hue.import.source_record")!.value
              .stringValue,
          ),
        );
    }
    const conversation = records.filter((record) =>
      ["user", "assistant", "system"].includes(record.type),
    );
    expect(conversation.filter((record) => !kept.has(record.uuid))).toEqual([]);
  });
  test("separates interleaved subagents of an older transcript by parentUuid and links them by prompt", async () => {
    const base = { sessionId: "s-old", cwd: "/work/demo", version: "1.0.40", userType: "external" };
    const at = (second: number) => `2026-06-01T08:00:${String(second).padStart(2, "0")}.000Z`;
    const say = (
      uuid: string,
      parentUuid: string | null,
      second: number,
      content: unknown,
      sidechain = false,
    ) => ({
      ...base,
      type: "user",
      uuid,
      parentUuid,
      isSidechain: sidechain,
      timestamp: at(second),
      message: { role: "user", content },
    });
    const reply = (
      uuid: string,
      parentUuid: string,
      second: number,
      id: string,
      block: unknown,
      sidechain = false,
    ) => ({
      ...base,
      type: "assistant",
      uuid,
      parentUuid,
      isSidechain: sidechain,
      timestamp: at(second),
      costUSD: 0.001,
      message: {
        id,
        type: "message",
        role: "assistant",
        model: "claude-sonnet-4-20250514",
        content: [block],
        usage: { input_tokens: 10, output_tokens: 5 },
      },
    });
    const task = (id: string, prompt: string) => ({
      type: "tool_use",
      id,
      name: "Task",
      input: { description: prompt, prompt },
    });
    const result = (id: string, text: string) => [
      { type: "tool_result", tool_use_id: id, content: text },
    ];
    const records = [
      say("m1", null, 0, "Survey the repo."),
      reply("m2", "m1", 1, "msg_m1", task("toolu_A", "List the docs.")),
      reply("m3", "m2", 1, "msg_m1", task("toolu_B", "List the tests.")),
      // Both subagents' lines, interleaved, with no agentId: only parentUuid tells them apart.
      say("x1", null, 2, "List the docs.", true),
      say("y1", null, 2, "List the tests.", true),
      reply("y2", "y1", 3, "msg_y", { type: "text", text: "Two tests." }, true),
      reply("x2", "x1", 4, "msg_x", { type: "text", text: "One doc." }, true),
      // A sidechain whose prompt no call made: a trace of its own.
      say("z1", null, 5, "Unrelated work.", true),
      say("m4", "m3", 6, result("toolu_A", "One doc.")),
      say("m5", "m4", 6, result("toolu_B", "Two tests.")),
      reply("m6", "m5", 7, "msg_m2", { type: "text", text: "One doc and two tests." }),
    ];
    const report = await prepare(
      await scratch({ "old.jsonl": records.map((record) => JSON.stringify(record)).join("\n") }),
    );
    expect(report.totals.traces).toBe(2);
    const { spans } = await bundle(report);
    const all = await spans(traceOf("m1", "s-old"));
    const docs = childrenOf(all, toolByCall(all, "toolu_A"));
    const tests = childrenOf(all, toolByCall(all, "toolu_B"));
    expect(docs.map((span) => json(span, "gen_ai.output.messages"))).toEqual([
      [{ role: "assistant", parts: [{ type: "text", content: "One doc." }] }],
    ]);
    expect(tests.map((span) => json(span, "gen_ai.output.messages"))).toEqual([
      [{ role: "assistant", parts: [{ type: "text", content: "Two tests." }] }],
    ]);
    expect(attr(chatById(all, "msg_m1"), "claude_code.cost_usd")).toEqual({ doubleValue: 0.001 });
    const alone = await spans(traceOf("z1", "s-old"));
    expect(alone.map((span) => span.name)).toEqual(["invoke_agent"]);
    expect(str(alone[0]!, "gen_ai.conversation.id")).toBe("s-old");
  });

  // Synthetic transcript and stream lines for the cases below.
  const at = (second: number) => new Date(Date.UTC(2026, 10, 1) + second * 1000).toISOString();
  const line = (fields: Record<string, unknown>): Record<string, unknown> => ({
    sessionId: "s-cases",
    cwd: "/work/demo",
    version: "2.1.30",
    isSidechain: false,
    ...fields,
  });
  const say = (
    uuid: string,
    parentUuid: string | null,
    second: number,
    content: unknown,
    extra = {},
  ) =>
    line({
      type: "user",
      uuid,
      parentUuid,
      timestamp: at(second),
      message: { role: "user", content },
      ...extra,
    });
  const reply = (
    uuid: string,
    parentUuid: string,
    second: number,
    id: string,
    content: unknown[],
    extra = {},
  ) =>
    line({
      type: "assistant",
      uuid,
      parentUuid,
      timestamp: at(second),
      message: {
        id,
        type: "message",
        role: "assistant",
        model: "claude-sonnet-4-5",
        content,
        usage: { input_tokens: 2, output_tokens: 3 },
      },
      ...extra,
    });
  const note = (
    uuid: string,
    parentUuid: string | null,
    second: number,
    subtype: string,
    extra = {},
  ) => line({ type: "system", subtype, uuid, parentUuid, timestamp: at(second), ...extra });
  const said = (value: string) => [{ type: "text", text: value }];
  const call = (id: string) => [{ type: "tool_use", id, name: "Bash", input: { command: "make" } }];
  const answer = (id: string, content = "ok") => [
    { type: "tool_result", tool_use_id: id, content },
  ];
  const jsonl = (records: unknown[]) => records.map((record) => JSON.stringify(record)).join("\n");
  const nanos = (second: number) => String(Date.parse(at(second)) * 1e6);
  type Event = { name: string };
  const eventsOf = (span: Span) =>
    ((span as Span & { events?: Event[] }).events ?? []).map((event) => event.name);

  test("starts a request at each prompt a person typed, and names the prompts Claude Code wrote", async () => {
    const report = await prepare(
      await scratch({
        "s.jsonl": jsonl([
          // Records before the first prompt join it.
          note("s0", null, 0, "local_command", {
            content: "<command-name>/model</command-name>",
            level: "info",
          }),
          say("m0", "s0", 1, "<local-command-caveat>Caveat</local-command-caveat>", {
            isMeta: true,
          }),
          say("u1", "m0", 2, "Build it."),
          reply("a1", "u1", 3, "msg_1", call("toolu_1")),
          // Typed while make ran: Claude reads it in the same request.
          say("q1", "a1", 4, "Also run the tests."),
          say("r1", "q1", 6, answer("toolu_1")),
          reply("a2", "r1", 7, "msg_2", said("Built and tested.")),
          // Bookkeeping long after the reply, and an auto compaction before the next prompt.
          note("d1", "a2", 8, "turn_duration", { durationMs: 6000 }),
          note("w1", "d1", 4000, "away_summary", { content: "Away." }),
          note("c1", null, 4100, "compact_boundary", {
            compactMetadata: { trigger: "auto", preTokens: 150000 },
          }),
          say("cs", "c1", 4101, "This session is being continued from a previous conversation.", {
            isCompactSummary: true,
          }),
          say(
            "u2",
            "cs",
            4102,
            "<task-notification>\n<task-id>bg1</task-id>\n<status>completed</status>\n</task-notification>",
          ),
          reply("a3", "u2", 4103, "msg_3", said("The background task finished.")),
          say(
            "u3",
            "a3",
            4200,
            "<command-name>/review</command-name>\n<command-message>review</command-message>",
          ),
          reply("a4", "u3", 4201, "msg_4", said("Reviewed.")),
        ]),
      }),
    );
    expect(report.formats).toEqual({ claude_code: 3 });
    const { spans } = await bundle(report);
    const build = await spans(traceOf("u1", "s-cases"));
    const root = build.find((span) => span.parentSpanId === undefined)!;
    expect(attr(root, "claude_code.prompt_source")).toBeUndefined();
    expect([root.startTimeUnixNano, root.endTimeUnixNano]).toEqual([nanos(2), nanos(7)]);
    expect(eventsOf(root)).toEqual([
      "claude_code.local_command",
      "claude_code.turn_duration",
      "claude_code.away_summary",
    ]);
    const roles = (
      json(chatById(build, "msg_2"), "gen_ai.input.messages") as { role: string; parts: any[] }[]
    ).map((message) => message.parts[0].content ?? message.parts[0].type);
    expect(roles).toEqual([
      "<local-command-caveat>Caveat</local-command-caveat>",
      "Build it.",
      "tool_call",
      "Also run the tests.",
      "tool_call_response",
    ]);

    const woken = await spans(traceOf("u2", "s-cases"));
    const notified = woken.find((span) => span.parentSpanId === undefined)!;
    expect(str(notified, "claude_code.prompt_source")).toBe("task_notification");
    expect(str(byName(woken, "compaction"), "claude_code.compaction.trigger")).toBe("auto");
    expect([notified.startTimeUnixNano, notified.endTimeUnixNano]).toEqual([
      nanos(4100),
      nanos(4103),
    ]);
    const review = await spans(traceOf("u3", "s-cases"));
    expect(
      str(review.find((span) => span.parentSpanId === undefined)!, "claude_code.prompt_source"),
    ).toBe("slash_command");
  });

  test("refuses only the request a malformed prompt falls in, and names a cloud provider", async () => {
    const bad = say("u2", "a1", 2, "Second.");
    bad.timestamp = "yesterday";
    const report = await prepare(
      await scratch({
        "s.jsonl": jsonl([
          say("u1", null, 0, "First."),
          reply("a1", "u1", 1, "msg_1", said("One.")),
          bad,
          reply("a2", "u2", 3, "msg_2", said("Two.")),
          say("u3", "a2", 4, "Third."),
          reply("a3", "u3", 5, "msg_bdrk_01Three", said("Three.")),
        ]),
      }),
    );
    expect(report.totals.traces).toBe(2);
    expect(report.traces.refused).toEqual([
      { trace_id: traceOf("u2", "s-cases"), reason: "record u2: Invalid source timestamp" },
    ]);
    const { spans } = await bundle(report);
    const third = chatById(await spans(traceOf("u3", "s-cases")), "msg_bdrk_01Three");
    expect(str(third, "gen_ai.provider.name")).toBe("aws.bedrock");
    expect(
      str(chatById(await spans(traceOf("u1", "s-cases")), "msg_1"), "gen_ai.provider.name"),
    ).toBe("anthropic");
  });

  test("gives each model call the request's conversation before it, refusing a request that repeats too much", async () => {
    const request = (prompt: string, calls: number, second: number) => {
      const out = [say(prompt, null, second, `Read ${calls} files.`)];
      let parent = prompt;
      for (let index = 0; index < calls; index++) {
        const id = `toolu_${prompt}_${index}`;
        out.push(
          reply(`${prompt}a${index}`, parent, second + 1, `msg_${prompt}_${index}`, call(id)),
        );
        out.push(
          say(`${prompt}r${index}`, `${prompt}a${index}`, second + 2, answer(id, "x".repeat(200))),
        );
        parent = `${prompt}r${index}`;
      }
      out.push(reply(`${prompt}end`, parent, second + 3, `msg_${prompt}_end`, said("Done.")));
      return out;
    };
    // 300 round trips repeat about 20 MB of conversation; 2,000 would repeat about 800 MB.
    const report = await prepare(
      await scratch({
        "s.jsonl": jsonl([...request("p300", 300, 0), ...request("p2000", 2000, 10)]),
      }),
    );
    expect(report.traces.refused).toEqual([
      {
        trace_id: traceOf("p2000", "s-cases"),
        reason:
          "a request whose model calls together repeat more than 67108864 bytes of conversation",
      },
    ]);
    expect(report.totals.spans).toBe(1 + 301 + 300);
    const { spans } = await bundle(report);
    const last = chatById(await spans(traceOf("p300", "s-cases")), "msg_p300_end");
    expect(json(last, "gen_ai.input.messages")).toHaveLength(1 + 2 * 300);
  });

  test("reads a stream's API errors: a failed result names its HTTP status, Claude Code's error message its kind", async () => {
    const session = "s-errors";
    const init = (uuid: string) => ({
      type: "system",
      subtype: "init",
      uuid,
      session_id: session,
      model: "claude-sonnet-4-5",
      tools: [],
      claude_code_version: "2.1.30",
    });
    const synthetic = (uuid: string, error: string, words: string) => ({
      type: "assistant",
      uuid,
      session_id: session,
      parent_tool_use_id: null,
      error,
      message: {
        id: `${uuid}-id`,
        type: "message",
        role: "assistant",
        model: "<synthetic>",
        content: said(words),
        usage: { input_tokens: 0, output_tokens: 0 },
      },
    });
    const result = (uuid: string, fields: Record<string, unknown>) => ({
      type: "result",
      subtype: "success",
      uuid,
      session_id: session,
      is_error: true,
      duration_ms: 10,
      num_turns: 1,
      total_cost_usd: 0,
      usage: { input_tokens: 0, output_tokens: 0 },
      ...fields,
    });
    const report = await prepare(
      await scratch({
        "stream.jsonl": jsonl([
          init("i1"),
          synthetic("e1", "authentication_failed", "Invalid API key · Please run /login"),
          result("r1", { api_error_status: 401, result: "Invalid API key · Please run /login" }),
          init("i2"),
          synthetic("e2", "server_error", "API Error: 500"),
          result("r2", { result: "API Error: 500" }),
        ]),
      }),
    );
    const { spans } = await bundle(report);
    const login = await spans(traceOf("i1", session));
    const root = login.find((span) => span.parentSpanId === undefined)!;
    expect(root.status).toEqual({ code: 2, message: "Invalid API key · Please run /login" });
    expect(str(root, "error.type")).toBe("401");
    const [chat] = login.filter((span) => operation(span) === "chat");
    expect(chat!.status).toEqual({ code: 2, message: "Invalid API key · Please run /login" });
    expect(str(chat!, "error.type")).toBe("authentication_failed");
    expect(attr(chat!, "gen_ai.usage.input_tokens")).toBeUndefined();
    const server = await spans(traceOf("i2", session));
    expect(str(server.find((span) => span.parentSpanId === undefined)!, "error.type")).toBe(
      "api_error",
    );
  });

  test("reads an older stream without uuids once however many copies, under ids from its content", async () => {
    const session = "s-old-stream";
    const old = jsonl([
      {
        type: "system",
        subtype: "init",
        session_id: session,
        model: "claude-sonnet-4",
        tools: [],
        cwd: "/work/demo",
      },
      {
        type: "assistant",
        session_id: session,
        parent_tool_use_id: null,
        message: {
          id: "msg_o1",
          type: "message",
          role: "assistant",
          model: "claude-sonnet-4",
          content: call("toolu_o"),
          usage: { input_tokens: 1, output_tokens: 1 },
        },
      },
      {
        type: "user",
        session_id: session,
        parent_tool_use_id: null,
        message: { role: "user", content: answer("toolu_o") },
      },
      {
        type: "result",
        subtype: "success",
        session_id: session,
        is_error: false,
        duration_ms: 1,
        num_turns: 1,
        result: "ok",
        total_cost_usd: 0.01,
        usage: { input_tokens: 2, output_tokens: 2 },
      },
    ]);
    // Another session's file read first: arrival order shifts, the ids stay.
    const other = jsonl([
      {
        type: "system",
        subtype: "init",
        uuid: "i-other",
        session_id: "s-first",
        model: "m",
        tools: [],
      },
    ]);
    const once = await prepare(await scratch({ "a.jsonl": old }));
    const copies = await prepare(
      await scratch({ "0.jsonl": other, "a.jsonl": old, "b.jsonl": old }),
    );
    expect(once.totals).toMatchObject({ traces: 1, spans: 3 });
    const ids = async (report: Record<string, any>) =>
      (await bundle(report)).manifest.traces.map((item) => item.trace_id);
    expect(await ids(copies)).toEqual(expect.arrayContaining(await ids(once)));
    expect(copies.totals.traces).toBe(2);
  });

  test("names only the records Claude Code writes", async () => {
    const report = await prepare(
      await scratch({
        "mixed.jsonl": jsonl([
          say("u1", null, 0, "Hi."),
          reply("a1", "u1", 1, "msg_1", said("Hello.")),
          { type: "event", session_id: "abc", name: "page_view" },
          { type: "ai-title", sessionId: "s-cases", aiTitle: "Greeting" },
          {
            type: "attachment",
            uuid: "t1",
            parentUuid: "a1",
            sessionId: "s-cases",
            attachment: { type: "todo" },
          },
        ]),
      }),
    );
    expect(report.files.skipped.map((item: { reason: string }) => item.reason)).toEqual([
      "a JSON document of no recognized format",
      'a Claude Code "ai-title" record, which holds no span',
      "a Claude Code attachment (context added to the next request), which holds no span",
    ]);
  });
});

/** JSON with sorted keys, as the importer derives a transcript's content id. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object")
    return `{${Object.keys(value)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonical((value as Record<string, unknown>)[key])}`)
      .join(",")}}`;
  return JSON.stringify(value);
}

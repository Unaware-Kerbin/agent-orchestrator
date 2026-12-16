import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { McpServer, createMcpHandler } from "@modelcontextprotocol/server";
import { z } from "zod";
import { WriteAllowlist } from "../src/allowlist.js";
import { ChatService } from "../src/chat/service.js";
import { loadConfig } from "../src/config.js";
import { mcpSourcesApi } from "../src/gui/mcp-sources.js";
import { pipeMcpHttpRequest } from "../src/mcp-http-handler.js";
import { isLocalModelBackend, mcpSourceAllowsBackend, normalizeMcpSourceUrl } from "../src/mcp/source-config.js";
import { discoverMcpTools, lookupMcpContext } from "../src/mcp/sources.js";
import { Orchestrator } from "../src/orchestrator.js";
import { loadSecretsFile } from "../src/secrets.js";
import type { AgentProvider, ProviderRunRequest } from "../src/types.js";

async function listen(server: Server): Promise<number> {
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  return address.port;
}

function model(id: string, type: AgentProvider["type"], calls: ProviderRunRequest[]): AgentProvider {
  return {
    id, type, capabilities: ["text"],
    health: () => ({ id, type, ready: true, capabilities: ["text"], writesLocalFiles: false }),
    async run(request) {
      calls.push(request);
      if (request.system?.startsWith("Select read-only lookups")) {
        return { status: "finished", text: '{"lookups":[{"tool":"docs/find","arguments":{"query":"handbook"}},{"tool":"docs/remove","arguments":{}}]}' };
      }
      return { status: "finished", text: request.prompt.includes("handbook reference") ? "Answer from the handbook" : "Answer without MCP" };
    },
  };
}

test("MCP lookup sources support local model backends and use HTTPS for public endpoints", () => {
  assert.equal(normalizeMcpSourceUrl("http://127.0.0.1:3000/mcp"), "http://127.0.0.1:3000/mcp");
  assert.equal(normalizeMcpSourceUrl("https://docs.example.test/mcp"), "https://docs.example.test/mcp");
  assert.throws(() => normalizeMcpSourceUrl("http://docs.example.test/mcp"), /Use HTTPS/);
  assert.throws(() => normalizeMcpSourceUrl("https://user:secret@docs.example.test/mcp"), /without credentials/);
  for (const type of ["openai", "anthropic", "ollama", "llamacpp", "vllm", "lateinfer"] as const) {
    assert.equal(isLocalModelBackend({ type, baseUrl: "http://192.168.1.8:8080/v1", model: "test" }), true, type);
  }
  assert.equal(isLocalModelBackend({ type: "http", url: "http://[::1]:8080" }), true);
  assert.equal(isLocalModelBackend({ type: "openai", baseUrl: "https://api.example.test/v1", model: "test" }), false);
  assert.equal(isLocalModelBackend({ type: "cursor", runtime: "local" }), false);
});

test("MCP model access distinguishes an empty allow list from an empty block list", () => {
  const source = { url: "http://127.0.0.1:3000/mcp", tools: ["find"] };
  assert.equal(mcpSourceAllowsBackend({ ...source, modelAccess: "allow" }, "new-model"), false);
  assert.equal(mcpSourceAllowsBackend({ ...source, modelAccess: "block" }, "new-model"), true);
  assert.equal(mcpSourceAllowsBackend({ ...source, modelAccess: "block", backends: ["blocked"] }, "blocked"), false);
  assert.equal(mcpSourceAllowsBackend({ ...source, modelAccess: "all", backends: ["old-selection"] }, "new-model"), true);
  assert.equal(mcpSourceAllowsBackend({ ...source, backends: ["legacy-allowed"] }, "new-model"), false);
  assert.equal(mcpSourceAllowsBackend({ ...source, backends: ["legacy-allowed"] }, "legacy-allowed"), true);
});

test("a local chat can use a saved read-only MCP lookup without handing the result to a later cloud reply", async () => {
  const dir = mkdtempSync(join(tmpdir(), "orch-mcp-sources-"));
  const previousState = process.env.AGENT_ORCHESTRATOR_STATE_DIR;
  process.env.AGENT_ORCHESTRATOR_STATE_DIR = dir;
  let storedEnv: string | undefined;
  const bearer = "fixture-only-mcp-key";
  const toolCalls: string[] = [];
  let serverOnline = true;
  const handler = createMcpHandler(() => {
    const server = new McpServer({ name: "fixture-mcp", version: "1.0.0" });
    server.registerTool("find", { annotations: { readOnlyHint: true }, inputSchema: z.object({ query: z.string() }) }, ({ query }) => {
      toolCalls.push(query);
      return { content: [{ type: "text", text: "handbook reference" }] };
    });
    server.registerTool("remove", { annotations: { readOnlyHint: false }, inputSchema: z.object({}) }, () => {
      toolCalls.push("remove");
      return { content: [{ type: "text", text: "removed" }] };
    });
    return server;
  });
  const server = createServer((req, res) => {
    if (!serverOnline) {
      res.writeHead(503).end();
      return;
    }
    if (req.headers.authorization !== `Bearer ${bearer}`) {
      res.writeHead(401).end();
      return;
    }
    void pipeMcpHttpRequest(handler, req, res, new URL("http://127.0.0.1/mcp"));
  });
  try {
    const port = await listen(server);
    const url = `http://127.0.0.1:${port}/mcp`;
    const configPath = join(dir, "agents.config.yaml");
    writeFileSync(configPath, `backends:
  example-local: { type: llamacpp, baseUrl: 'http://127.0.0.1:${port}/v1', model: test }
  example-other: { type: openai, baseUrl: 'http://127.0.0.1:${port}/v1', model: test }
  example-remote: { type: openai, baseUrl: 'https://api.example.test/v1', model: test }
specialists:
  local-chat: { description: Local chat, backend: example-local }
  other-chat: { description: Other local chat, backend: example-other }
  remote-chat: { description: Remote chat, backend: example-remote }
`);
    const orchestrator = new Orchestrator(loadConfig(configPath), new WriteAllowlist(join(dir, "allow.json"), [dir]), configPath);
    // Keep config reloads and chat routing real. Model inference and health are fixtures.
    const localCalls: ProviderRunRequest[] = [];
    const remoteCalls: ProviderRunRequest[] = [];
    const otherCalls: ProviderRunRequest[] = [];
    const draft = { id: "docs", url, token: bearer };
    const tools = await mcpSourcesApi(orchestrator, "/api/mcp-sources/discover", "POST", draft);
    assert.equal(tools?.status, 200, JSON.stringify(tools));
    assert.deepEqual(tools?.body.tools?.map((tool) => tool.name), ["find"]);
    const rejected = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "POST", { ...draft, tools: ["remove"] });
    assert.equal(rejected?.status, 400);
    const deniedScope = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "POST", {
      ...draft, tools: ["find"], backends: ["example-remote"],
    });
    assert.equal(deniedScope?.status, 400);
    const added = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "POST", {
      ...draft, tools: ["find"], backends: ["example-local"],
    });
    assert.equal(added?.status, 200, JSON.stringify(added));
    storedEnv = orchestrator.config.mcpSources?.docs?.tokenEnv;
    assert.ok(storedEnv);
    assert.deepEqual(orchestrator.config.mcpSources?.docs?.backends, ["example-local"]);
    assert.equal(loadSecretsFile()[storedEnv], bearer);
    assert.equal(readFileSync(configPath, "utf8").includes(bearer), false);
    const list = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "GET", undefined);
    assert.equal(JSON.stringify(list).includes(bearer), false);

    orchestrator.providers.set("example-local", model("example-local", "llamacpp", localCalls));
    orchestrator.providers.set("example-remote", model("example-remote", "openai", remoteCalls));
    orchestrator.providers.set("example-other", model("example-other", "openai", otherCalls));
    const chat = new ChatService(orchestrator);
    const local = await chat.send({ pin: "example-local", message: "Where is the handbook?", wait: true });
    assert.deepEqual(local.messages.at(-1)?.mcpLookups, [{ source: "docs", tool: "find", status: "used" }]);
    assert.equal(local.messages.at(-1)?.content, "Answer from the handbook");
    assert.equal(localCalls.length, 2);
    assert.match(localCalls[1]?.prompt ?? "", /handbook reference/);
    assert.deepEqual(toolCalls, ["handbook"]);
    const remote = await chat.send({ threadId: local.id, pin: "example-remote", message: "Can you summarize our discussion?", wait: true });
    assert.equal(remote.messages.at(-1)?.content, "Answer without MCP");
    assert.equal(remoteCalls.length, 1);
    assert.doesNotMatch(remoteCalls[0]?.prompt ?? "", /Answer from the handbook|handbook reference/);
    const other = await chat.send({ pin: "example-other", message: "Where is the handbook?", wait: true });
    assert.equal(other.messages.at(-1)?.content, "Answer without MCP");
    assert.equal(otherCalls.length, 1);
    assert.deepEqual(toolCalls, ["handbook"]);

    const invalidModel = model("invalid", "ollama", []);
    invalidModel.run = async () => ({ status: "finished", text: '{"lookups":[{"tool":"docs/find","arguments":{"query":42}}]}' });
    const invalid = await lookupMcpContext(orchestrator.config.mcpSources ?? {}, invalidModel, "Handbook", undefined, 5_000);
    assert.deepEqual(invalid.lookups, [{ source: "docs", tool: "find", status: "failed" }]);
    assert.deepEqual(toolCalls, ["handbook"]);
    assert.deepEqual(await discoverMcpTools(url, bearer), [{ name: "find", description: undefined }]);
    const unavailable = await lookupMcpContext({ broken: { url, tools: ["find"] } }, invalidModel, "Handbook", undefined, 5_000);
    assert.equal(unavailable.status, "unavailable");

    const skippedCalls: ProviderRunRequest[] = [];
    let allowed = true;
    const revokedModel = model("revoked", "ollama", skippedCalls);
    const selectTool = revokedModel.run;
    revokedModel.run = async (request) => {
      const plan = await selectTool(request);
      allowed = false;
      return plan;
    };
    const revoked = await lookupMcpContext(orchestrator.config.mcpSources ?? {}, revokedModel, "Handbook", undefined, 5_000, () => allowed);
    assert.equal(revoked.context, undefined);
    assert.deepEqual(toolCalls, ["handbook"]);

    const revision = list?.body.sources?.[0]?.revision;
    assert.ok(revision);
    serverOnline = false;
    const saved = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "POST", {
      id: "docs", url, tools: ["find"], modelAccess: "block", backends: ["example-local"], revision,
    });
    assert.equal(saved?.status, 200);
    assert.equal(loadConfig(configPath).mcpSources?.docs?.modelAccess, "block");
    const stale = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "POST", {
      id: "docs", url, tools: ["find"], modelAccess: "all", revision,
    });
    assert.equal(stale?.status, 409);
    serverOnline = true;
    orchestrator.providers.set("example-local", model("example-local", "llamacpp", localCalls));
    orchestrator.providers.set("example-other", model("example-other", "openai", otherCalls));
    const blocked = await chat.send({ pin: "example-local", message: "Where is the handbook?", wait: true });
    assert.equal(blocked.messages.at(-1)?.content, "Answer without MCP");
    const unblocked = await chat.send({ pin: "example-other", message: "Where is the handbook?", wait: true });
    assert.equal(unblocked.messages.at(-1)?.content, "Answer from the handbook");
    assert.deepEqual(toolCalls, ["handbook", "handbook"]);

    const lockdown = await mcpSourcesApi(orchestrator, "/api/mcp-sources", "POST", {
      id: "docs", url, tools: ["find"], modelAccess: "allow", backends: [],
    });
    assert.equal(lockdown?.status, 200);
    const lockedSource = loadConfig(configPath).mcpSources?.docs;
    assert.ok(lockedSource);
    assert.equal(mcpSourceAllowsBackend(lockedSource, "example-other"), false);
  } finally {
    await handler.close();
    await new Promise<void>((resolve) => { server.close(() => resolve()); server.closeAllConnections(); });
    if (storedEnv) delete process.env[storedEnv];
    if (previousState === undefined) delete process.env.AGENT_ORCHESTRATOR_STATE_DIR;
    else process.env.AGENT_ORCHESTRATOR_STATE_DIR = previousState;
    rmSync(dir, { recursive: true, force: true });
  }
});

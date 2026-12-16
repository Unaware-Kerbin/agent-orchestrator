import { createHash } from "node:crypto";
import { parseDocument } from "yaml";
import { z } from "zod";
import { readConfigYaml, writeConfigYaml } from "../config.js";
import { MCP_MODEL_ACCESS_MODES, isLocalModelBackend, mcpModelAccess, mcpSourceId, normalizeMcpSourceUrl } from "../mcp/source-config.js";
import { discoverMcpTools } from "../mcp/sources.js";
import type { Orchestrator } from "../orchestrator.js";
import type { McpSourceConfig } from "../types.js";
import { refreshRuntimeEnv, upsertSecrets } from "../secrets.js";

const form = z.object({
  id: z.string(),
  url: z.string(),
  token: z.string().trim().regex(/^[A-Za-z0-9._~+\/-]+=*$/).optional(),
  tools: z.array(z.string().min(1)).optional(),
  backends: z.array(z.string().min(1)).optional(),
  modelAccess: z.enum(MCP_MODEL_ACCESS_MODES).optional(),
  revision: z.string().max(64).optional(),
});

function sourceRevision(source: McpSourceConfig | undefined): string {
  return source ? createHash("sha256").update(JSON.stringify(source)).digest("hex") : "";
}

export async function mcpSourcesApi(orchestrator: Orchestrator, path: string, method: string, body: unknown) {
  if (path !== "/api/mcp-sources" && path !== "/api/mcp-sources/discover") return;
  refreshRuntimeEnv();
  orchestrator.syncFromDisk();
  const localBackends = Object.entries(orchestrator.config.backends)
    .filter(([, backend]) => isLocalModelBackend(backend));
  if (method === "GET" && path === "/api/mcp-sources") {
    return {
      status: 200,
      body: {
        sources: Object.entries(orchestrator.config.mcpSources ?? {}).map(([id, source]) => ({
          id, url: source.url, tools: source.tools, backends: source.backends,
          modelAccess: mcpModelAccess(source),
          revision: sourceRevision(source),
          hasKey: Boolean(source.tokenEnv && process.env[source.tokenEnv]?.trim()),
        })),
        backends: localBackends.map(([id, backend]) => ({ id, nickname: backend.nickname })),
      },
    };
  }
  if (method !== "POST") return { status: 405, body: { error: "Method not allowed" } };

  const submitted = form.safeParse(body);
  if (!submitted.success) return { status: 400, body: { error: "Enter a source name, MCP endpoint URL, and a bearer key if required." } };
  const draft = submitted.data;
  let id: string;
  let url: string;
  try {
    id = mcpSourceId(draft.id);
    url = normalizeMcpSourceUrl(draft.url);
  } catch (error) {
    return { status: 400, body: { error: (error as Error).message } };
  }
  const existing = Object.hasOwn(orchestrator.config.mcpSources ?? {}, id) ? orchestrator.config.mcpSources?.[id] : undefined;
  const storedEnv = existing?.url === url ? existing.tokenEnv : undefined;
  const token = draft.token ?? (storedEnv ? process.env[storedEnv]?.trim() : undefined);
  const selected = [...new Set(draft.tools ?? [])];
  const discoveryOnly = path.endsWith("/discover");
  if (!discoveryOnly && draft.revision !== undefined && draft.revision !== sourceRevision(existing)) {
    return { status: 409, body: { error: "This source already exists or changed since you opened it. Reopen it from Saved MCP sources before editing." } };
  }
  const modelAccess = draft.modelAccess ?? existing?.modelAccess ?? ((draft.backends ?? existing?.backends)?.length ? "allow" : "all");
  const backends = modelAccess === "all" ? [] : [...new Set(draft.backends ?? existing?.backends ?? [])];
  if (!discoveryOnly && backends.some((backendId) =>
    !existing?.backends?.includes(backendId) && !localBackends.some(([localId]) => localId === backendId))) {
    return { status: 400, body: { error: "Choose a configured local model for source access." } };
  }
  const currentYaml = discoveryOnly ? undefined : readConfigYaml(orchestrator.configPath);
  const newTools = selected.some((name) => existing?.url !== url || draft.token || !existing.tools.includes(name));
  if (discoveryOnly || newTools) {
    let tools;
    try {
      tools = await discoverMcpTools(url, token);
    } catch {
      return { status: 502, body: { error: "Could not list MCP lookup tools. Check the endpoint, server status, and bearer key." } };
    }
    if (discoveryOnly) return { status: 200, body: { tools } };
    const allowed = new Set(tools.map((tool) => tool.name));
    if (selected.some((name) => !allowed.has(name))) {
      return { status: 400, body: { error: "Some selected tools are unavailable or no longer marked read-only. Refresh the tool list." } };
    }
  }

  if (currentYaml === undefined || currentYaml !== readConfigYaml(orchestrator.configPath)) {
    return { status: 409, body: { error: "Settings changed while the server was checked. Try saving again." } };
  }
  const tokenEnv = draft.token
    ? `MCP_SOURCE_${createHash("sha256").update(id).digest("hex").slice(0, 16).toUpperCase()}_TOKEN`
    : storedEnv;
  const document = parseDocument(currentYaml);
  document.setIn(["mcpSources", id], {
    url, tools: selected, modelAccess, ...(tokenEnv ? { tokenEnv } : {}), ...(backends.length ? { backends } : {}),
  });
  const parsed = writeConfigYaml(document.toString({ lineWidth: 0 }), orchestrator.configPath);
  try {
    if (draft.token && tokenEnv) upsertSecrets({ [tokenEnv]: draft.token });
  } catch (error) {
    writeConfigYaml(currentYaml, orchestrator.configPath);
    throw error;
  }
  orchestrator.reloadConfig(parsed);
  return { status: 200, body: { ok: true, id } };
}

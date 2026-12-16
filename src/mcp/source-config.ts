import type { BackendConfig, McpModelAccess, McpSourceConfig } from "../types.js";
import { isLocalNetworkHost } from "./bind.js";

export const MCP_MODEL_ACCESS_MODES = ["all", "allow", "block"] as const satisfies readonly McpModelAccess[];

export function mcpModelAccess(source: McpSourceConfig): McpModelAccess {
  return source.modelAccess ?? (source.backends?.length ? "allow" : "all");
}

export function mcpSourceAllowsBackend(source: McpSourceConfig, backendId: string): boolean {
  const selected = source.backends?.includes(backendId) ?? false;
  switch (mcpModelAccess(source)) {
    case "allow": return selected;
    case "block": return !selected;
    case "all": return true;
  }
}

export function mcpSourceId(value: unknown): string {
  const id = typeof value === "string" ? value.trim() : "";
  if (!/^[a-z][a-z0-9-]{0,47}$/.test(id)) {
    throw new Error("Use a source name that starts with a lowercase letter and contains only lowercase letters, numbers, or hyphens.");
  }
  return id;
}

export function normalizeMcpSourceUrl(value: string): string {
  const url = URL.parse(value.trim());
  if (!url || url.username || url.password || url.search || url.hash) {
    throw new Error("Enter the MCP endpoint URL without credentials, a query, or a fragment.");
  }
  if (url.protocol !== "https:" && !(url.protocol === "http:" && isLocalNetworkHost(url.hostname))) {
    throw new Error("Use HTTPS for remote MCP endpoints. HTTP is supported on loopback and private IP addresses.");
  }
  return url.href;
}

export function isLocalModelBackend(backend: BackendConfig | undefined): boolean {
  if (!backend || backend.type === "cursor") return false;
  if (["lateinfer", "ollama", "llamacpp"].includes(backend.type)) return true;
  const endpoint = backend.type === "http" ? backend.url : backend.baseUrl;
  if (!endpoint) return backend.type === "vllm";
  const url = URL.parse(endpoint);
  return !!url && isLocalNetworkHost(url.hostname);
}

// Fixed-window rate limiting for /api/ask.
//
// Uses Upstash Redis over its REST API when configured (the Vercel Marketplace
// Upstash integration sets KV_REST_API_URL / KV_REST_API_TOKEN, or
// UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN), so limits hold across
// serverless instances. Without it, counts live in this instance's memory: fine
// locally, but on Vercel each instance keeps its own counts.

type Limit = {
  name: string;
  max: number;
  windowSeconds: number;
  scope: "ip" | "global";
};

export type RateLimitResult =
  | { ok: true }
  | { ok: false; retryAfterSeconds: number; scope: "ip" | "global" };

function envInt(name: string, fallback: number): number {
  const value = Number.parseInt(process.env[name] ?? "", 10);
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

const LIMITS: Limit[] = [
  { name: "minute", max: envInt("RATE_LIMIT_PER_MINUTE", 10), windowSeconds: 60, scope: "ip" },
  { name: "day", max: envInt("RATE_LIMIT_PER_DAY", 100), windowSeconds: 86_400, scope: "ip" },
  // Caps total model calls per day across all visitors, as a backstop on spend.
  { name: "global-day", max: envInt("RATE_LIMIT_GLOBAL_PER_DAY", 1000), windowSeconds: 86_400, scope: "global" },
];

const redisUrl = process.env.KV_REST_API_URL ?? process.env.UPSTASH_REDIS_REST_URL;
const redisToken = process.env.KV_REST_API_TOKEN ?? process.env.UPSTASH_REDIS_REST_TOKEN;

export const rateLimitStore = redisUrl && redisToken ? "redis" : "memory";

const memory = new Map<string, { count: number; expiresAt: number }>();

function incrementInMemory(keys: { key: string; ttl: number }[]): number[] {
  const now = Date.now();
  if (memory.size > 10_000) {
    for (const [key, entry] of memory) if (entry.expiresAt <= now) memory.delete(key);
  }
  return keys.map(({ key, ttl }) => {
    const entry = memory.get(key);
    if (!entry || entry.expiresAt <= now) {
      memory.set(key, { count: 1, expiresAt: now + ttl * 1000 });
      return 1;
    }
    entry.count += 1;
    return entry.count;
  });
}

async function incrementInRedis(keys: { key: string; ttl: number }[]): Promise<number[]> {
  const commands = keys.flatMap(({ key, ttl }) => [
    ["INCR", key],
    ["EXPIRE", key, String(ttl)],
  ]);
  const response = await fetch(`${redisUrl}/pipeline`, {
    method: "POST",
    headers: { Authorization: `Bearer ${redisToken}`, "Content-Type": "application/json" },
    body: JSON.stringify(commands),
    signal: AbortSignal.timeout(2_000),
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`Upstash returned HTTP ${response.status}`);
  const results = (await response.json()) as { result?: unknown; error?: string }[];
  return keys.map((_, index) => {
    const result = results[index * 2];
    if (!result || result.error || typeof result.result !== "number") {
      throw new Error(`Upstash INCR failed: ${result?.error ?? "no result"}`);
    }
    return result.result;
  });
}

export async function checkRateLimit(ip: string): Promise<RateLimitResult> {
  const nowSeconds = Math.floor(Date.now() / 1000);
  const windows = LIMITS.map((limit) => {
    const bucket = Math.floor(nowSeconds / limit.windowSeconds);
    const subject = limit.scope === "ip" ? ip : "all";
    return {
      limit,
      key: `quarterlens:rl:${limit.name}:${subject}:${bucket}`,
      ttl: limit.windowSeconds,
      resetsAt: (bucket + 1) * limit.windowSeconds,
    };
  });

  let counts: number[];
  if (rateLimitStore === "redis") {
    try {
      counts = await incrementInRedis(windows);
    } catch (error) {
      // Don't take the demo down if Redis blips; fall back to per-instance limits.
      console.error("Rate limit store unavailable, using in-memory limits:", error);
      counts = incrementInMemory(windows);
    }
  } else {
    counts = incrementInMemory(windows);
  }

  const exceeded = windows.find((window, index) => counts[index] > window.limit.max);
  if (!exceeded) return { ok: true };
  return {
    ok: false,
    retryAfterSeconds: Math.max(1, exceeded.resetsAt - nowSeconds),
    scope: exceeded.limit.scope,
  };
}

export function clientIp(request: Request): string {
  // On Vercel, x-forwarded-for is set by the platform, so the first entry is the client.
  const forwarded = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  return forwarded || request.headers.get("x-real-ip")?.trim() || "unknown";
}

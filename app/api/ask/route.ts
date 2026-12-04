import { NextResponse } from "next/server";
import { checkRateLimit, clientIp } from "@/lib/rate-limit";

// Two model attempts of up to 30 s each, plus retrieval.
export const maxDuration = 90;

const MAX_QUESTION_CHARS = 500;
const PIPELINE_TIMEOUT_MS = 80_000;

const UNAVAILABLE =
  process.env.NODE_ENV === "production"
    ? "QuarterLens couldn't generate an answer right now. Please try again in a moment."
    : "The retrieval pipeline is not running. In another terminal, run npm run pipeline.";

function pipelineAskUrl(): URL {
  const base = process.env.PIPELINE_URL ?? "http://127.0.0.1:8765";
  return new URL("ask", base.endsWith("/") ? base : `${base}/`);
}

function errorResponse(message: string, status: number, headers?: HeadersInit) {
  return NextResponse.json({ error: message }, { status, headers });
}

export async function POST(request: Request) {
  const limit = await checkRateLimit(clientIp(request));
  if (!limit.ok) {
    return errorResponse(
      limit.scope === "global"
        ? "The demo has reached its daily question limit. Please try again tomorrow."
        : "Too many questions, please try again shortly.",
      429,
      { "Retry-After": String(limit.retryAfterSeconds) },
    );
  }

  const body = (await request.json().catch(() => null)) as { question?: unknown } | null;
  if (!body || typeof body.question !== "string") {
    return errorResponse("Please send a question as text.", 400);
  }
  const question = body.question.trim();
  if (!question) {
    return errorResponse("Please enter a question.", 400);
  }
  if (question.length > MAX_QUESTION_CHARS) {
    return errorResponse(`Questions are limited to ${MAX_QUESTION_CHARS} characters.`, 400);
  }

  let response: Response;
  try {
    response = await fetch(pipelineAskUrl(), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: AbortSignal.timeout(PIPELINE_TIMEOUT_MS),
    });
  } catch (error) {
    console.error("Pipeline request failed:", error);
    return errorResponse(UNAVAILABLE, 503);
  }

  const text = await response.text();
  if (!response.ok) {
    // Log the upstream body; never forward it to the client.
    console.error(`Pipeline returned HTTP ${response.status}: ${text.slice(0, 1000)}`);
    if (response.status === 400 || response.status === 422) {
      return errorResponse("Please enter a question of up to 500 characters.", 400);
    }
    return errorResponse(
      "QuarterLens couldn't generate an answer right now. Please try again in a moment.",
      503,
    );
  }

  try {
    return NextResponse.json(JSON.parse(text));
  } catch {
    console.error(`Pipeline returned invalid JSON: ${text.slice(0, 1000)}`);
    return errorResponse(
      "QuarterLens couldn't generate an answer right now. Please try again in a moment.",
      502,
    );
  }
}

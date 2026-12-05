import { NextResponse, type NextRequest } from "next/server";
import {
  SESSION_COOKIE,
  SESSION_QUESTION_LIMIT,
  SESSION_TTL_SECONDS,
  checkRateLimit,
  clientIp,
  refundSessionQuestion,
  sessionIdFrom,
  takeSessionQuestion,
} from "@/lib/rate-limit";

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

export async function POST(request: NextRequest) {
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

  const session = sessionIdFrom(request.cookies.get(SESSION_COOKIE)?.value);
  const allowance = await takeSessionQuestion(session.id);

  // Every response from here on carries the session cookie and what is left.
  const finish = async (result: NextResponse, refund = false) => {
    let remaining = allowance.remaining;
    if (refund && allowance.ok) {
      await refundSessionQuestion(session.id);
      remaining += 1;
    }
    result.headers.set("X-Questions-Remaining", String(remaining));
    result.headers.set("X-Questions-Limit", String(SESSION_QUESTION_LIMIT));
    if (session.isNew) {
      result.cookies.set(SESSION_COOKIE, session.id, {
        httpOnly: true,
        sameSite: "lax",
        secure: process.env.NODE_ENV === "production",
        maxAge: SESSION_TTL_SECONDS,
        path: "/",
      });
    }
    return result;
  };

  if (!allowance.ok) {
    return finish(
      errorResponse(
        `This demo allows ${SESSION_QUESTION_LIMIT} questions per visitor. Please come back tomorrow to ask more.`,
        429,
      ),
    );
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
    return finish(errorResponse(UNAVAILABLE, 503), true);
  }

  const text = await response.text();
  if (!response.ok) {
    // Log the upstream body; never forward it to the client.
    console.error(`Pipeline returned HTTP ${response.status}: ${text.slice(0, 1000)}`);
    if (response.status === 400 || response.status === 422) {
      return finish(errorResponse("Please enter a question of up to 500 characters.", 400), true);
    }
    return finish(
      errorResponse(
        "QuarterLens couldn't generate an answer right now. Please try again in a moment.",
        503,
      ),
      true,
    );
  }

  try {
    return finish(NextResponse.json(JSON.parse(text)));
  } catch {
    console.error(`Pipeline returned invalid JSON: ${text.slice(0, 1000)}`);
    return finish(
      errorResponse(
        "QuarterLens couldn't generate an answer right now. Please try again in a moment.",
        502,
      ),
      true,
    );
  }
}

"""HTTP wrapper around hybrid retrieval and answer generation."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_ROOT.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env")

from answer_question import (  # noqa: E402
    ABSTAIN_PREFIX,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    ContentFilterError,
    EmptyAnswerError,
    build_context,
    generate_answer,
    generate_azure_answer,
)
from retrieval import load_chunks, retrieve  # noqa: E402
from units import billion_metrics, format_value, metric_label, unit_label  # noqa: E402


HOST = "127.0.0.1"
PORT = 8765
TOP_K = 4
MAX_QUESTION_CHARS = 500
PIPELINE_LOCK = threading.Lock()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("quarterlens")

app = FastAPI(title="QuarterLens retrieval")

COVERAGE_NOTE = (
    "The reports cover Infosys for fiscal year 2026 (Q1, Q2, Q3 and Q4 FY2026 "
    "and the full year), with FY2025 figures shown only as prior-year comparisons."
)
FALLBACK_ABSTENTION = (
    f"{ABSTAIN_PREFIX} I couldn't produce a reliable answer to this question from "
    f"them. {COVERAGE_NOTE}"
)
UNAVAILABLE_MESSAGE = (
    "QuarterLens couldn't generate an answer right now. Please try again in a moment."
)


class AskRequest(BaseModel):
    question: str = ""


# --- Scope check ------------------------------------------------------------

_FISCAL_YEAR = re.compile(
    r"\b(?:FY|fiscal(?:\s+year)?|financial\s+year)\s*'?\s*(\d{4}|\d{2})\b",
    re.IGNORECASE,
)
_YEAR_RANGE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2})\b")  # "2023-24" = FY2024
_CALENDAR_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")

_CORPUS_YEARS: tuple[set[int], set[int]] | None = None
_BILLION_METRICS: set[str] | None = None


def corpus_years() -> tuple[set[int], set[int]]:
    """Fiscal years and calendar years that appear anywhere in the indexed chunks."""
    global _CORPUS_YEARS
    if _CORPUS_YEARS is None:
        fiscal: set[int] = set()
        calendar: set[int] = set()
        for chunk in load_chunks():
            text = " ".join([
                str(chunk.get("content") or ""),
                " ".join(str(h) for h in chunk.get("headers") or []),
                " ".join(str(s) for s in chunk.get("section_path") or []),
            ])
            fiscal |= {int(y) for y in re.findall(r"FY\s?(\d{4})", text)}
            calendar |= {int(y) for y in _CALENDAR_YEAR.findall(text)}
        _CORPUS_YEARS = (fiscal, calendar)
    return _CORPUS_YEARS


def uncovered_period(question: str) -> str | None:
    """Name the first period the question asks about that the reports don't contain."""
    fiscal, calendar = corpus_years()
    remaining = question

    for match in _YEAR_RANGE.finditer(question):
        year = int(match.group(1)) + 1
        if year not in fiscal:
            return f"FY{year}"
        remaining = remaining.replace(match.group(0), " ")

    for match in _FISCAL_YEAR.finditer(remaining):
        raw = match.group(1)
        year = int(raw) if len(raw) == 4 else 2000 + int(raw)
        if year not in fiscal:
            return f"FY{year}"
    remaining = _FISCAL_YEAR.sub(" ", remaining)

    for match in _CALENDAR_YEAR.finditer(remaining):
        year = int(match.group(1))
        if year not in calendar:
            return str(year)
    return None


# --- Response shapes --------------------------------------------------------


def abstention(question: str, headline: str) -> dict[str, Any]:
    """The normal answer shape, with no evidence attached."""
    return {
        "question": question,
        "found": False,
        "headline": headline,
        "bullets": [],
        "footnote": "",
        "citations": [],
        "table": None,
        "evidence": [],
    }


def is_model_abstention(answer: str) -> bool:
    """True when the answer opens with the abstention sentence the prompt asks for."""
    opening = answer.lstrip(" *_#>\"'").replace("’", "'").lower()
    return opening.startswith("i can't find that in the supplied reports")


def evidence_from_results(results: list[dict]) -> tuple[list[dict], list[dict], dict | None]:
    """Turn retrieved chunks into the cards and table the web UI renders."""
    global _BILLION_METRICS
    if _BILLION_METRICS is None:
        _BILLION_METRICS = billion_metrics(load_chunks())

    evidence = []
    citations = []
    table_rows = []

    for item in results:
        chunk = item["chunk"]
        label_number = len(evidence) + 1
        evidence_id = f"E{label_number}"
        headers = chunk.get("headers") if isinstance(chunk.get("headers"), list) else []
        values = chunk.get("values") if isinstance(chunk.get("values"), dict) else {}
        title = str(chunk.get("title") or "Evidence")
        in_billions = title in _BILLION_METRICS
        label = metric_label(chunk, in_billions=in_billions)
        cells = [
            format_value(values.get(header, ""), chunk, in_billions=in_billions)
            for header in headers
        ]
        document = str(chunk.get("source_document") or "Unknown document")
        page = str(chunk.get("source_page") or "")

        evidence.append({
            "id": evidence_id,
            "document": document,
            "page": page,
            "section": str(chunk.get("table_title") or "Retrieved excerpt"),
            "unitNote": str(chunk.get("unit_note") or ""),
            "columns": [str(header) for header in headers],
            "rows": [
                {
                    "label": label,
                    "cells": cells,
                    "emphasize": True,
                }
            ] if headers else [],
            "metric": title,
            "unit": unit_label(chunk, in_billions=in_billions),
        })
        citations.append({
            "id": evidence_id,
            "label": f"{document}, page {page} — {label}",
        })
        preview = " | ".join(
            f"{header}: {cell}" for header, cell in list(zip(headers, cells))[:3]
        )
        table_rows.append([label, preview or str(chunk.get("content") or "")[:180], document, page])

    table = None
    if table_rows:
        table = {
            "headers": ["Metric", "Retrieved values", "Document", "Page"],
            "rows": table_rows,
        }

    return evidence, citations, table


# --- Answering --------------------------------------------------------------


class ModelUnavailableError(RuntimeError):
    """The model could not be reached after a retry."""


def generate_with_retry(question: str, context: str) -> str | None:
    """Ask the model, retrying once. Returns None when it should abstain."""
    provider = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()

    def call(retry: bool) -> str:
        if provider == "azure":
            # The retry skips reasoning so it can't run out of tokens the same way.
            return generate_azure_answer(
                question, context, reasoning_effort="minimal" if retry else None
            )
        return generate_answer(
            question,
            context,
            model=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
            ollama_url=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        )

    last_error: Exception | None = None
    for attempt in (1, 2):
        try:
            return call(retry=attempt == 2)
        except ContentFilterError as exc:
            log.warning("Model content filter, abstaining: %s", exc)
            return None
        except EmptyAnswerError as exc:
            log.warning("Empty model answer (attempt %d): %s", attempt, exc)
            last_error = exc
        except Exception as exc:  # noqa: BLE001 - logged, retried, then surfaced generically
            log.warning("Model call failed (attempt %d): %s", attempt, exc)
            last_error = exc

    if isinstance(last_error, EmptyAnswerError):
        return None
    raise ModelUnavailableError(str(last_error)) from last_error


def answer_question(question: str) -> dict[str, Any]:
    """Retrieve evidence, then ask the configured model from that evidence only."""
    period = uncovered_period(question)
    if period:
        log.info("Out-of-scope period %s, abstaining without a model call.", period)
        return abstention(
            question,
            f"{ABSTAIN_PREFIX} They don't include {period}. {COVERAGE_NOTE}",
        )

    with PIPELINE_LOCK:
        results = retrieve(question, rerank=True)
        selected = results[:TOP_K]
        context, _citations = build_context(selected)
        generated = generate_with_retry(question, context)
        if generated is None:
            return abstention(question, FALLBACK_ABSTENTION)
        if is_model_abstention(generated):
            # The model's extra sentences cite excerpts that don't answer the
            # question, so show the standard abstention without them.
            log.info("Model abstained; returning without evidence.")
            return abstention(question, f"{ABSTAIN_PREFIX} {COVERAGE_NOTE}")

        headline = re.sub(r"\[S(\d+)\]", r"[E\1]", generated)
        evidence, citations, table = evidence_from_results(selected)

        return {
            "question": question,
            "found": True,
            "headline": headline,
            "bullets": [],
            "footnote": "",
            "citations": citations,
            "table": table,
            "evidence": evidence,
        }


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/ask", response_model=None)
def ask(body: AskRequest) -> dict[str, Any] | JSONResponse:
    question = body.question.strip()
    if not question:
        return JSONResponse({"error": "Please enter a question."}, status_code=400)
    if len(question) > MAX_QUESTION_CHARS:
        return JSONResponse(
            {"error": f"Questions are limited to {MAX_QUESTION_CHARS} characters."},
            status_code=400,
        )
    try:
        return answer_question(question)
    except ModelUnavailableError:
        log.exception("Model unavailable for question %r", question[:200])
        return JSONResponse({"error": UNAVAILABLE_MESSAGE}, status_code=503)
    except Exception:  # noqa: BLE001 - details go to the server log, not the client
        log.exception("Pipeline failed for question %r", question[:200])
        return JSONResponse({"error": UNAVAILABLE_MESSAGE}, status_code=500)


def main() -> int:
    import uvicorn

    print("Loading embedding and reranking models...")
    try:
        retrieve("Infosys revenue Q1 FY2026", rerank=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Startup retrieval warmup skipped: {exc}")
    print(f"Retrieval pipeline listening on http://{HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

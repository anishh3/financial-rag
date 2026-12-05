"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Building2,
  ChevronDown,
  ChevronUp,
  List,
  Send,
  Settings,
  UserRound,
} from "lucide-react";
import Link from "next/link";
import { SUGGESTIONS } from "@/lib/questions";
import { useQuarterLens, type Turn } from "./AppShell";

function RichLine({ text }: { text: string }) {
  const parts = text.split(/(US\$ [\d,.]+(?: million| billion)?|Rs [\d,.]+ crore)/g);
  return parts.map((part, index) =>
    part.startsWith("US$") || part.startsWith("Rs") ? (
      <strong key={index}>{part}</strong>
    ) : (
      <span key={index}>{part}</span>
    ),
  );
}

function TurnView({
  turn,
  selected,
  onSelect,
}: {
  turn: Turn;
  selected: boolean;
  onSelect: () => void;
}) {
  const [detailsOpen, setDetailsOpen] = useState(true);
  const answer = turn.answer;

  return (
    <>
      <article className="question-row">
        <span className="avatar">
          <UserRound size={18} />
        </span>
        <div>
          <h2>{turn.question}</h2>
        </div>
        <time>{turn.timeLabel}</time>
      </article>

      <article
        className={selected ? "answer-card selected" : "answer-card"}
        onClick={onSelect}
      >
        <div className="answer-kicker">
          <BarChart3 size={16} />
          QuarterLens Answer
        </div>
        {turn.status === "loading" ? (
          <p className="headline">Searching the reports and drafting an answer…</p>
        ) : null}
        {turn.status === "error" ? <p className="headline">{turn.error}</p> : null}
        {answer ? (
          <>
            <p className="headline">
              <RichLine text={answer.headline} />
            </p>
            {answer.bullets.length > 0 ? (
              <ul>
                {answer.bullets.map((bullet) => (
                  <li key={bullet}>{bullet}</li>
                ))}
              </ul>
            ) : null}
            {answer.citations.length > 0 ? (
              <div className="citations">
                {answer.citations.map((citation) => (
                  <span key={citation.id}>
                    <b>{citation.id}</b> {citation.label}
                  </span>
                ))}
              </div>
            ) : null}
          </>
        ) : null}
      </article>

      {answer?.table ? (
        <section className="panel">
          <button
            type="button"
            className="panel-toggle"
            onClick={() => setDetailsOpen((open) => !open)}
          >
            <span>
              <List size={16} />
              Supporting Details
            </span>
            {detailsOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {detailsOpen ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    {answer.table.headers.map((header) => (
                      <th key={header}>{header}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {answer.table.rows.map((row) => (
                    <tr key={row.join("|")}>
                      {row.map((cell, index) => (
                        <td key={`${cell}-${index}`}>{cell}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </section>
      ) : null}
    </>
  );
}

export function ChatWorkspace() {
  const { turns, loading, allowance, ask } = useQuarterLens();
  const outOfQuestions = allowance?.remaining === 0;
  const [draft, setDraft] = useState("");
  const [evidenceOpen, setEvidenceOpen] = useState(true);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  // Show the newest answer's sources and scroll to it whenever a question is added.
  const latestId = turns.length > 0 ? turns[turns.length - 1].id : null;
  useEffect(() => {
    setSelectedId(latestId);
    setEvidenceOpen(true);
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [latestId]);

  // Keep the newest answer in view as it replaces the "searching" placeholder.
  const latestStatus = turns.length > 0 ? turns[turns.length - 1].status : null;
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [latestStatus]);

  const selectedTurn =
    turns.find((turn) => turn.id === selectedId) ?? turns[turns.length - 1];
  const evidence = selectedTurn?.answer?.evidence;

  function submit(event: FormEvent) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || loading || outOfQuestions) return;
    ask(text);
    setDraft("");
  }

  return (
    <section className="chat">
      <header className="topbar">
        <h1>Financial Report Q&A</h1>
        <div className="top-actions">
          <label className="company">
            <Building2 size={16} />
            <select aria-label="Company" defaultValue="infosys">
              <option value="infosys">Infosys (Current)</option>
            </select>
          </label>
          <Link href="/settings" className="icon-button" aria-label="Settings">
            <Settings size={18} />
          </Link>
        </div>
      </header>

      {turns.length > 0 ? (
        <div className="workspace">
          <div className="thread">
            {turns.map((turn) => (
              <TurnView
                key={turn.id}
                turn={turn}
                selected={turn.id === selectedTurn?.id}
                onSelect={() => {
                  setSelectedId(turn.id);
                  setEvidenceOpen(true);
                }}
              />
            ))}
            <div ref={endRef} />
          </div>

          <aside className="evidence">
            <button
              type="button"
              className="panel-toggle"
              onClick={() => setEvidenceOpen((open) => !open)}
            >
              <span>Source Evidence ({evidence?.length ?? 0})</span>
              {evidenceOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
            </button>
            {evidenceOpen && evidence ? (
              evidence.length > 0 ? (
                <div className="evidence-list">
                  {evidence.map((card) => (
                    <article key={card.id} className="evidence-card">
                      <header>
                        <b>{card.id}</b>
                        <span>
                          {card.document}
                          {" · "}
                          {/^\d+$/.test(card.page) ? `Page ${card.page}` : card.page}
                        </span>
                      </header>
                      <h3>{card.section}</h3>
                      <p>{card.unitNote}</p>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Particulars</th>
                              {card.columns.map((column) => (
                                <th key={column}>{column}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {card.rows.map((row) => (
                              <tr
                                key={row.label}
                                className={row.emphasize ? "emphasize" : undefined}
                              >
                                <td>{row.label}</td>
                                {row.cells.map((cell, index) => (
                                  <td key={`${cell}-${index}`}>{cell}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <dl>
                        <div>
                          <dt>Metric</dt>
                          <dd>{card.metric}</dd>
                        </div>
                        <div>
                          <dt>Unit</dt>
                          <dd>{card.unit}</dd>
                        </div>
                        <div>
                          <dt>Document</dt>
                          <dd>{card.document}</dd>
                        </div>
                        <div>
                          <dt>Page</dt>
                          <dd>{card.page}</dd>
                        </div>
                      </dl>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="empty-evidence">
                  No source excerpt matched this question.
                </p>
              )
            ) : null}
          </aside>
        </div>
      ) : (
        <div className="empty-state">
          <BarChart3 size={28} />
          <h2>Ask a question about Infosys FY2026</h2>
          <p>
            QuarterLens answers from indexed results for revenue, profit, margin,
            EPS, and headcount, and shows the source line beside the answer.
          </p>
        </div>
      )}

      <form className="composer" onSubmit={submit}>
        <input
          aria-label="Ask a question about Infosys financial reports"
          placeholder={
            outOfQuestions
              ? "You've used this session's demo questions"
              : "Ask a question about Infosys financial reports..."
          }
          disabled={outOfQuestions}
          value={draft}
          maxLength={500}
          onChange={(event) => setDraft(event.target.value)}
        />
        <button type="submit" aria-label="Send question" disabled={!draft.trim() || loading || outOfQuestions}>
          <Send size={18} />
        </button>
      </form>
      <p className="scope-note">
        Demo over public Infosys filings (Q1, Q2, Q3, FY2026).
        {allowance
          ? allowance.remaining > 0
            ? ` ${allowance.remaining} of ${allowance.limit} questions left in this session.`
            : ` You've used all ${allowance.limit} demo questions. Come back tomorrow to ask more.`
          : null}
      </p>
      <div className="suggestions">
        {SUGGESTIONS.map((suggestion) => (
          <button
            key={suggestion}
            type="button"
            disabled={loading || outOfQuestions}
            onClick={() => ask(suggestion)}
          >
            {suggestion}
          </button>
        ))}
      </div>
    </section>
  );
}

"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  FileText,
  Home,
  Menu,
  MessageSquare,
  Plus,
  Settings,
  X,
} from "lucide-react";
import type { AnswerResult } from "@/lib/types";

export type Turn = {
  id: number;
  question: string;
  timeLabel: string;
  status: "loading" | "done" | "error";
  answer?: AnswerResult;
  error?: string;
};

type QuarterLensContextValue = {
  turns: Turn[];
  loading: boolean;
  /** Questions left in this browser session, once the server has told us. */
  allowance: { remaining: number; limit: number } | null;
  ask: (question: string) => void;
  startNew: () => void;
};

const QuarterLensContext = createContext<QuarterLensContextValue | null>(null);

export function useQuarterLens() {
  const value = useContext(QuarterLensContext);
  if (!value) {
    throw new Error("useQuarterLens must be used inside AppShell");
  }
  return value;
}

const NAV = [
  { href: "/home", label: "Home", icon: Home },
  { href: "/", label: "Chat", icon: MessageSquare },
  { href: "/documents", label: "Documents", icon: FileText },
  { href: "/settings", label: "Settings", icon: Settings },
];

function nowLabel() {
  return new Date().toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
  });
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [allowance, setAllowance] = useState<{ remaining: number; limit: number } | null>(
    null,
  );
  const nextId = useRef(1);

  const updateTurn = useCallback((id: number, patch: Partial<Turn>) => {
    // After "New Question" the turn is gone, so a late response is dropped.
    setTurns((current) =>
      current.map((turn) => (turn.id === id ? { ...turn, ...patch } : turn)),
    );
  }, []);

  const ask = useCallback(
    (question: string) => {
      const text = question.trim();
      if (!text) return;
      const id = nextId.current++;
      setTurns((current) => [
        ...current,
        { id, question: text, timeLabel: `Today at ${nowLabel()}`, status: "loading" },
      ]);
      setOpen(false);
      if (pathname !== "/") router.push("/");

      fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text }),
      })
        .then(async (response) => {
          const remaining = response.headers.get("X-Questions-Remaining");
          const limit = response.headers.get("X-Questions-Limit");
          if (remaining !== null && limit !== null) {
            setAllowance({ remaining: Number(remaining), limit: Number(limit) });
          }
          // A platform error page may not be JSON, so never assume a body shape.
          const data = (await response.json().catch(() => null)) as
            | (AnswerResult & { error?: string })
            | null;
          if (!response.ok || !data || typeof data.headline !== "string") {
            const fallback =
              response.status === 429
                ? "Too many questions, please try again shortly."
                : "QuarterLens couldn't generate an answer right now. Please try again in a moment.";
            updateTurn(id, { status: "error", error: data?.error || fallback });
            return;
          }
          updateTurn(id, { status: "done", answer: data });
        })
        .catch(() => {
          updateTurn(id, {
            status: "error",
            error: "Couldn't reach QuarterLens. Check your connection and try again.",
          });
        });
    },
    [pathname, router, updateTurn],
  );

  const startNew = useCallback(() => {
    setTurns([]);
    setOpen(false);
    if (pathname !== "/") router.push("/");
  }, [pathname, router]);

  const loading = turns.some((turn) => turn.status === "loading");
  const value = useMemo<QuarterLensContextValue>(
    () => ({ turns, loading, allowance, ask, startNew }),
    [turns, loading, allowance, ask, startNew],
  );

  return (
    <QuarterLensContext.Provider value={value}>
      <div className="shell">
        <aside className={open ? "sidebar open" : "sidebar"}>
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            <span>QuarterLens</span>
          </div>
          <button className="new-question" type="button" onClick={value.startNew}>
            <Plus size={18} />
            New Question
          </button>
          <nav className="nav">
            {NAV.map((item) => {
              const Icon = item.icon;
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={active ? "nav-link active" : "nav-link"}
                  onClick={() => setOpen(false)}
                >
                  <Icon size={18} />
                  {item.label}
                </Link>
              );
            })}
          </nav>
          <a
            className="studio-link"
            href="https://www.inferastudio.in"
            target="_blank"
            rel="noopener noreferrer"
          >
            Built by Infera Studio
          </a>
        </aside>
        {open ? (
          <button
            className="backdrop"
            type="button"
            aria-label="Close menu"
            onClick={() => setOpen(false)}
          />
        ) : null}
        <div className="content">
          <button
            className="menu-button"
            type="button"
            aria-label="Open menu"
            onClick={() => setOpen(true)}
          >
            {open ? <X size={18} /> : <Menu size={18} />}
          </button>
          {children}
        </div>
      </div>
    </QuarterLensContext.Provider>
  );
}

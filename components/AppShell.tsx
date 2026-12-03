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
          const data = (await response.json()) as AnswerResult & { error?: string };
          if (!response.ok) throw new Error(data.error || "Retrieval failed.");
          updateTurn(id, { status: "done", answer: data });
        })
        .catch((caught: unknown) => {
          updateTurn(id, {
            status: "error",
            error: caught instanceof Error ? caught.message : "Retrieval failed.",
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
    () => ({ turns, loading, ask, startNew }),
    [turns, loading, ask, startNew],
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

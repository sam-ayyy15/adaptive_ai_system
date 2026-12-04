import clsx from "clsx";
import { Activity, Brain, Database, Home, LayoutDashboard, Lightbulb, PlayCircle } from "lucide-react";
import type { ComponentType } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { useMode } from "../lib/mode";

type Item = { to: string; label: string; icon: ComponentType<{ size?: number }> };
const SIMPLE: Item[] = [
  { to: "/", label: "Home", icon: Home },
  { to: "/flu", label: "Flu Surge Warning", icon: Activity },
  { to: "/datasets", label: "Datasets", icon: Database },
  { to: "/how", label: "How it works", icon: Lightbulb },
];
const TECHNICAL: Item[] = [
  { to: "/technical", label: "Technical overview", icon: LayoutDashboard },
  { to: "/runs", label: "Pipeline runs", icon: PlayCircle },
  { to: "/meta", label: "Meta-learning", icon: Brain },
];

function NavItem({ to, label, icon: Icon }: Item) {
  return (
    <NavLink to={to} end={to === "/"}
      className={({ isActive }) => clsx("flex items-center gap-2 rounded-lg px-2.5 py-2 text-sm",
        isActive ? "bg-blue-50 font-semibold text-[#1757ac]" : "text-[var(--text-secondary)] hover:bg-gray-50 hover:text-[var(--text-primary)]")}>
      <Icon size={16} /> {label}
    </NavLink>
  );
}

export default function Layout() {
  const { technical, setTechnical } = useMode();
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 flex h-screen w-60 shrink-0 flex-col border-r border-[var(--border)] bg-white px-3 py-4 print:hidden">
        <div className="px-2">
          <div className="text-[15px] font-bold leading-tight">IRAP</div>
          <div className="text-[11px] leading-snug text-[var(--text-secondary)]">Automatic prediction models with risk scoring</div>
        </div>
        <nav className="mt-6 flex flex-col gap-0.5">
          {SIMPLE.map((i) => <NavItem key={i.to} {...i} />)}
          {technical && (
            <>
              <div className="mt-4 px-2.5 pb-1 text-[10.5px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">Technical</div>
              {TECHNICAL.map((i) => <NavItem key={i.to} {...i} />)}
            </>
          )}
        </nav>
        <div className="mt-auto space-y-3 px-2">
          <label className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-[var(--border)] px-2.5 py-2 text-sm">
            <span>
              <span className="block font-medium">Technical details</span>
              <span className="block text-[11px] text-[var(--text-secondary)]">{technical ? "Showing all metrics" : "Simple view"}</span>
            </span>
            <button role="switch" aria-checked={technical} onClick={() => setTechnical(!technical)}
              className={clsx("relative h-5 w-9 shrink-0 rounded-full transition", technical ? "bg-[#1b64be]" : "bg-gray-300")}>
              <span className={clsx("absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition", technical ? "left-[18px]" : "left-0.5")} />
            </button>
          </label>
          <div className="text-[10.5px] leading-snug text-[var(--text-secondary)]">
            Implementation of “Model Management and Hyperparameter Optimization in Predictive Regression Pipelines”, ICoICI-2025. All data are real.
          </div>
        </div>
      </aside>
      <main className="min-w-0 flex-1 px-8 py-6 print:px-0 print:py-0">
        <Outlet />
      </main>
    </div>
  );
}
